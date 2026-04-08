"""
pipeline/cleaning/cleaner.py
----------------------------------
Data cleaning pipeline for sensor readings.

Why cleaning matters here

PLC and sensor data from MQTT brokers is noisy in several predictable ways:

  1. Duplicate messages -- MQTT QoS 1 guarantees at-least-once delivery,
     so the same reading can arrive twice within milliseconds.

  2. Missing values -- sensors go offline, cables fail, PLC scan cycles
     skip a tag. A gap in readings looks like a zero or NULL and will
     corrupt rolling averages and the anomaly model.

  3. Physical outliers -- a flowmeter reading of 99999.0 m³ or -1.0 m³
     is a sensor fault, not real data. If fed to the ML model it will
     produce false anomaly alerts.

  4. Type errors -- some plant firmware publishes values as strings
     ("12.5") rather than numbers. PostgreSQL will reject them at insert
     or silently coerce them.

  5. Stuck sensors -- a sensor that reports exactly the same value for
     30+ minutes is likely offline or stuck. This needs flagging for the
     job card scheduler.

Cleaning strategy

  -- All cleaning decisions are non-destructive: the original value is
    preserved in the cleaning_audit table alongside the action taken and
    the reason. Nothing is silently deleted.

  -- Cleaning runs as a scheduled batch job over a configurable time
    window (default: last 15 minutes of ingested data). It can also be
    invoked manually for historical backfill.

  -- Cleaned data is written to a separate sensor_data_clean table
    (or a 'is_clean' flag column, configurable). ML models and Grafana
    dashboards read from the clean table only.

Author : Mqondisi Magagula
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from pipeline.cleaning.audit import AuditLogger

logger = logging.getLogger(__name__)

#--------------------------------------------------------------
# Configuration 

@dataclass
class CleaningConfig:
    """
    Cleaning parameters -- tunable per deployment without code changes.

    Attributes
    ----------
    dedup_window_ms : int
        Two readings from the same sensor within this window (milliseconds)
        are considered duplicates. Default 500 ms matches MQTT QoS 1 retry
        behaviour observed in the field.

    iqr_multiplier : float
        Readings beyond median ± iqr_multiplier * IQR are flagged as
        outliers. 1.5 is the standard Tukey fence; we use 2.5 here because
        legitimate rapid-fill events can produce large spikes.

    zscore_threshold : float
        Secondary outlier check. Readings more than this many standard
        deviations from the rolling mean are flagged.

    stuck_sensor_window_min : int
        If a sensor reports the same value for this many consecutive minutes,
        it is flagged as potentially stuck / offline.

    min_valid_flow : float
        Physical lower bound for flow readings. Negative flow is impossible.

    max_valid_flow : float
        Physical upper bound. Plant-specific; override via plants.yaml.
    """
    dedup_window_ms:       int   = 500
    iqr_multiplier:        float = 2.5
    zscore_threshold:      float = 3.5
    stuck_sensor_window_min: int = 30
    min_valid_flow:        float = 0.0
    max_valid_flow:        float = 10_000.0

#---------------------------------------------------------------------------S
# Main cleaner 

class SensorDataCleaner:
    """
    Applies all cleaning rules to a DataFrame of raw sensor_data rows.

    Usage
    
    cleaner = SensorDataCleaner(config, audit_logger)
    clean_df, report = cleaner.clean(raw_df)

    The returned DataFrame has an extra 'is_clean' boolean column.
    Rows that failed any check have is_clean=False and a corresponding
    row in the audit table explaining why.
    """

    def __init__(self, config: CleaningConfig, audit: AuditLogger):
        self.config = config
        self.audit  = audit
#--------------------------------------------------------------------------------------------------
    #  Public entry point 

    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """
        Run all cleaning rules in sequence.
        Parameters
        ----------
        df : pd.DataFrame
            Raw sensor_data rows. Expected columns:
            id, plant_id, sensor_id, measurement_type, value, unit, timestamp

        Returns
        -------
        df : pd.DataFrame
            Same rows with is_clean column added.
        report : dict
            Summary counts of each cleaning action taken.
        """
        if df.empty:
            logger.info("Cleaner: empty DataFrame -- nothing to clean")
            return df, {}

        df = df.copy()
        df['is_clean']      = True
        df['clean_issues']  = ''

        report = {}

        df, report['type_coercion']       = self._coerce_types(df)
        df, report['range_violations']    = self._check_physical_range(df)
        df, report['exact_duplicates']    = self._remove_exact_duplicates(df)
        df, report['time_window_dups']    = self._remove_time_window_duplicates(df)
        df, report['missing_values']      = self._handle_missing_values(df)
        df, report['iqr_outliers']        = self._flag_iqr_outliers(df)
        df, report['zscore_outliers']     = self._flag_zscore_outliers(df)
        df, report['stuck_sensors']       = self._detect_stuck_sensors(df)

        dirty_count = (~df['is_clean']).sum()
        total       = len(df)
        logger.info(
            f"Cleaning complete -- {dirty_count}/{total} rows flagged "
            f"({dirty_count/total*100:.1f}%)"
        )
        self.audit.write_report(report)
        return df, report

    #  Step 1: Type coercion 

    def _coerce_types(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Ensure value column is float and timestamp is datetime.

        Some plant firmware publishes values as JSON strings ("12.5").
        Rows that cannot be coerced are flagged dirty and value set to NaN
        so downstream steps can impute or drop them cleanly.
        """
        original_value = df['value'].copy()

        df['value']     = pd.to_numeric(df['value'], errors='coerce')
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)

        coerced_mask = df['value'].isna() & original_value.notna()
        count = coerced_mask.sum()

        if count:
            df.loc[coerced_mask, 'is_clean']     = False
            df.loc[coerced_mask, 'clean_issues'] += 'type_coercion_failed;'
            self.audit.log_rows(
                df[coerced_mask], action='type_coercion_failed',
                reason='Value could not be coerced to float'
            )
            logger.warning(f"Type coercion: {count} rows had non-numeric values")

        return df, int(count)

    #  Step 2: Physical range check 

    def _check_physical_range(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Flag readings that violate known physical bounds.

        Flow values must be => 0 (negative flow is impossible with a unidirectional
        flowmeter). Values above max_valid_flow are sensor saturation / fault.
        """
        flow_mask = df['measurement_type'].isin(['continuous', 'daily', 'monthly'])

        below_min = flow_mask & (df['value'] < self.config.min_valid_flow)
        above_max = flow_mask & (df['value'] > self.config.max_valid_flow)
        bad_mask  = below_min | above_max

        count = bad_mask.sum()
        if count:
            df.loc[bad_mask, 'is_clean']     = False
            df.loc[bad_mask, 'clean_issues'] += 'physical_range_violation;'
            self.audit.log_rows(
                df[bad_mask], action='physical_range_violation',
                reason=f'Value outside [{self.config.min_valid_flow}, {self.config.max_valid_flow}]'
            )
            logger.warning(f"Physical range: {count} rows out of bounds")

        return df, int(count)

    # Step 3: Exact deduplication 

    def _remove_exact_duplicates(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Remove rows where (plant_id, sensor_id, value, timestamp) are identical.

        MQTT QoS 1 guarantees at-least-once delivery. The broker will retry
        a message if it does not receive an ACK within the retry window,
        which can produce exact duplicate rows in TimescaleDB.
        """
        key_cols  = ['plant_id', 'sensor_id', 'value', 'timestamp']
        dup_mask  = df.duplicated(subset=key_cols, keep='first')
        count     = dup_mask.sum()

        if count:
            self.audit.log_rows(
                df[dup_mask], action='exact_duplicate_removed',
                reason='Identical plant_id/sensor_id/value/timestamp'
            )
            df = df[~dup_mask].reset_index(drop=True)
            logger.info(f"Exact dedup: removed {count} duplicate rows")

        return df, int(count)

    # Step 4: Time-window deduplication 

    def _remove_time_window_duplicates(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Collapse readings from the same sensor within dedup_window_ms milliseconds.

        Even with slightly different timestamps, two readings arriving within
        500 ms of each other are almost certainly the same PLC scan-cycle value
        delivered twice (e.g. by two subscribers or a reconnect burst).

        Strategy: sort by sensor + timestamp, compute time delta to previous row
        within each sensor group, and flag rows where Δt < window as duplicates.
        """
        window = pd.Timedelta(milliseconds=self.config.dedup_window_ms)
        df = df.sort_values(['plant_id', 'sensor_id', 'timestamp'])

        df['_dt'] = (
            df.groupby(['plant_id', 'sensor_id'])['timestamp']
            .diff()
        )
        near_dup_mask = df['_dt'] < window
        count = near_dup_mask.sum()

        if count:
            self.audit.log_rows(
                df[near_dup_mask], action='time_window_duplicate_removed',
                reason=f'Δt < {self.config.dedup_window_ms} ms from previous reading'
            )
            df = df[~near_dup_mask].reset_index(drop=True)
            logger.info(f"Time-window dedup: removed {count} near-duplicate rows")

        df.drop(columns=['_dt'], inplace=True, errors='ignore')
        return df, int(count)

    # Step 5: Missing value handling

    def _handle_missing_values(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Detect and impute missing (NaN) values in the value column.

        Imputation strategy per measurement type:
          continuous -- forward-fill within sensor group (last known reading),
                       capped at 5 consecutive missing values before flagging.
          daily      -- interpolate linearly between known daily readings.
          monthly    -- keep NaN; flag for manual review (monthly totals cannot
                       be safely interpolated).

        A missing value in a continuous sensor for > 5 consecutive readings
        triggers a 'sensor_offline' alert (written to plant_alerts by the
        audit logger).
        """
        missing_mask = df['value'].isna()
        count = missing_mask.sum()

        if count == 0:
            return df, 0

        self.audit.log_rows(
            df[missing_mask], action='missing_value_detected',
            reason='value is NULL/NaN after type coercion'
        )

        # Forward-fill continuous readings within each sensor
        continuous_mask = df['measurement_type'] == 'continuous'
        df.loc[continuous_mask, 'value'] = (
            df.loc[continuous_mask]
            .groupby(['plant_id', 'sensor_id'])['value']
            .transform(lambda s: s.ffill(limit=5))
        )

        # Linear interpolation for daily readings
        daily_mask = df['measurement_type'] == 'daily'
        df.loc[daily_mask, 'value'] = (
            df.loc[daily_mask]
            .groupby(['plant_id', 'sensor_id'])['value']
            .transform(lambda s: s.interpolate(method='linear', limit_direction='both'))
        )

        # Flag rows still NaN after imputation (stuck / offline sensor)
        still_missing = df['value'].isna()
        if still_missing.sum():
            df.loc[still_missing, 'is_clean']     = False
            df.loc[still_missing, 'clean_issues'] += 'unimputable_missing;'
            self.audit.log_rows(
                df[still_missing], action='sensor_offline_alert',
                reason='Missing value could not be imputed -- sensor may be offline'
            )
            logger.warning(f"Missing values: {still_missing.sum()} rows could not be imputed")

        logger.info(f"Missing values: {count} detected, {count - still_missing.sum()} imputed")
        return df, int(count)

    #  Step 6: IQR outlier detection 

    def _flag_iqr_outliers(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Flag outliers using the Tukey IQR fence, computed per sensor.

        We compute IQR per (plant_id, sensor_id, measurement_type) group
        rather than globally, because different sensors have completely
        different value ranges (a discharge flowmeter vs. a level sensor).

        Outlier rows are flagged but not removed -- they are excluded from
        ML training features but kept in the audit trail. A genuine anomaly
        (what the anomaly model is trained to detect) will appear as an IQR
        outlier; we need that signal, just labelled correctly.
        """
        def iqr_mask(group: pd.Series) -> pd.Series:
            q1, q3 = group.quantile(0.25), group.quantile(0.75)
            iqr    = q3 - q1
            fence  = self.config.iqr_multiplier * iqr
            return (group < q1 - fence) | (group > q3 + fence)

        outlier_flags = (
            df.groupby(['plant_id', 'sensor_id', 'measurement_type'])['value']
            .transform(iqr_mask)
        )

        count = outlier_flags.sum()
        if count:
            df.loc[outlier_flags, 'is_clean']     = False
            df.loc[outlier_flags, 'clean_issues'] += 'iqr_outlier;'
            self.audit.log_rows(
                df[outlier_flags], action='iqr_outlier_flagged',
                reason=f'Outside {self.config.iqr_multiplier}×IQR fence'
            )
            logger.info(f"IQR outliers: {count} rows flagged")

        return df, int(count)

    #  Step 7: Z-score outlier detection 

    def _flag_zscore_outliers(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Secondary outlier check using rolling z-score per sensor.

        Catches outliers that slip through IQR detection when the distribution
        is heavily skewed (common with flowmeter data during high-demand events).
        Uses a 60-minute rolling window to account for diurnal patterns.
        """
        df = df.sort_values(['plant_id', 'sensor_id', 'timestamp'])

        def zscore_mask(group: pd.DataFrame) -> pd.Series:
            vals    = group['value']
            rolling = vals.rolling(window=60, min_periods=5)
            mean    = rolling.mean()
            std     = rolling.std().replace(0, np.nan)  # avoid div-by-zero on flat signals
            z       = (vals - mean) / std
            return z.abs() > self.config.zscore_threshold

        zscore_flags = (
            df.groupby(['plant_id', 'sensor_id'], group_keys=False)
            .apply(zscore_mask)
            .reindex(df.index)
            .fillna(False)
        )

        # Only flag rows not already caught by IQR check
        new_flags = zscore_flags & df['is_clean']
        count = new_flags.sum()

        if count:
            df.loc[new_flags, 'is_clean']     = False
            df.loc[new_flags, 'clean_issues'] += 'zscore_outlier;'
            self.audit.log_rows(
                df[new_flags], action='zscore_outlier_flagged',
                reason=f'Rolling z-score > {self.config.zscore_threshold}'
            )
            logger.info(f"Z-score outliers: {count} additional rows flagged")

        return df, int(count)
    # Step 8: Stuck sensor detection 

    def _detect_stuck_sensors(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """
        Detect sensors that report the same value for an extended period.

        A flowmeter that reports exactly 0.0 m³ for 30 minutes is either:
          (a) genuinely idle (valid), or
          (b) offline / stuck (invalid).

        We flag the condition and let the job card scheduler decide whether
        to raise a maintenance ticket based on equipment context (a pump that
        is intentionally off will have its flowmeter at 0.0; a discharge line
        that should be flowing is a fault).

        The flag is written to plant_alerts by the audit logger, not handled here.
        """
        window_min = self.config.stuck_sensor_window_min
        df = df.sort_values(['plant_id', 'sensor_id', 'timestamp'])

        def stuck_mask(group: pd.DataFrame) -> pd.Series:
            vals = group['value']
            # Count consecutive identical values
            changed   = vals.ne(vals.shift())
            run_id    = changed.cumsum()
            run_count = run_id.map(run_id.value_counts())

            # Approximate run duration using timestamp diff
            time_span = group['timestamp'].diff().dt.total_seconds() / 60
            # Rolling sum of time in the current run
            run_duration = time_span.groupby(run_id).cumsum()
            return run_duration > window_min

        stuck_flags = (
            df.groupby(['plant_id', 'sensor_id'], group_keys=False)
            .apply(stuck_mask)
            .reindex(df.index)
            .fillna(False)
        )

        count = stuck_flags.sum()
        if count:
            # Don't mark is_clean=False -- the value is real, just suspicious.
            # Let the alert system decide. We annotate the issue column only.
            df.loc[stuck_flags, 'clean_issues'] += 'stuck_sensor_suspected;'
            self.audit.log_rows(
                df[stuck_flags], action='stuck_sensor_alert',
                reason=f'Same value for >{window_min} consecutive minutes'
            )
            logger.warning(f"Stuck sensor: {count} rows flagged for review")

        return df, int(count)


# Database I/O 

class CleaningPipeline:
    """
    Orchestrates: load raw data → clean → write clean data → write audit.

    Designed to run as a scheduled job every 15 minutes over the most recent
    ingested data, or as a one-off backfill over any date range.
    """

    CLEAN_TABLE = 'sensor_data_clean'

    def __init__(self, db_config: dict, config: CleaningConfig = None):
        self.db_config = db_config
        self.config    = config or CleaningConfig()
        self.audit     = AuditLogger(db_config)
        self.cleaner   = SensorDataCleaner(self.config, self.audit)

    def run(
        self,
        plant_id:   str,
        from_time:  datetime,
        to_time:    datetime,
    ) -> dict:
        """
        Load raw sensor data for the given plant and time window,
        clean it, and persist the results.
        """
        logger.info(f"Cleaning run | plant={plant_id} | {from_time} → {to_time}")

        raw_df   = self._load_raw(plant_id, from_time, to_time)
        if raw_df.empty:
            logger.info("No data in window -- nothing to clean")
            return {}

        clean_df, report = self.cleaner.clean(raw_df)
        self._write_clean(clean_df)

        logger.info(f"Cleaning report: {report}")
        return report

    def _load_raw(self, plant_id: str, from_time: datetime, to_time: datetime) -> pd.DataFrame:
        """Load raw sensor_data from TimescaleDB for the specified window."""
        sql = """
            SELECT id, plant_id, sensor_id, measurement_type, value, unit, timestamp
            FROM   sensor_data
            WHERE  plant_id  = %s
            AND    timestamp >= %s
            AND    timestamp <  %s
            ORDER  BY sensor_id, timestamp
        """
        conn = psycopg2.connect(**self.db_config)
        try:
            df = pd.read_sql(sql, conn, params=(plant_id, from_time, to_time))
            logger.info(f"Loaded {len(df)} raw rows for plant '{plant_id}'")
            return df
        finally:
            conn.close()

    def _write_clean(self, df: pd.DataFrame):
        """
        Upsert cleaned rows into sensor_data_clean.
        Only rows with is_clean=True are written; dirty rows exist only
        in the audit table.
        """
        clean_rows = df[df['is_clean']].copy()
        if clean_rows.empty:
            logger.warning("No clean rows to write after cleaning pass")
            return

        records = [
            (row.plant_id, row.sensor_id, row.measurement_type,
             row.value, row.unit, row.timestamp)
            for row in clean_rows.itertuples()
        ]

        sql = """
            INSERT INTO sensor_data_clean
                (plant_id, sensor_id, measurement_type, value, unit, timestamp)
            VALUES %s
            ON CONFLICT DO NOTHING
        """
        conn = psycopg2.connect(**self.db_config)
        try:
            with conn.cursor() as cur:
                execute_values(cur, sql, records, page_size=500)
            conn.commit()
            logger.info(f"Wrote {len(records)} clean rows to {self.CLEAN_TABLE}")
        finally:
            conn.close()


# CLI entry point 

if __name__ == '__main__':
    import argparse
    import os
    from dotenv import load_dotenv
    load_dotenv()

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    parser = argparse.ArgumentParser(description='data cleaner')
    parser.add_argument('--plant',  required=True, help='plant_id to clean')
    parser.add_argument('--from',   dest='from_time', default=None,
                        help='Start datetime (ISO 8601). Default: 15 min ago.')
    parser.add_argument('--to',     dest='to_time',   default=None,
                        help='End datetime (ISO 8601). Default: now.')
    args = parser.parse_args()

    to_time   = datetime.fromisoformat(args.to_time)   if args.to_time   else datetime.utcnow()
    from_time = datetime.fromisoformat(args.from_time) if args.from_time else to_time - timedelta(minutes=15)

    db_cfg = {
        'host':     os.getenv('DB_HOST',     'localhost'),
        'database': os.getenv('DB_NAME',     ''),
        'user':     os.getenv('DB_USER',     ''),
        'password': os.getenv('DB_PASSWORD', ''),
        'port':     int(os.getenv('DB_PORT', '')),
    }

    pipeline = CleaningPipeline(db_cfg)
    pipeline.run(args.plant, from_time, to_time)
