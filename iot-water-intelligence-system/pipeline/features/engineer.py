"""
pipeline/features/engineer.py

Feature engineering for ML models.

All three models (anomaly detection, outage forecasting, sensor fault detection)
share a common feature matrix built here. The engineer reads from sensor_data_clean
(the output of the cleaning pipeline) and writes a feature table that models
consume directly.

Feature groups

  1. Rolling statistics   -- capture short/medium/long-term trends
  2. Lag features         -- give the model memory of recent readings
  3. Rate of change       -- the first derivative; detects spikes early
  4. Time features        -- diurnal and weekly patterns in water usage
  5. Plant state features -- how many pumps are on, any active faults

Design notes

   All features are computed per (plant_id, sensor_id) group to avoid
    cross-contamination between sensors or plants.
   Windows are defined in minutes and converted to row counts using the
    sensor's actual sampling frequency (derived from the data, not assumed).
  The resulting feature DataFrame has no leakage from the target column
    (anomaly label) -- that is added separately at training time.
  Feature names are deterministic strings so that a model trained today
    still matches the inference pipeline next month.

Author : Mqondisi Magagula
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


#  Configuration 

@dataclass
class FeatureConfig:
    """
    Window sizes and feature switches.

    All window sizes are in minutes. They are converted to row counts
    dynamically based on each sensor's median sampling interval.
    """
    rolling_windows_min:  List[int] = field(default_factory=lambda: [5, 15, 60])
    lag_windows_min:      List[int] = field(default_factory=lambda: [1, 5, 15, 60])
    include_time_features: bool = True
    include_plant_state:   bool = True


# Feature engineer

class FeatureEngineer:
    """
    Builds the ML feature matrix from a clean sensor_data DataFrame.

    Usage
    
    engineer = FeatureEngineer(config)
    features_df = engineer.build(clean_df, equipment_df)

    Output columns (example for a sensor with windows [5, 15, 60]):
        value
        rolling_mean_5min,  rolling_mean_15min,  rolling_mean_60min
        rolling_std_5min,   rolling_std_15min,   rolling_std_60min
        rolling_min_5min,   rolling_min_15min,   rolling_min_60min
        rolling_max_5min,   rolling_max_15min,   rolling_max_60min
        lag_1min,           lag_5min,            lag_15min,  lag_60min
        roc_1min                                   (rate of change)
        hour_of_day,        day_of_week,         is_weekend, is_night_shift
        equipment_on_count, active_fault_count   (plant state)
    """

    def __init__(self, config: FeatureConfig = None):
        self.config = config or FeatureConfig()

    def build(
        self,
        sensor_df:    pd.DataFrame,
        equipment_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Build feature matrix.

        Parameters
        ----------
        sensor_df : pd.DataFrame
            Clean sensor readings. Required columns:
            plant_id, sensor_id, measurement_type, value, timestamp

        equipment_df : pd.DataFrame, optional
            Equipment events for plant-state features.
            Required columns: plant_id, equipment_id, status, timestamp

        Returns
        -------
        pd.DataFrame
            One row per (plant_id, sensor_id, timestamp) with all features.
            Rows with insufficient history for rolling/lag features will have
            NaN in those columns -- models should use impute_missing_features()
            before training or inference.
        """
        if sensor_df.empty:
            logger.warning("FeatureEngineer: empty input -- returning empty DataFrame")
            return pd.DataFrame()

        df = sensor_df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
        df = df.sort_values(['plant_id', 'sensor_id', 'timestamp'])

        logger.info(f"Building features for {df['sensor_id'].nunique()} sensors "
                    f"across {df['plant_id'].nunique()} plant(s)")

        df = self._add_rolling_features(df)
        df = self._add_lag_features(df)
        df = self._add_rate_of_change(df)

        if self.config.include_time_features:
            df = self._add_time_features(df)

        if self.config.include_plant_state and equipment_df is not None:
            df = self._add_plant_state_features(df, equipment_df)

        logger.info(f"Feature matrix ready -- {len(df)} rows * {len(df.columns)} columns")
        return df

    # Rolling statistics

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute mean, std, min, max over configurable rolling windows.

        Rolling statistics capture the sensor's recent behaviour. A sudden
        spike will show up as a large deviation between the current value
        and rolling_mean -- which is one of the anomaly model's strongest
        predictors.

        Windows are specified in minutes; row counts are computed per sensor
        using that sensor's median Δt to avoid assuming a fixed 1-second rate
        (some sensors publish every 5 seconds, others every 60 seconds).
        """
        group_cols = ['plant_id', 'sensor_id']

        for window_min in self.config.rolling_windows_min:
            label = f"{window_min}min"

            def _rolling_stats(group: pd.DataFrame, wm: int = window_min) -> pd.DataFrame:
                # Derive row count from median sampling interval
                median_dt_sec = (
                    group['timestamp'].diff().dt.total_seconds().median()
                )
                if pd.isna(median_dt_sec) or median_dt_sec <= 0:
                    median_dt_sec = 1.0

                row_window = max(2, int((wm * 60) / median_dt_sec))
                v = group['value']
                r = v.rolling(window=row_window, min_periods=2)

                group[f'rolling_mean_{label}'] = r.mean()
                group[f'rolling_std_{label}']  = r.std()
                group[f'rolling_min_{label}']  = r.min()
                group[f'rolling_max_{label}']  = r.max()
                return group

            df = (
                df.groupby(group_cols, group_keys=False)
                .apply(_rolling_stats)
            )

        return df

    # Lag features 

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add lag features: the sensor's value N minutes ago.

        Lag features give the model explicit memory. For the anomaly detector,
        lag_1min captures "what was this sensor reading 1 minute ago?" -- if the
        current value is 10× the 1-minute lag, that is a strong anomaly signal.

        For the outage forecaster, lag_60min is the most important feature:
        recycled water reserve depletes roughly linearly, so the 1-hour-ago
        value is a strong predictor of remaining duration.
        """
        group_cols = ['plant_id', 'sensor_id']

        for lag_min in self.config.lag_windows_min:
            col_name = f'lag_{lag_min}min'

            def _lag(group: pd.DataFrame, lm: int = lag_min) -> pd.DataFrame:
                median_dt_sec = (
                    group['timestamp'].diff().dt.total_seconds().median()
                )
                if pd.isna(median_dt_sec) or median_dt_sec <= 0:
                    median_dt_sec = 1.0

                row_lag = max(1, int((lm * 60) / median_dt_sec))
                group[f'lag_{lm}min'] = group['value'].shift(row_lag)
                return group

            df = df.groupby(group_cols, group_keys=False).apply(_lag)

        return df

    # Rate of change

    def _add_rate_of_change(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        First derivative: (value[t] − value[t−1]) / Δt  in units per minute.

        Rate of change is the single most discriminative feature for detecting
        sudden water level spikes. A legitimate fill event increases level
        gradually; a burst pipe or PLC fault produces a near-vertical spike
        in the rate-of-change signal.
        """
        def _roc(group: pd.DataFrame) -> pd.DataFrame:
            dt_min = group['timestamp'].diff().dt.total_seconds() / 60
            dt_min = dt_min.replace(0, np.nan)  # avoid division by zero
            group['roc_1min'] = group['value'].diff() / dt_min
            return group

        df = df.groupby(['plant_id', 'sensor_id'], group_keys=False).apply(_roc)
        return df

    #  Time features 

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract calendar and shift-schedule features from the timestamp.

        Water treatment plants have strong diurnal patterns: peak inflow
        in the morning and evening, low overnight. These features let the
        model distinguish a genuine anomaly from expected high-demand periods.

        Night shift is defined as 22:00–06:00 SAST (UTC+2). Adjust per plant
        if operating hours differ.
        """
        ts = df['timestamp'].dt.tz_convert('Africa/Johannesburg')

        df['hour_of_day']   = ts.dt.hour.astype('int8')
        df['day_of_week']   = ts.dt.dayofweek.astype('int8')   # 0=Monday
        df['is_weekend']    = (ts.dt.dayofweek >= 5).astype('int8')
        df['is_night_shift'] = (
            (ts.dt.hour >= 22) | (ts.dt.hour < 6)
        ).astype('int8')

        # Cyclical encoding for hour and day so the model understands
        # that hour 23 and hour 0 are adjacent (not 23 units apart).
        df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
        df['dow_sin']  = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos']  = np.cos(2 * np.pi * df['day_of_week'] / 7)

        return df

    #  Plant state features 

    def _add_plant_state_features(
        self,
        sensor_df:    pd.DataFrame,
        equipment_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add snapshot of plant operational state at each sensor reading.

        Knowing how many pumps were on, or whether a fault was active, is
        critical context for the anomaly model. A flowmeter reading of 0.0 m³
        when all pumps are off is normal; the same reading when pumps are
        running signals a blockage or meter fault.

        Implementation: for each sensor timestamp, we look up the most recent
        equipment_events snapshot to get the current count of 'on' and 'fault'
        equipment items. This is an asof merge (last-known state at each time).
        """
        if equipment_df.empty:
            sensor_df['equipment_on_count']    = 0
            sensor_df['active_fault_count']    = 0
            return sensor_df

        equip = equipment_df.copy()
        equip['timestamp'] = pd.to_datetime(equip['timestamp'], utc=True)
        equip = equip.sort_values('timestamp')

        results = []
        for plant_id, s_group in sensor_df.groupby('plant_id'):
            e_group = equip[equip['plant_id'] == plant_id].copy()
            if e_group.empty:
                s_group['equipment_on_count'] = 0
                s_group['active_fault_count'] = 0
                results.append(s_group)
                continue

            # Pivot: one column per equipment_id, value = status
            state_pivot = (
                e_group.pivot_table(
                    index='timestamp', columns='equipment_id',
                    values='status', aggfunc='last'
                )
                .sort_index()
                .ffill()
            )

            # Asof merge: for each sensor timestamp, get the last known state
            s_ts = s_group['timestamp'].sort_values()
            merged_idx = state_pivot.index.searchsorted(s_ts, side='right') - 1
            merged_idx = merged_idx.clip(0, len(state_pivot) - 1)
            state_at_t = state_pivot.iloc[merged_idx].values

            on_count    = (state_at_t == 'on').sum(axis=1)
            fault_count = (state_at_t == 'fault').sum(axis=1)

            s_group = s_group.copy()
            s_group.loc[s_ts.index, 'equipment_on_count'] = on_count
            s_group.loc[s_ts.index, 'active_fault_count'] = fault_count
            results.append(s_group)

        return pd.concat(results, ignore_index=True)

    # Post-build utilities 

    @staticmethod
    def impute_missing_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Fill NaN feature values introduced by rolling/lag windows at the
        start of each sensor's time series.

        Strategy:
          - Numeric features → forward-fill then backward-fill within each
            (plant_id, sensor_id) group. If a sensor has fewer than 2 rows
            of history, fill with the column median.
          - Boolean / int features (is_weekend, etc.) → 0.
        """
        group_cols = ['plant_id', 'sensor_id']
        feature_cols = [c for c in df.columns
                        if c not in group_cols + ['timestamp', 'measurement_type',
                                                   'unit', 'id', 'is_clean', 'clean_issues']]

        def _fill(group: pd.DataFrame) -> pd.DataFrame:
            for col in feature_cols:
                if col in group.columns and group[col].isna().any():
                    group[col] = group[col].ffill().bfill()
            return group

        df = df.groupby(group_cols, group_keys=False).apply(_fill)

        # Any remaining NaNs (columns with all-null groups) → column median
        for col in feature_cols:
            if col in df.columns and df[col].isna().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val if pd.notna(median_val) else 0)

        return df

    @staticmethod
    def get_feature_columns(df: pd.DataFrame) -> list[str]:
        """
        Return the list of feature column names (excludes metadata columns).
        Use this to select X when passing to a model.
        """
        exclude = {'id', 'plant_id', 'sensor_id', 'measurement_type',
                   'unit', 'timestamp', 'is_clean', 'clean_issues', 'label'}
        return [c for c in df.columns if c not in exclude]
