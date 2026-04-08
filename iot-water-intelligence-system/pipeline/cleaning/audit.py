"""
pipeline/cleaning/audit.py
--------------------------------
Audit trail for all data cleaning actions.

Every cleaning decision --a duplicate removed, an outlier flagged, a value
imputed --is logged here with the original value, the action taken, the reason,
and a timestamp. This table is the answer to "why is this reading missing from
the clean dataset?" and is essential for debugging both the pipeline and the
ML models.

The cleaning_audit table is append-only. Nothing is ever updated or deleted.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

logger = logging.getLogger(__name__)

_CREATE_AUDIT_TABLE = """
    CREATE TABLE IF NOT EXISTS cleaning_audit (
        id              BIGSERIAL PRIMARY KEY,
        plant_id        VARCHAR(100),
        sensor_id       VARCHAR(200),
        original_value  DOUBLE PRECISION,
        timestamp       TIMESTAMPTZ,
        action          VARCHAR(100)   NOT NULL,
        reason          TEXT,
        audit_ts        TIMESTAMPTZ    DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS idx_audit_plant  ON cleaning_audit(plant_id, audit_ts DESC);
    CREATE INDEX IF NOT EXISTS idx_audit_action ON cleaning_audit(action, audit_ts DESC);
"""


class AuditLogger:
    """Writes cleaning actions to the cleaning_audit table."""

    def __init__(self, db_config: dict):
        self.db_config = db_config
        self._ensure_table()

    def _ensure_table(self):
        conn = psycopg2.connect(**self.db_config)
        try:
            with conn.cursor() as cur:
                cur.execute(_CREATE_AUDIT_TABLE)
            conn.commit()
        finally:
            conn.close()

    def log_rows(self, df: pd.DataFrame, action: str, reason: str):
        """
        Bulk-insert one audit row per flagged DataFrame row.

        Parameters
        ----------
        df     : rows that triggered the cleaning action
        action : short code, e.g. 'iqr_outlier_flagged'
        reason : human-readable explanation
        """
        if df.empty:
            return

        records = []
        for row in df.itertuples():
            records.append((
                getattr(row, 'plant_id',  None),
                getattr(row, 'sensor_id', None),
                getattr(row, 'value',     None),
                getattr(row, 'timestamp', None),
                action,
                reason,
            ))

        sql = """
            INSERT INTO cleaning_audit
                (plant_id, sensor_id, original_value, timestamp, action, reason)
            VALUES %s
        """
        conn = psycopg2.connect(**self.db_config)
        try:
            with conn.cursor() as cur:
                execute_values(cur, sql, records, page_size=500)
            conn.commit()
        except Exception as e:
            logger.error(f"Audit write failed: {e}")
        finally:
            conn.close()

    def write_report(self, report: dict):
        """Log a cleaning run summary to the application logger."""
        logger.info("Cleaning audit report ")
        for action, count in report.items():
            logger.info(f"  {action:<35} {count:>6} rows")
        logger.info("-----------------------------------")
