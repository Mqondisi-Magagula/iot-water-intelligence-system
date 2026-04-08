"""
models/savings_calculator.py

Calculates the rand value of water savings for each plant.

This is the primary business metric the client paid millions to see --
the financial return from recycled water, expressed in ZAR using each
plant's local municipal tariff structure.

How it works:
- Every time a continuous flow reading arrives, the volume is accumulated.
- Periodically (hourly, daily, monthly) the accumulated volume is flushed,
  the ZAR calculation is applied using the plant's tariff config, and the
  result is written to the savings_summary hypertable.
- The calculation uses: recycled_m3 * (potable_rate + sewer_rate) * (1 + vat)
  because using recycled water avoids BOTH the potable water charge AND
  the sewer/sanitation charge on the same volume.
- Each plant may sit in a different municipality with different tariff rates.
  Tariff config is read from the plant's YAML file and stored in the DB.

This module is intentionally kept free of database calls -- it accumulates
in memory and delegates writes to db/loader.py. This keeps the critical
ingestion path fast and the savings writes asynchronous.
"""

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from db import loader
from utils.logger import get_logger

logger = get_logger("models.savings_calculator")


@dataclass
class PlantAccumulator:
    """Holds accumulated volume and tariff rates for one plant."""
    plant_id:     str
    hourly_m3:    float = 0.0
    daily_m3:     float = 0.0
    monthly_m3:   float = 0.0
    tariff:       dict  = field(default_factory=dict)
    last_hourly:  Optional[datetime] = None
    last_daily:   Optional[datetime] = None
    last_monthly: Optional[datetime] = None
    lock:         threading.Lock = field(default_factory=threading.Lock)


class SavingsCalculator:
    """
    Accumulates recycled water volumes and periodically writes ZAR savings
    summaries to the database.

    A background thread flushes accumulated values on schedule.
    """

    # Flush intervals (seconds)
    HOURLY_INTERVAL  = 3600
    DAILY_INTERVAL   = 86400
    MONTHLY_INTERVAL = 86400 * 30

    def __init__(self):
        self._plants: dict[str, PlantAccumulator] = {}
        self._lock   = threading.Lock()
        self._start_flush_worker()

    # Public interface 
    def record(self, plant_id: str, volume_m3: float, tariff: dict) -> None:
        """
        Record a recycled water volume reading for a plant.
        Called by the pipeline on every continuous flow reading.
        Thread-safe.
        """
        acc = self._get_or_create(plant_id, tariff)
        with acc.lock:
            acc.hourly_m3  += volume_m3
            acc.daily_m3   += volume_m3
            acc.monthly_m3 += volume_m3
            # Keep tariff in sync in case config was reloaded
            acc.tariff = tariff

    def calculate_savings_zar(self, volume_m3: float, tariff: dict) -> dict:
        """
        Calculate the ZAR savings for a given volume and tariff config.
        Returns a breakdown for transparency in dashboard queries.

        Formula:
            savings_excl_vat = volume * (potable_rate + sewer_rate)
            vat              = savings_excl_vat * vat_rate
            total_savings    = savings_excl_vat + vat
        """
        potable_rate = float(tariff.get("rate_per_kl", 0))
        sewer_rate   = float(tariff.get("sewer_rate_per_kl", 0))
        vat_rate     = float(tariff.get("vat_rate", 0.15))

        savings_excl_vat = volume_m3 * (potable_rate + sewer_rate)
        vat_amount       = savings_excl_vat * vat_rate
        total_savings    = savings_excl_vat + vat_amount

        return {
            "volume_m3":        volume_m3,
            "potable_rate":     potable_rate,
            "sewer_rate":       sewer_rate,
            "vat_rate":         vat_rate,
            "savings_excl_vat": savings_excl_vat,
            "vat_amount":       vat_amount,
            "total_savings_zar": total_savings,
        }

    #  Background flush 

    def _start_flush_worker(self) -> None:
        def worker():
            while True:
                time.sleep(60)   # check every minute, flush based on elapsed time
                self._flush_due()

        t = threading.Thread(target=worker, name="savings-flush", daemon=True)
        t.start()

    def _flush_due(self) -> None:
        now = datetime.now(timezone.utc)

        with self._lock:
            plants = list(self._plants.values())

        for acc in plants:
            with acc.lock:
                if not acc.tariff:
                    continue

                # Hourly flush
                if acc.last_hourly is None or (now - acc.last_hourly).total_seconds() >= self.HOURLY_INTERVAL:
                    self._write(acc, "hourly", acc.hourly_m3)
                    acc.hourly_m3   = 0.0
                    acc.last_hourly = now

                # Daily flush
                if acc.last_daily is None or (now - acc.last_daily).total_seconds() >= self.DAILY_INTERVAL:
                    self._write(acc, "daily", acc.daily_m3)
                    acc.daily_m3   = 0.0
                    acc.last_daily = now

                # Monthly flush
                if acc.last_monthly is None or (now - acc.last_monthly).total_seconds() >= self.MONTHLY_INTERVAL:
                    self._write(acc, "monthly", acc.monthly_m3)
                    acc.monthly_m3   = 0.0
                    acc.last_monthly = now

    def _write(self, acc: PlantAccumulator, period: str, volume_m3: float) -> None:
        if volume_m3 <= 0:
            return
        t = acc.tariff
        try:
            loader.write_savings(
                plant_id=acc.plant_id,
                period=period,
                recycled_m3=volume_m3,
                potable_rate=float(t.get("rate_per_kl", 0)),
                sewer_rate=float(t.get("sewer_rate_per_kl", 0)),
                vat_rate=float(t.get("vat_rate", 0.15)),
            )
        except Exception as e:
            logger.error(f"Failed to write {period} savings for {acc.plant_id}: {e}")

    # Helpers 

    def _get_or_create(self, plant_id: str, tariff: dict) -> PlantAccumulator:
        with self._lock:
            if plant_id not in self._plants:
                self._plants[plant_id] = PlantAccumulator(
                    plant_id=plant_id, tariff=tariff
                )
            return self._plants[plant_id]
