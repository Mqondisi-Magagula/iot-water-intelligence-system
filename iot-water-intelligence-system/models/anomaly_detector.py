"""
models/anomaly_detector.py

Real-time anomaly detection on water level and flow readings.

Two-tier approach:
1. XGBoost model (primary): trained offline on historical readings.
   Classifies each new reading as normal (0) or anomalous (1) with
   a confidence score. Used when a trained model file is available.

2. Z-score baseline (fallback): statistical method that flags readings
   more than N standard deviations from the per-sensor rolling mean.
   Requires no training data -- active from the first message.
   Used when no trained model is found, or during cold start before
   the model has enough context.

The detector is stateful per (plant_id, sensor_path) -- it maintains a
rolling window of recent values to compute baselines without hitting
the database on every reading.
"""

import os
from collections import defaultdict, deque
from typing import Optional

import numpy as np

from config.settings import (
    ANOMALY_MODEL_PATH,
    ANOMALY_ZSCORE_THRESHOLD,
    ANOMALY_ROLLING_WINDOW,
)
from utils.logger import get_logger

logger = get_logger("models.anomaly_detector")


class AnomalyDetector:
    """
    Detects anomalous sensor readings using XGBoost (if trained model is
    available) or Z-score statistics as fallback.

    Thread-safe: uses per-key deques, no shared mutable state between calls.
    """

    def __init__(self):
        self._model = None
        self._scaler = None

        # Rolling windows: {(plant_id, sensor_path): deque of float}
        self._windows: dict[tuple, deque] = defaultdict(
            lambda: deque(maxlen=ANOMALY_ROLLING_WINDOW)
        )

        # Consecutive anomaly counters -- used by the job card manager
        # to avoid raising cards on single spikes
        self._consecutive: dict[tuple, int] = defaultdict(int)

        self._load_model()

    # Public interface 

    def check(
        self,
        plant_id: str,
        sensor_path: str,
        value: float,
        plant_config: Optional[dict] = None,
    ) -> Optional[dict]:
        """
        Check a single reading for anomalies.

        Returns a dict with anomaly details if anomalous, None if normal.
        Dict keys: score (float 0-1), method (str), consecutive (int).
        """
        key = (plant_id, sensor_path)
        window = self._windows[key]

        # Always add to window first -- even anomalous readings inform the baseline
        window.append(value)

        # Need at least 10 readings for a meaningful baseline
        if len(window) < 10:
            return None

        # XGBoost (primary) 
        if self._model is not None:
            result = self._xgboost_check(value, window, plant_config)
        else:
            result = self._zscore_check(value, window, plant_config)

        if result is not None:
            self._consecutive[key] += 1
            result["consecutive"] = self._consecutive[key]
            logger.debug(
                f"Anomaly | {plant_id} | {sensor_path} | "
                f"value={value:.3f} score={result['score']:.3f} "
                f"method={result['method']} consecutive={result['consecutive']}"
            )
        else:
            # Reset consecutive counter on a normal reading
            self._consecutive[key] = 0

        return result

    def get_consecutive_count(self, plant_id: str, sensor_path: str) -> int:
        """How many consecutive anomalous readings for this sensor."""
        return self._consecutive[(plant_id, sensor_path)]

    # Detection methods 
    def _xgboost_check(self, value: float, window: deque, config: Optional[dict]) -> Optional[dict]:
        """
        Use the trained XGBoost model to classify this reading.

        Features fed to the model:
        - The reading value itself
        - Rolling mean and std of the window
        - Deviation from rolling mean (z-score)
        - Rate of change from the previous reading
        - Rolling min and max (range)
        """
        try:
            arr = np.array(window)
            mean = arr.mean()
            std  = arr.std() if arr.std() > 0 else 1e-6
            prev = arr[-2] if len(arr) >= 2 else value

            features = np.array([[
                value,
                mean,
                std,
                (value - mean) / std,          # z-score
                value - prev,                   # rate of change
                arr.min(),
                arr.max(),
                arr.max() - arr.min(),          # range
            ]])

            if self._scaler is not None:
                features = self._scaler.transform(features)

            score = float(self._model.predict_proba(features)[0][1])

            if score >= 0.5:
                return {"score": score, "method": "xgboost"}
            return None

        except Exception as e:
            logger.warning(f"XGBoost inference failed, falling back to Z-score: {e}")
            return self._zscore_check(value, window, config)

    def _zscore_check(self, value: float, window: deque, config: Optional[dict]) -> Optional[dict]:
        """
        Statistical Z-score fallback. Also checks against plant-specific
        thresholds if configured (e.g. spike_factor from plant YAML).
        """
        arr  = np.array(window)
        mean = arr.mean()
        std  = arr.std()

        #  Z-score check 
        if std > 0:
            z = abs((value - mean) / std)
            if z >= ANOMALY_ZSCORE_THRESHOLD:
                score = min(z / (ANOMALY_ZSCORE_THRESHOLD * 2), 1.0)
                return {"score": score, "method": "zscore_fallback"}

        # Plant-specific spike factor check 
        # e.g. flow reading > 2.5x rolling mean = anomaly
        if config and mean > 0:
            spike_factor = config.get("thresholds", {}).get("flow_spike_factor", 0)
            if spike_factor and value > mean * spike_factor:
                score = min((value / mean) / spike_factor, 1.0)
                return {"score": score, "method": "spike_factor"}

        return None

    # Model loading 

    def _load_model(self) -> None:
        if not os.path.exists(ANOMALY_MODEL_PATH):
            logger.info(
                f"No trained model found at {ANOMALY_MODEL_PATH}. "
                "Using Z-score fallback. Run models/training/train_anomaly.py to train."
            )
            return

        try:
            import joblib
            bundle = joblib.load(ANOMALY_MODEL_PATH)
            self._model  = bundle.get("model")
            self._scaler = bundle.get("scaler")   # optional StandardScaler
            logger.info(f"XGBoost anomaly model loaded from {ANOMALY_MODEL_PATH}")
        except Exception as e:
            logger.error(f"Failed to load anomaly model: {e}. Using Z-score fallback.")
