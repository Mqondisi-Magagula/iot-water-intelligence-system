"""
models/training/train_anomaly.py

Offline training script for the XGBoost anomaly detection model.

Run this once you have sufficient historical data in the database
(recommend at least 2 weeks of readings per plant):

    python models/training/train_anomaly.py

What it does:
1. Pulls all continuous flowmeter readings from TimescaleDB.
2. Engineers features: rolling mean, std, z-score, rate of change, range.
3. Labels anomalies using Isolation Forest on the training data
   (unsupervised -- no manual labelling required).
4. Trains an XGBoost binary classifier on those labels.
5. Saves the model + scaler bundle to models/training/anomaly_model.joblib.

After training, restart the main application -- it will automatically
load the new model on startup.

Feature engineering mirrors exactly what anomaly_detector.py uses at
inference time so there is no train/serve skew.
"""

import sys
import os

# Add project root to path so we can import from config, db etc.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

from db.connection import initialise_pool, managed_connection, close_pool
from utils.logger import get_logger

logger = get_logger("training")

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "anomaly_model.joblib")
ROLLING_WINDOW = 100


def fetch_training_data() -> pd.DataFrame:
    """
    Pull all continuous flowmeter readings from the database.
    Returns a DataFrame with columns: plant_id, flowmeter_type, time, value.
    """
    logger.info("Fetching training data from database...")
    with managed_connection() as conn:
        df = pd.read_sql(
            """
            SELECT time, plant_id, flowmeter_type, value
            FROM flowmeter_readings
            WHERE reading_type = 'continuous'
            ORDER BY plant_id, flowmeter_type, time ASC
            """,
            conn,
        )
    logger.info(f"Fetched {len(df):,} readings from {df['plant_id'].nunique()} plant(s)")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rolling statistics per (plant_id, flowmeter_type) sensor series.
    These features mirror exactly what anomaly_detector.py computes at inference.
    """
    logger.info("Engineering features...")
    records = []

    for (plant_id, sensor), group in df.groupby(["plant_id", "flowmeter_type"]):
        group = group.sort_values("time").reset_index(drop=True)
        values = group["value"]

        rolling_mean = values.rolling(ROLLING_WINDOW, min_periods=10).mean()
        rolling_std  = values.rolling(ROLLING_WINDOW, min_periods=10).std().replace(0, 1e-6)
        rolling_min  = values.rolling(ROLLING_WINDOW, min_periods=10).min()
        rolling_max  = values.rolling(ROLLING_WINDOW, min_periods=10).max()
        prev_value   = values.shift(1).fillna(values)

        feat = pd.DataFrame({
            "value":        values,
            "rolling_mean": rolling_mean,
            "rolling_std":  rolling_std,
            "zscore":       (values - rolling_mean) / rolling_std,
            "rate_of_change": values - prev_value,
            "rolling_min":  rolling_min,
            "rolling_max":  rolling_max,
            "rolling_range": rolling_max - rolling_min,
        })

        # Drop rows where we don't have enough history yet
        feat = feat.dropna()
        records.append(feat)

    result = pd.concat(records, ignore_index=True)
    logger.info(f"Feature matrix shape: {result.shape}")
    return result


def label_with_isolation_forest(features: pd.DataFrame) -> np.ndarray:
    """
    Use Isolation Forest to generate anomaly labels from unlabelled data.
    Returns a binary array: 1 = anomaly, 0 = normal.

    Isolation Forest is well-suited here because:
    - We have no manually labelled anomalies
    - Anomalies in sensor data are genuinely rare and structurally isolated
    - It works well on the feature space we've built (z-scores, rate of change)
    """
    logger.info("Labelling training data with Isolation Forest...")

    feature_cols = [
        "value", "rolling_mean", "rolling_std", "zscore",
        "rate_of_change", "rolling_min", "rolling_max", "rolling_range"
    ]
    X = features[feature_cols].values

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.05,     # assume ~5% of readings are anomalous
        random_state=42,
        n_jobs=-1,
    )
    preds = iso.fit_predict(X)
    # Isolation Forest returns -1 for anomalies, 1 for normal -- convert to 0/1
    labels = np.where(preds == -1, 1, 0)

    anomaly_pct = labels.mean() * 100
    logger.info(f"Labelled {anomaly_pct:.1f}% of readings as anomalous")
    return labels


def train_xgboost(X_train, y_train, X_test, y_test) -> XGBClassifier:
    """Train XGBoost binary classifier on the labelled feature data."""
    logger.info("Training XGBoost classifier...")

    # Class imbalance: anomalies are rare -- use scale_pos_weight to compensate
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    logger.info(f"Class balance: normal={neg:,} anomaly={pos:,} scale_pos_weight={scale_pos_weight:.1f}")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Evaluation
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    logger.info("\nClassification Report:\n" + classification_report(y_test, y_pred))
    auc = roc_auc_score(y_test, y_proba)
    logger.info(f"ROC-AUC: {auc:.4f}")

    return model


def main():
    initialise_pool()

    try:
        #  1. Fetch 
        df = fetch_training_data()
        if len(df) < 1000:
            logger.error(
                f"Only {len(df)} readings available. Need at least 1,000 for "
                "meaningful training. Collect more data and retry."
            )
            sys.exit(1)

        # 2. Engineer features 
        features = engineer_features(df)

        feature_cols = [
            "value", "rolling_mean", "rolling_std", "zscore",
            "rate_of_change", "rolling_min", "rolling_max", "rolling_range"
        ]
        X = features[feature_cols].values

        # 3. Label 
        y = label_with_isolation_forest(features)

        # 4. Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 5. Split 
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )

        # 6. Train 
        model = train_xgboost(X_train, y_train, X_test, y_test)

        # 7. Save
        bundle = {"model": model, "scaler": scaler, "feature_cols": feature_cols}
        joblib.dump(bundle, OUTPUT_PATH)
        logger.info(f"Model saved to {OUTPUT_PATH}")
        logger.info("Restart the main application to load the new model.")

    finally:
        close_pool()


if __name__ == "__main__":
    main()
