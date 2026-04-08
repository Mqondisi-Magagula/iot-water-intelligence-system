"""
api/main.py

iot-water-intelligence-system FastAPI application.

All endpoints serve data from TimescaleDB. The API is the datasource for
Grafana dashboards and the trigger for on-demand ML inference runs.

Route structure

  /health                           — liveness check
  /plants                           — list all registered plants
  /plants/{plant_id}                — single plant detail

  /sensor-data/{plant_id}           — paginated clean sensor readings
  /equipment-events/{plant_id}      — equipment state change log
  /alerts/{plant_id}                — boolean PLC alert flags

  /anomalies/{plant_id}             — anomaly predictions (ML output)
  /anomalies/{plant_id}/run         — trigger live inference (POST)
  /reserve/{plant_id}               — latest reserve forecast
  /reserve/{plant_id}/run           — trigger live forecast (POST)
  /faults/{plant_id}                — detected sensor faults
  /faults/{plant_id}/run            — trigger live fault detection (POST)

  /savings/{plant_id}               — cumulative and period savings
  /savings/{plant_id}/run           — trigger savings recalculation (POST)

  /pipeline/{plant_id}/status       — pipeline run stats
  /cleaning-audit/{plant_id}        — data quality audit log

Grafana datasource pattern

Grafana uses the SimpleJSON / JSON API datasource plugin to query these
endpoints. Panel variables pass $plant and time range as query params.

Author : Mqondisi Magagula / BaneBethu
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Literal

import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, HTTPException, Query, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# 
# App setup
# 

app = FastAPI(
    title="SewTreat Water Treatment Intelligence API",
    description="Real-time IoT analytics, ML inference, and financial savings for water treatment plants.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Lock this down per-env in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# 
# DB dependency
# 

def _db_cfg() -> dict:
    return {
        "host":     os.getenv("DB_HOST",     "localhost"),
        "port":     int(os.getenv("DB_PORT", "5432")),
        "database": os.getenv("DB_NAME",     "sewtreat_db"),
        "user":     os.getenv("DB_USER",     "sewtreat_user"),
        "password": os.getenv("DB_PASSWORD", ""),
    }


def get_db():
    """FastAPI dependency: yield a psycopg2 RealDictCursor connection."""
    conn = psycopg2.connect(**_db_cfg(), cursor_factory=RealDictCursor)
    try:
        yield conn
    finally:
        conn.close()


def _plant_or_404(plant_id: str, conn) -> dict:
    """Raise 404 if plant_id doesn't exist in the plants table."""
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM plants WHERE plant_id = %s", (plant_id,))
        row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Plant '{plant_id}' not found.")
    return dict(row)


# 
# Pydantic response models
# 

class Plant(BaseModel):
    plant_id:     str
    plant_name:   str
    location:     Optional[str]
    municipality: Optional[str]
    status:       Optional[str]
    description:  Optional[str]

class SensorReading(BaseModel):
    sensor_id:        str
    measurement_type: str
    value:            float
    unit:             Optional[str]
    timestamp:        datetime

class EquipmentEvent(BaseModel):
    equipment_id:   str
    equipment_type: str
    status:         str
    timestamp:      datetime

class AlertRecord(BaseModel):
    alert_type:  str
    alert_value: bool
    timestamp:   datetime

class AnomalyPrediction(BaseModel):
    sensor_id:    str
    timestamp:    datetime
    prediction:   str
    confidence:   float
    predicted_at: datetime

class ReserveForecast(BaseModel):
    forecast_hours:             float
    current_volume_m3:          float
    avg_consumption_m3_per_hr:  float
    forecast_at:                datetime

class FaultRecord(BaseModel):
    equipment_id:     str
    fault_type:       str
    confidence:       float
    job_card_created: bool
    detected_at:      datetime

class SavingsSummary(BaseModel):
    total_savings_rand: float
    total_recycled_m3:  float
    municipality:       Optional[str]
    currency:           str = "ZAR"

class RunResponse(BaseModel):
    status:  str
    message: str
    plant_id: str

class HealthResponse(BaseModel):
    status:    str
    db:        str
    timestamp: datetime


# 
# Health
# 

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Liveness check. Verifies DB connectivity."""
    try:
        conn = psycopg2.connect(**_db_cfg())
        conn.close()
        db_status = "connected"
    except Exception as e:
        db_status = f"error: {e}"

    return {
        "status":    "ok" if db_status == "connected" else "degraded",
        "db":        db_status,
        "timestamp": datetime.utcnow(),
    }


# 
# Plants
# 

@app.get("/plants", response_model=list[Plant], tags=["Plants"])
def list_plants(
    status: Optional[str] = Query(None, description="Filter by status: active|inactive|maintenance"),
    conn = Depends(get_db),
):
    """List all registered treatment plants."""
    sql = "SELECT * FROM plants"
    params = []
    if status:
        sql += " WHERE status = %s"
        params.append(status)
    sql += " ORDER BY plant_name"

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


@app.get("/plants/{plant_id}", response_model=Plant, tags=["Plants"])
def get_plant(plant_id: str, conn = Depends(get_db)):
    """Get a single plant by ID."""
    return _plant_or_404(plant_id, conn)


# 
# Sensor data
# 

@app.get("/sensor-data/{plant_id}", response_model=list[SensorReading], tags=["Sensor Data"])
def get_sensor_data(
    plant_id: str,
    sensor_id: Optional[str] = Query(None, description="Filter to a specific sensor"),
    measurement_type: Optional[Literal["continuous", "daily", "monthly"]] = None,
    from_ts:   Optional[datetime] = Query(None, description="ISO 8601 start time"),
    to_ts:     Optional[datetime] = Query(None, description="ISO 8601 end time. Default: now"),
    limit:     int = Query(1000, ge=1, le=50_000),
    conn = Depends(get_db),
):
    """
    Paginated clean sensor readings for a plant.
    Reads from sensor_data_clean (ML and dashboard source of truth).
    """
    _plant_or_404(plant_id, conn)

    to_ts   = to_ts   or datetime.utcnow()
    from_ts = from_ts or (to_ts - timedelta(hours=1))

    sql    = """
        SELECT sensor_id, measurement_type, value, unit, timestamp
        FROM   sensor_data_clean
        WHERE  plant_id  = %s
          AND  timestamp >= %s
          AND  timestamp <  %s
    """
    params = [plant_id, from_ts, to_ts]

    if sensor_id:
        sql    += " AND sensor_id = %s"
        params.append(sensor_id)
    if measurement_type:
        sql    += " AND measurement_type = %s"
        params.append(measurement_type)

    sql += " ORDER BY timestamp DESC LIMIT %s"
    params.append(limit)

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


# 
# Equipment events
# 

@app.get("/equipment-events/{plant_id}", response_model=list[EquipmentEvent], tags=["Equipment"])
def get_equipment_events(
    plant_id: str,
    equipment_id:   Optional[str] = None,
    equipment_type: Optional[str] = None,
    status:         Optional[str] = None,
    from_ts: Optional[datetime]   = None,
    to_ts:   Optional[datetime]   = None,
    limit:   int = Query(500, ge=1, le=10_000),
    conn = Depends(get_db),
):
    """Equipment state change log. Only transitions are stored (not every heartbeat)."""
    _plant_or_404(plant_id, conn)
    to_ts   = to_ts   or datetime.utcnow()
    from_ts = from_ts or (to_ts - timedelta(hours=24))

    sql    = """
        SELECT equipment_id, equipment_type, status, timestamp
        FROM   equipment_events
        WHERE  plant_id  = %s AND timestamp >= %s AND timestamp < %s
    """
    params = [plant_id, from_ts, to_ts]

    for col, val in [("equipment_id", equipment_id), ("equipment_type", equipment_type), ("status", status)]:
        if val:
            sql += f" AND {col} = %s"
            params.append(val)

    sql += " ORDER BY timestamp DESC LIMIT %s"
    params.append(limit)

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


# 
# Alerts
# 

@app.get("/alerts/{plant_id}", response_model=list[AlertRecord], tags=["Alerts"])
def get_alerts(
    plant_id:  str,
    active_only: bool = Query(False, description="Return only active (True) alerts"),
    from_ts: Optional[datetime] = None,
    to_ts:   Optional[datetime] = None,
    limit:   int = Query(200, ge=1, le=5_000),
    conn = Depends(get_db),
):
    """PLC boolean alert flags (low level, fault conditions, stops)."""
    _plant_or_404(plant_id, conn)
    to_ts   = to_ts   or datetime.utcnow()
    from_ts = from_ts or (to_ts - timedelta(hours=1))

    sql = """
        SELECT alert_type, alert_value, timestamp
        FROM   plant_alerts
        WHERE  plant_id  = %s AND timestamp >= %s AND timestamp < %s
    """
    params = [plant_id, from_ts, to_ts]
    if active_only:
        sql += " AND alert_value = TRUE"
    sql += " ORDER BY timestamp DESC LIMIT %s"
    params.append(limit)

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


# 
# ML — Anomaly detection
# 

@app.get("/anomalies/{plant_id}", response_model=list[AnomalyPrediction], tags=["ML — Anomaly"])
def get_anomalies(
    plant_id:    str,
    only_anomaly: bool = Query(True, description="Return only anomaly predictions (not normal)"),
    from_ts: Optional[datetime] = None,
    to_ts:   Optional[datetime] = None,
    limit:   int = Query(200, ge=1, le=10_000),
    conn = Depends(get_db),
):
    """Anomaly detection predictions from the XGBoost model."""
    _plant_or_404(plant_id, conn)
    to_ts   = to_ts   or datetime.utcnow()
    from_ts = from_ts or (to_ts - timedelta(hours=6))

    sql = """
        SELECT sensor_id, timestamp, prediction, confidence, predicted_at
        FROM   anomaly_predictions
        WHERE  plant_id  = %s AND timestamp >= %s AND timestamp < %s
    """
    params = [plant_id, from_ts, to_ts]
    if only_anomaly:
        sql += " AND prediction = 'anomaly'"
    sql += " ORDER BY timestamp DESC LIMIT %s"
    params.append(limit)

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


@app.post("/anomalies/{plant_id}/run", response_model=RunResponse, tags=["ML — Anomaly"])
def run_anomaly_inference(
    plant_id: str,
    background_tasks: BackgroundTasks,
    lookback_hours: int = Query(1, ge=1, le=24),
    conn = Depends(get_db),
):
    """
    Trigger live anomaly detection inference for the last N hours.
    Runs in background — returns immediately.
    """
    _plant_or_404(plant_id, conn)

    def _run():
        import psycopg2 as _pg
        from models.anomaly.model import AnomalyDetector, _load_sensor_data, _load_equipment_events
        db_cfg  = _db_cfg()
        to_dt   = datetime.utcnow()
        from_dt = to_dt - timedelta(hours=lookback_hours)
        _conn   = _pg.connect(**db_cfg)
        try:
            detector     = AnomalyDetector(plant_id, db_cfg).load()
            sensor_df    = _load_sensor_data(_conn, plant_id, from_dt, to_dt)
            equipment_df = _load_equipment_events(_conn, plant_id, from_dt, to_dt)
            n = detector.predict_and_write(_conn, sensor_df, equipment_df)
            logger.info("Anomaly inference complete: %d predictions for %s", n, plant_id)
        except Exception as e:
            logger.error("Anomaly inference failed for %s: %s", plant_id, e)
        finally:
            _conn.close()

    background_tasks.add_task(_run)
    return {"status": "accepted", "message": f"Anomaly inference running for last {lookback_hours}h", "plant_id": plant_id}


# 
# ML — Reserve forecasting
# 

@app.get("/reserve/{plant_id}", response_model=ReserveForecast, tags=["ML — Forecasting"])
def get_latest_reserve_forecast(plant_id: str, conn = Depends(get_db)):
    """Latest reserve duration forecast for the plant."""
    _plant_or_404(plant_id, conn)
    with conn.cursor() as cur:
        cur.execute(
            """SELECT forecast_hours, current_volume_m3, avg_consumption_m3_per_hr, forecast_at
               FROM   reserve_forecasts
               WHERE  plant_id = %s
               ORDER  BY forecast_at DESC
               LIMIT  1""",
            (plant_id,),
        )
        row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="No forecast available yet.")
    return dict(row)


@app.get("/reserve/{plant_id}/history", response_model=list[ReserveForecast], tags=["ML — Forecasting"])
def get_reserve_forecast_history(
    plant_id: str,
    from_ts: Optional[datetime] = None,
    to_ts:   Optional[datetime] = None,
    limit:   int = Query(96, ge=1, le=1_000),   # 96 × 15min = 24 hours
    conn = Depends(get_db),
):
    """Historical reserve forecast trend (for Grafana gauge panel)."""
    _plant_or_404(plant_id, conn)
    to_ts   = to_ts   or datetime.utcnow()
    from_ts = from_ts or (to_ts - timedelta(hours=24))

    with conn.cursor() as cur:
        cur.execute(
            """SELECT forecast_hours, current_volume_m3, avg_consumption_m3_per_hr, forecast_at
               FROM   reserve_forecasts
               WHERE  plant_id = %s AND forecast_at >= %s AND forecast_at < %s
               ORDER  BY forecast_at DESC LIMIT %s""",
            (plant_id, from_ts, to_ts, limit),
        )
        return [dict(r) for r in cur.fetchall()]


@app.post("/reserve/{plant_id}/run", response_model=RunResponse, tags=["ML — Forecasting"])
def run_reserve_forecast(
    plant_id: str,
    background_tasks: BackgroundTasks,
    conn = Depends(get_db),
):
    """Trigger live reserve forecast computation. Runs in background."""
    _plant_or_404(plant_id, conn)

    def _run():
        import psycopg2 as _pg
        from models.forecasting.model import OutageForecaster, _load_volume_and_flow
        db_cfg  = _db_cfg()
        to_dt   = datetime.utcnow()
        from_dt = to_dt - timedelta(hours=48)  # 48h lookback for consumption rate calc
        _conn   = _pg.connect(**db_cfg)
        try:
            forecaster = OutageForecaster(plant_id, db_cfg).load()
            volume_df, inflow_df, outflow_df = _load_volume_and_flow(_conn, plant_id, from_dt, to_dt)
            equipment_df = _pg.connect(**db_cfg)  # brief second conn for equipment
            result = forecaster.predict_and_write(_conn, volume_df, inflow_df, outflow_df, pd.DataFrame())
            logger.info("Reserve forecast: %s", result)
        except Exception as e:
            logger.error("Forecast failed for %s: %s", plant_id, e)
        finally:
            _conn.close()

    background_tasks.add_task(_run)
    return {"status": "accepted", "message": "Reserve forecast running", "plant_id": plant_id}


# 
# ML — Fault detection
# 

@app.get("/faults/{plant_id}", response_model=list[FaultRecord], tags=["ML — Fault Detection"])
def get_faults(
    plant_id: str,
    fault_type: Optional[Literal["offline", "stuck", "drift", "noise"]] = None,
    from_ts: Optional[datetime] = None,
    to_ts:   Optional[datetime] = None,
    limit:   int = Query(100, ge=1, le=5_000),
    conn = Depends(get_db),
):
    """Recent sensor fault detections."""
    _plant_or_404(plant_id, conn)
    to_ts   = to_ts   or datetime.utcnow()
    from_ts = from_ts or (to_ts - timedelta(hours=24))

    sql = """
        SELECT equipment_id, fault_type, confidence, job_card_created, detected_at
        FROM   equipment_faults
        WHERE  plant_id = %s AND detected_at >= %s AND detected_at < %s
    """
    params = [plant_id, from_ts, to_ts]
    if fault_type:
        sql += " AND fault_type = %s"
        params.append(fault_type)
    sql += " ORDER BY detected_at DESC LIMIT %s"
    params.append(limit)

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


@app.post("/faults/{plant_id}/run", response_model=RunResponse, tags=["ML — Fault Detection"])
def run_fault_detection(
    plant_id: str,
    background_tasks: BackgroundTasks,
    lookback_minutes: int = Query(5, ge=1, le=60),
    conn = Depends(get_db),
):
    """Trigger live fault detection for the last N minutes."""
    _plant_or_404(plant_id, conn)

    def _run():
        import psycopg2 as _pg
        import pandas as pd
        from models.fault_detection.model import SensorFaultDetector, _load_clean_sensors
        db_cfg  = _db_cfg()
        to_dt   = datetime.utcnow()
        from_dt = to_dt - timedelta(minutes=lookback_minutes)
        _conn   = _pg.connect(**db_cfg)
        try:
            detector  = SensorFaultDetector(plant_id, db_cfg).load()
            sensor_df = _load_clean_sensors(_conn, plant_id, from_dt, to_dt)
            faults    = detector.predict_and_write(_conn, sensor_df, pd.DataFrame())
            logger.info("Fault detection: %d faults for %s", len(faults), plant_id)
        except Exception as e:
            logger.error("Fault detection failed for %s: %s", plant_id, e)
        finally:
            _conn.close()

    background_tasks.add_task(_run)
    return {"status": "accepted", "message": f"Fault detection running for last {lookback_minutes}min", "plant_id": plant_id}


# 
# Savings
# 

@app.get("/savings/{plant_id}", response_model=SavingsSummary, tags=["Savings"])
def get_savings_summary(plant_id: str, conn = Depends(get_db)):
    """Cumulative financial savings for the plant (from savings_log)."""
    _plant_or_404(plant_id, conn)
    with conn.cursor() as cur:
        cur.execute(
            """SELECT COALESCE(SUM(savings_rand), 0)       AS total_savings_rand,
                      COALESCE(SUM(recycled_volume_m3), 0) AS total_recycled_m3,
                      MAX(municipality)                     AS municipality
               FROM   savings_log
               WHERE  plant_id    = %s
                 AND  period_type = 'hourly'""",
            (plant_id,),
        )
        row = conn.cursor().fetchone() or {}

    with conn.cursor() as cur:
        cur.execute(
            """SELECT COALESCE(SUM(savings_rand), 0)       AS total_savings_rand,
                      COALESCE(SUM(recycled_volume_m3), 0) AS total_recycled_m3,
                      MAX(municipality)                     AS municipality
               FROM   savings_log
               WHERE  plant_id    = %s
                 AND  period_type = 'hourly'""",
            (plant_id,),
        )
        row = cur.fetchone() or {}

    return {
        "total_savings_rand": float(row.get("total_savings_rand", 0)),
        "total_recycled_m3":  float(row.get("total_recycled_m3", 0)),
        "municipality":       row.get("municipality"),
        "currency":           "ZAR",
    }


@app.get("/savings/{plant_id}/history", tags=["Savings"])
def get_savings_history(
    plant_id: str,
    period_type: Literal["hourly", "daily", "monthly"] = "daily",
    from_ts: Optional[datetime] = None,
    to_ts:   Optional[datetime] = None,
    limit:   int = Query(90, ge=1, le=1_000),
    conn = Depends(get_db),
):
    """Savings time series for Grafana time-series panel."""
    _plant_or_404(plant_id, conn)
    to_ts   = to_ts   or datetime.utcnow()
    from_ts = from_ts or (to_ts - timedelta(days=30))

    with conn.cursor() as cur:
        cur.execute(
            """SELECT period_start, period_end, period_type,
                      recycled_volume_m3, tariff_rate_per_m3, savings_rand
               FROM   savings_log
               WHERE  plant_id    = %s
                 AND  period_type = %s
                 AND  period_start >= %s
                 AND  period_end   <  %s
               ORDER  BY period_start DESC
               LIMIT  %s""",
            (plant_id, period_type, from_ts, to_ts, limit),
        )
        return [dict(r) for r in cur.fetchall()]


@app.post("/savings/{plant_id}/run", response_model=RunResponse, tags=["Savings"])
def run_savings_calculation(
    plant_id: str,
    background_tasks: BackgroundTasks,
    days: int = Query(1, ge=1, le=365),
    conn = Depends(get_db),
):
    """Trigger savings recalculation for the last N days."""
    plant = _plant_or_404(plant_id, conn)
    municipality = plant.get("municipality", "")

    def _run():
        import psycopg2 as _pg
        from savings.calculator import SavingsCalculator
        db_cfg = _db_cfg()
        # Find the tariff file for this plant's municipality
        tariff_dir  = Path(__file__).parent.parent / "savings" / "tariffs"
        tariff_slug = municipality.lower().replace(" ", "_") if municipality else "example"
        tariff_path = tariff_dir / f"{tariff_slug}_2024.json"
        if not tariff_path.exists():
            tariff_path = tariff_dir / "example_tariff.json"

        to_dt   = datetime.utcnow()
        from_dt = to_dt - timedelta(days=days)
        try:
            calc = SavingsCalculator(plant_id, tariff_path, db_cfg)
            results = calc.run(from_dt, to_dt)
            logger.info("Savings calc: %d records for %s", len(results), plant_id)
        except Exception as e:
            logger.error("Savings calc failed for %s: %s", plant_id, e)

    background_tasks.add_task(_run)
    return {"status": "accepted", "message": f"Savings calculation running for last {days} days", "plant_id": plant_id}


# 
# Data quality
# 

@app.get("/cleaning-audit/{plant_id}", tags=["Data Quality"])
def get_cleaning_audit(
    plant_id: str,
    action:   Optional[str] = None,
    sensor_id: Optional[str] = None,
    from_ts: Optional[datetime] = None,
    to_ts:   Optional[datetime] = None,
    limit:   int = Query(500, ge=1, le=10_000),
    conn = Depends(get_db),
):
    """Audit trail of all cleaning actions applied to this plant's data."""
    _plant_or_404(plant_id, conn)
    to_ts   = to_ts   or datetime.utcnow()
    from_ts = from_ts or (to_ts - timedelta(hours=24))

    sql = """
        SELECT plant_id, sensor_id, original_value, timestamp,
               action, reason, audit_ts
        FROM   cleaning_audit
        WHERE  plant_id  = %s AND audit_ts >= %s AND audit_ts < %s
    """
    params = [plant_id, from_ts, to_ts]
    if action:
        sql += " AND action = %s"
        params.append(action)
    if sensor_id:
        sql += " AND sensor_id = %s"
        params.append(sensor_id)
    sql += " ORDER BY audit_ts DESC LIMIT %s"
    params.append(limit)

    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


@app.get("/pipeline/{plant_id}/status", tags=["Data Quality"])
def get_pipeline_status(plant_id: str, conn = Depends(get_db)):
    """High-level pipeline health: row counts, latest timestamps, fault summary."""
    _plant_or_404(plant_id, conn)
    result = {}

    queries = {
        "sensor_data_clean": "SELECT COUNT(*) AS n, MAX(timestamp) AS latest FROM sensor_data_clean WHERE plant_id=%s",
        "equipment_events":  "SELECT COUNT(*) AS n, MAX(timestamp) AS latest FROM equipment_events WHERE plant_id=%s",
        "anomaly_predictions": "SELECT COUNT(*) AS n, MAX(predicted_at) AS latest FROM anomaly_predictions WHERE plant_id=%s",
        "reserve_forecasts":   "SELECT COUNT(*) AS n, MAX(forecast_at) AS latest FROM reserve_forecasts WHERE plant_id=%s",
        "equipment_faults":    "SELECT COUNT(*) AS n, MAX(detected_at) AS latest FROM equipment_faults WHERE plant_id=%s",
        "savings_log":         "SELECT COUNT(*) AS n, MAX(calculated_at) AS latest FROM savings_log WHERE plant_id=%s",
    }

    with conn.cursor() as cur:
        for table, sql in queries.items():
            cur.execute(sql, (plant_id,))
            row = cur.fetchone()
            result[table] = {"count": row["n"], "latest": row["latest"]}

    return result


# 
# Startup
# 

@app.on_event("startup")
async def on_startup():
    """Ensure output tables exist on every startup."""
    try:
        conn = psycopg2.connect(**_db_cfg())
        conn.close()
        logger.info("SewTreat API started — DB connection verified.")
    except Exception as e:
        logger.error("DB connection failed on startup: %s", e)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=int(os.getenv("API_PORT", "8000")),
        reload=os.getenv("ENV", "production") == "development",
        workers=int(os.getenv("API_WORKERS", "2")),
        log_level="info",
    )
