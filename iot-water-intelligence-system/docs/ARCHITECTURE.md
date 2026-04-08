# Architecture -- water-treatment-analytics-platform

## Problem statement

Industrial waste water treatment plants generate continuous sensor and PLC data (every second, 24/7) from flowmeters, level sensors, pumps, blowers, and valves. This data was being discarded -- published to MQTT brokers with no subscriber, no storage, and no analysis.

The client had spent two years and significant budget attempting to build a solution. Two engineers were unable to deliver. The core failures were:

1. **Wrong transport layer** -- Node.js MQTT ingestion with no reconnect logic, dropping messages under load
2. **Wrong database** -- MongoDB is a document store, not a time-series database; range queries on sensor data were slow and expensive
3. **No schema strategy** -- each plant's payload structure was treated as a unique problem rather than a variant of a common schema

This platform replaces all three.

---

## Design principles

**1. Schema-agnostic ingestion**
Plants were built at different times by different contractors. Payload schemas vary -- key names, nesting depth, presence of envelopes. The ingestion layer uses recursive pattern-matching rather than per-plant parsers. Adding a new plant requires only a config entry, not code.

**2. Time-series first**
TimescaleDB is PostgreSQL with automatic time-based partitioning (hypertables). Queries like "all flowmeter readings from plant X in the last 24 hours" execute in milliseconds because they hit a single partition rather than scanning the full table. This is not possible with MongoDB or plain PostgreSQL on multi-year sensor data.

**3. State-change detection**
Equipment status (pumps, blowers, valves) is published every second even when nothing changes. Storing every heartbeat for 20+ equipment items across 10+ plants is 17 million rows/day of redundant data. The pipeline stores only state transitions (off-->on, on-->fault) in `equipment_events`. Continuous sensor readings are always stored because they feed volume calculations and the ML models.

**4. Clean data as a first-class artefact**
Raw data is ingested as-is. Cleaning runs as a separate pipeline stage and writes to `sensor_data_clean`. ML models and Grafana dashboards read only from the clean table. The `cleaning_audit` table records every action taken on every row -- nothing is silently deleted.

**5. Tariff-configurable financial engine**
The financial savings calculator is the primary business metric. Each plant is configured with its local municipality's water tariff schedule (R/m³ by tier). The calculator multiplies metered recycled volume by the applicable rate. Adding a new municipality requires a tariff JSON file -- no code changes.

---

## Data flow

```
PLC / Sensor
    |
    |  publish (every 1 second)
    
MQTT Broker  -------------------------------------------
    │
    │  subscribe '#' (all topics)
    
ingestion/ingestor.py
    │  ┌─ Auto-register unknown plant topics
    │  ├─ Decode JSON payload
    │  ├─ Unwrap 'd' envelope variants
    │  ├─ Extract: sensor readings, equipment states, alert flags
    │  └─ Apply state-change detection before writing equipment_events
    │
    ├──> sensor_data          (TimescaleDB hypertable -- all continuous readings)
    ├──> equipment_events     (TimescaleDB hypertable -- state changes only)
    └──> plant_alerts         (boolean alert flags from PLC logic)

    │  (every 15 min, scheduled)
    
pipeline/cleaning/cleaner.py
    │  ┌─ Load sensor_data window
    │  ├─ Coerce types
    │  ├─ Check physical bounds (flow ≥ 0)
    │  ├─ Exact deduplication
    │  ├─ Time-window deduplication (500 ms)
    │  ├─ Missing value imputation (ffill, interpolate)
    │  ├─ IQR outlier detection (per sensor)
    │  ├─ Z-score outlier detection (rolling 60 min)
    │  └─ Stuck sensor detection
    │
    ├──> sensor_data_clean    (ML and dashboard source of truth)
    └──> cleaning_audit       (full audit trail, append-only)

    │
    
pipeline/features/engineer.py
    │  ┌─ Rolling statistics  (5 / 15 / 60 min windows)
    │  ├─ Lag features        (1 / 5 / 15 / 60 min)
    │  ├─ Rate of change      (Δvalue / Δtime)
    │  ├─ Time features       (hour, day, cyclical encoding)
    │  └─ Plant state         (equipment_on_count, active_fault_count)
    │
    └──> feature matrix (used by all three ML models)

    │
    ├──> models/anomaly/         XGBoost -- water level spike detection
    ├──> models/forecasting/     XGBoost -- outage reserve duration
    └──> models/fault_detection/ Isolation Forest -- sensor health

    │
    
savings/calculator.py
    │  ┌─ Load recycled volume from sensor_data_clean
    │  ├─ Look up municipality tariff for plant
    │  └─ Compute rand savings (hourly, daily, monthly, cumulative)
    │
    └──> savings_log table

    │
    
api/main.py  (FastAPI)
    └──> Grafana datasource (engineering + executive dashboards)
```

---

## Database schema

### sensor_data (hypertable, partitioned by timestamp, 7-day chunks)

| Column | Type | Description |
|---|---|---|
| id | bigserial | Surrogate key |
| plant_id | varchar(100) | FK --> plants.plant_id |
| sensor_id | varchar(200) | e.g. `discharge_flowmeter_continuous` |
| measurement_type | varchar(100) | `continuous` -- `daily` -- `monthly` |
| value | double precision | Raw sensor reading |
| unit | varchar(20) | `m3` -- `m` -- `bar` etc. |
| timestamp | timestamptz | PLC clock time (not server insert time) |

### equipment_events (hypertable, partitioned by timestamp, 7-day chunks)

| Column | Type | Description |
|---|---|---|
| id | bigserial | Surrogate key |
| plant_id | varchar(100) | FK --> plants.plant_id |
| equipment_id | varchar(200) | e.g. `blower_1` |
| equipment_type | varchar(100) | `blower` -- `pump` -- `valve` |
| status | varchar(20) | `off` -- `on` -- `fault` |
| raw_value | integer | Original PLC integer (0/1/2) |
| timestamp | timestamptz | Server time of state change |

### plants

| Column | Type | Description |
|---|---|---|
| plant_id | varchar(100) | Primary key, URL-safe slug |
| plant_name | varchar(200) | Human-readable name |
| location | varchar(300) | Physical address |
| municipality | varchar(200) | Used by tariff savings calculator |
| status | varchar(50) | `active` -- `inactive` -- `maintenance` |

### sensor_data_clean

Same schema as `sensor_data` plus:

| Column | Type | Description |
|---|---|---|
| is_clean | boolean | Always true (dirty rows excluded) |
| clean_issues | text | Comma-separated flags from cleaning pass |

### cleaning_audit (append-only)

| Column | Type | Description |
|---|---|---|
| plant_id | varchar(100) | Plant the row came from |
| sensor_id | varchar(200) | Sensor the row came from |
| original_value | double precision | Value before any cleaning action |
| timestamp | timestamptz | Original PLC timestamp |
| action | varchar(100) | e.g. `iqr_outlier_flagged` |
| reason | text | Human-readable explanation |
| audit_ts | timestamptz | When the cleaning action was taken |

---

## Infrastructure

### Production (current)

- Oracle Cloud VM (ARM, 4 OCPU, 24 GB RAM) -- free tier
- Ubuntu 22.04 LTS
- TimescaleDB 2.x on PostgreSQL 15
- Python 3.11 (systemd service for 24/7 ingestion)
- Grafana OSS (self-hosted)

### Docker Compose (development / future production)

```
services:
  timescaledb   -- postgres:15 + timescaledb extension
  ingestor      -- python:3.11 running ingestion/ingestor.py
  cleaner       -- python:3.11 running pipeline/cleaning/cleaner.py on cron
  api           -- python:3.11 running api/main.py (FastAPI + uvicorn)
  grafana       -- grafana/grafana:latest with provisioned dashboards
```

---

## Scalability

The platform was designed from the start for multi-plant, multi-country deployment.

**Per-plant isolation:** `plant_id` is a column on every table. All queries are plant-scoped. Adding a new plant requires: one row in `plants`, one tariff JSON file, one entry in `config/plants.yaml`.

**Per-plant MQTT brokers:** Each plant runs its own broker. In a multi-plant deployment, one ingestor process per broker writes to the same TimescaleDB instance. The `plant_id` column keeps data separated.

**TimescaleDB hypertables:** Partition pruning means queries never scan more data than necessary. A 3-year history of 10 plants (~50 billion rows) with a 24-hour time filter will hit only the relevant partitions.

**Grafana variables:** Both dashboards use a `$plant` template variable. Switching between plants is a dropdown -- no separate dashboard per plant.
