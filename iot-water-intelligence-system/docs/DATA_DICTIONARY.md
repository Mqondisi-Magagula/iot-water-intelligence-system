# Data Dictionary -- water-treatment-analytics-platform

All tables are in the `db` PostgreSQL / TimescaleDB database.
Hypertables are marked with (---TIME---).

---

## plants

Plant registry. One row per physical water treatment site.

| Column | Type | Nullable | Description |
|---|---|---|---|
| plant_id | varchar(100) | NO | Primary key. URL-safe slug derived from MQTT topic name. e.g. `mall_plant` |
| plant_name | varchar(200) | NO | Human-readable name. e.g. `Mall Water Treatment Plant` |
| location | varchar(300) | YES | Physical address or GPS coordinates |
| municipality | varchar(200) | YES | Local municipality name -- used by savings calculator to look up tariff schedule |
| status | varchar(50) | YES | `active` -- `inactive` -- `maintenance`. Default `active` |
| description | text | YES | Free-text notes |
| created_at | timestamptz | NO | Auto-set on insert |
| updated_at | timestamptz | NO | Updated by application on change |

---

## sensor_data (---TIME---)

TimescaleDB hypertable. Continuous sensor readings from PLCs and flowmeters.
Partitioned by `timestamp` in 7-day chunks.

| Column | Type | Nullable | Description |
|---|---|---|---|
| id | bigserial | NO | Surrogate key (part of composite PK with timestamp) |
| plant_id | varchar(100) | NO | FK --> plants.plant_id |
| sensor_id | varchar(200) | NO | Derived from MQTT payload key path. e.g. `discharge_flowmeter_continuous`, `level_sensor_tank_a` |
| measurement_type | varchar(100) | NO | `continuous` -- every-second reading -- `daily` -- daily accumulated total -- `monthly` -- monthly accumulated total |
| value | double precision | NO | Sensor reading in the unit specified by the `unit` column |
| unit | varchar(20) | YES | `m3` (cubic metres) -- `m` (metres, for level sensors) -- `bar` (pressure). Default `m3` |
| timestamp | timestamptz | NO | PLC clock timestamp. Partition key. |

**Indexes:**
- `(plant_id, timestamp DESC)` -- plant + time range queries
- `(measurement_type, timestamp DESC)` -- filter by type

---

## sensor_data_clean (---TIME---)

Cleaned version of `sensor_data`. Written by the cleaning pipeline.
Same schema as `sensor_data` plus two additional columns.

| Column | Type | Nullable | Description |
|---|---|---|---|
| (all sensor_data columns) | | | |
| is_clean | boolean | NO | Always `true` -- dirty rows are excluded entirely (they exist only in `cleaning_audit`) |
| clean_issues | text | YES | Semicolon-separated list of any non-fatal flags, e.g. `stuck_sensor_suspected` |

**ML models and Grafana dashboards read from this table, not `sensor_data`.**

---

## equipment_events (---TIME---)

TimescaleDB hypertable. Equipment state-change log.
Only written when state changes (off-->on, on-->fault, etc.).
Partitioned by `timestamp` in 7-day chunks.

| Column | Type | Nullable | Description |
|---|---|---|---|
| id | bigserial | NO | Surrogate key |
| plant_id | varchar(100) | NO | FK --> plants.plant_id |
| equipment_id | varchar(200) | NO | e.g. `blower_1`, `sump_pump_a`, `inlet_valve` |
| equipment_type | varchar(100) | NO | `blower` -- `pump` -- `sump` -- `valve` -- `motor` -- `fan` |
| status | varchar(20) | NO | Normalised state: `off` -- `on` -- `fault` |
| raw_value | integer | YES | Original PLC integer (0=off, 1=on, 2=fault) |
| timestamp | timestamptz | NO | Server time of state change |

**Indexes:**
- `(plant_id, timestamp DESC)`
- `(status, timestamp DESC)` -- fault queries

---

## plant_alerts

Boolean alert flags raised by PLC logic. Stored on every message (not state-change-only).

| Column | Type | Nullable | Description |
|---|---|---|---|
| id | bigserial | NO | Primary key |
| plant_id | varchar(100) | NO | FK --> plants.plant_id |
| alert_type | varchar(200) | NO | Key path from payload, e.g. `tank_a_low_level_stop`, `blower_overtemp_alarm` |
| alert_value | boolean | NO | `true` = alert active -- `false` = alert cleared |
| timestamp | timestamptz | NO | Server insert time |

---

## cleaning_audit

Append-only audit trail of every cleaning action taken by the pipeline.
Used for debugging, data quality reporting, and model training transparency.

| Column | Type | Nullable | Description |
|---|---|---|---|
| id | bigserial | NO | Primary key |
| plant_id | varchar(100) | YES | Plant the affected row came from |
| sensor_id | varchar(200) | YES | Sensor the affected row came from |
| original_value | double precision | YES | Raw value before any cleaning action |
| timestamp | timestamptz | YES | Original PLC timestamp of the affected row |
| action | varchar(100) | NO | Cleaning action code (see table below) |
| reason | text | YES | Human-readable explanation |
| audit_ts | timestamptz | NO | When the cleaning pipeline processed this row |

**Cleaning action codes:**

| Action | Meaning |
|---|---|
| `type_coercion_failed` | Value could not be converted to float |
| `physical_range_violation` | Value outside [min_valid_flow, max_valid_flow] |
| `exact_duplicate_removed` | Identical row (plant/sensor/value/timestamp) |
| `time_window_duplicate_removed` | Same sensor, at < 500 ms |
| `missing_value_detected` | NULL or NaN value |
| `sensor_offline_alert` | Missing value could not be imputed (5+ consecutive) |
| `iqr_outlier_flagged` | Outside 2.5 * IQR fence |
| `zscore_outlier_flagged` | Rolling z-score > 3.5 |
| `stuck_sensor_alert` | Same value for > 30 consecutive minutes |

---

## savings_log

Output of the municipality-tariff savings calculator.

| Column | Type | Nullable | Description |
|---|---|---|---|
| id | bigserial | NO | Primary key |
| plant_id | varchar(100) | NO | FK --> plants.plant_id |
| period_start | timestamptz | NO | Start of the calculation period |
| period_end | timestamptz | NO | End of the calculation period |
| period_type | varchar(20) | NO | `hourly` -- `daily` -- `monthly` -- `cumulative` |
| recycled_volume_m3 | double precision | NO | Volume of recycled water used in this period |
| tariff_rate_per_m3 | double precision | NO | Municipality tariff rate applied (R/m³) |
| savings_rand | double precision | NO | `recycled_volume_m3 * tariff_rate_per_m3` |
| municipality | varchar(200) | YES | Municipality tariff schedule used |
| calculated_at | timestamptz | NO | When the calculation was run |

---

## anomaly_predictions

Output of the XGBoost anomaly detection model.

| Column | Type | Nullable | Description |
|---|---|---|---|
| id | bigserial | NO | Primary key |
| plant_id | varchar(100) | NO | FK --> plants.plant_id |
| sensor_id | varchar(200) | NO | Sensor the prediction is for |
| timestamp | timestamptz | NO | Sensor reading timestamp |
| prediction | varchar(20) | NO | `anomaly` -- `normal` |
| confidence | double precision | NO | Model probability score (0-1) |
| predicted_at | timestamptz | NO | When inference was run |

---

## reserve_forecasts

Output of the outage duration forecasting model.

| Column | Type | Nullable | Description |
|---|---|---|---|
| id | bigserial | NO | Primary key |
| plant_id | varchar(100) | NO | FK --> plants.plant_id |
| forecast_hours | double precision | NO | Predicted hours of recycled water reserve remaining |
| current_volume_m3 | double precision | NO | Tank volume at forecast time |
| avg_consumption_m3_per_hr | double precision | NO | Rolling 24-hour average consumption rate |
| forecast_at | timestamptz | NO | When the forecast was computed |

---

## equipment_faults

Output of the sensor fault detection model. Triggers job card creation.

| Column | Type | Nullable | Description |
|---|---|---|---|
| id | bigserial | NO | Primary key |
| plant_id | varchar(100) | NO | FK --> plants.plant_id |
| equipment_id | varchar(200) | NO | Sensor or equipment ID flagged |
| fault_type | varchar(100) | NO | `offline` -- `stuck` -- `drift` -- `noise` |
| confidence | double precision | NO | Isolation Forest anomaly score (higher = more anomalous) |
| job_card_created | boolean | NO | Whether a job card was raised |
| detected_at | timestamptz | NO | When the fault was detected |
