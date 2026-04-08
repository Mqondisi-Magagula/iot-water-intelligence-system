# iot-water-intelligence-system

> Real-time IoT data pipeline, ML analytics and financial ROI engine for industrial waste water treatment plants across Africa.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Pipeline Stages](#pipeline-stages)
- [ML Models](#ml-models)
- [Financial Savings Engine](#financial-savings-engine)
- [Dashboards](#dashboards)
- [Configuration](#configuration)
- [Development](#development)
- [Docs](#docs)

---

## Overview

Waste water treatment plants collect sensor and PLC data continuously — every second, 24/7. Before this platform existed, that data sat unused inside MQTT brokers with no way to analyse it, visualise it, or report on it.

This platform solves four problems:

| Problem | Solution |
|---|---|
| Raw PLC data arriving every second with no storage | Real-time MQTT ingestion → TimescaleDB hypertables |
| Each plant has a different payload schema | Unified ETL pipeline with recursive normalisation |
| Unusual spikes in water levels go undetected | XGBoost anomaly detection model |
| No way to prove financial ROI to clients and boards | Municipality-tariff-based rand savings calculator |

**Scale:** Designed for multi-plant, multi-country deployment. Each plant runs its own MQTT broker. The pipeline handles schema variance without code changes per plant.

**Stack:** Python · MQTT (paho) · TimescaleDB · PostgreSQL · XGBoost · scikit-learn · Pandas · NumPy · FastAPI · Grafana · Docker Compose · Oracle Cloud Linux

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Plant Site (per plant)                   │
│   PLCs / Sensors ──► MQTT Broker (1883)                         │
└──────────────────────────────┬──────────────────────────────────┘
                               │  MQTT subscribe (#)
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Ingestion Layer                             │
│   ingestion/ingestor.py                                         │
│   • Auto-discovers plants from topic names                      │
│   • Decodes JSON payloads (handles 'd' envelope variants)       │
│   • Extracts: sensor readings · equipment states · alerts       │
└──────────────────────────────┬──────────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                     ETL / Cleaning Layer                        │
│   pipeline/cleaning/cleaner.py                                  │
│   • Deduplication (exact + near-duplicate by time window)       │
│   • Missing value detection and imputation                      │
│   • Outlier detection (IQR + z-score)                           │
│   • Type validation and unit normalisation                      │
│   • Audit log of every cleaning action                          │
└──────────────────────────────┬──────────────────────────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Feature Engineering Layer                     │
│   pipeline/features/engineer.py                                 │
│   • Rolling statistics (mean, std, min, max)                    │
│   • Lag features (t-1, t-5, t-15, t-60 minutes)                 │
│   • Rate-of-change (first derivative)                           │
│   • Time features (hour, day_of_week, is_weekend)               │
│   • Plant operational state encoding                            │
└──────┬───────────────────────┬──────────────────────────────────┘
       │                       │
       ▼                       ▼
┌──────────────┐    ┌──────────────────────────────────────────────┐
│  TimescaleDB │    │              ML Models                        │
│              │    │  models/anomaly/         XGBoost spike detect │
│  sensor_data │    │  models/forecasting/     Outage duration      │
│  equipment_  │    │  models/fault_detection/ Sensor health        │
│  events      │    └──────────────────────────────────────────────┘
│  plant_alerts│
│  plants      │    ┌──────────────────────────────────────────────┐
└──────┬───────┘    │         Savings Engine                        │
       │            │  savings/calculator.py                        │
       │            │  • Municipality tariff config per plant       │
       │            │  • Rand value of recycled water per m³        │
       │            │  • Daily / monthly / cumulative savings       │
       │            └──────────────────────────────────────────────┘
       ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Dashboards (Grafana)                         │
│   Engineering dashboard  — sensor health, alerts, job cards     │
│   Executive dashboard    — rand savings, recycled volumes, ROI  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
iot-water-intelligence-system/
│
├── ingestion/
│   ├── ingestor.py          # MQTT → TimescaleDB (24/7 production service)
│   └── schema.sql           # TimescaleDB hypertable definitions
│
├── pipeline/
│   ├── cleaning/
│   │   ├── cleaner.py       # Deduplication, imputation, outlier removal
│   │   └── audit.py         # Cleaning audit trail logger
│   └── features/
│       └── engineer.py      # Rolling stats, lags, rate-of-change, time features
│
├── models/
│   ├── anomaly/
│   │   ├── train.py         # XGBoost anomaly detection training
│   │   ├── predict.py       # Real-time inference
│   │   └── README.md
│   ├── forecasting/
│   │   ├── train.py         # Outage duration forecasting
│   │   ├── predict.py
│   │   └── README.md
│   └── fault_detection/
│       ├── train.py         # Sensor fault detection
│       ├── predict.py
│       └── README.md
│
├── savings/
│   ├── calculator.py        # Municipality tariff → rand savings engine
│   └── tariffs/
│       └── example_tariff.json
│
├── api/
│   ├── main.py              # FastAPI application
│   └── routers/
│       ├── plants.py
│       ├── sensor_data.py
│       └── savings.py
│
├── grafana/
│   ├── dashboards/
│   │   ├── engineering.json
│   │   └── executive.json
│   └── provisioning/
│
├── docs/
│   ├── ARCHITECTURE.md      # Deep-dive system design
│   ├── DATA_DICTIONARY.md   # All tables, columns, types, descriptions
│   ├── ML_MODELS.md         # Model cards for each ML model
│   └── DEPLOYMENT.md        # VM and Docker deployment guides
│
├── tests/
│   ├── test_cleaner.py
│   ├── test_engineer.py
│   └── test_savings.py
│
├── scripts/
│   ├── setup_db.sh
│   └── seed_tariffs.py
│
├── config/
│   └── plants.yaml
│
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Quick Start

### Prerequisites

- Python 3.13

- Docker & Docker Compose

### 1. Clone and configure

```bash
git clone https://github.com/mqondisi-magagula/iot-water-intelligence-system.git
cd iot-water-intelligence-system
cp .env.example .env
# Edit .env — add your MQTT broker address, DB credentials
```

### 2. Start with Docker Compose

```bash
docker-compose up -d
```

Starts: TimescaleDB · MQTT ingestor · FastAPI service

### 3. Run on a Linux VM (production)

```bash
pip install -r requirements.txt
bash scripts/setup_db.sh
python ingestion/ingestor.py
```

### 4. Grafana dashboards

Import `grafana/dashboards/engineering.json` and `executive.json`. Point the datasource at your TimescaleDB connection string.

---

## Pipeline Stages

### Stage 1 — Ingestion

`ingestion/ingestor.py` subscribes to all MQTT topics on a plant broker and writes raw records to TimescaleDB.

### Stage 2 — Cleaning

`pipeline/cleaning/cleaner.py` applies:

- **Exact deduplication** — removes identical (plant_id, sensor_id, value, timestamp) rows
- **Time-window deduplication** — collapses readings within 500 ms that are likely the same reading published twice
- **Missing value detection** — flags sensors that stop reporting; triggers an alert
- **Outlier detection** — IQR and z-score methods, configurable per sensor type
- **Type and range validation** — flow values must be ≥ 0; status integers must be 0/1/2

Every action is written to a `cleaning_audit` table.

### Stage 3 — Feature Engineering

`pipeline/features/engineer.py` builds the feature matrix used by all ML models.

| Feature group | Features |
|---|---|
| Rolling statistics | mean, std, min, max over 5/15/60 min windows |
| Lag features | t−1, t−5, t−15, t−60 minute readings |
| Rate of change | first derivative (value / time) |
| Time features | hour_of_day, day_of_week, is_weekend, is_night_shift |
| Plant state | equipment_on_count, active_fault_count |

---

## ML Models

See [docs/ML_MODELS.md](docs/ML_MODELS.md) for full model cards.

| Model | Algorithm | Target |
|---|---|---|
| Anomaly detection | XGBoost classifier | Unusual spike in water level |
| Outage forecasting | XGBoost regressor | Hours of reserve remaining |
| Sensor fault detection | Isolation Forest | Sensor producing anomalous / flat readings |

---

## Financial Savings Engine

`savings/calculator.py` computes the rand value saved by using recycled water instead of purchasing municipal supply. Each plant is configured with its local municipality tariff schedule. Adding a new plant requires only a tariff JSON file and a `config/plants.yaml` entry — no code changes.

---

## Dashboards

| Dashboard | Audience | Key metrics |
|---|---|---|
| Engineering | Head of Engineering | Sensor health, alerts, job cards, equipment state |
| Executive | CEO / Board | Rand savings, recycled volumes, ROI trend |

---

## Configuration

```yaml
# config/plants.yaml
plants:
  - plant_id: mall_plant
    plant_name: "Mall Water Treatment Plant"
    broker_host: ""
    broker_port: 
    municipality: "City of Tshwane"
    tariff_file: "savings/tariffs/tshwane_2024.json"
    timezone: "Africa/Johannesburg"
```

---

## Development

```bash
pytest tests/ -v
python pipeline/cleaning/cleaner.py --plant mall_plant --from 2026-01-01
python models/anomaly/train.py --plant mall_plant
python savings/calculator.py --plant mall_plant --month 2026-01
```

---

## Docs

| Document | Description |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Full system design and data flow |
| [DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) | Every table, column, type, and description |
| [ML_MODELS.md](docs/ML_MODELS.md) | Model cards: features, training, evaluation |
| [DEPLOYMENT.md](docs/DEPLOYMENT.md) | VM setup, Docker Compose, environment variables |

---

**Mqondisi Magagula** — Data Engineer · IoT Data Engineer
[LinkedIn](https://www.linkedin.com/in/mqondisipmagagula/) · magagula.mqo@gmail.com

create a new repository on the command line
echo "# iot-water-intelligence-system" >> README.md
git init
git add README.md
git commit -m "first commit"
git branch -M main
git remote add origin git@github.com:Mqondisi-Magagula/iot-water-intelligence-system.git
git push -u origin main
