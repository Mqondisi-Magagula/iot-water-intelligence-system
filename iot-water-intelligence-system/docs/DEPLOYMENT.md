# Deployment Guide — water-treatment-analytics-platform

Two deployment modes are supported: **Linux VM** (current production) and **Docker Compose** (recommended for new deployments).

---

## Linux VM (Oracle Cloud / Ubuntu)

### 1. Prerequisites

```bash
# Ubuntu 22.04 LTS
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3.13 python3.13-venv python3-pip git
```

### 2. Install TimescaleDB

```bash
sudo apt install -y postgresql-15
sudo apt install -y timescaledb-2-postgresql-15
sudo timescaledb-tune --quiet --yes
sudo systemctl restart postgresql
```

### 3. Create database

```bash
sudo -u postgres psql << 'EOF'
CREATE DATABASE db;
CREATE USER user WITH PASSWORD 'your_secure_password';
GRANT ALL PRIVILEGES ON DATABASE _db TO _user;
\c _db
CREATE EXTENSION IF NOT EXISTS timescaledb;
EOF
```

### 4. Clone and install

```bash
git clone https://github.com/mqondisi-magagula/water-treatment-analytics-platform.git
cd water-treatment-analytics-platform
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env
```

### 5. Run the ingestor as a systemd service (24/7)

```bash
sudo nano /etc/systemd/system/ingestor.service
```

```ini
[Unit]
Description= MQTT Ingestor
After=network.target postgresql.service

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/water-treatment-analytics-platform
EnvironmentFile=/home/ubuntu/water-treatment-analytics-platform/.env
ExecStart=/home/ubuntu/water-treatment-analytics-platform/.venv/bin/python ingestion/ingestor.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable ingestor
sudo systemctl start ingestor
sudo systemctl status ingestor
```

### 6. Schedule the cleaning pipeline

```bash
crontab -e
# Add:
*/15 * * * * /home/ubuntu/water-treatment-analytics-platform/.venv/bin/python /home/ubuntuwater-treatment-analytics-platform/pipeline/cleaning/cleaner.py --plant all
```

---

## Docker Compose

### 1. Prerequisites

- Docker Engine 24+
- Docker Compose v2

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your MQTT broker address
```

### 3. Start

```bash
docker-compose up -d
docker-compose logs -f ingestor
```

### 4. Services

| Service | Port | Description |
|---|---|---|
| timescaledb | 5432 | PostgreSQL + TimescaleDB |
| ingestor | -- | MQTT --> TimescaleDB (background) |
| api | 8000 | FastAPI (`http://localhost:8000/docs`) |
| grafana | 3000 | Dashboards (`http://localhost:3000`) |

---

## Environment variables

Copy `.env.example` to `.env` and fill in all values.

```bash
# Database
DB_HOST=localhost
DB_PORT=5432
DB_NAME=
DB_USER=
DB_PASSWORD=your_secure_password

# MQTT (one broker per plant -- change per deployment)
MQTT_BROKER_ADDRESS=
MQTT_PORT=
MQTT_USERNAME=
MQTT_PASSWORD=
MQTT_CLIENT_ID=

# API
API_HOST=0.0.0.0
API_PORT=8000
```

---

## Adding a new plant

1. Add an entry to `config/plants.yaml`
2. Add the municipality tariff file to `savings/tariffs/`
3. Update `MQTT_BROKER_ADDRESS` in `.env` (or add a second ingestor service in docker-compose.yml)
4. Restart the ingestor -- it will auto-register the new plant on first message

No code changes required.
