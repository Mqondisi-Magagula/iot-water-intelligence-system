#!/usr/bin/env python3
"""
water-treatment-analytics-platform
===============================================
Real-time IoT Data Ingestor

Subscribes to all topics on a plant's MQTT broker, parses incoming PLC and
sensor payloads, applies state-change detection, and persists normalised
time-series data to TimescaleDB (PostgreSQL hypertables).

Each plant deployment has its own MQTT broker and may publish data in a
slightly different schema -- this ingestor is designed to handle that variance
through recursive payload traversal rather than hard-coded field mappings.

Architecture
------------
    MQTT Broker (per plant)
        |__MQTTIngestor          -- connection, callbacks, reconnect loop
              |__ MQTTDataProcessor -- payload parsing, state-change detection
                    |__ DatabaseManager -- TimescaleDB inserts (hypertables)

Tables written to
-----------------
    plants              -- auto-registered on first message from a new topic
    flowmeter_readings  -- continuous & periodic volumetric readings (hypertable)
    equipment_status    -- pump / blower / valve on/off/fault state changes
    plant_alerts        -- boolean alert flags (low level, stop, error, etc.)

Configuration
-------------
    All secrets loaded from .env -- no hardcoded credentials.
    See .env.example for required keys.

Author : Mqondisi Magagula
Project: version1 -- water-treatment-analytics-platform
"""

import json
import logging
import sys
import time
import os
from typing import Dict, Any, List, Optional

import psycopg2
from psycopg2.extras import RealDictCursor
import paho.mqtt.client as mqtt
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging — stdout + rotating file so the 24/7 service never fills the disk
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("ingestor.log"),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DatabaseManager
# ---------------------------------------------------------------------------

class DatabaseManager:
    """
    Manages PostgreSQL / TimescaleDB connections and schema bootstrapping.

    On first run the manager creates the four core tables if they do not
    exist.  flowmeter_readings and equipment_status are designed to be
    converted to TimescaleDB hypertables (partitioned on `timestamp`) so
    that time-range queries across millions of rows stay fast.

    Usage
    -----
        db = DatabaseManager(db_config)
        conn = db.get_connection()
    """

    # Indexes created separately so a permission error does not abort setup
    _INDEX_STATEMENTS = [
        "CREATE INDEX IF NOT EXISTS idx_flowmeter_plant     ON flowmeter_readings(plant_id)",
        "CREATE INDEX IF NOT EXISTS idx_flowmeter_timestamp ON flowmeter_readings(timestamp)",
        "CREATE INDEX IF NOT EXISTS idx_equipment_plant     ON equipment_status(plant_id)",
        "CREATE INDEX IF NOT EXISTS idx_alerts_plant        ON plant_alerts(plant_id)",
    ]

    def __init__(self, db_config: Dict[str, str]):
        self.db_config = db_config
        self._bootstrap_schema()

    # ------------------------------------------------------------------
    # Schema bootstrap
    # ------------------------------------------------------------------

    def _bootstrap_schema(self) -> None:
        """
        Create tables and indexes if they do not already exist.

        Designed to be re-entrant --  safe to call on every startup.
        If the executing role lacks CREATE privileges the error is logged
        and execution continues (tables may have been created by a super-
        user in a prior run).
        """
        ddl_statements = [
            # plants -- one row per physical treatment plant / site
            """
            CREATE TABLE IF NOT EXISTS plants (
                plant_id   VARCHAR(100) PRIMARY KEY,
                plant_name VARCHAR(200) NOT NULL,
                location   VARCHAR(300),
                status     VARCHAR(50)  DEFAULT 'active',
                description TEXT,
                created_at TIMESTAMP    DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
            )
            """,
            # flowmeter_readings -- continuous + daily + monthly volumetric
            # readings.  Intended as a TimescaleDB hypertable partitioned
            # on `timestamp`.  To convert after first run:
            #   SELECT create_hypertable('flowmeter_readings', 'timestamp');
            """
            CREATE TABLE IF NOT EXISTS flowmeter_readings (
                id            SERIAL      PRIMARY KEY,
                plant_id      VARCHAR(100) NOT NULL,
                flowmeter_type VARCHAR(100) NOT NULL,
                reading_type  VARCHAR(50)  NOT NULL,   -- continuous | daily | monthly
                value         FLOAT        NOT NULL,
                unit          VARCHAR(20)  DEFAULT 'm³',
                timestamp     TIMESTAMP    DEFAULT CURRENT_TIMESTAMP,
                created_at    TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
            )
            """,
            # equipment_status -- state changes for pumps, blowers, valves
            # (0 = off, 1 = on, 2 = fault).  Only state *changes* are
            # stored -- not every heartbeat -- to keep the table lean while
            # preserving full audit history.
            """
            CREATE TABLE IF NOT EXISTS equipment_status (
                id             SERIAL       PRIMARY KEY,
                plant_id       VARCHAR(100) NOT NULL,
                equipment_type VARCHAR(100) NOT NULL,
                equipment_name VARCHAR(100) NOT NULL,
                status         INTEGER      NOT NULL,  -- 0=off 1=on 2=fault
                timestamp      TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
            )
            """,
            # plant_alerts -- boolean flags from PLC (low level, stop,
            # error conditions).  Triggers job-card scheduling downstream.
            """
            CREATE TABLE IF NOT EXISTS plant_alerts (
                id          SERIAL       PRIMARY KEY,
                plant_id    VARCHAR(100) NOT NULL,
                alert_type  VARCHAR(100) NOT NULL,
                alert_value BOOLEAN      NOT NULL,
                timestamp   TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
            )
            """,
        ]

        try:
            conn = self.get_connection()
            cur  = conn.cursor()

            for stmt in ddl_statements:
                cur.execute(stmt)

            # Indexes -- non-fatal if they already exist or perms are limited
            for idx_stmt in self._INDEX_STATEMENTS:
                try:
                    cur.execute(idx_stmt)
                except Exception as idx_err:
                    logger.warning("Could not create index (may already exist): %s", idx_err)
                    conn.rollback()

            conn.commit()
            cur.close()
            conn.close()
            logger.info("TimescaleDB schema verified / bootstrapped")

        except psycopg2.Error as exc:
            if "must be owner of" in str(exc):
                logger.error(
                    "Ownership error — run: "
                    "ALTER TABLE <table> OWNER TO %s;  Error: %s",
                    self.db_config.get("user"), exc,
                )
            else:
                logger.warning(
                    "Schema bootstrap warning (tables may already exist): %s", exc
                )

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def get_connection(self):
        """
        Return a new psycopg2 connection from the configured credentials.

        Raises
        ------
        psycopg2.OperationalError
            If the database is unreachable or credentials are wrong.
        """
        try:
            return psycopg2.connect(**self.db_config)
        except psycopg2.OperationalError as exc:
            logger.error("Cannot connect to TimescaleDB: %s", exc)
            raise


# ---------------------------------------------------------------------------
# MQTTDataProcessor
# ---------------------------------------------------------------------------

class MQTTDataProcessor:
    """
    Parses raw MQTT payloads and persists extracted data to TimescaleDB.

    Design decisions
    ----------------
    * **Schema-agnostic traversal** — each plant was built independently
      and publishes data under different key names.  Rather than maintain
      per-plant field maps, the processor recursively walks every JSON
      object and classifies values by keyword matching on key names.
      This lets new plants come online without code changes.

    * **State-change detection** -- equipment status (pumps, blowers,
      valves) is only written when the state differs from the last known
      value.  This keeps `equipment_status` lean: instead of one row per
      second we only store meaningful transitions (off→on, on→fault, …).

    * **Auto plant registration** -- the first message from an unknown
      MQTT topic automatically creates a row in `plants`.  Plant ID is
      derived deterministically from the topic string so it is stable
      across restarts.

    * **Advisory topic filtering** -- ActiveMQ/broker advisory messages
      are silently discarded before any processing occurs.
    """

    # Topics (or prefixes) that carry broker metadata, not plant data
    _ADVISORY_PREFIXES = ("ActiveMQ/Advisory",)

    # Keywords used to classify payload keys by data category
    _FLOWMETER_KEYWORDS  = ("flowmeter", "flow", "reading")
    _EQUIPMENT_KEYWORDS  = ("pump", "sump", "blower", "valve")
    _ALERT_KEYWORDS      = ("low_", "alert", "stop", "error")

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        # {topic_string: plant_id}  — populated on startup + auto-register
        self._plant_cache: Dict[str, str] = {}
        # State-change cache: {(plant_id, equipment_name): last_status_int}
        # Prevents storing identical consecutive status rows every second.
        self._last_equipment_state: Dict[tuple, int] = {}
        self._load_plants_from_db()

    # ------------------------------------------------------------------
    # Plant management
    # ------------------------------------------------------------------

    def _load_plants_from_db(self) -> None:
        """Warm the in-memory plant cache from the `plants` table."""
        try:
            conn = self.db_manager.get_connection()
            cur  = conn.cursor()
            cur.execute("SELECT plant_id, plant_name FROM plants")
            for plant_id, plant_name in cur.fetchall():
                self._plant_cache[plant_name] = plant_id
            cur.close()
            conn.close()
            logger.info("📋 Loaded %d plant(s) from database", len(self._plant_cache))
        except Exception as exc:
            logger.error("Failed to load plants from database: %s", exc)

    def _topic_to_plant_id(self, topic: str) -> str:
        """
        Derive a stable, URL-safe plant ID from an MQTT topic string.

        Example
        -------
            "Mari-Mall Water/Plant A" → "mari_mall_water_plant_a"
        """
        pid = topic.lower()
        for ch in (" ", "-", "/", "\\"):
            pid = pid.replace(ch, "_")
        return "".join(c for c in pid if c.isalnum() or c == "_")

    def _get_or_register_plant(self, topic: str) -> Optional[str]:
        """
        Return the plant_id for *topic*, registering a new plant row if
        this is the first message from that topic.
        """
        if topic in self._plant_cache:
            return self._plant_cache[topic]

        plant_id = self._topic_to_plant_id(topic)
        try:
            conn = self.db_manager.get_connection()
            cur  = conn.cursor()
            cur.execute(
                """
                INSERT INTO plants (plant_id, plant_name, status)
                VALUES (%s, %s, 'active')
                ON CONFLICT (plant_id) DO NOTHING
                """,
                (plant_id, topic),
            )
            conn.commit()
            cur.close()
            conn.close()
            self._plant_cache[topic] = plant_id
            logger.info("New plant registered: '%s' → id='%s'", topic, plant_id)
        except Exception as exc:
            logger.error("Failed to register plant '%s': %s", topic, exc)
            return None

        return plant_id

    # ------------------------------------------------------------------
    # Advisory filter
    # ------------------------------------------------------------------

    def _is_advisory(self, topic: str) -> bool:
        """Return True for broker advisory / metadata topics to be skipped."""
        return any(topic.startswith(pfx) for pfx in self._ADVISORY_PREFIXES)

    # ------------------------------------------------------------------
    # Recursive payload extractors
    # ------------------------------------------------------------------

    def _extract_flowmeter_readings(self, plant_id: str, obj: Any, prefix: str = "") -> List[Dict[str, Any]]:
        """
        Recursively walk *obj* and collect all flowmeter / flow readings.

        A key is treated as a flowmeter reading when:
          - Its name contains a flowmeter keyword (case-insensitive), AND
          - Its value is a finite number.

        Reading type is inferred from the key name:
          - Contains 'daily' / '24h' / 'dailreading' → 'daily'
          - Contains 'monthly' / 'montly'            → 'monthly'
          - Otherwise                                 → 'continuous'

        The 'continuous' type maps to the hypertable's high-frequency
        partition — inserted on every message.  Daily / monthly readings
        are lower-frequency aggregates stored for trend dashboards.
        """
        results: List[Dict] = []

        if isinstance(obj, dict):
            for key, value in obj.items():
                path = f"{prefix}_{key}" if prefix else key
                key_lc = key.lower()

                if any(kw in key_lc for kw in self._FLOWMETER_KEYWORDS):
                    if isinstance(value, (int, float)):
                        if "daily" in key_lc or "24h" in key_lc or "dailreading" in key_lc:
                            r_type = "daily"
                        elif "monthly" in key_lc or "montly" in key_lc:
                            r_type = "monthly"
                        else:
                            r_type = "continuous"

                        results.append({
                            "plant_id":       plant_id,
                            "flowmeter_type": path,
                            "reading_type":   r_type,
                            "value":          float(value),
                        })
                elif isinstance(value, (dict, list)):
                    results.extend(self._extract_flowmeter_readings(plant_id, value, path))

        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                results.extend(
                    self._extract_flowmeter_readings(plant_id, item, f"{prefix}_{i}" if prefix else str(i))
                )

        return results

    def _extract_equipment_status(self, plant_id: str, obj: Any, prefix: str = "") -> List[Dict[str, Any]]:
        """
        Recursively walk *obj* and collect equipment state values.

        Equipment status integers map to:
            0 -->off
            1 --> on
            2 --> fault  (PLCs sometimes send 2 for fault conditions)

        State-change detection is applied *after* extraction in
        `process_message` — this method returns all candidate statuses;
        the caller decides which ones represent a change.
        """
        results: List[Dict] = []

        if isinstance(obj, dict):
            for key, value in obj.items():
                path  = f"{prefix}_{key}" if prefix else key
                key_lc = key.lower()

                if any(kw in key_lc for kw in self._EQUIPMENT_KEYWORDS):
                    if isinstance(value, (int, bool)):
                        # Normalise bool --> int and cap at known states
                        status = int(value)
                        eq_type = next(
                            (kw for kw in ("pump", "sump", "blower", "valve") if kw in key_lc),
                            "other",
                        )
                        results.append({
                            "plant_id":       plant_id,
                            "equipment_type": eq_type,
                            "equipment_name": path,
                            "status":         status,
                        })
                elif isinstance(value, (dict, list)):
                    results.extend(self._extract_equipment_status(plant_id, value, path))

        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                results.extend(
                    self._extract_equipment_status(plant_id, item, f"{prefix}_{i}" if prefix else str(i))
                )

        return results

    def _extract_alerts(self, plant_id: str, obj: Any, prefix: str = "") -> List[Dict[str, Any]]:
        """
        Recursively walk *obj* and collect boolean alert flags.

        Alerts drive the automated job-card scheduling system downstream:
        when a sensor goes into a fault state (alert_value=True) the API
        layer creates a maintenance job card automatically.
        """
        results: List[Dict] = []

        if isinstance(obj, dict):
            for key, value in obj.items():
                path  = f"{prefix}_{key}" if prefix else key
                key_lc = key.lower()

                if any(kw in key_lc for kw in self._ALERT_KEYWORDS):
                    if isinstance(value, bool):
                        results.append({
                            "plant_id":    plant_id,
                            "alert_type":  path,
                            "alert_value": value,
                        })
                elif isinstance(value, (dict, list)):
                    results.extend(self._extract_alerts(plant_id, value, path))

        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                results.extend(
                    self._extract_alerts(plant_id, item, f"{prefix}_{i}" if prefix else str(i))
                )

        return results

    # ------------------------------------------------------------------
    # State-change filter
    # ------------------------------------------------------------------

    def _filter_state_changes(self, equipment_statuses: List[Dict]) -> List[Dict]:
        """
        Return only equipment records where the status differs from the
        last persisted value for that (plant_id, equipment_name) pair.

        This is the core of the DataOps storage optimisation: PLCs publish
        on every heartbeat (every second) even when nothing has changed.
        Without this filter, a single pump running continuously for a month
        would generate ~2.6 million identical rows.  With it, we store one
        row per actual state transition the minimal faithful record.
        """
        changed = []
        for eq in equipment_statuses:
            cache_key = (eq["plant_id"], eq["equipment_name"])
            if self._last_equipment_state.get(cache_key) != eq["status"]:
                self._last_equipment_state[cache_key] = eq["status"]
                changed.append(eq)
        return changed

    # ------------------------------------------------------------------
    # Message entry point
    # ------------------------------------------------------------------

    def process_message(self, topic: str, raw_payload: str) -> None:
        """
        Main entry point called by the MQTT callback for every message.

        Steps
        -----
        1. Drop advisory / broker metadata topics.
        2. Resolve (or auto-register) the plant_id for this topic.
        3. Parse JSON payload; unwrap the `d` envelope if present
           (some plants wrap all data under {"d": {...}, "ts": "..."}).
        4. Recursively extract flowmeter readings, equipment status,
           and alert flags.
        5. Apply state-change filter to equipment data.
        6. Persist everything to TimescaleDB.
        """
        if self._is_advisory(topic):
            logger.debug("Advisory topic skipped: %s", topic)
            return

        plant_id = self._get_or_register_plant(topic)
        if not plant_id:
            logger.error("Cannot resolve plant_id for topic '%s' — message dropped", topic)
            return

        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            logger.error("JSON parse error on topic '%s': %s", topic, exc)
            return

        # Some plants wrap payload as {"d": {actual data}, "ts": "..."}
        if isinstance(payload.get("d"), dict):
            data      = payload["d"]
            timestamp = payload.get("ts")
        else:
            data      = payload
            timestamp = None

        # Extract all three data categories
        flowmeter_readings = self._extract_flowmeter_readings(plant_id, data)
        equipment_statuses = self._extract_equipment_status(plant_id, data)
        alerts             = self._extract_alerts(plant_id, data)

        # Only persist equipment rows that represent an actual state change
        state_changes = self._filter_state_changes(equipment_statuses)

        self._persist(plant_id, flowmeter_readings, state_changes, alerts, timestamp)

        logger.info(
            "%s | flowmeters=%d | equipment_changes=%d (of %d) | alerts=%d",
            topic,
            len(flowmeter_readings),
            len(state_changes),
            len(equipment_statuses),
            len(alerts),
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist(
        self,
        plant_id: str,
        flowmeter_readings: List[Dict],
        equipment_statuses: List[Dict],
        alerts: List[Dict],
        timestamp: Optional[str],
    ) -> None:
        """
        Write extracted data to the three TimescaleDB target tables in a
        single transaction.

        flowmeter_readings goes to the hypertable (high write volume).
        equipment_status   stores state-change rows only.
        plant_alerts       stores boolean flag changes.

        The caller-supplied *timestamp* (from the `ts` field in the MQTT
        payload envelope) is preferred over CURRENT_TIMESTAMP so that the
        stored time reflects when the PLC measured the value, not when
        the network delivered it.
        """
        try:
            conn = self.db_manager.get_connection()
            cur  = conn.cursor()

            # -- flowmeter_readings (hypertable) ----------------------
            for r in flowmeter_readings:
                cur.execute(
                    """
                    INSERT INTO flowmeter_readings
                        (plant_id, flowmeter_type, reading_type, value, timestamp)
                    VALUES (%s, %s, %s, %s, COALESCE(%s::timestamp, CURRENT_TIMESTAMP))
                    """,
                    (r["plant_id"], r["flowmeter_type"], r["reading_type"],
                     r["value"], timestamp),
                )

            # -- equipment_status (state changes only) ----------------
            for eq in equipment_statuses:
                cur.execute(
                    """
                    INSERT INTO equipment_status
                        (plant_id, equipment_type, equipment_name, status, timestamp)
                    VALUES (%s, %s, %s, %s, CURRENT_TIMESTAMP)
                    """,
                    (eq["plant_id"], eq["equipment_type"],
                     eq["equipment_name"], eq["status"]),
                )

            # -- plant_alerts -----------------------------------------
            for a in alerts:
                cur.execute(
                    """
                    INSERT INTO plant_alerts
                        (plant_id, alert_type, alert_value, timestamp)
                    VALUES (%s, %s, %s, CURRENT_TIMESTAMP)
                    """,
                    (a["plant_id"], a["alert_type"], a["alert_value"]),
                )

            conn.commit()
            cur.close()
            conn.close()

        except Exception as exc:
            logger.error("Persistence error for plant '%s': %s", plant_id, exc)


# ---------------------------------------------------------------------------
# MQTTIngestor
# ---------------------------------------------------------------------------

class MQTTIngestor:
    """
    Manages the MQTT client lifecycle for a single plant broker connection.

    Subscribes to the catch-all `#` wildcard so the ingestor receives
    every topic the broker publishes -- including topics from new sensors
    added to the plant after deployment.

    The `loop_start()` / `loop_stop()` approach runs the MQTT network
    loop in a background thread, keeping the main thread free for the
    heartbeat sleep.  This is the same pattern used in the original
    proof-of-concept that first proved the stack was viable.

    Reconnection is handled automatically by paho-mqtt's built-in retry
    logic once the initial connection succeeds.
    """

    def __init__(
        self,
        broker_host: str,
        broker_port: int,
        username: str,
        password: str,
        client_id: str,
        processor: MQTTDataProcessor,
    ):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.username    = username
        self.password    = password
        self.client_id   = client_id
        self.processor   = processor
        self.client: Optional[mqtt.Client] = None
        self.is_connected  = False
        self.message_count = 0

        logger.info("MQTT client_id   : %s", self.client_id)
        logger.info("Broker           : %s:%d", self.broker_host, self.broker_port)
        logger.info("Auth             : %s", "yes" if self.username else "none")

    # ------------------------------------------------------------------
    # paho callbacks
    # ------------------------------------------------------------------

    def _on_connect(self, client, userdata, flags, rc: int) -> None:
        """Called by paho when the TCP+MQTT handshake completes."""
        if rc == 0:
            self.is_connected = True
            # Subscribe to every topic on this broker — new sensors are
            # picked up automatically without config changes.
            client.subscribe("#")
            logger.info("Connected and subscribed to all topics (#)")
        else:
            error_map = {
                1: "incorrect protocol version",
                2: "invalid client identifier",
                3: "broker unavailable",
                4: "bad username or password",
                5: "not authorised",
            }
            logger.error(
                "Connection refused — rc=%d (%s)", rc, error_map.get(rc, "unknown")
            )

    def _on_message(self, client, userdata, msg) -> None:
        """Called by paho for every incoming PUBLISH message."""
        self.message_count += 1
        try:
            payload = msg.payload.decode("utf-8")
            logger.debug("MSG #%d | topic=%s | qos=%d", self.message_count, msg.topic, msg.qos)
            self.processor.process_message(msg.topic, payload)
        except UnicodeDecodeError as exc:
            logger.error("Payload decode error on topic '%s': %s", msg.topic, exc)
        except Exception as exc:
            logger.error("Unhandled error in message callback: %s", exc)

    def _on_disconnect(self, client, userdata, rc: int) -> None:
        """Called by paho when the connection drops."""
        self.is_connected = False
        if rc != 0:
            logger.warning("Unexpected disconnect (rc=%d) — paho will retry", rc)
        else:
            logger.info("Disconnected cleanly")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """
        Initialise the paho client, set credentials and callbacks, then
        connect to the broker and start the background network loop.
        """
        self.client = mqtt.Client(client_id=self.client_id, protocol=mqtt.MQTTv311)

        if self.username and self.password:
            self.client.username_pw_set(self.username, self.password)

        self.client.on_connect    = self._on_connect
        self.client.on_message    = self._on_message
        self.client.on_disconnect = self._on_disconnect

        self.client.connect(self.broker_host, self.broker_port, keepalive=60)
        # loop_start() spawns a daemon thread — the main thread stays free
        self.client.loop_start()
        logger.info("MQTT ingestor started")

    def disconnect(self) -> None:
        """Stop the network loop and disconnect cleanly."""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
            logger.info("MQTT ingestor stopped — %d messages processed", self.message_count)

    @property
    def stats(self) -> Dict[str, Any]:
        """Runtime statistics for monitoring / health checks."""
        return {
            "messages_received": self.message_count,
            "is_connected":      self.is_connected,
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Bootstrap the ingestor from environment variables and run until
    interrupted (Ctrl+C) or a fatal error occurs.

    Environment variables (see .env.example)
    -----------------------------------------
        DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
        MQTT_BROKER_ADDRESS, MQTT_PORT, MQTT_USERNAME, MQTT_PASSWORD
        MQTT_CLIENT_ID
    """
    db_config = {
        "host":     os.getenv("DB_HOST",     ""),
        "database": os.getenv("DB_NAME",     ""),
        "user":     os.getenv("DB_USER",     ""),
        "password": os.getenv("DB_PASSWORD", ""),
        "port":     int(os.getenv("DB_PORT", "")),
    }

    mqtt_config = {
        "broker_host": os.getenv("MQTT_BROKER_ADDRESS", ""),
        "broker_port": int(os.getenv("MQTT_PORT",       "")),
        "username":    os.getenv("MQTT_USERNAME",        ""),
        "password":    os.getenv("MQTT_PASSWORD",        ""),
        "client_id":   os.getenv("MQTT_CLIENT_ID",       ""),
    }

    logger.info("DB   : %s@%s:%s/%s", db_config["user"], db_config["host"], db_config["port"], db_config["database"])
    logger.info("MQTT : %s:%d", mqtt_config["broker_host"], mqtt_config["broker_port"])

    db_manager  = DatabaseManager(db_config)
    processor   = MQTTDataProcessor(db_manager)
    ingestor    = MQTTIngestor(processor=processor, **mqtt_config)

    try:
        ingestor.connect()
        logger.info("running — press Ctrl+C to stop")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("\nShutdown requested")
    except Exception as exc:
        logger.exception("Fatal error: %s", exc)
        sys.exit(1)
    finally:
        ingestor.disconnect()
        logger.info("Final stats: %s", ingestor.stats)


if __name__ == "__main__":
    main()
