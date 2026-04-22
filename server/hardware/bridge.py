"""
Hardware bridge: polls The Wand via WiFi (HTTP) or USB Serial and funnels
readings to:
  1. state.broadcast_sensor()  →  SSE clients in realtime
  2. SQLite sensor_readings table  →  persistent history
  3. Local MQTT broker (optional)  →  interop with external MQTT clients

Runs as a persistent asyncio task inside the FastAPI process.
Mode and IP / port are controlled at runtime via state.bridge_state.
"""
import asyncio
import http.client
import json
import logging
import math
import random
from datetime import datetime, timezone
from typing import Optional

from server.ml.sensor_config import (
    ENV_TEMP_MIN, ENV_TEMP_MAX,
    ENV_HUM_MIN,  ENV_HUM_MAX,
    ENV_PRES_MIN, ENV_PRES_MAX,
)

logger = logging.getLogger(__name__)

POLL_INTERVAL = 1.0          # seconds between readings
MQTT_TOPIC = "wand/sensors"


# ── Env sanitization ─────────────────────────────────────────────────────────

def _sanitize_env(reading: dict) -> dict:
    """
    Replace out-of-range or zero env values with None so they are stored as
    missing rather than as bogus readings.

    This is defence-in-depth for older Arduino sketches that emit temperature:0,
    humidity:0, pressure:0 when the BME280 is absent. Updated sketches omit those
    keys entirely, but this guard keeps old flashed devices safe too.
    """
    def _check(val, lo, hi):
        if val is None:
            return None
        return val if lo <= val <= hi else None

    return {
        **reading,
        "temperature": _check(reading.get("temperature"), ENV_TEMP_MIN, ENV_TEMP_MAX),
        "humidity":    _check(reading.get("humidity"),    ENV_HUM_MIN,  ENV_HUM_MAX),
        "pressure":    _check(reading.get("pressure"),    ENV_PRES_MIN, ENV_PRES_MAX),
    }


# ── Simulation ────────────────────────────────────────────────────────────────

def _simulate() -> dict:
    """Return realistic-looking synthetic readings (mirrors App.tsx simulation)."""
    t = datetime.now(timezone.utc).timestamp()
    raw = {
        "mq2":   15 + 5  * math.sin(t / 30)           + random.gauss(0, 2),
        "mq3":   20 + 8  * math.sin(t / 45 + 1.0)     + random.gauss(0, 3),
        "mq135": 45 + 15 * math.sin(t / 60 + 2.0)     + random.gauss(0, 5),
    }
    pressure = 1000 + 2 * math.sin(t / 50) + random.gauss(0, 0.5)
    return {k: round(max(0.0, min(500.0, v)), 2) for k, v in raw.items()} | {
        "temperature": None,
        "humidity": None,
        "pressure": round(pressure, 2),
    }


# ── WiFi polling ──────────────────────────────────────────────────────────────

def _fetch_wifi(ip: str) -> Optional[dict]:
    """
    Blocking HTTP GET to Arduino endpoint.
    Returns normalised dict or None on any network / parse failure.

    Only private / loopback IPs are permitted to prevent SSRF
    (the Pydantic validator on the API layer enforces this too).
    """
    import ipaddress

    try:
        addr = ipaddress.ip_address(ip)
        if not (addr.is_private or addr.is_loopback):
            logger.warning("Blocked non-private WiFi IP: %s", ip)
            return None
    except ValueError:
        logger.warning("Invalid WiFi IP address: %s", ip)
        return None

    try:
        conn = http.client.HTTPConnection(ip, port=80, timeout=2)
        conn.request("GET", "/?status=ready", headers={"User-Agent": "SenseTUAI-Bridge/1.0"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        conn.close()
        data = json.loads(raw)
        if not all(k in data for k in ("mq2", "mq3", "mq135")):
            return None
        return {
            "mq2":   float(data["mq2"]),
            "mq3":   float(data["mq3"]),
            "mq135": float(data["mq135"]),
            "temperature": float(data["temperature"])
                if "temperature" in data else None,
            "humidity": float(data["humidity"])
                if "humidity" in data else None,
            "pressure": float(data["pressure"])
                if "pressure" in data else None,
        }
    except Exception as exc:
        logger.debug("WiFi fetch failed (%s): %s", ip, exc)
        return None


# ── Optional MQTT publish ─────────────────────────────────────────────────────

async def _try_mqtt_publish(payload: dict) -> None:
    """Publish to Mosquitto if it is running. Silently skips otherwise."""
    try:
        import paho.mqtt.publish as pub  # type: ignore

        await asyncio.to_thread(
            pub.single,
            MQTT_TOPIC,
            json.dumps(payload),
            hostname="localhost",
            port=1883,
        )
    except Exception:
        pass  # MQTT is entirely optional


# ── Main bridge loop ──────────────────────────────────────────────────────────

async def run_bridge(session_factory) -> None:
    """
    Persistent asyncio coroutine.  Reads bridge_state each iteration so mode
    changes (via POST /api/hardware/connect) take effect immediately.

    session_factory is SessionLocal from db.database.
    """
    from server import state  # late import avoids circular dependency

    while True:
        mode = state.bridge_state["mode"]
        wifi_ip = state.bridge_state.get("wifi_ip", "")
        serial_port = state.bridge_state.get("serial_port", "")

        reading: Optional[dict] = None
        source = "simulation"

        try:
            prev_connected = bool(state.bridge_state.get("connected", False))

            if mode == "wifi" and wifi_ip:
                reading = await asyncio.to_thread(_fetch_wifi, wifi_ip)
                if reading:
                    reading = _sanitize_env(reading)
                    source = "wifi"
                    state.bridge_state["connected"] = True
                    state.bridge_state["error_count"] = 0
                    state.bridge_state["last_error"] = None
                else:
                    # WiFi read failed — mark disconnected and broadcast event.
                    state.bridge_state["connected"] = False
                    state.bridge_state["error_count"] = state.bridge_state.get("error_count", 0) + 1
                    state.bridge_state["last_error"] = f"WiFi unreachable: no response from {wifi_ip}"
                    if prev_connected:
                        state.broadcast_sensor({
                            "type": "connection_lost",
                            "source": "wifi",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        })
                    reading = None

            elif mode == "usb" and serial_port:
                from .serial_reader import read_line_json, diagnose_serial_port

                reading = await asyncio.to_thread(read_line_json, serial_port)
                if reading:
                    reading = _sanitize_env(reading)
                    source = "usb"
                    state.bridge_state["connected"] = True
                    state.bridge_state["error_count"] = 0
                    state.bridge_state["last_error"] = None
                else:
                    # Serial read failed — mark disconnected and broadcast event.
                    state.bridge_state["connected"] = False
                    state.bridge_state["error_count"] = state.bridge_state.get("error_count", 0) + 1
                    # On first failure, run a quick diagnostic for a detailed message
                    if state.bridge_state.get("error_count", 0) == 1:
                        _, diagnostic = await asyncio.to_thread(diagnose_serial_port, serial_port)
                        state.bridge_state["last_error"] = diagnostic
                    else:
                        state.bridge_state["last_error"] = f"USB read failed on {serial_port}"
                    if prev_connected:
                        state.broadcast_sensor({
                            "type": "connection_lost",
                            "source": "usb",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        })
                    reading = None

            else:
                # Pure simulation mode — always produce simulated readings
                reading = _simulate()
                state.bridge_state["connected"] = False
                state.bridge_state["error_count"] = 0
                state.bridge_state["last_error"] = None

            # If we have a real reading (either simulation mode or hardware success), publish it.
            if reading is not None:
                payload = {
                    **reading,
                    "source": source,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                state.bridge_state["last_reading"] = payload
                if source in ("wifi", "usb"):
                    state.bridge_state["last_successful_reading"] = payload

                # If we just restored a connection, notify clients
                if not prev_connected and state.bridge_state.get("connected"):
                    state.broadcast_sensor({
                        "type": "connection_restored",
                        "source": source,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })

                # Broadcast to SSE clients (non-blocking)
                state.broadcast_sensor(payload)

                # Persist to SQLite — only real hardware readings
                if source != "simulation":
                    await asyncio.to_thread(_persist_reading, session_factory, reading, source)
                else:
                    logger.debug("Skipping DB persist for simulation reading")

                # Optional MQTT (fire-and-forget)
                asyncio.create_task(_try_mqtt_publish(payload))

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("Bridge loop error: %s", exc)

        # React to config changes immediately
        evt = state.bridge_restart_event
        if evt and evt.is_set():
            evt.clear()
            await asyncio.sleep(0.05)
            continue

        await asyncio.sleep(POLL_INTERVAL)


def _persist_reading(session_factory, reading: dict, source: str) -> None:
    """Write one sensor reading to SQLite. Runs in a thread pool."""
    from server.db.models import SensorReading
    import logging

    logger = logging.getLogger(__name__)

    # Hard guard: NEVER persist simulation data to the database.
    # Only real hardware readings (wifi, usb, mqtt) are stored.
    if source == "simulation":
        logger.debug("Skipping DB persist — simulation data is never saved")
        return

    with session_factory() as db:
        db.add(
            SensorReading(
                mq2=reading["mq2"],
                mq3=reading["mq3"],
                mq135=reading["mq135"],
                temperature=reading.get("temperature"),
                humidity=reading.get("humidity"),
                pressure=reading.get("pressure"),
                source=source,
            )
        )
        db.commit()
