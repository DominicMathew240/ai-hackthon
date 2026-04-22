"""
USB Serial reader for The Wand (Arduino).
Auto-detects Arduino devices on macOS / Linux / Windows.
"""
import json
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


def list_arduino_ports() -> list[str]:
    """Return a list of likely Arduino serial port device paths."""
    try:
        import serial.tools.list_ports  # type: ignore

        ports: list[str] = []
        for p in serial.tools.list_ports.comports():
            desc = (p.description or "").lower()
            hwid = (p.hwid or "").lower()
            # Known Arduino / clone VIDs: 2341 (Arduino), 1A86 (CH340), 0403 (FTDI)
            is_arduino = (
                "arduino" in desc
                or "ch340" in desc
                or "2341" in hwid
                or "1a86" in hwid
                or "0403" in hwid
            )
            if is_arduino or p.device.startswith(
                ("/dev/cu.usb", "/dev/ttyUSB", "/dev/ttyACM")
            ):
                ports.append(p.device)
        return sorted(set(ports))
    except Exception as exc:
        logger.warning("Could not enumerate serial ports: %s", exc)
        return []


def parse_serial_text(text: str) -> Optional[dict]:
    """Parse a single serial text line from the Wand into a normalized dict.

    Accepts either JSON (preferred) or legacy human-readable key:value pairs.
    Returns a dict with keys `mq2`, `mq3`, `mq135` and optional `temperature`, `humidity`, `pressure`,
    or None if parsing fails.
    """
    if not text:
        return None

    # Try strict JSON first
    data = None
    try:
        data = json.loads(text)
    except Exception:
        # Fallback: try to parse legacy human-readable lines like
        # "MQ135_Air:123,MQ3_Alcohol:45,MQ2_Smoke:678"
        pairs = re.findall(r"([A-Za-z0-9_\-]+)\s*:\s*(-?\d+(?:\.\d+)?)", text)
        if not pairs:
            return None
        data = {}
        for k, v in pairs:
            key = k.lower()
            val = float(v)
            if "mq2" in key:
                data["mq2"] = val
            elif "mq3" in key:
                data["mq3"] = val
            elif "mq135" in key:
                data["mq135"] = val
            elif "temp" in key or "temperature" in key:
                data["temperature"] = val
            elif "hum" in key:
                data["humidity"] = val
            elif "press" in key:
                data["pressure"] = val

    if not isinstance(data, dict) or not all(k in data for k in ("mq2", "mq3", "mq135")):
        return None

    return {
        "mq2": float(data["mq2"]),
        "mq3": float(data["mq3"]),
        "mq135": float(data["mq135"]),
        "temperature": float(data["temperature"]) if "temperature" in data else None,
        "humidity": float(data["humidity"]) if "humidity" in data else None,
        "pressure": float(data["pressure"]) if "pressure" in data else None,
    }


def read_line_json(
    port_name: str,
    baud: int = 115200,
    timeout: float = 2.0,
) -> Optional[dict]:
    """
    Open a serial port, read one newline-delimited JSON line, then close.
    Expected Arduino JSON format: {"mq2": 120, "mq3": 45, "mq135": 200}
    Optional fields: temperature, humidity, pressure.
    Returns a normalised dict or None on any failure.
    Called inside asyncio.to_thread() so blocking is acceptable.
    """
    try:
        import serial  # type: ignore

        with serial.Serial(port_name, baud, timeout=timeout) as ser:
            ser.reset_input_buffer()
            raw = ser.readline()
            if not raw:
                return None
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                return None

            parsed = parse_serial_text(text)
            if not parsed:
                logger.debug("Serial parse failed or missing keys: %s", text)
                return None

            return parsed
    except Exception as exc:
        logger.debug("Serial read error on %s: %s", port_name, exc)
        return None


def diagnose_serial_port(port_name: str, baud: int = 115200) -> tuple[bool, str]:
    """
    Attempt to open a serial port and return a human-readable diagnostic message.
    Returns (success: bool, detail: str).
    """
    try:
        import serial  # type: ignore

        with serial.Serial(port_name, baud, timeout=2.0) as ser:
            raw = ser.readline()
            if not raw:
                return False, f"Port {port_name} opened but no data was received. Is the Arduino running the SenseByTuai sketch?"
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                return False, f"Port {port_name} returned empty data. Check the Arduino sketch."
            parsed = parse_serial_text(text)
            if not parsed:
                return False, f"Port {port_name} returned unreadable data: '{text[:80]}'. Verify the Arduino is printing JSON."
            return True, f"Successfully read from {port_name}"
    except serial.SerialException as exc:
        err = str(exc).lower()
        if "permission" in err or "access" in err:
            return False, f"Permission denied for {port_name}. Close the Serial Monitor in Arduino IDE and try again."
        if "could not open" in err or "no such file" in err:
            return False, f"Cannot open {port_name}. The device may be disconnected."
        return False, f"Serial error on {port_name}: {exc}"
    except Exception as exc:
        return False, f"Unexpected error testing {port_name}: {exc}"
