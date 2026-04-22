"""
Seed the sensor_readings table with simulated readings for testing ExplorePanel time-series.
Run from project root with the workspace venv active:

  source .venv/bin/activate && python server/scripts/seed_simulated_readings.py

This script inserts N readings spaced by interval_ms milliseconds using the same
simulation curve as the bridge, but persisted as `simulation` source so
`/api/sensors/history` will return data for the frontend to render.
"""
from datetime import datetime, timezone, timedelta
import math
import random
import sys

from server.db.database import SessionLocal
from server.db.models import SensorReading


def generate_reading(ts: datetime) -> dict:
    t = ts.timestamp()
    raw_mq2 = 15 + 5 * math.sin(t / 30) + random.gauss(0, 2)
    raw_mq3 = 20 + 8 * math.sin(t / 45 + 1.0) + random.gauss(0, 3)
    raw_mq135 = 45 + 15 * math.sin(t / 60 + 2.0) + random.gauss(0, 5)
    pressure = 1000 + 2 * math.sin(t / 50) + random.gauss(0, 0.5)
    return {
        "mq2": round(max(0.0, min(500.0, raw_mq2)), 2),
        "mq3": round(max(0.0, min(500.0, raw_mq3)), 2),
        "mq135": round(max(0.0, min(500.0, raw_mq135)), 2),
        "temperature": None,
        "humidity": None,
        "pressure": round(pressure, 2),
    }


def main(n=20, interval_ms=250):
    session = SessionLocal()
    now = datetime.now(timezone.utc)
    inserted = 0
    try:
        for i in range(n):
            ts = now + timedelta(milliseconds=i * interval_ms)
            r = generate_reading(ts)
            sr = SensorReading(
                timestamp=ts,
                mq2=r['mq2'],
                mq3=r['mq3'],
                mq135=r['mq135'],
                temperature=r['temperature'],
                humidity=r['humidity'],
                pressure=r['pressure'],
                source='simulation',
            )
            session.add(sr)
            inserted += 1
        session.commit()
        print(f"Inserted {inserted} simulated sensor_readings into the DB.")
    except Exception as exc:
        session.rollback()
        print("Error while inserting simulated readings:", exc, file=sys.stderr)
        raise
    finally:
        session.close()


if __name__ == '__main__':
    main(n=25, interval_ms=200)
