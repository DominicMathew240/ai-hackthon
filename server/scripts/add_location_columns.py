#!/usr/bin/env python3
"""Add project/location columns to the `scans` table.

This script makes a timestamped backup of the SQLite DB and then adds
the optional columns if they are missing. Safe to run multiple times.
"""
from __future__ import annotations

import datetime
import shutil
from pathlib import Path
import logging

from sqlalchemy import inspect, text

from server.db.database import engine, DB_PATH


def main() -> None:
    ts = datetime.datetime.now().strftime('%Y%m%d%H%M%S')
    backup = DB_PATH.with_name(f"{DB_PATH.stem}.backup-{ts}{DB_PATH.suffix}")
    try:
        shutil.copy2(DB_PATH, backup)
        print("Database backup created:", backup)
    except Exception as exc:
        print("Failed to create backup — aborting:", exc)
        return

    inspector = inspect(engine)
    try:
        cols = [c['name'] for c in inspector.get_columns('scans')]
    except Exception as exc:
        print("Failed to inspect 'scans' table:", exc)
        return

    with engine.connect() as conn:
        if 'project_name' not in cols:
            print('Adding scans.project_name')
            conn.execute(text("ALTER TABLE scans ADD COLUMN project_name VARCHAR(100)"))
        else:
            print('scans.project_name already present')

        if 'location_name' not in cols:
            print('Adding scans.location_name')
            conn.execute(text("ALTER TABLE scans ADD COLUMN location_name VARCHAR(150)"))
        else:
            print('scans.location_name already present')

        if 'latitude' not in cols:
            print('Adding scans.latitude')
            conn.execute(text("ALTER TABLE scans ADD COLUMN latitude FLOAT"))
        else:
            print('scans.latitude already present')

        if 'longitude' not in cols:
            print('Adding scans.longitude')
            conn.execute(text("ALTER TABLE scans ADD COLUMN longitude FLOAT"))
        else:
            print('scans.longitude already present')

    print('Migration complete')


if __name__ == '__main__':
    main()
