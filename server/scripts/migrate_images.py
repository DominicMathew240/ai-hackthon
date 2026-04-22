#!/usr/bin/env python3
"""One-time migration: move scan image_data (base64) into files.

Usage:
  python3 server/scripts/migrate_images.py
"""
from __future__ import annotations

import base64
import re

from server.db.database import SessionLocal, DATA_DIR
from server.db.models import Scan

IMAGES_DIR = DATA_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

DATA_URL_RE = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$")


def _decode_data_url(data_url: str) -> tuple[bytes, str] | None:
    match = DATA_URL_RE.match(data_url.strip())
    if not match:
        return None
    mime, b64_data = match.groups()
    ext = "jpg"
    if mime == "image/png":
        ext = "png"
    elif mime == "image/webp":
        ext = "webp"
    try:
        raw = base64.b64decode(b64_data)
    except Exception:
        return None
    return raw, ext


def _next_filename(scan_id: int, ext: str) -> str:
    base = f"scan-{scan_id}.{ext}"
    path = IMAGES_DIR / base
    if not path.exists():
        return base
    counter = 1
    while True:
        candidate = f"scan-{scan_id}-{counter}.{ext}"
        path = IMAGES_DIR / candidate
        if not path.exists():
            return candidate
        counter += 1


def main() -> None:
    migrated = 0
    skipped = 0
    failed = 0

    with SessionLocal() as db:
        rows = (
            db.query(Scan)
            .filter(Scan.image_data.isnot(None))
            .filter((Scan.image_file.is_(None)) | (Scan.image_file == ""))
            .all()
        )

        for row in rows:
            if not row.image_data:
                skipped += 1
                continue
            decoded = _decode_data_url(row.image_data)
            if not decoded:
                failed += 1
                continue
            raw, ext = decoded
            filename = _next_filename(row.id, ext)
            path = IMAGES_DIR / filename
            try:
                path.write_bytes(raw)
            except Exception:
                failed += 1
                continue

            row.image_file = filename
            row.image_data = None
            migrated += 1

        db.commit()

    print(f"Migrated: {migrated}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()
