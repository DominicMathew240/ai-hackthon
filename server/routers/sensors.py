"""
/api/sensors/* endpoints

GET  /api/sensors/current      → latest reading
GET  /api/sensors/history      → readings by time range (optional downsampling)
GET  /api/sensors/stream       → SSE live stream
GET  /api/sensors/export       → export time-series data (CSV/JSON)
"""
import asyncio
import csv
import io
import json
import logging
from typing import AsyncGenerator
from datetime import datetime, timezone
import math

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from server.db.database import get_db
from server.db.models import SensorReading
from server.db.schemas import SensorReadingOut
from server import state
from server.ml.sensor_config import (
    VOC_MQ3_RATIO_THRESHOLD, VOC_MQ135_RATIO_THRESHOLD, VOC_RATIO_MAX,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/sensors", tags=["sensors"])


def _voc_signature(mq3_ratio: float, mq135_ratio: float) -> str:
    """Classify a VOC signature from pre-clamped MQ ratios.

    Ratios must already be clamped to VOC_RATIO_MAX before calling here.
    Returns one of: severe_stress, fermentation, bacterial_voc, healthy, balanced.
    """
    if mq3_ratio > VOC_MQ3_RATIO_THRESHOLD and mq135_ratio > VOC_MQ135_RATIO_THRESHOLD:
        return "severe_stress"
    if mq3_ratio > VOC_MQ3_RATIO_THRESHOLD:
        return "fermentation"
    if mq135_ratio > VOC_MQ135_RATIO_THRESHOLD:
        return "bacterial_voc"
    if mq3_ratio < 1.0 and mq135_ratio < 2.0:
        return "healthy"
    return "balanced"


@router.get("/current", response_model=SensorReadingOut | None)
def get_current(db: Session = Depends(get_db)):
    """Return the most recent sensor reading stored in SQLite."""
    row = (
        db.query(SensorReading)
        .order_by(SensorReading.timestamp.desc())
        .first()
    )
    return row


@router.get("/history", response_model=list[SensorReadingOut])
def get_history(
    start: datetime | None = Query(default=None),
    end: datetime | None = Query(default=None),
    max_points: int = Query(default=5000, ge=100, le=50000),
    db: Session = Depends(get_db),
):
    """Return sensor readings in time range (oldest first), with optional downsampling."""
    query = db.query(SensorReading)
    if start is not None:
        query = query.filter(SensorReading.timestamp >= start)
    if end is not None:
        query = query.filter(SensorReading.timestamp <= end)

    rows = query.order_by(SensorReading.timestamp.asc()).all()

    if max_points and len(rows) > max_points:
        stride = max(1, math.ceil(len(rows) / max_points))
        sampled = rows[::stride]
        if sampled and sampled[-1].id != rows[-1].id:
            sampled.append(rows[-1])
        rows = sampled

    return rows


@router.get("/stream")
async def sensor_stream():
    """
    Server-Sent Events stream.  Each event is a JSON payload:
      data: {"mq2": 45, "mq3": 60, "mq135": 200, "source": "wifi", ...}

    Clients subscribe by opening EventSource('/api/sensors/stream').
    """
    client_queue: asyncio.Queue = asyncio.Queue(maxsize=60)
    state.sse_clients.add(client_queue)

    async def generate() -> AsyncGenerator[str, None]:
        try:
            yield "data: {\"type\":\"connected\"}\n\n"
            while True:
                try:
                    data = await asyncio.wait_for(client_queue.get(), timeout=25.0)
                    yield f"data: {json.dumps(data)}\n\n"
                except asyncio.TimeoutError:
                    # Keep-alive comment so the browser does not time out
                    yield ": keep-alive\n\n"
                except asyncio.CancelledError:
                    break
        finally:
            state.sse_clients.discard(client_queue)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/export")
def export_sensor_readings(
    format: str = Query(default="csv", pattern="^(csv|json)$"),
    start: datetime | None = Query(default=None),
    end: datetime | None = Query(default=None),
    source: str | None = Query(default=None, pattern="^(wifi|usb|simulation|mqtt)$"),
    max_points: int = Query(default=10000, ge=100, le=50000),
    include_ratios: bool = Query(default=True, description="Include MQ-3/MQ-2 and MQ-135/MQ-2 ratios"),
    db: Session = Depends(get_db),
):
    """
    Export sensor readings as CSV or JSON for VOC pattern analysis.
    
    This endpoint streams results for large datasets. Use query params to filter:
    - `start` / `end`: ISO datetime for date range
    - `source`: Filter by data source (wifi, usb, simulation, mqtt)
    - `max_points`: Limit total rows (automatic downsampling if exceeded)
    - `include_ratios`: Include computed VOC signature ratios
    
    Examples:
    - `/api/sensors/export?format=csv` - Export all data as CSV
    - `/api/sensors/export?format=json&start=2026-04-01T00:00:00` - Export from date
    - `/api/sensors/export?format=csv&source=wifi` - Export only WiFi hardware data
    """
    query = db.query(SensorReading)
    
    # Apply filters
    if start is not None:
        query = query.filter(SensorReading.timestamp >= start)
    if end is not None:
        query = query.filter(SensorReading.timestamp <= end)
    if source is not None:
        query = query.filter(SensorReading.source == source)
    
    # Order by timestamp (oldest first for time-series analysis)
    query = query.order_by(SensorReading.timestamp.asc())
    
    # Get total count for metadata
    total_count = query.count()
    
    # Apply downsampling if needed
    if max_points and total_count > max_points:
        stride = max(1, math.ceil(total_count / max_points))
        # We'll handle this during iteration
    else:
        stride = 1
    
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    
    # JSON export
    if format == "json":
        def iter_json():
            first = True
            yield '{\n'
            yield '  "metadata": {\n'
            yield f'    "exported_at": "{datetime.now(timezone.utc).isoformat()}",\n'
            yield f'    "total_available": {total_count},\n'
            yield f'    "stride": {stride},\n'
            yield f'    "exported_count": {math.ceil(total_count / stride)},\n'
            if start:
                yield f'    "start_filter": "{start.isoformat()}",\n'
            if end:
                yield f'    "end_filter": "{end.isoformat()}",\n'
            if source:
                yield f'    "source_filter": "{source}",\n'
            yield f'    "include_ratios": {str(include_ratios).lower()}\n'
            yield '  },\n'
            yield '  "data": [\n'
            
            row_idx = 0
            for row in query.yield_per(500):
                row_idx += 1
                if (row_idx - 1) % stride != 0:
                    continue
                    
                obj = {
                    "id": row.id,
                    "timestamp": row.timestamp.isoformat() if row.timestamp else None,
                    "mq2": row.mq2,
                    "mq3": row.mq3,
                    "mq135": row.mq135,
                    "temperature": row.temperature,
                    "humidity": row.humidity,
                    "pressure": row.pressure,
                    "source": row.source,
                }
                
                if include_ratios and row.mq2 and row.mq2 > 0:
                    mq3_ratio   = min(row.mq3   / row.mq2, VOC_RATIO_MAX)
                    mq135_ratio = min(row.mq135 / row.mq2, VOC_RATIO_MAX)
                    obj["mq3_mq2_ratio"]   = round(mq3_ratio, 4)
                    obj["mq135_mq2_ratio"] = round(mq135_ratio, 4)
                    obj["voc_signature"]   = _voc_signature(mq3_ratio, mq135_ratio)
                
                chunk = json.dumps(obj, default=str)
                if not first:
                    yield ",\n"
                yield f"    {chunk}"
                first = False
            
            yield '\n  ]\n}'
        
        filename = f"sensor-readings-{source or 'all'}-{timestamp}.json"
        headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
        return StreamingResponse(iter_json(), media_type="application/json", headers=headers)
    
    # CSV export (default)
    def iter_csv():
        buf = io.StringIO()
        writer = csv.writer(buf)
        
        # Header row
        fieldnames = [
            "id", "timestamp", "mq2", "mq3", "mq135",
            "temperature", "humidity", "pressure", "source"
        ]
        if include_ratios:
            fieldnames.extend(["mq3_mq2_ratio", "mq135_mq2_ratio", "voc_signature"])
        
        writer.writerow(fieldnames)
        yield buf.getvalue().encode("utf-8")
        buf.seek(0)
        buf.truncate(0)
        
        # Data rows
        row_idx = 0
        for row in query.yield_per(500):
            row_idx += 1
            if (row_idx - 1) % stride != 0:
                continue
            
            rowvals = [
                row.id,
                row.timestamp.isoformat() if row.timestamp else "",
                row.mq2,
                row.mq3,
                row.mq135,
                row.temperature if row.temperature is not None else "",
                row.humidity if row.humidity is not None else "",
                row.pressure if row.pressure is not None else "",
                row.source or "",
            ]
            
            if include_ratios and row.mq2 and row.mq2 > 0:
                mq3_ratio   = min(row.mq3   / row.mq2, VOC_RATIO_MAX)
                mq135_ratio = min(row.mq135 / row.mq2, VOC_RATIO_MAX)
                rowvals.extend([
                    round(mq3_ratio, 4),
                    round(mq135_ratio, 4),
                    _voc_signature(mq3_ratio, mq135_ratio),
                ])
            elif include_ratios:
                rowvals.extend(["", "", ""])
            
            writer.writerow(rowvals)
            yield buf.getvalue().encode("utf-8")
            buf.seek(0)
            buf.truncate(0)
    
    filename = f"sensor-readings-{source or 'all'}-{timestamp}.csv"
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    return StreamingResponse(iter_csv(), media_type="text/csv", headers=headers)
