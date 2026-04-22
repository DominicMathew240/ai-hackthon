"""
/api/scans/* endpoints

POST  /api/scans              → run ML inference + persist scan
GET   /api/scans              → list scans (most-recent first)
GET   /api/scans/{id}         → single scan
PATCH /api/scans/{id}/label   → assign ground-truth label
"""
import json
import logging
import base64
import os
import re
from typing import Iterable, Optional
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
import csv
import io
from datetime import datetime, timezone
from time import perf_counter
from sqlalchemy import or_
from sqlalchemy.orm import Session

from server.db.database import get_db
from server.db.models import Scan
from server.db.schemas import (
    ScanCreate,
    ScanLabel,
    ScanOut,
    ScanXAIOut,
    is_supported_label,
    normalize_supported_label,
    validate_supported_label,
)
from server.db.database import DATA_DIR
from server.dataset_scope import (
    DEFAULT_DATASET_SCOPE,
    TRAINING_READY_SCOPE,
    apply_scan_dataset_scope,
    build_dataset_summary,
)
from server.utils import slugify

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/scans", tags=["scans"])

IMAGES_DIR = DATA_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


_DATA_URL_RE = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$")

_VERDICT_LABELS = {
    "healthy": "Healthy",
    "fungal_blight": "Confirmed Blight",
    "fermentation_rot": "High Ethanol - Fermentation/Rot",
    "harvest_shock": "Harvest Shock / Bruising",
    "unripe": "Unripe",
    "bacterial": "Bacterial Infection",
    "viral": "Viral Infection",
    "unknown": "Unknown",
}


def _reference_image_analysis_enabled() -> bool:
    return os.getenv("ENABLE_REFERENCE_IMAGE_ANALYSIS", "false").strip().lower() in {"1", "true", "yes", "on"}


def _normalize_crop_name(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = re.sub(r"\s+", " ", value).strip()
    return normalized or None


def _format_verdict_label(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = value.strip()
    if not normalized:
        return None

    verdict = _VERDICT_LABELS.get(normalized.lower())
    if verdict:
        return verdict

    if "_" in normalized or "-" in normalized or normalized == normalized.lower():
        return re.sub(r"\s+", " ", normalized.replace("_", " ").replace("-", " ")).title().strip()

    return normalized


def _parse_raw_ai_suggestion(raw_value: Optional[str]) -> dict:
    if not raw_value:
        return {}
    try:
        parsed = json.loads(raw_value)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _get_supported_label_metadata(value: Optional[str], raw_ai_suggestion: Optional[str] = None) -> tuple[bool, Optional[str]]:
    display_canonical = normalize_supported_label(value)
    display_supported = bool(display_canonical and is_supported_label(display_canonical))
    if display_supported:
        return True, display_canonical

    raw_payload = _parse_raw_ai_suggestion(raw_ai_suggestion)
    raw_canonical = normalize_supported_label(raw_payload.get("suggested_label_canonical"))
    if raw_canonical and is_supported_label(raw_canonical):
        return False, raw_canonical

    canonical = normalize_supported_label(value)
    if canonical and is_supported_label(canonical):
        return True, canonical
    return False, None


def _build_crop_option_list(values: Iterable[Optional[str]]) -> list[str]:
    normalized_values = [normalized for value in values if (normalized := _normalize_crop_name(value))]
    normalized_values.sort(key=lambda crop: (crop.lower(), crop))

    seen: set[str] = set()
    options: list[str] = []
    for crop in normalized_values:
        key = crop.lower()
        if key in seen:
            continue
        seen.add(key)
        options.append(crop)
    return options


def _resolve_scan_search_term(search: Optional[str], label_search: Optional[str] = None) -> Optional[str]:
    for candidate in (search, label_search):
        if candidate is None:
            continue
        normalized = candidate.strip()
        if normalized:
            return normalized
    return None


def _apply_scan_search(query, search_term: Optional[str], *, include_context_fields: bool = False):
    if not search_term:
        return query

    pattern = f"%{search_term}%"
    search_filters = []

    try:
        search_filters.append(Scan.id == int(search_term))
    except ValueError:
        pass

    text_fields = [
        Scan.label,
        Scan.crop_label,
        Scan.user_identified_crop,
        Scan.ai_detected_crop_type,
        Scan.ai_suggested_label,
        Scan.user_corrected_label,
        Scan.consensus_label,
    ]
    if include_context_fields:
        text_fields.extend([
            Scan.notes,
            Scan.project_name,
            Scan.location_name,
        ])

    search_filters.extend(field.ilike(pattern) for field in text_fields)
    return query.filter(or_(*search_filters))


def _save_image_data_url(data_url: str, scan_id: int, project: Optional[str] = None, location: Optional[str] = None) -> str | None:
    """
    Decode a data URL and write it to disk. Returns the filename or None.
    """
    if not data_url:
        return None
    match = _DATA_URL_RE.match(data_url.strip())
    if not match:
        logger.warning("Invalid image data URL for scan %s", scan_id)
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
        logger.exception("Failed to decode image data for scan %s", scan_id)
        return None

    # Build subdirectory path based on project/location (slugified)
    parts = []
    pslug = slugify(project) if project else None
    lslug = slugify(location) if location else None
    if pslug:
        parts.append(pslug)
    if lslug:
        parts.append(lslug)

    subdir = IMAGES_DIR
    if parts:
        subdir = IMAGES_DIR.joinpath(*parts)
        try:
            subdir.mkdir(parents=True, exist_ok=True)
        except Exception:
            logger.exception("Failed to create image subdirectory for scan %s", scan_id)

    filename_base = f"scan-{scan_id}.{ext}"
    filename = filename_base
    path = subdir / filename
    counter = 1
    while path.exists():
        filename = f"scan-{scan_id}-{counter}.{ext}"
        path = subdir / filename
        counter += 1

    try:
        path.write_bytes(raw)
        # Return path relative to IMAGES_DIR so the /media mount can serve it
        rel = Path(path).relative_to(IMAGES_DIR)
        return str(rel).replace('\\', '/')
    except Exception:
        logger.exception("Failed to write image file for scan %s", scan_id)
        return None


def _build_scan_out(row: Scan) -> ScanOut:
    """Convert a Scan ORM row to a ScanOut schema, deserialising confidence JSON."""
    conf = None
    if row.confidence_json:
        try:
            raw = json.loads(row.confidence_json)
            conf = {
                "healthy": float(raw.get("healthy", 0)),
                "fungal_blight": float(raw.get("fungal_blight", 0)),
                "fermentation_rot": float(raw.get("fermentation_rot", 0)),
                "harvest_shock": float(raw.get("harvest_shock", 0)),
                "unripe": float(raw.get("unripe", 0)),
            }
        except Exception:
            pass

    baseline = None
    if getattr(row, 'baseline_json', None):
        try:
            baseline = json.loads(row.baseline_json)
        except Exception:
            baseline = None

    image_file = getattr(row, 'image_file', None)
    image_url = f"/media/{image_file}" if image_file else None

    # Parse sensor_history JSON if present
    sensor_history = None
    if getattr(row, 'sensor_history', None):
        try:
            sensor_history = json.loads(row.sensor_history)
        except Exception:
            sensor_history = None

    return ScanOut(
        id=row.id,
        timestamp=row.timestamp,
        mq2=row.mq2,
        mq3=row.mq3,
        mq135=row.mq135,
        temperature=row.temperature,
        humidity=row.humidity,
        pressure=getattr(row, "pressure", None),
        diagnosis=row.diagnosis,
        diagnosis_display=_format_verdict_label(row.diagnosis),
        confidence=conf,
        details=row.details,
        label=row.label,
        label_display=_format_verdict_label(row.label),
        severity=row.severity,
        notes=row.notes,
        baseline=baseline,
        baseline_name=getattr(row, 'baseline_name', None),
        baseline_last_captured=getattr(row, 'baseline_last_captured', None),
        image_file=image_file,
        image_url=image_url,
        project_name=getattr(row, 'project_name', None),
        location_name=getattr(row, 'location_name', None),
        latitude=getattr(row, 'latitude', None),
        longitude=getattr(row, 'longitude', None),
        source=getattr(row, 'source', None),
        crop_label=getattr(row, "crop_label", None),
        reading_context=getattr(row, "reading_context", None),
        harvest_status=getattr(row, "harvest_status", None),
        sensor_history=sensor_history,
    )


@router.post("", response_model=ScanOut)
def create_scan(body: ScanCreate, db: Session = Depends(get_db)):
    """
    Run ML inference on the provided sensor snapshot and persist the result.
    Returns the full scan record including diagnosis, confidence, and details.
    """
    from server.ml.inference import predict

    # Reject simulation data — only real hardware readings are persisted.
    scan_source = getattr(body, 'source', None)
    if scan_source == 'simulation':
        raise HTTPException(
            status_code=422,
            detail="Simulation data is not saved to the database. Connect real hardware (WiFi/USB) to persist scans.",
        )

    # Allow the inference function to receive an optional baseline object
    # so the server can perform baseline-aware preprocessing if the client
    # provided raw readings + baseline.
    # Guard: physically impossible temperature — reject the scan outright.
    temp = getattr(body, "temperature", None)
    if temp is not None and temp > 100:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Temperature reading {temp:.1f}°C exceeds physical limits (>100°C). "
                "Check the BME280 sensor for wiring faults or a short circuit. "
                "Scan rejected — no diagnosis has been run."
            ),
        )
    # Sanitize implausible env sensor values (these previously triggered Pydantic 422s)
    pres = getattr(body, "pressure", None)
    if temp is not None and (temp < -50 or temp > 60):
        logger.warning("Sanitising out-of-range temperature: %s", temp)
        body.temperature = None
        temp = None
    # Accept a broad upper bound for pressure to allow for unit mismatches, but
    # treat obviously invalid values as missing so inference uses imputation.
    if pres is not None and (pres < 300 or pres > 11000):
        logger.warning("Sanitising out-of-range pressure: %s", pres)
        body.pressure = None
        pres = None

    # Use enhanced inference with environmental compensation (V3.md Phase 1)
    try:
        from server.ml.inference_v2 import predict_v2
        result = predict_v2(
            body.mq2,
            body.mq3,
            body.mq135,
            baseline=getattr(body, 'baseline', None),
            temperature=temp,
            humidity=getattr(body, "humidity", None),
            pressure=pres,
            sensor_history=getattr(body, "sensor_history", None),
            harvest_status=getattr(body, "harvest_status", None),
            crop_label=getattr(body, "crop_label", None),
            use_environmental_compensation=True,
        )
    except Exception as exc:
        logger.warning("Enhanced inference failed (%s), falling back to standard", exc)
        result = predict(
            body.mq2,
            body.mq3,
            body.mq135,
            baseline=getattr(body, 'baseline', None),
            temperature=temp,
            humidity=getattr(body, "humidity", None),
            pressure=pres,
            harvest_status=getattr(body, "harvest_status", None),
            crop_label=getattr(body, "crop_label", None),
        )

    row = Scan(
        mq2=body.mq2,
        mq3=body.mq3,
        mq135=body.mq135,
        temperature=body.temperature,
        humidity=body.humidity,
        pressure=getattr(body, "pressure", None),
        project_name=getattr(body, 'project_name', None),
        location_name=getattr(body, 'location_name', None),
        latitude=getattr(body, 'latitude', None),
        longitude=getattr(body, 'longitude', None),
        source=scan_source,
        crop_label=getattr(body, "crop_label", None),
        reading_context=getattr(body, "reading_context", None),
        harvest_status=getattr(body, "harvest_status", None),
        diagnosis=result["diagnosis"],
        confidence_json=json.dumps(result["confidence"]),
        details=result["details"],
        baseline_json=json.dumps(body.baseline) if getattr(body, 'baseline', None) is not None else None,
        baseline_name=getattr(body, 'baseline_name', None),
        baseline_last_captured=body.baseline_last_captured if getattr(body, 'baseline_last_captured', None) is not None else None,
        image_data=None,
        image_file=None,
        sensor_history=json.dumps(body.sensor_history) if getattr(body, 'sensor_history', None) is not None else None,
    )
    db.add(row)
    try:
        db.commit()
        db.refresh(row)
    except Exception:
        db.rollback()
        logger.exception("Error saving scan to database")
        raise HTTPException(status_code=500, detail="Internal server error saving scan")

    if body.image_data:
        filename = _save_image_data_url(body.image_data, row.id, project=getattr(body, 'project_name', None), location=getattr(body, 'location_name', None))
        if filename:
            row.image_file = filename
            try:
                db.commit()
                db.refresh(row)
            except Exception:
                db.rollback()
                logger.exception("Error updating scan image file in database")
                raise HTTPException(status_code=500, detail="Internal server error saving scan image")

    return _build_scan_out(row)


@router.get("", response_model=list[ScanOut])
def list_scans(
    limit: int = Query(default=100, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
    project: Optional[str] = None,
    location: Optional[str] = None,
    search: Optional[str] = None,
    label: Optional[str] = None,
    label_search: Optional[str] = None,
    source: Optional[str] = None,
    has_label: Optional[bool] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Return the most recent `limit` scans, with optional offset for pagination.

    Query params:
    - `search` combined search across scan ID, label fields, crop fields, notes, project and location
    - `label` exact-match filter on the `label` column
    - `label_search` backward-compatible alias for text search
    - `source` filter by data source (wifi, usb, simulation)
    - `has_label` filter by label presence (True = has label, False = unlabeled)
    """
    q = db.query(Scan)
    if project:
        q = q.filter(Scan.project_name == project)
    if location:
        q = q.filter(Scan.location_name == location)
    if label:
        q = q.filter(Scan.label == label)
    if source:
        q = q.filter(Scan.source == source)
    if has_label is True:
        q = q.filter(Scan.label.isnot(None), Scan.label != "")
    elif has_label is False:
        q = q.filter(or_(Scan.label.is_(None), Scan.label == ""))
    q = _apply_scan_search(
        q,
        _resolve_scan_search_term(search, label_search),
        include_context_fields=True,
    )

    rows = (
        q.order_by(Scan.timestamp.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [_build_scan_out(r) for r in rows]


@router.get("/export")
def export_scans(
    format: str = "csv",
    project: Optional[str] = None,
    location: Optional[str] = None,
    search: Optional[str] = None,
    label: Optional[str] = None,
    label_search: Optional[str] = None,
    has_label: Optional[bool] = Query(default=None),
    dataset_scope: Optional[str] = Query(default=None, pattern="^(all|reviewed_db|training_ready)$"),
    review_status: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Stream matching scans as CSV or JSON for large exports.

    This endpoint streams results in chunks to avoid loading all rows into memory.
    Use `?format=csv` or `?format=json` and the same filter params as the listing endpoint.
    """
    q = db.query(Scan)
    if project:
        q = q.filter(Scan.project_name == project)
    if location:
        q = q.filter(Scan.location_name == location)
    if label:
        q = q.filter(Scan.label == label)
    if has_label is True:
        q = q.filter(Scan.label.isnot(None), Scan.label != "")
    elif has_label is False:
        q = q.filter(or_(Scan.label.is_(None), Scan.label == ""))
    if dataset_scope:
        q = apply_scan_dataset_scope(q, dataset_scope, default=DEFAULT_DATASET_SCOPE)
    if review_status:
        q = q.filter(Scan.label_review_status == review_status)
    q = _apply_scan_search(
        q,
        _resolve_scan_search_term(search, label_search),
        include_context_fields=True,
    )

    # Order results consistently (most recent first)
    q = q.order_by(Scan.timestamp.desc())

    # JSON streaming generator
    if format == "json":
        def iter_json():
            first = True
            yield "["
            for row in q.yield_per(500):
                obj = _build_scan_out(row).dict()
                obj.update({
                    "label_review_status": row.label_review_status,
                    "dataset_status": row.dataset_status,
                    "user_corrected_label": row.user_corrected_label,
                    "correction_type": row.correction_type,
                })
                chunk = json.dumps(obj, default=str)
                if not first:
                    yield ","
                yield chunk
                first = False
            yield "]"

        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        headers = {"Content-Disposition": f"attachment; filename=\"scans-{(dataset_scope or 'all')}-{timestamp}.json\""}
        return StreamingResponse(iter_json(), media_type="application/json", headers=headers)

    # CSV streaming generator
    def iter_csv():
        buf = io.StringIO()
        writer = csv.writer(buf)
        fieldnames = [
            "id",
            "timestamp",
            "project_name",
            "location_name",
            "latitude",
            "longitude",
            "crop_label",
            "reading_context",
            "mq2",
            "mq3",
            "mq135",
            "temperature",
            "humidity",
            "pressure",
            "diagnosis",
            "label",
            "severity",
            "notes",
            "confidence_healthy",
            "confidence_fungal_blight",
            "confidence_fermentation_rot",
            "confidence_harvest_shock",
            "confidence_unripe",
            "baseline_json",
            "baseline_last_captured",
            "details",
            "image_file",
            "label_review_status",
            "dataset_status",
            "user_corrected_label",
            "correction_type",
        ]
        writer.writerow(fieldnames)
        yield buf.getvalue().encode("utf-8")
        buf.seek(0)
        buf.truncate(0)

        for row in q.yield_per(500):
            try:
                conf = json.loads(row.confidence_json) if row.confidence_json else {}
            except Exception:
                conf = {}

            rowvals = [
                row.id,
                row.timestamp.isoformat() if row.timestamp else "",
                row.project_name or "",
                row.location_name or "",
                str(row.latitude) if getattr(row, 'latitude', None) is not None else "",
                str(row.longitude) if getattr(row, 'longitude', None) is not None else "",
                getattr(row, "crop_label", None) or "",
                getattr(row, "reading_context", None) or "",
                row.mq2 if getattr(row, 'mq2', None) is not None else "",
                row.mq3 if getattr(row, 'mq3', None) is not None else "",
                row.mq135 if getattr(row, 'mq135', None) is not None else "",
                row.temperature if getattr(row, 'temperature', None) is not None else "",
                row.humidity if getattr(row, 'humidity', None) is not None else "",
                row.pressure if getattr(row, 'pressure', None) is not None else "",
                row.diagnosis or "",
                row.label or "",
                row.severity or "",
                row.notes or "",
                conf.get("healthy", ""),
                conf.get("fungal_blight", ""),
                conf.get("fermentation_rot", ""),
                conf.get("harvest_shock", ""),
                conf.get("unripe", ""),
                row.baseline_json or "",
                row.baseline_last_captured.isoformat() if getattr(row, 'baseline_last_captured', None) else "",
                row.details or "",
                row.image_file or "",
                row.label_review_status or "",
                row.dataset_status or "",
                row.user_corrected_label or "",
                row.correction_type or "",
            ]
            writer.writerow(rowvals)
            yield buf.getvalue().encode("utf-8")
            buf.seek(0)
            buf.truncate(0)

    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    headers = {"Content-Disposition": f"attachment; filename=\"scans-{(dataset_scope or 'all')}-{timestamp}.csv\""}
    return StreamingResponse(iter_csv(), media_type="text/csv", headers=headers)



# ── Analytics / Explore endpoints ─────────────────────────────────────────────

def _get_effective_diagnosis(r: Scan) -> str:
    """Return the ground-truth label if set, otherwise the ML prediction."""
    val = r.label or r.diagnosis or "unknown"
    if val == "healthy":
        return "Healthy"
    if val == "fungal_blight":
        return "Confirmed Blight"
    if val == "fermentation_rot":
        return "High Ethanol - Fermentation/Rot"
    if val == "harvest_shock":
        return "Harvest Shock / Bruising"
    if val == "unripe":
        return "Unripe"
    if val == "bacterial":
        return "Bacterial Infection"
    if val == "viral":
        return "Viral Infection"
    return val

@router.get("/stats")
def scan_stats(
    project: Optional[str] = None,
    location: Optional[str] = None,
    dataset_scope: Optional[str] = Query(default=DEFAULT_DATASET_SCOPE, pattern="^(all|reviewed_db|training_ready)$"),
    db: Session = Depends(get_db),
):
    """Aggregate statistics for the Explore dashboard."""
    from sqlalchemy import func, case, cast, Date

    q = db.query(Scan)
    # Exclude simulation data from stats
    q = q.filter(or_(Scan.source != 'simulation', Scan.source.is_(None)))
    q = apply_scan_dataset_scope(q, dataset_scope, default=DEFAULT_DATASET_SCOPE)
    if project:
        q = q.filter(Scan.project_name == project)
    if location:
        q = q.filter(Scan.location_name == location)

    all_rows = q.all()
    dataset_summary = build_dataset_summary(all_rows)
    total = len(all_rows)
    if total == 0:
        return {
            "total": 0,
            "labeled": 0,
            "unlabeled": 0,
            "diagnosis_distribution": {},
            "avg_sensors_by_diagnosis": {},
            "scans_per_day": [],
            "projects": [],
            "locations": [],
            "source_distribution": {},
            "label_distribution": {},
            "severity_distribution": {},
            "dataset_scope": dataset_scope,
            "dataset_summary": dataset_summary,
        }

    labeled = sum(1 for r in all_rows if r.label)
    unlabeled = total - labeled

    # Diagnosis distribution
    diag_dist: dict[str, int] = {}
    for r in all_rows:
        d = _get_effective_diagnosis(r)
        diag_dist[d] = diag_dist.get(d, 0) + 1

    # Average sensors by diagnosis
    avg_by_diag: dict[str, dict] = {}
    for d in diag_dist:
        rows_d = [r for r in all_rows if _get_effective_diagnosis(r) == d]
        n = len(rows_d)
        avg_by_diag[d] = {
            "mq2": round(sum(r.mq2 for r in rows_d) / n, 2),
            "mq3": round(sum(r.mq3 for r in rows_d) / n, 2),
            "mq135": round(sum(r.mq135 for r in rows_d) / n, 2),
            "temperature": round(sum(r.temperature or 0 for r in rows_d) / n, 1),
            "humidity": round(sum(r.humidity or 0 for r in rows_d) / n, 1),
            "count": n,
        }

    # Scans per day (last 30 days)
    from collections import Counter
    day_counter: Counter = Counter()
    for r in all_rows:
        if r.timestamp:
            day_counter[r.timestamp.strftime("%Y-%m-%d")] += 1
    scans_per_day = sorted(
        [{"date": k, "count": v} for k, v in day_counter.items()],
        key=lambda x: x["date"],
    )[-30:]

    # Projects and locations
    projects = sorted(set(r.project_name for r in all_rows if r.project_name))
    locations = sorted(set(r.location_name for r in all_rows if r.location_name))

    # Source distribution
    source_dist: dict[str, int] = {}
    for r in all_rows:
        s = r.source or "unknown"
        source_dist[s] = source_dist.get(s, 0) + 1

    # Label distribution
    label_dist: dict[str, int] = {}
    for r in all_rows:
        l = r.label or "unlabeled"
        label_dist[l] = label_dist.get(l, 0) + 1

    # Severity distribution
    sev_dist: dict[str, int] = {}
    for r in all_rows:
        if r.severity is not None:
            sev_dist[str(r.severity)] = sev_dist.get(str(r.severity), 0) + 1

    return {
        "total": total,
        "labeled": labeled,
        "unlabeled": unlabeled,
        "diagnosis_distribution": diag_dist,
        "avg_sensors_by_diagnosis": avg_by_diag,
        "scans_per_day": scans_per_day,
        "projects": projects,
        "locations": locations,
        "source_distribution": source_dist,
        "label_distribution": label_dist,
        "severity_distribution": sev_dist,
        "dataset_scope": dataset_scope,
        "dataset_summary": dataset_summary,
    }


@router.get("/correlations")
def scan_correlations(
    project: Optional[str] = None,
    location: Optional[str] = None,
    limit: int = Query(default=500, ge=10, le=2000),
    dataset_scope: Optional[str] = Query(default=DEFAULT_DATASET_SCOPE, pattern="^(all|reviewed_db|training_ready)$"),
    db: Session = Depends(get_db),
):
    """Sensor correlation data for scatter plots and heatmaps."""
    q = db.query(Scan)
    q = q.filter(or_(Scan.source != 'simulation', Scan.source.is_(None)))
    q = apply_scan_dataset_scope(q, dataset_scope, default=DEFAULT_DATASET_SCOPE)
    if project:
        q = q.filter(Scan.project_name == project)
    if location:
        q = q.filter(Scan.location_name == location)
    rows = q.order_by(Scan.timestamp.desc()).limit(limit).all()

    points = []
    for r in rows:
        points.append({
            "id": r.id,
            "mq2": r.mq2,
            "mq3": r.mq3,
            "mq135": r.mq135,
            "temperature": r.temperature,
            "humidity": r.humidity,
            "diagnosis": _get_effective_diagnosis(r),
            "label": r.label,
            "timestamp": r.timestamp.isoformat() if r.timestamp else None,
        })

    # Compute simple Pearson correlations
    def _pearson(xs, ys):
        n = len(xs)
        if n < 3:
            return 0.0
        mx = sum(xs) / n
        my = sum(ys) / n
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sx = (sum((x - mx) ** 2 for x in xs)) ** 0.5
        sy = (sum((y - my) ** 2 for y in ys)) ** 0.5
        if sx == 0 or sy == 0:
            return 0.0
        return round(cov / (sx * sy), 4)

    mq2s = [p["mq2"] for p in points]
    mq3s = [p["mq3"] for p in points]
    mq135s = [p["mq135"] for p in points]
    temps = [p["temperature"] for p in points if p["temperature"] is not None]
    hums = [p["humidity"] for p in points if p["humidity"] is not None]

    corr_matrix = {
        "mq2_mq3": _pearson(mq2s, mq3s),
        "mq2_mq135": _pearson(mq2s, mq135s),
        "mq3_mq135": _pearson(mq3s, mq135s),
    }
    if len(temps) >= 3:
        corr_matrix["mq2_temp"] = _pearson(mq2s[:len(temps)], temps)
        corr_matrix["mq3_temp"] = _pearson(mq3s[:len(temps)], temps)
        corr_matrix["mq135_temp"] = _pearson(mq135s[:len(temps)], temps)
    if len(hums) >= 3:
        corr_matrix["mq2_humidity"] = _pearson(mq2s[:len(hums)], hums)
        corr_matrix["mq3_humidity"] = _pearson(mq3s[:len(hums)], hums)
        corr_matrix["mq135_humidity"] = _pearson(mq135s[:len(hums)], hums)

    return {
        "points": points,
        "correlation_matrix": corr_matrix,
        "dataset_scope": dataset_scope,
        "dataset_summary": build_dataset_summary(rows),
    }


@router.get("/anomalies")
def scan_anomalies(
    project: Optional[str] = None,
    location: Optional[str] = None,
    dataset_scope: Optional[str] = Query(default=DEFAULT_DATASET_SCOPE, pattern="^(all|reviewed_db|training_ready)$"),
    db: Session = Depends(get_db),
):
    """Auto-detect anomalous scans using simple statistical thresholds (mean ± 2σ)."""
    q = db.query(Scan)
    q = q.filter(or_(Scan.source != 'simulation', Scan.source.is_(None)))
    q = apply_scan_dataset_scope(q, dataset_scope, default=DEFAULT_DATASET_SCOPE)
    if project:
        q = q.filter(Scan.project_name == project)
    if location:
        q = q.filter(Scan.location_name == location)
    rows = q.order_by(Scan.timestamp.desc()).limit(1000).all()
    dataset_summary = build_dataset_summary(rows)

    if len(rows) < 5:
        return {
            "anomalies": [],
            "insights": ["Not enough data for anomaly detection (need at least 5 scans)."],
            "dataset_scope": dataset_scope,
            "dataset_summary": dataset_summary,
        }

    import math

    def _stats(vals):
        n = len(vals)
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / n
        std = math.sqrt(var) if var > 0 else 0
        return mean, std

    mq2_mean, mq2_std = _stats([r.mq2 for r in rows])
    mq3_mean, mq3_std = _stats([r.mq3 for r in rows])
    mq135_mean, mq135_std = _stats([r.mq135 for r in rows])

    anomalies = []
    for r in rows:
        reasons = []
        if mq2_std > 0 and abs(r.mq2 - mq2_mean) > 2 * mq2_std:
            reasons.append(f"MQ2 reading ({r.mq2:.1f}) is {'high' if r.mq2 > mq2_mean else 'low'} (avg: {mq2_mean:.1f})")
        if mq3_std > 0 and abs(r.mq3 - mq3_mean) > 2 * mq3_std:
            reasons.append(f"MQ3 reading ({r.mq3:.1f}) is {'high' if r.mq3 > mq3_mean else 'low'} (avg: {mq3_mean:.1f})")
        if mq135_std > 0 and abs(r.mq135 - mq135_mean) > 2 * mq135_std:
            reasons.append(f"MQ135 reading ({r.mq135:.1f}) is {'high' if r.mq135 > mq135_mean else 'low'} (avg: {mq135_mean:.1f})")
        if reasons:
            anomalies.append({
                "scan_id": r.id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
                "diagnosis": _get_effective_diagnosis(r),
                "mq2": r.mq2,
                "mq3": r.mq3,
                "mq135": r.mq135,
                "reasons": reasons,
                "location": r.location_name,
                "project": r.project_name,
            })

    # Generate smart insights
    insights = []
    total = len(rows)
    diseased = sum(1 for r in rows if 'blight' in _get_effective_diagnosis(r).lower() or 'rot' in _get_effective_diagnosis(r).lower() or 'high' in _get_effective_diagnosis(r).lower() or 'infection' in _get_effective_diagnosis(r).lower())
    healthy = total - diseased

    if total > 0:
        disease_pct = round(diseased / total * 100, 1)
        insights.append(f"{disease_pct}% of your {total} scans show potential issues ({diseased} out of {total}).")

    if anomalies:
        insights.append(f"Found {len(anomalies)} unusual readings that deviate significantly from the average.")

    # Location hot zones
    loc_disease: dict[str, dict] = {}
    for r in rows:
        loc = r.location_name or "Unknown"
        if loc not in loc_disease:
            loc_disease[loc] = {"total": 0, "diseased": 0}
        loc_disease[loc]["total"] += 1
        d_text = _get_effective_diagnosis(r).lower()
        if 'blight' in d_text or 'rot' in d_text or 'high' in d_text or 'infection' in d_text:
            loc_disease[loc]["diseased"] += 1

    hot_zones = []
    for loc, data in loc_disease.items():
        if data["total"] >= 3 and data["diseased"] / data["total"] > 0.3:
            pct = round(data["diseased"] / data["total"] * 100, 1)
            hot_zones.append({"location": loc, "disease_rate": pct, "total_scans": data["total"]})
            insights.append(f"Hot zone: {loc} has {pct}% disease rate ({data['diseased']}/{data['total']} scans).")

    # Trend analysis (last 7 vs previous 7 scans)
    if len(rows) >= 14:
        recent_7 = rows[:7]
        prev_7 = rows[7:14]
        
        def is_diseased(r):
            d_text = _get_effective_diagnosis(r).lower()
            return 'blight' in d_text or 'rot' in d_text or 'infection' in d_text
            
        recent_disease = sum(1 for r in recent_7 if is_diseased(r))
        prev_disease = sum(1 for r in prev_7 if is_diseased(r))
        if recent_disease > prev_disease:
            insights.append(f"⚠ Disease detections are increasing: {recent_disease} in recent scans vs {prev_disease} previously.")
        elif recent_disease < prev_disease:
            insights.append(f"✓ Disease detections are decreasing: {recent_disease} in recent scans vs {prev_disease} previously.")

    return {
        "anomalies": anomalies[:20],  # Cap at 20
        "insights": insights,
        "hot_zones": hot_zones,
        "sensor_stats": {
            "mq2": {"mean": round(mq2_mean, 2), "std": round(mq2_std, 2)},
            "mq3": {"mean": round(mq3_mean, 2), "std": round(mq3_std, 2)},
            "mq135": {"mean": round(mq135_mean, 2), "std": round(mq135_std, 2)},
        },
        "dataset_scope": dataset_scope,
        "dataset_summary": dataset_summary,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# LABEL REVIEW SYSTEM ENDPOINTS (must be defined BEFORE /{scan_id})
# ═══════════════════════════════════════════════════════════════════════════════

from pydantic import BaseModel, field_validator

class LabelReviewAction(BaseModel):
    action: str  # 'approve', 'reject', 'modify'
    label: Optional[str] = None  # Required if action='modify'
    notes: Optional[str] = None
    reviewer_id: Optional[str] = None  # Optional reviewer identifier for reward system

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: Optional[str]) -> Optional[str]:
        return validate_supported_label(value, field_name="label")


class BulkReviewRequest(BaseModel):
    scan_ids: list[int]
    action: str  # 'approve', 'reject'
    notes: Optional[str] = None
    reviewer_id: Optional[str] = None


class CropIdentificationRequest(BaseModel):
    crop_type: str
    selection_coords: Optional[dict] = None
    notes: Optional[str] = None
    image_context: Optional[str] = None

    @field_validator("crop_type")
    @classmethod
    def validate_crop_type(cls, value: str) -> str:
        normalized = _normalize_crop_name(value)
        if not normalized:
            raise ValueError("crop_type is required")
        if len(normalized) > 100:
            raise ValueError("crop_type must be 100 characters or fewer")
        return normalized


def _parse_crop_selection(raw_value: Optional[str]) -> Optional[dict]:
    if not raw_value:
        return None
    try:
        return normalize_selection_box(json.loads(raw_value))
    except Exception:
        return None


@router.get("/crops", response_model=dict)
def list_crop_options(db: Session = Depends(get_db)):
    crop_values: list[Optional[str]] = []
    for column in (Scan.crop_label, Scan.user_identified_crop):
        rows = db.query(column).filter(column.isnot(None)).distinct().all()
        crop_values.extend(value for (value,) in rows)

    return {"crops": _build_crop_option_list(crop_values)}


@router.get("/pending-review", response_model=dict)
def get_pending_reviews(
    limit: int = 50,
    offset: int = 0,
    search: Optional[str] = None,
    crop_filter: Optional[str] = None,
    harvest_status: Optional[str] = None,
    has_ai_suggestion: Optional[bool] = None,
    status_filter: Optional[str] = "pending",
    db: Session = Depends(get_db)
):
    """
    Get scans pending label review. Supports status_filter to browse approved/rejected/modified scans.
    """
    if status_filter == "all":
        query = db.query(Scan)
    elif status_filter in ("approved", "rejected", "modified"):
        query = db.query(Scan).filter(Scan.label_review_status == status_filter)
    else:
        # Default: pending (includes NULL, pending, ai_suggested)
        query = db.query(Scan).filter(
            or_(
                Scan.label_review_status.is_(None),
                Scan.label_review_status == "pending",
                Scan.label_review_status == "ai_suggested"
            )
        )

    query = _apply_scan_search(query, search)
    
    if crop_filter:
        query = query.filter(
            or_(
                Scan.crop_label.ilike(f"%{crop_filter}%"),
                Scan.user_identified_crop.ilike(f"%{crop_filter}%"),
                Scan.ai_detected_crop_type.ilike(f"%{crop_filter}%"),
            )
        )
    
    if harvest_status:
        query = query.filter(Scan.harvest_status == harvest_status)
    
    if has_ai_suggestion is not None:
        if has_ai_suggestion:
            query = query.filter(Scan.ai_suggested_label.isnot(None))
        else:
            query = query.filter(Scan.ai_suggested_label.is_(None))
    
    total = query.count()
    scans = query.order_by(Scan.timestamp.desc()).offset(offset).limit(limit).all()
    
    results = []
    for scan in scans:
        crop_coords = _parse_crop_selection(scan.crop_selection_coords)
        ai_suggested_supported, ai_suggested_canonical = _get_supported_label_metadata(
            scan.ai_suggested_label,
            scan.raw_ai_suggestion,
        )
        
        try:
            mq_confidence = json.loads(scan.confidence_json) if scan.confidence_json else None
        except Exception:
            mq_confidence = None

        # Parse baseline JSON for context display in the review UI
        scan_baseline = None
        if getattr(scan, 'baseline_json', None):
            try:
                scan_baseline = json.loads(scan.baseline_json)
            except Exception:
                scan_baseline = None

        results.append({
            "scan_id": scan.id,
            "timestamp": scan.timestamp.isoformat() if scan.timestamp else None,
            "crop_label": scan.crop_label,
            "harvest_status": scan.harvest_status,
            "mq_data": {
                "mq2": scan.mq2,
                "mq3": scan.mq3,
                "mq135": scan.mq135
            },
            "baseline": scan_baseline,
            "baseline_name": getattr(scan, 'baseline_name', None),
            "mq_diagnosis": scan.diagnosis,
            "mq_diagnosis_display": _format_verdict_label(scan.diagnosis),
            "mq_confidence": mq_confidence,
            "current_label": scan.label,
            "current_label_display": _format_verdict_label(scan.label),
            "ai_suggested_label": scan.ai_suggested_label,
            "ai_suggested_label_display": _format_verdict_label(scan.ai_suggested_label),
            "ai_suggested_label_supported": ai_suggested_supported,
            "ai_suggested_label_canonical": ai_suggested_canonical,
            "ai_confidence": scan.ai_confidence,
            "ai_reasoning": scan.ai_reasoning,
            "ai_used_image": scan.ai_used_image,
            "ai_thought_process": scan.ai_thought_process,
            "ai_visual_analysis": scan.ai_visual_analysis,
            "ai_detected_crop_type": scan.ai_detected_crop_type,
            "ai_detection_confidence": scan.ai_detection_confidence,
            "visual_detection_failed": bool(scan.visual_detection_failed) if scan.visual_detection_failed is not None else False,
            "ai_analysis_started_at": scan.ai_analysis_started_at.isoformat() if scan.ai_analysis_started_at else None,
            "ai_analysis_completed_at": scan.ai_analysis_completed_at.isoformat() if scan.ai_analysis_completed_at else None,
            "ai_analysis_duration_ms": scan.ai_analysis_duration_ms,
            "ai_used_knowledge_base": bool(scan.ai_used_knowledge_base) if scan.ai_used_knowledge_base is not None else True,
            "ai_used_reference_images": bool(scan.ai_used_reference_images) if scan.ai_used_reference_images is not None else False,
            "use_thinking_mode": bool(scan.use_thinking_mode) if scan.use_thinking_mode is not None else True,
            "image_url": scan.image_file,
            "review_status": scan.label_review_status or "pending",
            "user_identified_crop": scan.user_identified_crop,
            "crop_selection_coords": crop_coords,
            "image_context": scan.image_context,
            "user_corrected_label": scan.user_corrected_label,
            "user_corrected_label_display": _format_verdict_label(scan.user_corrected_label),
            "correction_type": scan.correction_type,
            "dataset_status": scan.dataset_status,
            "label_reviewed_at": scan.label_reviewed_at.isoformat() if scan.label_reviewed_at else None,
            "label_reviewed_by": scan.label_reviewed_by,
            "consensus_label": scan.consensus_label,
            "consensus_label_display": _format_verdict_label(scan.consensus_label),
            "consensus_confidence": scan.consensus_confidence,
        })
    
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "scans": results
    }


@router.post("/bulk-review", response_model=dict)
def bulk_review_labels(
    body: BulkReviewRequest,
    db: Session = Depends(get_db)
):
    """
    Bulk approve or reject AI-suggested labels.
    """
    if body.action not in ['approve', 'reject']:
        raise HTTPException(status_code=400, detail="Invalid action. Use 'approve' or 'reject'")
    
    from datetime import datetime, timezone
    
    scans = db.query(Scan).filter(Scan.id.in_(body.scan_ids)).all()
    
    approved = []
    rejected = []
    errors = []
    reviewer_id = (body.reviewer_id or "").strip() or "user"
    
    for scan in scans:
        try:
            if body.action == 'approve':
                if not scan.ai_suggested_label:
                    errors.append({"scan_id": scan.id, "error": "No AI suggestion"})
                    continue
                suggested_supported, suggested_canonical = _get_supported_label_metadata(
                    scan.ai_suggested_label,
                    scan.raw_ai_suggestion,
                )
                if not suggested_supported or not suggested_canonical:
                    errors.append({
                        "scan_id": scan.id,
                        "error": (
                            f"AI suggested unsupported label '{scan.ai_suggested_label}'. "
                            "Use modify to choose a supported label instead of approve."
                        ),
                    })
                    continue
                scan.label = suggested_canonical
                scan.user_corrected_label = suggested_canonical
                scan.label_review_status = "approved"
                scan.dataset_status = "validated"
                scan.correction_type = "approve"
                approved.append(scan.id)
            else:  # reject
                scan.label_review_status = "rejected"
                scan.dataset_status = "excluded"
                scan.correction_type = "reject"
                rejected.append(scan.id)
            
            scan.label_reviewed_at = datetime.now(timezone.utc)
            scan.label_reviewed_by = reviewer_id
            
            note = f"[Bulk {body.action.upper()}]"
            if body.notes:
                note += f" {body.notes}"
            if scan.notes:
                scan.notes = f"{scan.notes}\n{note}"
            else:
                scan.notes = note
                
        except Exception as e:
            errors.append({"scan_id": scan.id, "error": str(e)})
    
    try:
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Error in bulk review")
        raise HTTPException(status_code=500, detail="Failed to save bulk review")
    
    return {
        "action": body.action,
        "processed": len(approved) + len(rejected),
        "approved": approved,
        "rejected": rejected,
        "errors": errors
    }


@router.get("/review-stats", response_model=dict)
def get_review_stats(db: Session = Depends(get_db)):
    """
    Get statistics about label review status.
    """
    from sqlalchemy import func
    
    stats = {
        "total_unlabeled": 0,
        "pending": 0,
        "ai_suggested": 0,
        "approved": 0,
        "rejected": 0,
        "modified": 0,
        "by_crop": {},
        "export_counts": {
            "reviewed_db": 0,
            "training_ready": 0,
            "rejected": 0,
        },
    }
    
    # Overall counts
    stats["total_unlabeled"] = db.query(Scan).filter(
        or_(Scan.label.is_(None), Scan.label == "")
    ).count()
    
    status_counts = db.query(
        Scan.label_review_status,
        func.count(Scan.id)
    ).group_by(Scan.label_review_status).all()
    
    for status, count in status_counts:
        if status:
            stats[status] = count
    
    # By crop
    crop_stats = db.query(
        Scan.crop_label,
        Scan.label_review_status,
        func.count(Scan.id)
    ).group_by(Scan.crop_label, Scan.label_review_status).all()
    
    for crop, status, count in crop_stats:
        crop_name = crop or "Unknown"
        if crop_name not in stats["by_crop"]:
            stats["by_crop"][crop_name] = {}
        if status:
            stats["by_crop"][crop_name][status] = count

    all_scans = db.query(Scan).all()
    dataset_summary = build_dataset_summary(all_scans)
    stats["export_counts"]["reviewed_db"] = dataset_summary["reviewed_total"]
    stats["export_counts"]["training_ready"] = dataset_summary["training_ready_total"]
    stats["export_counts"]["rejected"] = dataset_summary["rejected_total"]
    
    return stats


@router.get("/{scan_id}", response_model=ScanOut)
def get_scan(scan_id: int, db: Session = Depends(get_db)):
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")
    return _build_scan_out(row)


@router.delete("/{scan_id}")
def delete_scan(scan_id: int, db: Session = Depends(get_db)):
    """Delete a scan and its associated image file if present."""
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")
    
    # Delete image file from disk if it exists
    image_file = getattr(row, "image_file", None)
    if image_file:
        try:
            img_path = IMAGES_DIR / image_file
            if img_path.exists():
                img_path.unlink()
        except Exception:
            logger.exception("Failed to delete image file for scan %s", scan_id)
    
    try:
        db.delete(row)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Error deleting scan %s", scan_id)
        raise HTTPException(status_code=500, detail="Internal server error deleting scan")
    return {"deleted": True, "scan_id": scan_id}


@router.get("/{scan_id}/xai", response_model=ScanXAIOut)
def get_scan_xai(scan_id: int, db: Session = Depends(get_db)):
    """
    Local explainability endpoint for a scan.

    Notes:
    - The current production model is sensor-based (mq2/mq3/mq135).
    - Explanations are computed deterministically (no external services).
    """
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")

    from server.ml.xai import explain_scan

    res = explain_scan(
        scan_id=row.id,
        mq2=row.mq2,
        mq3=row.mq3,
        mq135=row.mq135,
        diagnosis=row.diagnosis,
        temperature=row.temperature,
        humidity=row.humidity,
        pressure=getattr(row, "pressure", None),
    )

    # Convert to schema payload
    return ScanXAIOut(
        scan_id=res.scan_id,
        diagnosis=res.diagnosis,
        predicted_class=res.predicted_class,
        confidence=res.confidence,  # pydantic will coerce to ConfidenceOut
        summary=res.summary,
        evidence=res.evidence,
        experts=res.experts,  # pydantic will validate roles
        disclaimers=res.disclaimers,
    )


@router.patch("/{scan_id}/label", response_model=ScanOut)
def label_scan(scan_id: int, body: ScanLabel, db: Session = Depends(get_db)):
    """Assign a ground-truth label (and optional severity + notes + baseline + harvest_status) to a scan."""
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")
    if body.label is not None:
        row.label = body.label
    if body.severity is not None:
        row.severity = body.severity
    if body.notes is not None:
        row.notes = body.notes
    
    # Handle baseline data if provided
    if body.baseline is not None:
        row.baseline_json = json.dumps(body.baseline)
    if body.baseline_name is not None:
        row.baseline_name = body.baseline_name
    if body.baseline_last_captured is not None:
        row.baseline_last_captured = body.baseline_last_captured
    
    # Handle harvest_status if provided
    if body.harvest_status is not None:
        row.harvest_status = body.harvest_status
    
    try:
        db.commit()
        db.refresh(row)
    except Exception:
        db.rollback()
        logger.exception("Error updating scan label in database")
        raise HTTPException(status_code=500, detail="Internal server error updating scan")
    return _build_scan_out(row)


# ═══════════════════════════════════════════════════════════════════════════════
# AI LABEL SUGGESTION & REVIEW ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@router.post("/{scan_id}/review-label", response_model=dict)
def review_label(
    scan_id: int,
    body: LabelReviewAction,
    db: Session = Depends(get_db)
):
    """
    Review and approve/reject/modify an AI-suggested label.
    
    Actions:
    - approve: Accept AI suggestion as final label
    - reject: Mark as rejected (keeps current label or null)
    - modify: Apply a different label
    
    Stores correction data for ML training dataset.
    Processes reward points if reviewer_id is provided.
    """
    from server.rewards import RewardSystem
    from server.ml.ensemble import EnsembleTracker
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")
    
    if body.action not in ['approve', 'reject', 'modify']:
        raise HTTPException(status_code=400, detail="Invalid action. Use 'approve', 'reject', or 'modify'")
    
    from datetime import datetime, timezone
    import json
    
    reviewer_id = (body.reviewer_id or "").strip() or None
    old_label = row.label
    ai_suggested = row.ai_suggested_label
    ai_suggested_supported, ai_suggested_canonical = _get_supported_label_metadata(
        ai_suggested,
        row.raw_ai_suggestion,
    )
    review_note = f"[Label Review {body.action.upper()}]"
    
    # Track correction for dataset
    row.correction_type = body.action
    
    # Determine the vote label based on action
    vote_label = None
    if body.action == 'approve':
        if not row.ai_suggested_label:
            raise HTTPException(status_code=400, detail="No AI suggestion to approve")
        if not ai_suggested_supported or not ai_suggested_canonical:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"AI suggested unsupported label '{row.ai_suggested_label}'. "
                    "Choose a supported label with modify instead of approve."
                ),
            )
        vote_label = ai_suggested_canonical
        row.user_corrected_label = ai_suggested_canonical  # User confirmed this is correct
        row.label = ai_suggested_canonical
        row.label_review_status = "approved"
        row.dataset_status = "validated"  # Approved = good training data
        review_note += f" Approved AI suggestion: {row.ai_suggested_label}"
        
    elif body.action == 'reject':
        vote_label = row.ai_suggested_label or 'rejected'
        row.label_review_status = "rejected"
        row.dataset_status = "excluded"  # Rejected = don't use for training
        review_note += f" Rejected AI suggestion: {row.ai_suggested_label}"
        
    elif body.action == 'modify':
        if not body.label:
            raise HTTPException(status_code=400, detail="Label required for modify action")
        vote_label = body.label
        row.user_corrected_label = body.label  # User provided correction
        row.label = body.label
        row.label_review_status = "modified"
        row.dataset_status = "validated"  # Modified = corrected training data
        review_note += f" Modified to: {body.label} (was: {row.ai_suggested_label})"
    
    # Add user's notes if provided
    if body.notes:
        review_note += f" | User notes: {body.notes}"
    
    # Update review metadata
    row.label_reviewed_at = datetime.now(timezone.utc)
    row.label_reviewed_by = reviewer_id or "user"
    
    # Append to notes
    if row.notes:
        row.notes = f"{row.notes}\n{review_note}"
    else:
        row.notes = review_note
    
    # Register the vote before consensus so the current review is part of the final result.
    reward_result = None
    reward_system = None
    pending_review = None
    if reviewer_id and vote_label:
        reward_system = RewardSystem(db)
        pending_review = reward_system.register_review(
            reviewer_id=reviewer_id,
            scan_id=scan_id,
            vote_type=body.action,
            vote_label=vote_label,
            ai_suggested_label=ai_suggested,
        )
    
    # Update consensus after new vote
    if pending_review and reward_system:
        tracker = EnsembleTracker(db)
        consensus = tracker.update_scan_consensus(scan_id)
        if consensus:
            row.consensus_label = consensus.consensus_label
            row.consensus_confidence = consensus.confidence
        reward_result = reward_system.finalize_review(pending_review, row.consensus_label)
        reward_system.refresh_scan_reviewer_metrics(
            scan_id,
            exclude_reviewer_ids={pending_review.reviewer.reviewer_id},
        )
    
    try:
        db.commit()
        db.refresh(row)
    except Exception:
        db.rollback()
        logger.exception("Error saving label review")
        raise HTTPException(status_code=500, detail="Failed to save review")
    
    response = {
        "scan_id": scan_id,
        "action": body.action,
        "previous_label": old_label,
        "previous_label_display": _format_verdict_label(old_label),
        "final_label": row.label,
        "final_label_display": _format_verdict_label(row.label),
        "ai_suggested_label": ai_suggested,
        "ai_suggested_label_display": _format_verdict_label(ai_suggested),
        "ai_suggested_label_supported": ai_suggested_supported,
        "ai_suggested_label_canonical": ai_suggested_canonical,
        "user_corrected_label": row.user_corrected_label,
        "user_corrected_label_display": _format_verdict_label(row.user_corrected_label),
        "correction_type": row.correction_type,
        "dataset_status": row.dataset_status,
        "review_status": row.label_review_status,
        "reviewed_at": row.label_reviewed_at.isoformat() if row.label_reviewed_at else None,
        "review_notes": body.notes,
        "reviewer_count": row.reviewer_count,
        "consensus_label": row.consensus_label,
        "consensus_label_display": _format_verdict_label(row.consensus_label),
        "consensus_confidence": row.consensus_confidence,
    }
    
    # Include reward info if available
    if reward_result:
        response["rewards"] = {
            "points_earned": reward_result.points_earned,
            "total_points": reward_result.total_points,
            "badges_unlocked": reward_result.badges_unlocked,
            "new_streak": reward_result.new_streak,
            "accuracy": round(reward_result.accuracy * 100, 1) if reward_result.accuracy else None,
            "message": reward_result.message,
        }
    
    return response


@router.post("/{scan_id}/identify-crop", response_model=dict)
def identify_crop(
    scan_id: int,
    body: CropIdentificationRequest,
    db: Session = Depends(get_db)
):
    """
    Manually identify the crop type when vision model fails to detect it.
    
    This allows users to:
    1. Select the crop type from a list or enter custom name
    2. Optionally draw a bounding box around the plant region in the image
    3. Re-trigger AI analysis with the correct crop context
    
    The correction is stored for dataset training purposes.
    """
    from datetime import datetime, timezone
    
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")
    
    # Store user-identified crop
    normalized_selection = normalize_selection_box(body.selection_coords)

    row.user_identified_crop = body.crop_type
    row.crop_selection_coords = json.dumps(normalized_selection) if normalized_selection else None
    row.correction_type = "manual_crop"
    if body.image_context is not None:
        row.image_context = body.image_context
    
    # Update the crop_label if it was empty or different
    old_crop = row.crop_label
    row.crop_label = body.crop_type
    
    # Add note about manual identification
    note = f"[Manual Crop Identification] User identified as: {body.crop_type}"
    if body.notes:
        note += f" | {body.notes}"
    if normalized_selection:
        note += (
            " | Bounding Box "
            f"(x={normalized_selection.get('x', 0):.1f}%, y={normalized_selection.get('y', 0):.1f}%, "
            f"w={normalized_selection.get('width', 0):.1f}%, h={normalized_selection.get('height', 0):.1f}%)"
        )
    if body.image_context:
        note += f" | Context: {body.image_context}"
    
    if row.notes:
        row.notes = f"{row.notes}\n{note}"
    else:
        row.notes = note
    
    try:
        db.commit()
        db.refresh(row)
    except Exception:
        db.rollback()
        logger.exception("Error saving crop identification")
        raise HTTPException(status_code=500, detail="Failed to save crop identification")
    
    return {
        "scan_id": scan_id,
        "success": True,
        "user_identified_crop": body.crop_type,
        "previous_crop": old_crop,
        "current_crop": row.crop_label,
        "selection_coords": normalized_selection,
        "message": f"Crop identified as '{body.crop_type}'. You can now re-analyze with the correct crop context."
    }


@router.post("/{scan_id}/auto-label", response_model=dict)
def auto_label_scan(
    scan_id: int,
    dry_run: bool = False,
    min_confidence: float = 0.5,
    db: Session = Depends(get_db)
):
    """
    Auto-infer label for a scan based on crop type and MQ sensor patterns.
    
    Args:
        dry_run: If True, returns predicted label without updating
        min_confidence: Minimum confidence threshold (0-1) to apply label
    
    Returns predicted label, confidence, and reasoning.
    """
    from server.ml.auto_label import infer_label_from_scan
    
    row = db.query(Scan).filter(Scan.id == scan_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Scan not found")
    
    result = infer_label_from_scan(row)
    
    if not result:
        return {
            "scan_id": scan_id,
            "inferred_label": None,
            "confidence": 0,
            "reason": "Could not infer label from current data",
            "applied": False
        }
    
    response = {
        "scan_id": scan_id,
        "inferred_label": result.label,
        "confidence": result.confidence,
        "reason": result.reason,
        "crop_specific": result.crop_specific,
        "current_label": row.label,
        "applied": False
    }
    
    # Apply label if confidence is sufficient and not dry_run
    if not dry_run and result.confidence >= min_confidence and result.label != "calibration":
        row.label = result.label
        # Add note about auto-labeling
        note_addition = f"[Auto-labeled: {result.label} (conf={result.confidence:.0%}) - {result.reason}]"
        if row.notes:
            row.notes = f"{row.notes}\n{note_addition}"
        else:
            row.notes = note_addition
        
        try:
            db.commit()
            db.refresh(row)
            response["applied"] = True
        except Exception:
            db.rollback()
            logger.exception("Error auto-labeling scan %s", scan_id)
            raise HTTPException(status_code=500, detail="Failed to apply auto-label")
    
    return response


@router.post("/auto-label-batch", response_model=dict)
def auto_label_batch(
    dry_run: bool = True,  # Default to dry-run for safety
    min_confidence: float = 0.6,
    harvest_status: Optional[str] = None,
    crop_filter: Optional[str] = None,
    only_unknown: bool = True,
    db: Session = Depends(get_db)
):
    """
    Batch auto-label scans based on filters.
    
    Args:
        dry_run: If True (default), previews changes without applying
        min_confidence: Minimum confidence threshold (0-1)
        harvest_status: Filter by "harvested" or "in_soil"
        crop_filter: Filter by crop label (substring match)
        only_unknown: Only label scans with label="unknown" or null
    
    Returns summary of predicted changes.
    """
    from server.ml.auto_label import infer_label_from_scan
    
    # Build query
    query = db.query(Scan)
    
    if only_unknown:
        query = query.filter(
            or_(Scan.label == "unknown", Scan.label.is_(None), Scan.label == "")
        )
    
    if harvest_status:
        query = query.filter(Scan.harvest_status == harvest_status)
    
    if crop_filter:
        query = query.filter(Scan.crop_label.ilike(f"%{crop_filter}%"))
    
    scans = query.all()
    
    results = []
    applied_count = 0
    skipped_count = 0
    
    for scan in scans:
        result = infer_label_from_scan(scan)
        
        if not result:
            skipped_count += 1
            continue
        
        # Skip calibration labels in batch mode
        if result.label == "calibration":
            skipped_count += 1
            continue
        
        action = "skip"
        if result.confidence >= min_confidence:
            action = "would_apply" if dry_run else "applied"
            
            if not dry_run and result.confidence >= min_confidence:
                scan.label = result.label
                note_addition = f"[Batch auto-labeled: {result.label} (conf={result.confidence:.0%}) - {result.reason}]"
                if scan.notes:
                    scan.notes = f"{scan.notes}\n{note_addition}"
                else:
                    scan.notes = note_addition
                applied_count += 1
        else:
            skipped_count += 1
        
        results.append({
            "scan_id": scan.id,
            "crop": scan.crop_label,
            "harvest_status": scan.harvest_status,
            "mq": (scan.mq2, scan.mq3, scan.mq135),
            "current_label": scan.label,
            "inferred_label": result.label,
            "confidence": result.confidence,
            "reason": result.reason,
            "action": action
        })
    
    if not dry_run:
        try:
            db.commit()
        except Exception:
            db.rollback()
            logger.exception("Error in batch auto-labeling")
            raise HTTPException(status_code=500, detail="Failed to apply batch labels")
    
    return {
        "dry_run": dry_run,
        "total_scans": len(scans),
        "inferred_count": len(results),
        "would_apply" if dry_run else "applied": len([r for r in results if r["action"] in ("would_apply", "applied")]),
        "skipped": skipped_count,
        "min_confidence": min_confidence,
        "results": results[:50]  # Limit detail output
    }
