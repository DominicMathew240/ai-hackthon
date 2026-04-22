"""
CRUD endpoints for saved baselines.

POST   /api/baselines         -> create a named baseline
GET    /api/baselines         -> list baselines
GET    /api/baselines/{id}    -> read baseline
PATCH  /api/baselines/{id}    -> update baseline metadata or values
DELETE /api/baselines/{id}    -> delete baseline
"""
import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from server.db.database import get_db
from server.db.models import Baseline
from server.db.schemas import BaselineCreate, BaselineOut, BaselineUpdate

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/baselines", tags=["baselines"])


def _build_baseline_out(row: Baseline) -> BaselineOut:
    try:
        baseline = json.loads(row.baseline_json)
    except Exception:
        baseline = {}
    return BaselineOut(
        id=row.id,
        name=row.name,
        baseline=baseline,
        mq2=row.mq2,
        mq3=row.mq3,
        mq135=row.mq135,
        temperature=getattr(row, 'temperature', None),
        humidity=getattr(row, 'humidity', None),
        baseline_last_captured=row.baseline_last_captured,
        notes=row.notes,
        created_at=row.created_at,
    )


@router.post("", response_model=BaselineOut)
def create_baseline(body: BaselineCreate, db: Session = Depends(get_db)):
    row = Baseline(
        name=body.name,
        baseline_json=json.dumps(body.baseline),
        mq2=body.baseline.get("mq2"),
        mq3=body.baseline.get("mq3"),
        mq135=body.baseline.get("mq135"),
        temperature=body.temperature,
        humidity=body.humidity,
        baseline_last_captured=body.baseline_last_captured,
        notes=body.notes,
    )
    db.add(row)
    try:
        db.commit()
        db.refresh(row)
    except Exception:
        db.rollback()
        logger.exception("Error creating baseline in database")
        raise HTTPException(status_code=500, detail="Internal server error creating baseline")
    return _build_baseline_out(row)


@router.get("", response_model=list[BaselineOut])
def list_baselines(db: Session = Depends(get_db)):
    rows = db.query(Baseline).order_by(Baseline.created_at.desc()).all()
    return [_build_baseline_out(r) for r in rows]


@router.get("/{baseline_id}", response_model=BaselineOut)
def get_baseline(baseline_id: int, db: Session = Depends(get_db)):
    row = db.query(Baseline).filter(Baseline.id == baseline_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Baseline not found")
    return _build_baseline_out(row)


@router.patch("/{baseline_id}", response_model=BaselineOut)
def update_baseline(baseline_id: int, body: BaselineUpdate, db: Session = Depends(get_db)):
    row = db.query(Baseline).filter(Baseline.id == baseline_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Baseline not found")
    if body.name is not None:
        row.name = body.name
    if body.baseline is not None:
        row.baseline_json = json.dumps(body.baseline)
        row.mq2 = body.baseline.get("mq2")
        row.mq3 = body.baseline.get("mq3")
        row.mq135 = body.baseline.get("mq135")
    if body.temperature is not None:
        row.temperature = body.temperature
    if body.humidity is not None:
        row.humidity = body.humidity
    if body.baseline_last_captured is not None:
        row.baseline_last_captured = body.baseline_last_captured
    if body.notes is not None:
        row.notes = body.notes
    try:
        db.commit()
        db.refresh(row)
    except Exception:
        db.rollback()
        logger.exception("Error updating baseline in database")
        raise HTTPException(status_code=500, detail="Internal server error updating baseline")
    return _build_baseline_out(row)


@router.delete("/{baseline_id}")
def delete_baseline(baseline_id: int, db: Session = Depends(get_db)):
    row = db.query(Baseline).filter(Baseline.id == baseline_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Baseline not found")
    try:
        db.delete(row)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Error deleting baseline in database")
        raise HTTPException(status_code=500, detail="Internal server error deleting baseline")
    return {"detail": "deleted"}
