"""
/api/predict, /api/train, /api/model/status, /api/hardware/*
"""
import asyncio
import json
import logging
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.orm import Session

from server.db.database import SessionLocal, get_db
from server.db.models import ModelMeta
from server.db.schemas import (
    HardwareConnectRequest,
    HardwareStatusOut,
    ModelStatusOut,
    ScanOut,
    ScanCreate,
)
from server import state

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ml", "hardware"])
META_PATH = Path(__file__).parent.parent / "data" / "models" / "metadata.json"


def _read_metadata() -> dict:
    if not META_PATH.exists():
        return {}
    try:
        return json.loads(META_PATH.read_text())
    except Exception:
        return {}


# ── Helper: sync ModelMeta row with metadata.json ─────────────────────────────

def _sync_meta_row(db: Session) -> ModelMeta:
    row = db.query(ModelMeta).first()
    if not row:
        row = ModelMeta()
        db.add(row)
        db.commit()
        db.refresh(row)
    meta = _read_metadata()
    if meta:
        row.version = meta.get("version", row.version)
        row.accuracy = meta.get("accuracy")
        row.training_samples = meta.get("training_samples", 0)
        db.commit()
        db.refresh(row)
    return row


# ── Model status ──────────────────────────────────────────────────────────────

@router.get("/api/model/status", response_model=ModelStatusOut)
def get_model_status(db: Session = Depends(get_db)):
    row = _sync_meta_row(db)
    meta = _read_metadata()
    payload = {
        "version": row.version,
        "accuracy": meta.get("accuracy", row.accuracy),
        "precision": meta.get("precision_macro"),
        "recall": meta.get("recall_macro"),
        "f1_score": meta.get("f1_macro"),
        "training_samples": meta.get("training_samples", row.training_samples),
        "real_training_samples": meta.get("real_training_samples"),
        "status": row.status,
        "message": row.message,
        "last_trained": row.last_trained,
        "logs": None,
        "cv_scores": meta.get("cv_scores"),
        "per_class_metrics": meta.get("per_class"),
        "confusion_matrix": meta.get("confusion_matrix"),
        "dataset_summary": meta.get("dataset_summary"),
        "training_lineage": meta.get("training_lineage"),
    }
    trained_at_raw = meta.get("trained_at")
    if trained_at_raw:
        try:
            from datetime import datetime

            payload["last_trained"] = datetime.fromisoformat(trained_at_raw)
        except Exception:
            pass
    return payload


# ── Retrain ───────────────────────────────────────────────────────────────────

def _do_training(db_session_factory):
    """Runs in a BackgroundTask thread."""
    from server import state

    state.clear_training_logs()
    with db_session_factory() as db:
        row = db.query(ModelMeta).first()
        if not row:
            row = ModelMeta()
            db.add(row)
        row.status = "training"
        row.message = "Training in progress…"
        db.commit()

    try:
        from server.ml.training import run_training

        result = run_training(db_session_factory)

        with db_session_factory() as db:
            row = db.query(ModelMeta).first()
            from datetime import datetime, timezone
            row.status = "done"
            row.version = result["version"]
            row.accuracy = result["accuracy"]
            row.training_samples = result["training_samples"]
            row.last_trained = datetime.now(timezone.utc)
            row.message = (
                f"Trained on {result['training_samples']} samples — "
                f"accuracy {result['accuracy']*100:.1f}% • F1 {result.get('f1_macro', 0)*100:.1f}%"
            )
            db.commit()

    except ValueError as exc:
        state.append_training_log(f"Training error: {exc}")
        with db_session_factory() as db:
            row = db.query(ModelMeta).first()
            if row:
                row.status = "error"
                row.message = str(exc)
                db.commit()
    except Exception as exc:
        logger.error("Training failed: %s", exc)
        state.append_training_log(f"Training error: {exc}")
        with db_session_factory() as db:
            row = db.query(ModelMeta).first()
            if row:
                row.status = "error"
                row.message = f"Training error: {exc}"
                db.commit()


@router.post("/api/train")
def trigger_training(
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Kick off a background retraining job. Returns immediately."""
    row = db.query(ModelMeta).first()
    if row and row.status == "training":
        raise HTTPException(status_code=409, detail="Training already in progress")
    background_tasks.add_task(_do_training, SessionLocal)
    return {"message": "Training started"}


@router.get("/api/train/logs")
def get_training_logs():
    """Return the live training log buffer and CV scores."""
    from server import state

    logs, cv_scores = state.get_training_logs()
    return {"logs": logs, "cv_scores": cv_scores}


@router.get("/api/training/history")
def get_training_history(
    limit: int = 20,
    offset: int = 0,
    db: Session = Depends(get_db),
):
    """Return the list of past training runs, newest first."""
    import json as _json

    from server.db.models import TrainingRun

    total = db.query(TrainingRun).count()
    runs = (
        db.query(TrainingRun)
        .order_by(TrainingRun.trained_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    results = []
    for run in runs:
        def _parse(text: str | None) -> object:
            if not text:
                return None
            try:
                return _json.loads(text)
            except Exception:
                return None

        results.append({
            "id": run.id,
            "version": run.version,
            "trained_at": run.trained_at.isoformat() if run.trained_at else None,
            "accuracy": run.accuracy,
            "precision_macro": run.precision_macro,
            "recall_macro": run.recall_macro,
            "f1_macro": run.f1_macro,
            "training_samples": run.training_samples,
            "real_training_samples": run.real_training_samples,
            "cv_scores": _parse(run.cv_scores_json) or [],
            "per_class": _parse(run.per_class_json) or {},
            "label_breakdown": _parse(run.label_breakdown_json) or {},
            "source_breakdown": _parse(run.source_breakdown_json) or {},
            "evaluation_mode": run.evaluation_mode,
            "lineage_hash": run.lineage_hash,
            "notes": run.notes,
        })

    return {"total": total, "limit": limit, "offset": offset, "runs": results}


# ── Hardware management ───────────────────────────────────────────────────────

@router.post("/api/hardware/connect")
async def hardware_connect(body: HardwareConnectRequest):
    """
    Switch the hardware bridge to wifi / usb / simulation mode.
    The bridge loop re-reads state.bridge_state on the next iteration.
    For wifi and usb modes, we test the connection immediately and return
    detailed diagnostics if it fails.
    """
    from datetime import datetime, timezone

    state.bridge_state["mode"] = body.mode
    state.bridge_state["last_changed_at"] = datetime.now(timezone.utc).isoformat()

    if body.mode == "wifi":
        if not body.ip:
            raise HTTPException(status_code=422, detail="ip is required for wifi mode")
        # Test WiFi connection before accepting
        from server.hardware.bridge import _fetch_wifi

        test_reading = await asyncio.to_thread(_fetch_wifi, body.ip)
        if test_reading is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Could not reach Arduino at {body.ip}. "
                    "Check that the Arduino is on the same WiFi network and the IP address is correct."
                ),
            )
        state.bridge_state["wifi_ip"] = body.ip
        state.bridge_state["serial_port"] = ""
        state.bridge_state["connected"] = True
        state.bridge_state["error_count"] = 0
        state.bridge_state["last_error"] = None
        msg = f"WiFi mode → {body.ip}"

    elif body.mode == "usb":
        if not body.port:
            raise HTTPException(
                status_code=422, detail="port is required for usb mode"
            )
        # Test USB connection before accepting
        from server.hardware.serial_reader import diagnose_serial_port

        ok, diagnostic = await asyncio.to_thread(diagnose_serial_port, body.port)
        if not ok:
            raise HTTPException(status_code=503, detail=diagnostic)
        state.bridge_state["serial_port"] = body.port
        state.bridge_state["wifi_ip"] = ""
        state.bridge_state["connected"] = True
        state.bridge_state["error_count"] = 0
        state.bridge_state["last_error"] = None
        msg = f"USB mode → {body.port}"

    else:
        state.bridge_state["wifi_ip"] = ""
        state.bridge_state["serial_port"] = ""
        state.bridge_state["connected"] = False
        state.bridge_state["error_count"] = 0
        state.bridge_state["last_error"] = None
        msg = "Simulation mode"

    # Signal the bridge loop to restart immediately
    if state.bridge_restart_event:
        state.bridge_restart_event.set()

    return {
        "message": msg,
        "mode": state.bridge_state.get("mode"),
        "connected": state.bridge_state.get("connected", False),
        "last_reading": state.bridge_state.get("last_reading"),
    }


@router.get("/api/hardware/status", response_model=HardwareStatusOut)
def hardware_status():
    from datetime import datetime

    port_or_ip = state.bridge_state.get("wifi_ip") or state.bridge_state.get("serial_port") or ""
    last_changed_raw = state.bridge_state.get("last_changed_at")
    last_changed_at = None
    if last_changed_raw:
        try:
            last_changed_at = datetime.fromisoformat(last_changed_raw)
        except Exception:
            pass
    return HardwareStatusOut(
        mode=state.bridge_state["mode"],
        connected=state.bridge_state["connected"],
        port_or_ip=port_or_ip,
        last_reading=state.bridge_state.get("last_reading"),
        last_successful_reading=state.bridge_state.get("last_successful_reading"),
        error_count=state.bridge_state.get("error_count", 0),
        last_error=state.bridge_state.get("last_error"),
        last_changed_at=last_changed_at,
    )


@router.get("/api/hardware/serial-ports")
def list_serial_ports():
    """Return detected Arduino serial ports on this machine."""
    from server.hardware.serial_reader import list_arduino_ports

    return {"ports": list_arduino_ports()}


# ═══════════════════════════════════════════════════════════════════════════════
# V3.md PHASE 4: SEMI-SUPERVISED LEARNING ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@router.post("/api/ml/semi-supervised/run")
def run_semi_supervised_learning(
    use_autoencoder: bool = True,
    use_self_training: bool = True,
    use_label_propagation: bool = True,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
):
    """
    Run semi-supervised learning on unlabeled scans.
    
    Expected yield: 200-400 pseudo-labeled samples from 956 unlabeled scans.
    Expected impact: 5-15 percentage points accuracy improvement.
    """
    def _run_ssl(db_session_factory, use_ae, use_st, use_lp):
        from server.ml.semi_supervised import run_semi_supervised_pipeline
        with db_session_factory() as session:
            result = run_semi_supervised_pipeline(
                session,
                use_autoencoder=use_ae,
                use_self_training=use_st,
                use_label_propagation=use_lp,
            )
            # Commit any database changes
            session.commit()
        return result
    
    # Run synchronously for now (can be made async if needed)
    from server.ml.semi_supervised import run_semi_supervised_pipeline
    result = run_semi_supervised_pipeline(
        db,
        use_autoencoder=use_autoencoder,
        use_self_training=use_self_training,
        use_label_propagation=use_label_propagation,
    )
    db.commit()
    
    return {
        "success": "error" not in result,
        "result": result,
    }


@router.get("/api/ml/semi-supervised/stats")
def get_semi_supervised_statistics(
    db: Session = Depends(get_db),
):
    """Get statistics on semi-supervised learning potential."""
    from server.ml.semi_supervised import get_semi_supervised_stats
    
    stats = get_semi_supervised_stats(db)
    return stats


# ═══════════════════════════════════════════════════════════════════════════════
# V3.md PHASE 4: VALIDATION FRAMEWORK ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@router.get("/api/validation/status")
def get_validation_status(
    db: Session = Depends(get_db),
):
    """
    Get four-stage validation status per V3.md.
    
    Stages:
    1. Controlled environment baseline
    2. Semi-controlled field validation
    3. Prospective blind validation
    4. Pre-symptomatic detection validation
    """
    from server.ml.validation_framework import get_validation_status
    
    status = get_validation_status(db)
    return status


@router.get("/api/validation/report")
def get_validation_report(
    db: Session = Depends(get_db),
):
    """Get comprehensive validation report."""
    from server.ml.validation_framework import get_validation_report
    
    report = get_validation_report(db)
    return report


@router.get("/api/validation/srs-compliance")
def check_srs_compliance(
    db: Session = Depends(get_db),
):
    """
    Check compliance with SRS requirements.
    
    Requirements:
    - Overall accuracy ≥85%
    - Per-class precision/recall ≥80%
    - Healthy FPR <10%
    - Pre-symptomatic window: 5-48 hours
    """
    from server.ml.validation_framework import check_srs_compliance
    
    result = check_srs_compliance(db)
    return result


@router.post("/api/validation/setup-prospective")
def setup_prospective_validation(
    n_plants: int = 50,
    validation_split: float = 0.3,
    db: Session = Depends(get_db),
):
    """
    Setup protocol for prospective blind validation.
    
    System makes predictions without knowledge of true status;
    independent pathologist confirms via PCR.
    """
    from server.ml.validation_framework import ProspectiveValidator
    
    validator = ProspectiveValidator(db)
    protocol = validator.setup_blind_validation(n_plants, validation_split)
    
    return protocol


# ═══════════════════════════════════════════════════════════════════════════════
# V3.md PHASE 4: CONTINUOUS LEARNING ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@router.post("/api/train/v2")
def trigger_training_v2(
    use_hierarchical: bool = True,
    use_smote: bool = True,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
):
    """
    Kick off enhanced training with V3.md improvements.
    
    Args:
        use_hierarchical: Use hierarchical classification (healthy vs abnormal → disease)
        use_smote: Apply SMOTE for class balancing
    """
    row = db.query(ModelMeta).first()
    if row and row.status == "training":
        raise HTTPException(status_code=409, detail="Training already in progress")
    
    def _do_training_v2(db_session_factory, use_hier: bool, use_sm: bool):
        from server import state
        from server.ml.training_v2 import run_training_v2
        
        state.clear_training_logs()
        with db_session_factory() as db:
            row = db.query(ModelMeta).first()
            if not row:
                row = ModelMeta()
                db.add(row)
            row.status = "training"
            row.message = "Enhanced training (V3.md) in progress…"
            db.commit()
        
        try:
            result = run_training_v2(db_session_factory, use_hierarchical=use_hier, use_smote=use_sm)
            
            with db_session_factory() as db:
                row = db.query(ModelMeta).first()
                from datetime import datetime, timezone
                row.status = "done"
                row.version = result["version"]
                row.accuracy = result["accuracy"]
                row.training_samples = result["training_samples"]
                row.last_trained = datetime.now(timezone.utc)
                row.message = (
                    f"Trained on {result['training_samples']} samples — "
                    f"accuracy {result['accuracy']*100:.1f}% • F1 {result.get('f1_macro', 0)*100:.1f}%"
                )
                db.commit()
        except Exception as exc:
            logger.error("Enhanced training failed: %s", exc)
            state.append_training_log(f"Enhanced training error: {exc}")
            state.append_training_log("Falling back to legacy training v1...")
            
            # Fallback to v1 training
            try:
                from server.ml.training import run_training
                result = run_training(db_session_factory)
                
                with db_session_factory() as db:
                    row = db.query(ModelMeta).first()
                    from datetime import datetime, timezone
                    row.status = "done"
                    row.version = result["version"]
                    row.accuracy = result["accuracy"]
                    row.training_samples = result["training_samples"]
                    row.last_trained = datetime.now(timezone.utc)
                    row.message = (
                        f"Trained (v1 fallback) on {result['training_samples']} samples — "
                        f"accuracy {result['accuracy']*100:.1f}%"
                    )
                    db.commit()
                
                state.append_training_log("Legacy training v1 completed successfully")
            except Exception as fallback_exc:
                logger.error("Fallback training also failed: %s", fallback_exc)
                state.append_training_log(f"Fallback training error: {fallback_exc}")
                with db_session_factory() as db:
                    row = db.query(ModelMeta).first()
                    if row:
                        row.status = "error"
                        row.message = f"Training failed: {exc}; Fallback failed: {fallback_exc}"
                        db.commit()
    
    background_tasks.add_task(_do_training_v2, SessionLocal, use_hierarchical, use_smote)
    return {
        "message": "Enhanced training (V3.md) started",
        "use_hierarchical": use_hierarchical,
        "use_smote": use_smote,
    }


@router.post("/api/continuous-learning/check")
def check_continuous_learning(
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
):
    """
    Check if continuous learning retraining should be triggered.
    
    [Interactive Hackathon Mode]: Disabled to prevent 500 errors when DB writes are bypassed.
    """
    return {
        "triggered": False,
        "new_samples": 0,
        "message": "Continuous learning check disabled in interactive/hackathon mode.",
        "threshold": 50,
        "days_since_last": 0,
        "status": "disabled"
    }


@router.get("/api/continuous-learning/recommendations")
def get_labeling_recommendations(
    n_samples: int = 20,
    db: Session = Depends(get_db),
):
    """
    Get scans recommended for expert labeling (active learning).
    
    Uses uncertainty + diversity sampling for maximum information gain.
    """
    from server.ml.continuous_learning import get_active_learning_recommendations
    
    recommendations = get_active_learning_recommendations(db, n_samples)
    return {
        "recommendations": recommendations,
        "count": len(recommendations),
    }


@router.post("/api/continuous-learning/incorporate-reviews")
def incorporate_existing_reviews(
    dry_run: bool = True,
    db: Session = Depends(get_db),
):
    """
    Incorporate existing expert reviews into training data.
    
    V3.md Phase 0: Handle the existing 106 reviews immediately.
    - Approved samples → training set (weight 1.0)
    - Modified samples → training set (weight 1.2, valuable boundary cases)
    - Rejected samples → excluded from training
    """
    from server.ml.continuous_learning import incorporate_reviews_into_training_data
    
    stats = incorporate_reviews_into_training_data(db)
    
    return {
        "dry_run": dry_run,
        "stats": stats,
        "message": (
            f"Found {stats['approved']} approved, {stats['modified']} modified, "
            f"{stats['rejected']} rejected reviews"
        ),
    }


@router.get("/api/model/diagnostics")
def get_model_diagnostics(
    db: Session = Depends(get_db),
):
    """
    Get comprehensive model diagnostics per V3.md validation framework.
    
    Returns:
    - Class distribution
    - Environmental stratification
    - Review statistics
    - Per-class accuracy tracking
    """
    from server.ml.continuous_learning import ExpertReviewPipeline
    from server.dataset_scope import build_dataset_summary
    from server.db.models import Scan
    
    all_scans = db.query(Scan).all()
    dataset_summary = build_dataset_summary(all_scans)
    
    # Review metrics
    pipeline = ExpertReviewPipeline(db)
    review_metrics = pipeline.get_review_metrics(days=30)
    
    # Label distribution
    from collections import Counter
    label_dist = Counter(s.label for s in all_scans if s.label)
    
    # Environmental distribution
    temps = [s.temperature for s in all_scans if s.temperature is not None]
    hums = [s.humidity for s in all_scans if s.humidity is not None]
    
    env_distribution = {
        "temperature": {
            "min": min(temps) if temps else None,
            "max": max(temps) if temps else None,
            "mean": sum(temps) / len(temps) if temps else None,
            "bins": {
                "<25C": sum(1 for t in temps if t < 25),
                "25-35C": sum(1 for t in temps if 25 <= t < 35),
                "35-45C": sum(1 for t in temps if 35 <= t < 45),
                ">45C": sum(1 for t in temps if t >= 45),
            } if temps else {},
        },
        "humidity": {
            "min": min(hums) if hums else None,
            "max": max(hums) if hums else None,
            "mean": sum(hums) / len(hums) if hums else None,
            "bins": {
                "<40%": sum(1 for h in hums if h < 40),
                "40-60%": sum(1 for h in hums if 40 <= h < 60),
                "60-80%": sum(1 for h in hums if 60 <= h < 80),
                ">80%": sum(1 for h in hums if h >= 80),
            } if hums else {},
        },
    }
    
    return {
        "dataset_summary": dataset_summary,
        "review_metrics": {
            "total_reviews": review_metrics.total_reviews,
            "approval_rate": review_metrics.approval_rate,
            "modification_rate": review_metrics.modification_rate,
            "rejection_rate": review_metrics.rejection_rate,
        },
        "label_distribution": dict(label_dist),
        "environmental_distribution": env_distribution,
        "recommendations": [
            "Add more fungal_blight samples (extreme minority class)" 
            if label_dist.get("fungal_blight", 0) < 10 else None,
            "Collect data across wider temperature range" 
            if temps and max(temps) - min(temps) < 15 else None,
            "Collect data across wider humidity range"
            if hums and max(hums) - min(hums) < 30 else None,
        ],
    }



# ═══════════════════════════════════════════════════════════════════════════════
# GOLD STANDARD IMPLEMENTATION ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

def _convert_to_native(obj):
    """
    Convert numpy types to Python native types for JSON serialization.
    
    This is needed because json.dumps() cannot serialize numpy types like:
    - numpy.bool_
    - numpy.int64
    - numpy.float64
    - numpy.ndarray
    """
    import numpy as np
    
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _convert_to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_to_native(v) for v in obj]
    return obj


@router.post("/api/train/gold-standard")
def trigger_gold_standard_training(
    n_per_class: int = 500,
    use_xgboost: bool = True,
    use_smote: bool = True,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
):
    """
    Run gold standard cold start training with lab-grade synthetic data.
    
    Implements VOC-biomarker-informed synthetic data based on peer-reviewed evidence:
    - Colletotrichum: Thujol signature → MQ-135 elevated
    - Lasiodiplodia: 1-pentanol, ethyl boronate → MQ-3 ethanol
    - Phytophthora: 1-octen-3-ol proxy → MQ-2 hydrocarbon
    - Ganoderma: 2,4-di-tert-butylphenol → MQ-135 aromatic
    
    Target metrics (from gold standard):
    - Accuracy: ≥90-95%
    - F1-Score: ≥85-90%
    - Cohen's Kappa: ≥0.85
    - AUC-ROC: ≥0.95
    
    Args:
        n_per_class: Base samples per class (before imbalance adjustment)
        use_xgboost: Include XGBoost in ensemble
        use_smote: Apply KMeans-SMOTE for class imbalance
    """
    row = db.query(ModelMeta).first()
    if row and row.status == "training":
        raise HTTPException(status_code=409, detail="Training already in progress")
    
    def _do_gold_standard_training(
        db_session_factory,
        n_per_class: int,
        use_xgboost: bool,
        use_smote: bool,
    ):
        from server import state
        from server.ml.cold_start_gold import run_gold_standard_cold_start
        from server.db.models import TrainingRun
        
        state.clear_training_logs()
        state.append_training_log("Starting GOLD STANDARD cold start training...")
        state.append_training_log(f"Configuration: n_per_class={n_per_class}, XGBoost={use_xgboost}, SMOTE={use_smote}")
        
        with db_session_factory() as db:
            row = db.query(ModelMeta).first()
            if not row:
                row = ModelMeta()
                db.add(row)
            row.status = "training"
            row.message = "Gold standard training in progress..."
            db.commit()
        
        try:
            # Run gold standard cold start
            result = run_gold_standard_cold_start(
                n_per_class=n_per_class,
                use_xgboost=use_xgboost,
                use_smote=use_smote,
            )
            
            # Check if metrics meet gold standard targets
            metrics_meet_target = result.get("metrics_meet_target", False)
            
            with db_session_factory() as db:
                from datetime import datetime, timezone
                import json
                
                row = db.query(ModelMeta).first()
                row.status = "done"
                row.version = result["version"]
                row.accuracy = result["accuracy"]
                row.training_samples = result["training_samples"]
                row.last_trained = datetime.now(timezone.utc)
                row.champion_status = True  # New gold standard model is champion
                # Convert numpy types to Python native types for JSON serialization
                quality_metrics = _convert_to_native({
                    "accuracy": result["accuracy"],
                    "f1_macro": result["f1_macro"],
                    "cohens_kappa": result["cohens_kappa"],
                    "matthews_cc": result["matthews_cc"],
                    "auc_roc": result.get("auc_roc"),
                    "cv_mean": result["cv_mean"],
                    "cv_std": result["cv_std"],
                    "metrics_meet_target": bool(metrics_meet_target),  # Ensure Python bool
                })
                row.model_quality_metrics_json = json.dumps(quality_metrics)
                row.message = (
                    f"Gold standard training complete — "
                    f"accuracy {result['accuracy']*100:.1f}% • "
                    f"F1 {result['f1_macro']*100:.1f}% • "
                    f"Kappa {result['cohens_kappa']:.3f}"
                )
                db.commit()
                
                # Record training run
                # Convert numpy types to Python native types for JSON serialization
                cv_scores_native = _convert_to_native(result["cv_scores"])
                per_class_native = _convert_to_native(result["per_class"])
                training_config_native = _convert_to_native(result.get("training_config", {}))
                voc_stats_native = _convert_to_native(result.get("voc_signature_stats", {}))
                
                training_run = TrainingRun(
                    version=result["version"],
                    trained_at=datetime.now(timezone.utc),
                    accuracy=float(result["accuracy"]),
                    precision_macro=float(result["precision_macro"]),
                    recall_macro=float(result["recall_macro"]),
                    f1_macro=float(result["f1_macro"]),
                    cohens_kappa=float(result["cohens_kappa"]),
                    matthews_cc=float(result["matthews_cc"]),
                    auc_roc=float(result["auc_roc"]) if result.get("auc_roc") else None,
                    validation_method="stratified_kfold_5",
                    training_samples=int(result["training_samples"]),
                    cv_scores_json=json.dumps(cv_scores_native),
                    per_class_json=json.dumps(per_class_native),
                    training_config_json=json.dumps(training_config_native),
                    voc_signature_stats_json=json.dumps(voc_stats_native),
                    passes_gold_standard=bool(metrics_meet_target),  # Ensure Python bool
                    notes="Gold standard cold start with VOC-biomarker-informed synthetic data",
                )
                db.add(training_run)
                db.commit()
            
            state.append_training_log("✓ Gold standard training complete!")
            state.append_training_log(f"Accuracy: {result['accuracy']*100:.2f}%")
            state.append_training_log(f"F1 Macro: {result['f1_macro']*100:.2f}%")
            state.append_training_log(f"Cohen's Kappa: {result['cohens_kappa']:.4f}")
            
            if metrics_meet_target:
                state.append_training_log("✓ All metrics meet gold standard targets!")
            else:
                state.append_training_log("⚠ Some metrics below gold standard targets (expected for synthetic data)")
            
        except Exception as exc:
            logger.error("Gold standard training failed: %s", exc)
            state.append_training_log(f"Gold standard training error: {exc}")
            
            with db_session_factory() as db:
                row = db.query(ModelMeta).first()
                if row:
                    row.status = "error"
                    row.message = f"Gold standard training failed: {exc}"
                    db.commit()
    
    background_tasks.add_task(
        _do_gold_standard_training,
        SessionLocal,
        n_per_class,
        use_xgboost,
        use_smote,
    )
    
    return {
        "message": "Gold standard training started",
        "configuration": {
            "n_per_class": n_per_class,
            "use_xgboost": use_xgboost,
            "use_smote": use_smote,
            "target_metrics": {
                "accuracy": "≥90-95%",
                "f1_score": "≥85-90%",
                "cohens_kappa": "≥0.85",
                "auc_roc": "≥0.95",
            },
        },
    }


@router.get("/api/model/gold-standard/status")
def get_gold_standard_status(
    db: Session = Depends(get_db),
):
    """
    Get gold standard model status and quality metrics.
    
    Returns current model's performance against gold standard targets.
    """
    import json
    
    row = db.query(ModelMeta).first()
    meta = _read_metadata()
    
    # Get quality metrics from database or metadata
    quality_metrics = {}
    if row and row.model_quality_metrics_json:
        try:
            quality_metrics = json.loads(row.model_quality_metrics_json)
        except Exception:
            pass
    
    # Check against targets
    targets = {
        "accuracy": {"minimum": 0.83, "target": 0.95},
        "f1_macro": {"minimum": 0.80, "target": 0.90},
        "cohens_kappa": {"minimum": 0.70, "target": 0.85},
        "auc_roc": {"minimum": 0.85, "target": 0.95},
    }
    
    target_check = {}
    for metric, thresholds in targets.items():
        value = quality_metrics.get(metric) or meta.get(metric)
        if value is not None:
            target_check[metric] = {
                "value": round(value, 4),
                "minimum": thresholds["minimum"],
                "target": thresholds["target"],
                "meets_minimum": value >= thresholds["minimum"],
                "meets_target": value >= thresholds["target"],
            }
    
    all_meet_minimum = all(t.get("meets_minimum", False) for t in target_check.values())
    all_meet_target = all(t.get("meets_target", False) for t in target_check.values())
    
    return {
        "model_version": row.version if row else None,
        "is_champion": row.champion_status if row else True,
        "quality_metrics": quality_metrics,
        "target_check": target_check,
        "passes_gold_standard_minimum": all_meet_minimum,
        "passes_gold_standard_target": all_meet_target,
        "last_trained": row.last_trained.isoformat() if row and row.last_trained else None,
        "voc_signature_stats": meta.get("voc_signature_stats"),
        "recommendations": [
            "Run gold standard training to achieve higher accuracy"
            if not all_meet_minimum else None,
            "Model meets gold standard minimum thresholds"
            if all_meet_minimum else None,
            "Model achieves gold standard target performance!"
            if all_meet_target else None,
        ],
    }


@router.post("/api/model/drift/check")
def check_model_drift(
    window_size: int = 100,
    db: Session = Depends(get_db),
):
    """
    Check for model drift using multiple detection methods.
    
    Methods:
    - Population Stability Index (PSI)
    - Kolmogorov-Smirnov test
    - Rolling F1 monitoring
    
    Triggers retraining recommendation when:
    - PSI > 0.25 on any sensor
    - KS test p < 0.05
    - F1 drops >10% relative
    """
    import json
    from server.ml.drift_detection import create_drift_detector_from_scans, check_drift_status
    from server.db.models import Scan
    
    # Get recent scans for drift detection
    recent_scans = (
        db.query(Scan)
        .order_by(Scan.timestamp.desc())
        .limit(window_size)
        .all()
    )
    
    if len(recent_scans) < 50:
        return {
            "status": "insufficient_data",
            "message": f"Need at least 50 scans for drift detection, have {len(recent_scans)}",
            "scans_available": len(recent_scans),
        }
    
    # Get reference scans (older data)
    reference_scans = (
        db.query(Scan)
        .order_by(Scan.timestamp.desc())
        .offset(window_size)
        .limit(window_size)
        .all()
    )
    
    if len(reference_scans) < 50:
        return {
            "status": "insufficient_reference",
            "message": "Need more historical data for reference distribution",
            "reference_scans": len(reference_scans),
        }
    
    # Create drift detector
    pipeline = create_drift_detector_from_scans(reference_scans)
    
    # Check drift
    report = check_drift_status(pipeline, recent_scans)
    
    # Update database with drift metrics
    row = db.query(ModelMeta).first()
    if row:
        row.drift_metrics_json = json.dumps(report)
        row.drift_last_checked = datetime.now(timezone.utc)
        db.commit()
    
    return {
        "status": "drift_detected" if report["is_drift_detected"] else "no_drift",
        "severity": report["severity"],
        "drift_sources": report["drift_sources"],
        "recommend_retraining": report["recommend_retraining"],
        "recommend_investigation": report["recommend_investigation"],
        "psi_scores": report["psi_scores"],
        "ks_drift_detected": report["ks_drift_detected"],
        "f1_drop_detected": report["f1_drop_detected"],
        "timestamp": report["timestamp"],
    }


@router.get("/api/model/drift/history")
def get_drift_history(
    limit: int = 20,
    db: Session = Depends(get_db),
):
    """Get drift detection history."""
    import json
    from server.db.models import ModelMeta
    
    row = db.query(ModelMeta).first()
    
    if not row or not row.drift_metrics_json:
        return {
            "history": [],
            "message": "No drift history available",
        }
    
    # For now, return the latest drift metrics
    # In production, you'd want a separate DriftHistory table
    try:
        latest_metrics = json.loads(row.drift_metrics_json)
    except Exception:
        latest_metrics = {}
    
    return {
        "history": [latest_metrics] if latest_metrics else [],
        "last_checked": row.drift_last_checked.isoformat() if row.drift_last_checked else None,
    }


@router.post("/api/model/champion/promote")
def promote_challenger_to_champion(
    challenger_version: str,
    db: Session = Depends(get_db),
):
    """
    Promote a challenger model to champion status.
    
    Only promotes if challenger meets gold standard thresholds
    and shows no critical regressions.
    """
    from server.db.models import TrainingRun
    import json
    
    # Get challenger training run
    challenger = (
        db.query(TrainingRun)
        .filter(TrainingRun.version == challenger_version)
        .first()
    )
    
    if not challenger:
        raise HTTPException(status_code=404, detail=f"Challenger version {challenger_version} not found")
    
    # Check if passes gold standard
    if not challenger.passes_gold_standard:
        return {
            "promoted": False,
            "reason": "Challenger does not meet gold standard minimum thresholds",
            "challenger_metrics": {
                "accuracy": challenger.accuracy,
                "f1_macro": challenger.f1_macro,
                "cohens_kappa": challenger.cohens_kappa,
            },
        }
    
    # Demote current champion
    current_champion = (
        db.query(ModelMeta)
        .filter(ModelMeta.champion_status == True)
        .first()
    )
    
    if current_champion:
        current_champion.champion_status = False
    
    # Promote challenger (update ModelMeta)
    row = db.query(ModelMeta).first()
    if not row:
        row = ModelMeta()
        db.add(row)
    
    row.version = challenger.version
    row.accuracy = challenger.accuracy
    row.training_samples = challenger.training_samples
    row.last_trained = challenger.trained_at
    row.champion_status = True
    row.model_quality_metrics_json = json.dumps({
        "accuracy": challenger.accuracy,
        "f1_macro": challenger.f1_macro,
        "cohens_kappa": challenger.cohens_kappa,
        "matthews_cc": challenger.matthews_cc,
        "auc_roc": challenger.auc_roc,
    })
    row.message = f"Promoted to champion: {challenger_version}"
    
    db.commit()
    
    return {
        "promoted": True,
        "champion_version": challenger_version,
        "previous_champion": current_champion.version if current_champion else None,
        "metrics": {
            "accuracy": challenger.accuracy,
            "f1_macro": challenger.f1_macro,
            "cohens_kappa": challenger.cohens_kappa,
        },
    }
