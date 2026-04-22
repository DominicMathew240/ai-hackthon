"""
FastAPI application entry point.

Start with:
  uvicorn server.main:app --reload --port 8000
  (from the project root: /Users/.../senseByTuai)
"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

# Load environment variables early so routers and config can read them
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except Exception:
    # dotenv is optional in some environments; fall back silently if unavailable
    pass
from sqlalchemy import inspect, text

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from server.db.database import Base, SessionLocal, engine
from server.db.models import ModelMeta
from server import state

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s  %(name)s  %(message)s",
)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Create all tables
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables ready")

    # Lightweight migration: ensure new optional columns exist on the `scans` table.
    try:
        inspector = inspect(engine)
        cols = [c["name"] for c in inspector.get_columns("scans")]
        with engine.connect() as conn:
            if "baseline_json" not in cols:
                logger.info("Adding missing column scans.baseline_json")
                conn.execute(text('ALTER TABLE scans ADD COLUMN baseline_json TEXT'))
            if "baseline_last_captured" not in cols:
                logger.info("Adding missing column scans.baseline_last_captured")
                conn.execute(text('ALTER TABLE scans ADD COLUMN baseline_last_captured DATETIME'))
            if "image_data" not in cols:
                logger.info("Adding missing column scans.image_data")
                conn.execute(text('ALTER TABLE scans ADD COLUMN image_data TEXT'))
            if "image_file" not in cols:
                logger.info("Adding missing column scans.image_file")
                conn.execute(text('ALTER TABLE scans ADD COLUMN image_file VARCHAR(255)'))
            if "project_name" not in cols:
                logger.info("Adding missing column scans.project_name")
                conn.execute(text('ALTER TABLE scans ADD COLUMN project_name VARCHAR(100)'))
            if "location_name" not in cols:
                logger.info("Adding missing column scans.location_name")
                conn.execute(text('ALTER TABLE scans ADD COLUMN location_name VARCHAR(150)'))
            if "latitude" not in cols:
                logger.info("Adding missing column scans.latitude")
                conn.execute(text('ALTER TABLE scans ADD COLUMN latitude FLOAT'))
            if "longitude" not in cols:
                logger.info("Adding missing column scans.longitude")
                conn.execute(text('ALTER TABLE scans ADD COLUMN longitude FLOAT'))
            if "source" not in cols:
                logger.info("Adding missing column scans.source")
                conn.execute(text('ALTER TABLE scans ADD COLUMN source VARCHAR(20)'))
            if "pressure" not in cols:
                logger.info("Adding missing column scans.pressure")
                conn.execute(text('ALTER TABLE scans ADD COLUMN pressure FLOAT'))
            if "crop_label" not in cols:
                logger.info("Adding missing column scans.crop_label")
                conn.execute(text('ALTER TABLE scans ADD COLUMN crop_label VARCHAR(150)'))
            if "reading_context" not in cols:
                logger.info("Adding missing column scans.reading_context")
                conn.execute(text('ALTER TABLE scans ADD COLUMN reading_context VARCHAR(32)'))
            if "sensor_history" not in cols:
                logger.info("Adding missing column scans.sensor_history")
                conn.execute(text('ALTER TABLE scans ADD COLUMN sensor_history TEXT'))
            if "harvest_status" not in cols:
                logger.info("Adding missing column scans.harvest_status")
                conn.execute(text('ALTER TABLE scans ADD COLUMN harvest_status VARCHAR(32)'))
            # Label review system columns
            if "label_review_status" not in cols:
                logger.info("Adding missing column scans.label_review_status")
                conn.execute(text('ALTER TABLE scans ADD COLUMN label_review_status VARCHAR(20)'))
            if "ai_suggested_label" not in cols:
                logger.info("Adding missing column scans.ai_suggested_label")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_suggested_label VARCHAR(100)'))
            if "ai_confidence" not in cols:
                logger.info("Adding missing column scans.ai_confidence")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_confidence FLOAT'))
            if "ai_reasoning" not in cols:
                logger.info("Adding missing column scans.ai_reasoning")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_reasoning TEXT'))
            if "ai_used_image" not in cols:
                logger.info("Adding missing column scans.ai_used_image")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_used_image VARCHAR(10)'))
            if "ai_visual_analysis" not in cols:
                logger.info("Adding missing column scans.ai_visual_analysis")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_visual_analysis TEXT'))
            if "ai_thought_process" not in cols:
                logger.info("Adding missing column scans.ai_thought_process")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_thought_process TEXT'))
            if "ai_detected_crop_type" not in cols:
                logger.info("Adding missing column scans.ai_detected_crop_type")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_detected_crop_type VARCHAR(100)'))
            if "ai_detection_confidence" not in cols:
                logger.info("Adding missing column scans.ai_detection_confidence")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_detection_confidence FLOAT'))
            if "visual_detection_failed" not in cols:
                logger.info("Adding missing column scans.visual_detection_failed")
                conn.execute(text('ALTER TABLE scans ADD COLUMN visual_detection_failed INTEGER'))
            if "ai_analysis_started_at" not in cols:
                logger.info("Adding missing column scans.ai_analysis_started_at")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_analysis_started_at DATETIME'))
            if "ai_analysis_completed_at" not in cols:
                logger.info("Adding missing column scans.ai_analysis_completed_at")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_analysis_completed_at DATETIME'))
            if "ai_analysis_duration_ms" not in cols:
                logger.info("Adding missing column scans.ai_analysis_duration_ms")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_analysis_duration_ms INTEGER'))
            if "ai_used_knowledge_base" not in cols:
                logger.info("Adding missing column scans.ai_used_knowledge_base")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_used_knowledge_base BOOLEAN DEFAULT 1'))
            if "ai_used_reference_images" not in cols:
                logger.info("Adding missing column scans.ai_used_reference_images")
                conn.execute(text('ALTER TABLE scans ADD COLUMN ai_used_reference_images BOOLEAN DEFAULT 0'))
            if "user_corrected_label" not in cols:
                logger.info("Adding missing column scans.user_corrected_label")
                conn.execute(text('ALTER TABLE scans ADD COLUMN user_corrected_label VARCHAR(100)'))
            if "correction_type" not in cols:
                logger.info("Adding missing column scans.correction_type")
                conn.execute(text('ALTER TABLE scans ADD COLUMN correction_type VARCHAR(20)'))
            if "raw_ai_suggestion" not in cols:
                logger.info("Adding missing column scans.raw_ai_suggestion")
                conn.execute(text('ALTER TABLE scans ADD COLUMN raw_ai_suggestion TEXT'))
            if "dataset_status" not in cols:
                logger.info("Adding missing column scans.dataset_status")
                conn.execute(text('ALTER TABLE scans ADD COLUMN dataset_status VARCHAR(20)'))
            if "label_reviewed_at" not in cols:
                logger.info("Adding missing column scans.label_reviewed_at")
                conn.execute(text('ALTER TABLE scans ADD COLUMN label_reviewed_at DATETIME'))
            if "label_reviewed_by" not in cols:
                logger.info("Adding missing column scans.label_reviewed_by")
                conn.execute(text('ALTER TABLE scans ADD COLUMN label_reviewed_by VARCHAR(100)'))
            if "label_review_notes" not in cols:
                logger.info("Adding missing column scans.label_review_notes")
                conn.execute(text('ALTER TABLE scans ADD COLUMN label_review_notes TEXT'))
            if "user_identified_crop" not in cols:
                logger.info("Adding missing column scans.user_identified_crop")
                conn.execute(text('ALTER TABLE scans ADD COLUMN user_identified_crop VARCHAR(100)'))
            if "crop_selection_coords" not in cols:
                logger.info("Adding missing column scans.crop_selection_coords")
                conn.execute(text('ALTER TABLE scans ADD COLUMN crop_selection_coords TEXT'))
            if "image_context" not in cols:
                logger.info("Adding missing column scans.image_context")
                conn.execute(text('ALTER TABLE scans ADD COLUMN image_context TEXT'))
            # Ensemble learning columns
            if "consensus_label" not in cols:
                logger.info("Adding missing column scans.consensus_label")
                conn.execute(text('ALTER TABLE scans ADD COLUMN consensus_label VARCHAR(100)'))
            if "consensus_confidence" not in cols:
                logger.info("Adding missing column scans.consensus_confidence")
                conn.execute(text('ALTER TABLE scans ADD COLUMN consensus_confidence FLOAT'))
            if "reviewer_count" not in cols:
                logger.info("Adding missing column scans.reviewer_count")
                conn.execute(text('ALTER TABLE scans ADD COLUMN reviewer_count INTEGER DEFAULT 0'))
            if "use_thinking_mode" not in cols:
                logger.info("Adding missing column scans.use_thinking_mode")
                conn.execute(text('ALTER TABLE scans ADD COLUMN use_thinking_mode BOOLEAN DEFAULT 1'))
            if "baseline_name" not in cols:
                logger.info("Adding missing column scans.baseline_name")
                conn.execute(text('ALTER TABLE scans ADD COLUMN baseline_name VARCHAR(100)'))
    except Exception as exc:
        logger.debug("DB migration check failed or not required: %s", exc)

    # Lightweight migration: ensure optional columns exist on `baselines`.
    try:
        inspector = inspect(engine)
        baseline_cols = [c["name"] for c in inspector.get_columns("baselines")]
        with engine.connect() as conn:
            if "temperature" not in baseline_cols:
                logger.info("Adding missing column baselines.temperature")
                conn.execute(text('ALTER TABLE baselines ADD COLUMN temperature FLOAT'))
            if "humidity" not in baseline_cols:
                logger.info("Adding missing column baselines.humidity")
                conn.execute(text('ALTER TABLE baselines ADD COLUMN humidity FLOAT'))
            conn.commit()
    except Exception as exc:
        logger.debug("Baselines migration check failed or not required: %s", exc)

    # Lightweight migration: ensure optional columns exist on `sensor_readings`.
    try:
        inspector = inspect(engine)
        cols = [c["name"] for c in inspector.get_columns("sensor_readings")]
        with engine.connect() as conn:
            if "pressure" not in cols:
                logger.info("Adding missing column sensor_readings.pressure")
                conn.execute(text('ALTER TABLE sensor_readings ADD COLUMN pressure FLOAT'))
    except Exception as exc:
        logger.debug("Sensor readings migration check failed or not required: %s", exc)

    # 2. Ensure model_meta has at least one row
    with SessionLocal() as db:
        if not db.query(ModelMeta).first():
            db.add(ModelMeta(status="idle", message="No model trained yet"))
            db.commit()

    # 3. Bootstrap ML model if none exists
    from pathlib import Path
    models_dir = Path(__file__).parent / "data" / "models"
    ensemble_path = models_dir / "ensemble.joblib"

    if not ensemble_path.exists():
        logger.info("No model found — running cold-start training (one-time)…")
        try:
            from server.ml.cold_start import run_cold_start
            meta = await asyncio.to_thread(run_cold_start)
            with SessionLocal() as db:
                from datetime import datetime, timezone
                row = db.query(ModelMeta).first()
                row.version = meta["version"]
                row.accuracy = meta["accuracy"]
                row.training_samples = meta["training_samples"]
                row.status = "done"
                row.message = (
                    f"Cold-start complete — "
                    f"acc {meta['accuracy']*100:.1f}% on synthetic data"
                )
                row.last_trained = datetime.now(timezone.utc)
                db.commit()
            logger.info("Cold-start model ready (v%s)", meta["version"])
        except Exception as exc:
            logger.error("Cold-start failed: %s", exc)

    # 4. Ensure knowledge base defaults exist on disk
    ensure_defaults()

    # 5. Load model into memory
    from server.ml.inference import load_model
    load_model()

    # 6. Initialise bridge restart event and start bridge
    state.bridge_restart_event = asyncio.Event()
    bridge_task = asyncio.create_task(
        _run_bridge_forever(), name="hardware_bridge"
    )
    logger.info("Hardware bridge started (simulation mode)")

    yield

    # Shutdown
    bridge_task.cancel()
    try:
        await bridge_task
    except asyncio.CancelledError:
        pass
    logger.info("Bridge stopped")


async def _run_bridge_forever():
    from server.hardware.bridge import run_bridge

    await run_bridge(SessionLocal)


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SenseByTUAI Backend",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS origins can be driven by the ALLOW_ORIGINS env var (comma-separated).
# If unset, fall back to localhost dev origins.
allow_origins_env = os.getenv('ALLOW_ORIGINS')
if allow_origins_env:
    allow_origins = [o.strip() for o in allow_origins_env.split(',') if o.strip()]
else:
    allow_origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Serve scan images from disk
media_dir = Path(__file__).parent / "data" / "images"
media_dir.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(media_dir)), name="media")

# ── Routers ───────────────────────────────────────────────────────────────────

from server.routers.sensors import router as sensors_router
from server.routers.scans import router as scans_router
from server.routers.ml import router as ml_router
from server.routers.baselines import router as baselines_router
from server.routers.chat import router as chat_router
from server.routers.clustering import router as clustering_router
from server.routers.knowledge_base import router as kb_router, ensure_defaults
from server.routers.reviewers import router as reviewers_router

app.include_router(sensors_router)
app.include_router(scans_router)
app.include_router(ml_router)
app.include_router(baselines_router)
app.include_router(chat_router)
app.include_router(clustering_router)
app.include_router(kb_router)
app.include_router(reviewers_router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    # Log validation errors so clients returning 422 can be diagnosed from server logs
    try:
        logger.warning("Request validation failed: %s %s - errors: %s", request.method, request.url, exc.errors())
    except Exception:
        logger.warning("Request validation failed (could not format errors)")
    return await request_validation_exception_handler(request, exc)


@app.get("/api/health")
def health():
    return {"status": "ok"}


# =========================================================================================
# CLOUD RUN ARCHITECTURE: REACT SPA FALLBACK
# =========================================================================================
# Instead of deploying the frontend and backend on separate servers, we use a monolithic 
# Cloud Run container. During the Docker build, the React frontend is compiled to the `dist/` 
# directory. FastAPI then intercepts all non-API routes and serves the static files.
# This ensures zero CORS issues and a single, unified deployment scaling seamlessly.
# =========================================================================================
from fastapi.responses import FileResponse
from fastapi import HTTPException
from pathlib import Path

dist_dir = Path("dist")

@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    # Don't handle API paths
    if full_path.startswith("api/") or full_path.startswith("media/"):
        raise HTTPException(status_code=404, detail="Not Found")
    
    file_path = dist_dir / full_path
    if file_path.exists() and file_path.is_file():
        return FileResponse(str(file_path))
    
    index_file = dist_dir / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    
    raise HTTPException(status_code=404, detail="Not Found")
