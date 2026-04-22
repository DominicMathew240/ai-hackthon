"""
Knowledge Base management for AI Vision (llava) and Sensor Fusion (qwen3-coder).

Provides file-backed storage for editable prompts and reference images.
"""
import logging
import os
import re
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/knowledge-base", tags=["knowledge-base"])

# Paths
KB_DIR = Path(__file__).parent.parent / "data" / "knowledge_base"
REF_IMAGES_DIR = KB_DIR / "reference_images"
VISION_KB_PATH = KB_DIR / "vision_kb.txt"
FUSION_KB_PATH = KB_DIR / "fusion_kb.txt"

KB_DIR.mkdir(parents=True, exist_ok=True)
REF_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_SIZE = 5 * 1024 * 1024  # 5 MB


def _knowledge_base_editor_enabled() -> bool:
    return os.getenv("ENABLE_KNOWLEDGE_BASE_EDITOR", "false").strip().lower() in {"1", "true", "yes", "on"}


def _require_knowledge_base_editor_enabled() -> None:
    if not _knowledge_base_editor_enabled():
        raise HTTPException(status_code=403, detail="Knowledge base editing is disabled")

# Default knowledge bases (mirroring label_suggestion.py defaults)
DEFAULT_VISION_KB = """AGRICULTURAL VISION ANALYSIS KNOWLEDGE BASE
============================================

You are an expert in agricultural crop and fruit visual inspection. Your ONLY job is to analyze crops, fruits, vegetables, and plant material.

COMMON VISUAL INDICATORS BY CONDITION:

Healthy:
- Uniform, vibrant color appropriate for the species and ripeness stage
- Intact skin/peel without cracks, bruises, or lesions
- Firm texture, no soft spots or wrinkles
- No visible mold, fungal growth, or bacterial ooze
- Fresh appearance, no dehydration or shriveling

Fungal Blight:
- Visible mold patches (white, gray, green, or black fuzz)
- Dark necrotic spots with defined margins
- Powdery or downy mildew coatings
- Stem-end rot or calyx infections
- Lesions that may spread across the surface

Fermentation Rot:
- Soft, mushy, or water-soaked tissue
- Sunken lesions with a sour or alcoholic odor
- Skin ruptures or splits where internal decay is visible
- Discolored flesh (brown, black, or translucent)
- May show bacterial ooze or slimy texture

Harvest Shock / Bruising:
- Impact wounds, indentations, or compression damage
- Brown or black bruising under the skin
- Skin breaks from mechanical handling
- Localized discoloration around damaged areas
- Fruit may still be firm except at bruise sites

CRITICAL INSTRUCTIONS:
- If electronic devices, wires, sensors, circuit boards, or e-nose equipment are visible, COMPLETELY IGNORE them.
- Focus exclusively on agricultural subjects: crops, fruits, vegetables, leaves, stems, soil, or plants.
- If no agricultural subject is visible, clearly state that no crop or fruit is present.
- When analyzing a cropped region, assume the region contains the crop of interest.
"""

DEFAULT_FUSION_KB = """SENSOR-VISION FUSION KNOWLEDGE BASE
====================================

ENHANCED VOC/CHEMICAL INTERPRETATION:

Ethylene (C₂H₄):
- Primary marker for ripening and mechanical damage
- MQ-2 detects combustible gases including ethylene
- Post-harvest stress: MQ-2 > 40 ppm indicates accelerated respiration/ethylene surge

Ethanol (C₂H₅OH):
- Primary marker for anaerobic respiration and bacterial fermentation
- MQ-3 is the "breathalyzer" sensor for plants
- > 25 ppm: early fermentation | > 50 ppm: active rot | > 150 ppm: advanced decay

Broad VOCs / Ammonia:
- Primary marker for fungal/bacterial colonization and protein decomposition
- MQ-135 detects complex VOCs and ammonia
- > 60 ppm: elevated | > 100 ppm: likely infection | > 300 ppm: severe decay/fertilizer anomaly

CROP-SPECIFIC PATTERNS:

Palm Oil FFB (Fresh Fruit Bunch):
- In-soil + MQ-2 > 40 ppm + normal MQ-3/MQ-135 = waterlogging / soil anaerobiosis
- Harvested + MQ-2 > 40 ppm + normal MQ-3/MQ-135 = harvest shock / bruising (process immediately)
- Harvested + MQ-3 > 25 ppm = active fermentation (spoiling)
- Harvested + MQ-135 > 60 ppm = advanced rot / pathogen infection

Tropical Fruits (Mango, Durian, Rambutan, Mangosteen):
- High MQ-2 after harvest = ethylene surge from ripening or bruising
- MQ-3 spike = over-ripeness or internal breakdown
- MQ-135 elevation = fungal rot or stem-end decay

Leafy Vegetables (Lettuce, Spinach, Kangkung):
- MQ-3 > 50 ppm = bacterial soft rot (especially in high humidity)
- MQ-135 > 100 ppm = fungal decay or downy mildew
- Visual wilting + normal MQ = dehydration, not disease

Solanaceae (Tomato, Chili, Eggplant):
- MQ-135 elevation relative to baseline = fungal blight or viral stress
- MQ-3 spike = bacterial canker or fermentation in damaged fruit
- Visible mold on skin strongly correlates with MQ-135 > 80 ppm

FUSION PRINCIPLES:
- Sensor and visual evidence should corroborate each other
- When visual shows mold/fungal growth but MQ-135 is low, trust the visual (early infection)
- When MQ-3 is very high but visual looks normal, suspect internal rot not yet visible externally
- Harvest status is CRITICAL for interpreting MQ-2 spikes
- Confidence should be higher when both sensor and visual evidence agree
"""


def ensure_defaults() -> None:
    """Write default KB files if they don't already exist."""
    if not VISION_KB_PATH.exists():
        VISION_KB_PATH.write_text(DEFAULT_VISION_KB, encoding="utf-8")
        logger.info("Created default vision knowledge base at %s", VISION_KB_PATH)
    if not FUSION_KB_PATH.exists():
        FUSION_KB_PATH.write_text(DEFAULT_FUSION_KB, encoding="utf-8")
        logger.info("Created default fusion knowledge base at %s", FUSION_KB_PATH)


def load_vision_kb() -> str:
    ensure_defaults()
    try:
        return VISION_KB_PATH.read_text(encoding="utf-8")
    except Exception:
        logger.exception("Failed to read vision_kb.txt, using fallback")
        return DEFAULT_VISION_KB


def load_fusion_kb() -> str:
    ensure_defaults()
    try:
        return FUSION_KB_PATH.read_text(encoding="utf-8")
    except Exception:
        logger.exception("Failed to read fusion_kb.txt, using fallback")
        return DEFAULT_FUSION_KB


def _sanitize_filename(name: str) -> str:
    """Strip path traversal and weird characters from uploaded filenames."""
    base = Path(name).name
    # Remove anything that isn't alphanumeric, dot, dash, or underscore
    base = re.sub(r"[^\w\.-]", "_", base)
    if not base or base.startswith("."):
        base = f"ref_{base}"
    return base


class KnowledgeBaseUpdate(BaseModel):
    vision_kb: Optional[str] = None
    fusion_kb: Optional[str] = None


class ReferenceImageOut(BaseModel):
    name: str
    url: str


class KnowledgeBaseOut(BaseModel):
    vision_kb: str
    fusion_kb: str
    reference_images: List[ReferenceImageOut]


@router.get("")
def get_knowledge_base() -> KnowledgeBaseOut:
    """Return current knowledge base text and reference image list."""
    vision_kb = load_vision_kb()
    fusion_kb = load_fusion_kb()

    images: List[ReferenceImageOut] = []
    if REF_IMAGES_DIR.exists():
        for f in sorted(REF_IMAGES_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if f.is_file() and f.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                images.append(ReferenceImageOut(name=f.name, url=f"/api/knowledge-base/reference-images/{f.name}"))

    return KnowledgeBaseOut(vision_kb=vision_kb, fusion_kb=fusion_kb, reference_images=images)


@router.get("/reference-images/{filename}")
def serve_reference_image(filename: str):
    """Serve a reference image file directly."""
    safe = _sanitize_filename(filename)
    target = REF_IMAGES_DIR / safe
    try:
        resolved = target.resolve()
        if not str(resolved).startswith(str(REF_IMAGES_DIR.resolve())):
            raise HTTPException(status_code=400, detail="Invalid filename")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not resolved.exists():
        raise HTTPException(status_code=404, detail="Image not found")

    return FileResponse(resolved)


@router.post("")
def update_knowledge_base(body: KnowledgeBaseUpdate) -> dict:
    """Update one or both knowledge base text files."""
    _require_knowledge_base_editor_enabled()
    if body.vision_kb is not None:
        VISION_KB_PATH.write_text(body.vision_kb, encoding="utf-8")
        logger.info("Updated vision knowledge base")
    if body.fusion_kb is not None:
        FUSION_KB_PATH.write_text(body.fusion_kb, encoding="utf-8")
        logger.info("Updated fusion knowledge base")
    return {"success": True}


@router.post("/reference-images")
async def upload_reference_image(file: UploadFile = File(...)) -> dict:
    """Upload a new reference image for the vision model."""
    _require_knowledge_base_editor_enabled()
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    safe_name = _sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(ALLOWED_IMAGE_EXTENSIONS)}"
        )

    contents = await file.read()
    if len(contents) > MAX_IMAGE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 5 MB)")

    dest = REF_IMAGES_DIR / safe_name
    counter = 1
    stem = Path(safe_name).stem
    while dest.exists():
        dest = REF_IMAGES_DIR / f"{stem}_{counter}{ext}"
        counter += 1

    try:
        dest.write_bytes(contents)
    except Exception as exc:
        logger.exception("Failed to save reference image")
        raise HTTPException(status_code=500, detail="Failed to save image") from exc

    return {
        "success": True,
        "name": dest.name,
        "url": f"/api/knowledge-base/reference-images/{dest.name}",
    }


@router.delete("/reference-images/{filename}")
def delete_reference_image(filename: str) -> dict:
    """Delete a reference image by filename."""
    _require_knowledge_base_editor_enabled()
    safe = _sanitize_filename(filename)
    target = REF_IMAGES_DIR / safe
    # Resolve to prevent any traversal
    try:
        resolved = target.resolve()
        if not str(resolved).startswith(str(REF_IMAGES_DIR.resolve())):
            raise HTTPException(status_code=400, detail="Invalid filename")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not resolved.exists():
        raise HTTPException(status_code=404, detail="Image not found")

    try:
        resolved.unlink()
    except Exception as exc:
        logger.exception("Failed to delete reference image")
        raise HTTPException(status_code=500, detail="Failed to delete image") from exc

    return {"success": True, "deleted": safe}


def auto_update_fusion_kb_with_review(crop: str, mq2: float, mq3: float, mq135: float, final_label: str, action: str):
    """Automatically append a reviewed VOC pattern to the fusion knowledge base."""
    kb_text = load_fusion_kb()
    header = "\n\n═══════════════════════════════════════════════════════════════════════════════\n"
    header += "SECTION 6: AUTO-LEARNED FROM REVIEW DATA\n"
    header += "═══════════════════════════════════════════════════════════════════════════════\n\n"
    
    if "SECTION 6: AUTO-LEARNED FROM REVIEW DATA" not in kb_text:
        kb_text += header
        
    entry = f"- [Reviewed Pattern] Crop: {crop or 'Unknown'}, MQ-2: {mq2:.1f}, MQ-3: {mq3:.1f}, MQ-135: {mq135:.1f} -> Confirmed Label: {final_label} (Action: {action})\n"
    
    # Don't add if the exact line already exists
    if entry.strip() not in kb_text:
        kb_text += entry
        FUSION_KB_PATH.write_text(kb_text, encoding="utf-8")
        logger.info("Automatically appended new reviewed pattern to fusion knowledge base.")
