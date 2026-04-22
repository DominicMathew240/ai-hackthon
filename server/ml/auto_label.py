"""
Crop-aware auto-labeling for harvested produce.

Uses crop-specific rules and MQ sensor patterns to infer labels.
Based on VOC signatures documented in chat.py CSTO system prompt.

Baseline note: scan.mq2/mq3/mq135 stored in the DB are already
baseline-corrected (raw - baseline). When baseline_json is present on
a scan object, infer_label_from_scan sets baseline_applied=True so
crop-specific functions can use tighter thresholds that mirror the
original inference.py guards.
"""
import json
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class LabelResult:
    label: str
    confidence: float
    reason: str
    crop_specific: bool


# Crop-specific thresholds
PALM_OIL_THRESHOLDS = {
    "harvested": {
        "mq2_high": 40,      # Ethylene surge threshold
        "mq3_normal": 25,    # No fermentation
        "mq135_normal": 60,  # No decay
        "mq3_fermentation": 25,   # Active fermentation
        "mq135_infection": 60,    # Pathogen colonization
    },
    "in_soil": {
        "mq2_high": 40,      # Soil anaerobiosis
        "mq3_rot": 50,       # Bacterial heart rot
    }
}

GENERIC_THRESHOLDS = {
    "mq3_fermentation": 100,
    "mq135_fungal": 200,
    "mq135_bacterial": 150,
}


def _is_zero_reading(mq2: float, mq3: float, mq135: float) -> bool:
    """Check if readings are effectively zero (calibration/error)."""
    return mq2 < 1 and mq3 < 1 and mq135 < 1


def _is_palm_oil(crop_label: Optional[str]) -> bool:
    """Check if crop is Palm Oil FFB."""
    if not crop_label:
        return False
    crop_lower = crop_label.lower()
    return any(kw in crop_lower for kw in ["palm", "oil palm", "ffb"])


def _is_mango(crop_label: Optional[str]) -> bool:
    """Check if crop is Mango."""
    if not crop_label:
        return False
    return "mango" in crop_label.strip().lower()


def _get_effective_crop_label(scan) -> Optional[str]:
    """
    Get the effective crop label for a scan.
    
    Priority:
    1. user_identified_crop (manual correction)
    2. crop_label (user-specified during scan)
    3. ai_detected_crop_type (AI vision detection)
    
    Returns the most reliable crop label available.
    """
    # Priority 1: User manually identified crop (highest trust)
    user_identified = getattr(scan, 'user_identified_crop', None)
    if user_identified:
        return user_identified
    
    # Priority 2: User-specified crop label during scan
    crop_label = getattr(scan, 'crop_label', None)
    if crop_label:
        return crop_label
    
    # Priority 3: AI detected crop type (lowest trust - may be wrong)
    ai_detected = getattr(scan, 'ai_detected_crop_type', None)
    if ai_detected:
        return ai_detected
    
    return None


# Mango-specific thresholds — mirrors inference.py _mango_rule_based_result
# Two sets: tighter when values are already baseline-corrected, looser when raw.
MANGO_THRESHOLDS = {
    "corrected": {  # baseline_applied=True
        "fungal_mq135": 80.0,
        "fungal_mq3": 20.0,
        "fungal_mq2": 20.0,
        "fermentation_mq3": 60.0,
        "fermentation_mq135": 40.0,
        "unripe_mq2": 20.0,
        "unripe_mq3": 15.0,
        "unripe_mq135": 45.0,
    },
    "raw": {  # baseline_applied=False
        "fungal_mq135": 110.0,
        "fungal_mq3": 30.0,
        "fungal_mq2": 30.0,
        "fermentation_mq3": 90.0,
        "fermentation_mq135": 55.0,
        "unripe_mq2": 20.0,
        "unripe_mq3": 15.0,
        "unripe_mq135": 45.0,
    },
}


def _label_mango(
    mq2: float, mq3: float, mq135: float,
    baseline_applied: bool = False,
) -> Optional["LabelResult"]:
    """
    Mango-specific labeling rules.

    Mirrors inference.py _mango_rule_based_result so that the auto-label
    system produces the same classifications as the live inference pipeline.
    When baseline_applied=True the stored values are already corrected
    (raw - baseline), so sensitivity thresholds are tighter.

    Priority order (matches inference.py):
    1. Fermentation — concurrent MQ-3 + MQ-135 rise
    2. Fungal decay  — broad-spectrum MQ-135 spike
    3. Unripe        — all sensors below maturity threshold
    """
    th = MANGO_THRESHOLDS["corrected" if baseline_applied else "raw"]
    threshold_note = "(baseline-adjusted)" if baseline_applied else "(raw reading)"

    # 1. Active fermentation: MQ-3 + MQ-135 co-elevation
    if mq3 >= th["fermentation_mq3"] and mq135 >= th["fermentation_mq135"]:
        return LabelResult(
            label="fermentation_rot",
            confidence=0.73,
            reason=(
                f"Mango fermentation guard {threshold_note}: "
                f"MQ-3 ({mq3:.0f}) >= {th['fermentation_mq3']:.0f} and "
                f"MQ-135 ({mq135:.0f}) >= {th['fermentation_mq135']:.0f} — "
                "alcohol and VOC rise indicates active spoilage."
            ),
            crop_specific=True,
        )

    # 2. Fungal / tissue breakdown: high MQ-135 + supporting MQ-2 or MQ-3
    if mq135 >= th["fungal_mq135"] and (mq3 >= th["fungal_mq3"] or mq2 >= th["fungal_mq2"]):
        return LabelResult(
            label="fungal_blight",
            confidence=0.76,
            reason=(
                f"Mango decay guard {threshold_note}: "
                f"MQ-135 ({mq135:.0f}) >= {th['fungal_mq135']:.0f} with supporting MQ-3/MQ-2 — "
                "mold growth or tissue breakdown suspected."
            ),
            crop_specific=True,
        )

    # 3. Unripe: all sensors below maturity signature
    if mq2 <= th["unripe_mq2"] and mq3 <= th["unripe_mq3"] and mq135 <= th["unripe_mq135"]:
        return LabelResult(
            label="unripe",
            confidence=0.72,
            reason=(
                f"Mango ripeness guard {threshold_note}: "
                f"MQ-2 ({mq2:.0f}) <= {th['unripe_mq2']:.0f}, "
                f"MQ-3 ({mq3:.0f}) <= {th['unripe_mq3']:.0f}, "
                f"MQ-135 ({mq135:.0f}) <= {th['unripe_mq135']:.0f} — "
                "fruit has not yet developed a mature VOC/ethanol signature."
            ),
            crop_specific=True,
        )

    return None


def _label_palm_oil_harvested(
    mq2: float, mq3: float, mq135: float
) -> Optional[LabelResult]:
    """
    Apply Palm Oil FFB post-harvest degradation rules.
    
    Timeline:
    1. Harvest Shock: MQ-2 > 40, MQ-3/MQ-135 normal (ethylene surge)
    2. Fermentation: MQ-3 spikes > 25 (active spoilage)
    3. Advanced Rot: MQ-135 > 60 (pathogen colonization)
    """
    th = PALM_OIL_THRESHOLDS["harvested"]
    
    # Rule 3: Advanced rot / pathogen infection
    if mq135 > th["mq135_infection"]:
        return LabelResult(
            label="fungal_blight",
            confidence=0.85,
            reason=f"MQ-135 ({mq135:.0f}) > {th['mq135_infection']} - pathogen colonization",
            crop_specific=True
        )
    
    # Rule 2: Active fermentation
    if mq3 > th["mq3_fermentation"]:
        return LabelResult(
            label="fermentation_rot",
            confidence=0.80,
            reason=f"MQ-3 ({mq3:.0f}) > {th['mq3_fermentation']} - active fermentation",
            crop_specific=True
        )
    
    # Rule 1: Harvest shock / bruising
    if mq2 > th["mq2_high"] and mq3 < th["mq3_normal"] and mq135 < th["mq135_normal"]:
        return LabelResult(
            label="harvest_shock",
            confidence=0.90,
            reason=f"MQ-2 ({mq2:.0f}) > {th['mq2_high']}, MQ-3/MQ-135 normal - post-harvest bruising",
            crop_specific=True
        )
    
    # Healthy harvested fruit
    if mq2 < th["mq2_high"] and mq3 < th["mq3_normal"] and mq135 < th["mq135_normal"]:
        return LabelResult(
            label="healthy",
            confidence=0.75,
            reason="All MQ readings within normal post-harvest baseline",
            crop_specific=True
        )
    
    return None


def _label_palm_oil_in_soil(
    mq2: float, mq3: float, mq135: float
) -> Optional[LabelResult]:
    """
    Apply Palm Oil in-soil rules.
    
    Key distinction: High MQ-2 with normal MQ-3/MQ-135 indicates soil
    anaerobiosis (waterlogged roots), NOT fruit disease.
    """
    th = PALM_OIL_THRESHOLDS["in_soil"]
    
    # Bacterial heart rot (fermentation in plant tissue)
    if mq3 > th["mq3_rot"]:
        return LabelResult(
            label="fermentation_rot",
            confidence=0.75,
            reason=f"MQ-3 ({mq3:.0f}) > {th['mq3_rot']} - bacterial heart rot",
            crop_specific=True
        )
    
    # Soil anaerobiosis - plant is healthy but roots are waterlogged
    # This is abiotic stress, label as healthy for fruit quality
    if mq2 > th["mq2_high"]:
        return LabelResult(
            label="healthy",
            confidence=0.70,
            reason=f"MQ-2 ({mq2:.0f}) high - soil anaerobiosis, fruit likely healthy",
            crop_specific=True
        )
    
    return None


def _label_generic(
    mq2: float, mq3: float, mq135: float,
    harvest_status: Optional[str]
) -> Optional[LabelResult]:
    """
    Generic produce labeling rules for non-Palm Oil crops.
    
    Thresholds based on SRS documentation:
    - MQ-2 > 40: Abnormal (ethylene surge from bruising or soil anaerobiosis)
    - MQ-3 > 50: Active fermentation/rot
    - MQ-135 > 100: Infection/decay
    """
    th = GENERIC_THRESHOLDS
    
    # Fungal infection (high broad-spectrum VOCs)
    if mq135 > th["mq135_fungal"]:
        return LabelResult(
            label="fungal_blight",
            confidence=0.75,
            reason=f"MQ-135 ({mq135:.0f}) > {th['mq135_fungal']} - fungal infection",
            crop_specific=False
        )
    
    # Bacterial rot (moderate MQ-135)
    if mq135 > th["mq135_bacterial"] and mq3 > 50:
        return LabelResult(
            label="fermentation_rot",
            confidence=0.70,
            reason=f"MQ-135 ({mq135:.0f}) elevated with MQ-3 ({mq3:.0f}) - bacterial rot",
            crop_specific=False
        )
    
    # Fermentation rot (high alcohol)
    if mq3 > th["mq3_fermentation"]:
        return LabelResult(
            label="fermentation_rot",
            confidence=0.75,
            reason=f"MQ-3 ({mq3:.0f}) > {th['mq3_fermentation']} - fermentation",
            crop_specific=False
        )
    
    # Post-harvest shock (MQ-2 spike only, for harvested items)
    # Per SRS: MQ-2 > 40 ppm + harvested + normal MQ-3/MQ-135 = harvest_shock
    if harvest_status == "harvested" and mq2 > 40 and mq3 < 50 and mq135 < 100:
        return LabelResult(
            label="harvest_shock",
            confidence=0.75,
            reason=f"MQ-2 ({mq2:.0f}) > 40 ppm post-harvest - ethylene surge from mechanical stress",
            crop_specific=False
        )
    
    # Soil anaerobiosis / waterlogging (MQ-2 spike for in-soil items)
    # Per SRS: MQ-2 > 40 ppm + in_soil + normal MQ-3/MQ-135 = waterlogging
    if harvest_status == "in_soil" and mq2 > 40 and mq3 < 50 and mq135 < 100:
        return LabelResult(
            label="healthy",
            confidence=0.65,
            reason=f"MQ-2 ({mq2:.0f}) > 40 ppm with in-soil status indicates waterlogging stress, not fruit disease",
            crop_specific=False
        )
    
    # Abnormal MQ-2 without clear pattern - flag for review
    if mq2 > 40:
        if harvest_status is None:
            return LabelResult(
                label="healthy",
                confidence=0.50,
                reason=f"MQ-2 ({mq2:.0f}) exceeds 40 ppm threshold but harvest status unknown. May indicate: (1) harvest_shock if harvested, or (2) soil anaerobiosis if in_soil. MQ-3 ({mq3:.1f}) and MQ-135 ({mq135:.1f}) are normal.",
                crop_specific=False
            )
        else:
            return LabelResult(
                label="healthy",
                confidence=0.55,
                reason=f"MQ-2 ({mq2:.0f}) exceeds 40 ppm threshold. Elevated combustible gas detected but MQ-3 ({mq3:.1f}) and MQ-135 ({mq135:.1f}) within normal range.",
                crop_specific=False
            )
    
    # Healthy baseline - all sensors within normal range
    # Strict definition: MQ-2 <= 40 (not just < 50)
    if mq2 <= 40 and mq3 < 50 and mq135 < 100:
        return LabelResult(
            label="healthy",
            confidence=0.75,
            reason=f"All readings within normal range: MQ-2 ({mq2:.1f}) ≤ 40, MQ-3 ({mq3:.1f}) < 50, MQ-135 ({mq135:.1f}) < 100",
            crop_specific=False
        )
    
    # Edge case: MQ-2 slightly elevated but other sensors normal
    if mq2 <= 50 and mq3 < 50 and mq135 < 100:
        return LabelResult(
            label="healthy",
            confidence=0.60,
            reason=f"MQ-2 ({mq2:.1f}) slightly elevated but within acceptable range. MQ-3 ({mq3:.1f}) and MQ-135 ({mq135:.1f}) normal.",
            crop_specific=False
        )
    
    return None


def infer_label(
    mq2: float,
    mq3: float,
    mq135: float,
    crop_label: Optional[str] = None,
    harvest_status: Optional[str] = None,
    current_label: Optional[str] = None,
    temperature: Optional[float] = None,
    baseline_applied: bool = False,
) -> Optional["LabelResult"]:
    """
    Infer label from MQ sensor readings and context.
    
    Args:
        mq2: MQ-2 reading (combustibles/ethylene)
        mq3: MQ-3 reading (alcohols/ethanol)
        mq135: MQ-135 reading (broad VOCs)
        crop_label: Crop type (e.g., "Palm Oil")
        harvest_status: "in_soil" or "harvested"
        current_label: Existing label (if user-confirmed, respect it)
        temperature: Ambient temperature in °C (validated; None = unknown)
        baseline_applied: True when the MQ values have already been
            corrected by subtracting the captured baseline (raw - baseline).
            Crop-specific rules use tighter thresholds in this mode to match
            the live inference pipeline.
    
    Returns:
        LabelResult with inferred label and confidence, or None if can't infer
    """
    # Guard: physically impossible temperature — refuse to diagnose
    if temperature is not None and temperature > 100:
        logger.warning(
            "Impossible temperature reading (%.1f°C) detected in label inference.",
            temperature,
        )
        return LabelResult(
            label="sensor_error",
            confidence=0.0,
            reason=(
                f"Temperature {temperature:.1f}°C exceeds physical limits (>100°C). "
                "BME280 sensor malfunction suspected — check wiring. No diagnosis performed."
            ),
            crop_specific=False,
        )

    # Respect existing user-confirmed labels
    if current_label and current_label not in ["unknown", None, ""]:
        logger.debug(f"Respecting existing label: {current_label}")
        return None
    
    # Skip zero readings (calibration errors)
    if _is_zero_reading(mq2, mq3, mq135):
        logger.debug(f"Zero reading detected ({mq2}, {mq3}, {mq135}), skipping")
        return LabelResult(
            label="calibration",
            confidence=0.95,
            reason="Zero MQ readings - likely calibration or sensor error",
            crop_specific=False
        )
    
    result = None

    # Apply crop-specific rules — Mango (must come before generic)
    if _is_mango(crop_label):
        result = _label_mango(mq2, mq3, mq135, baseline_applied=baseline_applied)

    # Apply crop-specific rules — Palm Oil FFB
    if result is None and _is_palm_oil(crop_label) and harvest_status:
        if harvest_status == "harvested":
            result = _label_palm_oil_harvested(mq2, mq3, mq135)
        elif harvest_status == "in_soil":
            result = _label_palm_oil_in_soil(mq2, mq3, mq135)

    # Fall back to generic rules if no crop-specific match
    if result is None:
        result = _label_generic(mq2, mq3, mq135, harvest_status)
    
    if result:
        logger.info(
            f"Inferred label '{result.label}' (conf={result.confidence:.2f}): {result.reason}"
        )
    else:
        logger.debug(f"Could not infer label for MQ=({mq2}, {mq3}, {mq135})")
    
    return result


def infer_label_from_scan(scan) -> Optional["LabelResult"]:
    """
    Convenience wrapper that extracts fields from a Scan object.

    Uses the effective crop label which prioritizes:
    1. user_identified_crop (manual correction)
    2. crop_label (user-specified)
    3. ai_detected_crop_type (AI vision)

    Baseline detection: scans store *corrected* MQ values
    (raw - baseline). When baseline_json is present we know the stored
    values are already baseline-adjusted and pass baseline_applied=True
    so crop-specific rules use the appropriate tighter thresholds.
    """
    # Get effective crop label with priority order
    effective_crop = _get_effective_crop_label(scan)

    # Detect whether stored MQ values are already baseline-corrected
    baseline_applied = False
    raw_baseline_json = getattr(scan, 'baseline_json', None)
    if raw_baseline_json:
        try:
            bl = json.loads(raw_baseline_json)
            # Baseline is meaningful only if at least one sensor has a
            # non-zero reference value captured
            if isinstance(bl, dict) and any(
                float(bl.get(k, 0)) > 0 for k in ("mq2", "mq3", "mq135")
            ):
                baseline_applied = True
        except (ValueError, TypeError):
            pass

    return infer_label(
        mq2=getattr(scan, 'mq2', 0) or 0,
        mq3=getattr(scan, 'mq3', 0) or 0,
        mq135=getattr(scan, 'mq135', 0) or 0,
        crop_label=effective_crop,
        harvest_status=getattr(scan, 'harvest_status', None),
        current_label=getattr(scan, 'label', None),
        temperature=getattr(scan, 'temperature', None),
        baseline_applied=baseline_applied,
    )
