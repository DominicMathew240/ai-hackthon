"""
ML inference module.
Loads the saved ensemble model and produces diagnoses from sensor snapshots.
"""
import json
import logging
from pathlib import Path
from typing import Optional, Literal

import numpy as np

from server.ml import features as feat
from server.ml.sensor_config import (
    RULE_MQ2_HIGH, RULE_FERMENTATION_MQ3, RULE_FUNGAL_MQ135,
    RULE_PALM_MQ3_LIMIT, RULE_PALM_MQ135_LIMIT,
    RULE_UNRIPE_MQ2_MAX, RULE_UNRIPE_MQ3_MAX, RULE_UNRIPE_MQ135_MAX,
    MANGO_FERM_MQ3_WITH_BL, MANGO_FERM_MQ135_WITH_BL,
    MANGO_FUNGAL_MQ135_WITH_BL, MANGO_FUNGAL_MQ3_WITH_BL, MANGO_FUNGAL_MQ2_WITH_BL,
    MANGO_FERM_MQ3_NO_BL, MANGO_FERM_MQ135_NO_BL,
    MANGO_FUNGAL_MQ135_NO_BL, MANGO_FUNGAL_MQ3_NO_BL, MANGO_FUNGAL_MQ2_NO_BL,
    MANGO_UNRIPE_MQ2_MAX, MANGO_UNRIPE_MQ3_MAX, MANGO_UNRIPE_MQ135_MAX,
    FERM_DUAL_SENSOR_FRAC, PINEAPPLE_RIPE_MQ2_FRAC,
)

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "data" / "models"
META_PATH = MODELS_DIR / "metadata.json"

_CLASSES = ["healthy", "fungal_blight", "fermentation_rot", "harvest_shock", "unripe"]

_DIAGNOSIS_LABELS = {
    "healthy": "Healthy",
    "fungal_blight": "Confirmed Blight",
    "fermentation_rot": "High Ethanol - Fermentation/Rot",
    "harvest_shock": "Accelerated Post-Harvest Degradation (Bruising)",
    "unripe": "Unripe",
}

_DETAILS = {
    "healthy": (
        "All olfactory sensor readings are within normal ranges. "
        "No signs of disease detected. Continue standard monitoring."
    ),
    "fungal_blight": (
        "Elevated VOC readings combined with combustion gas traces suggest "
        "fungal infection (blight). Immediate field inspection recommended."
    ),
    "fermentation_rot": (
        "High alcohol vapour levels indicate active fermentation or decay. "
        "Check for rotting tissue and remove affected material promptly."
    ),
    "harvest_shock": (
        "High respiration and ethylene surge detected. The physical shock of "
        "harvesting has caused cell damage, triggering lipolysis (oil breakdown into FFAs). "
        "MQ-2 is elevated but MQ-3/MQ-135 remain normal — this is pre-rot degradation. "
        "Process immediately to prevent oil quality degradation."
    ),
    "unripe": (
        "Low-ripeness signature detected. VOC and ethanol development remain below mature fruit thresholds, "
        "suggesting the sample is still immature rather than diseased or fermenting. Allow more ripening time "
        "before harvest, sale, or destructive intervention."
    ),
}

_HEALTHY_LABEL = _DIAGNOSIS_LABELS["healthy"]

# ──────────────────────────────────────────────────────────────────────────────
# Palm Oil FFB (Fresh Fruit Bunch) Specific Diagnostic Thresholds
# ──────────────────────────────────────────────────────────────────────────────
# Post-harvest baselines for detached FFB (from Gemini/agronomy research)
PALM_OIL_BASELINES = {
    "harvested": {"mq2": 20.0, "mq3": 25.0, "mq135": 60.0},
    "in_soil": {"mq2": 40.0, "mq3": 25.0, "mq135": 60.0},
}

# Palm Oil FFB-specific diagnosis labels and details
_PALM_FFB_DIAGNOSIS = {
    "harvest_shock": "Accelerated Post-Harvest Degradation (Bruising)",
    "waterlogging": "Abiotic Stress: Severe Waterlogging",
    "fermentation_rot": "Active Fermentation / Rot Tissue Breakdown",
    "fungal_blight": "Fungal Blight / Bacterial Colonization",
    "healthy": "Healthy",
    "unripe": "Unripe",
}

_PALM_FFB_DETAILS = {
    "harvest_shock": (
        "High respiration and ethylene surge detected. The physical shock of "
        "harvesting has caused cell damage, triggering lipolysis (oil breakdown into FFAs). "
        "MQ-2 is elevated but MQ-3/MQ-135 remain normal — this is pre-rot degradation. "
        "Process immediately to prevent oil quality degradation."
    ),
    "waterlogging": (
        "Soil methanogenesis detected in root zone. The elevated MQ-2 indicates "
        "anaerobic soil conditions (methane production), not fruit rot. "
        "Canopy appears intact. Clear drainage trenches to aerate roots immediately."
    ),
    "fermentation_rot": (
        "Active fermentation detected. MQ-3 spike indicates sugars converting to ethanol. "
        "Bruised tissues have begun fermenting — the fruit is actively spoiling. "
        "Immediate processing required to salvage oil quality."
    ),
    "fungal_blight": (
        "Fungal or bacterial colonization detected. MQ-135 spike indicates complex "
        "decay VOCs and ammonia from protein breakdown. Advanced rot/pathogen infection present. "
        "Isolate affected bunches to prevent spread."
    ),
    "unripe": _DETAILS["unripe"],
}

# Module-level model cache
_ensemble = None
_model_version: Optional[str] = None


def _confidence_payload(**overrides: float) -> dict[str, float]:
    payload = {label: 0.0 for label in _CLASSES}
    for key, value in overrides.items():
        if key in payload:
            payload[key] = round(float(value), 4)
    return payload


def load_model() -> bool:
    """Load the ensemble model from disk. Returns True on success."""
    global _ensemble, _model_version
    ensemble_path = MODELS_DIR / "ensemble.joblib"
    if not ensemble_path.exists():
        logger.warning("No ensemble model found at %s", ensemble_path)
        return False
    try:
        import joblib

        _ensemble = joblib.load(ensemble_path)
        if META_PATH.exists():
            meta = json.loads(META_PATH.read_text())
            _model_version = meta.get("version", "unknown")
        logger.info("Model v%s loaded from %s", _model_version, ensemble_path)
        return True
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        _ensemble = None
        return False


def _rule_based_fallback(
    mq2: float,
    mq3: float,
    mq135: float,
    harvest_status: Optional[Literal["in_soil", "harvested"]] = None,
    crop_label: Optional[str] = None,
    baseline_applied: bool = False,
) -> dict:
    """
    Heuristic classifier used when no trained model is available.
    Mirrors the original App.tsx diagnosis logic.
    
    For Palm Oil FFB, if harvest_status is provided, applies context-aware diagnosis:
    - "harvested" (detached FFB): MQ-2 spike = bruising/shock, not waterlogging
    - "in_soil" (attached plant): MQ-2 spike = waterlogging/anaerobic soil
    """
    # ── Baseline-relative co-elevation guards (only when baseline was applied) ──
    # These operate on fractional-response values where 0.20 = 20% above baseline.
    if baseline_applied:
        # 1. Universal fermentation: both MQ2 AND MQ3 > 20% above baseline
        if mq2 > FERM_DUAL_SENSOR_FRAC and mq3 > FERM_DUAL_SENSOR_FRAC:
            cls = "fermentation_rot"
            conf = _confidence_payload(healthy=0.05, fungal_blight=0.10, fermentation_rot=0.78, harvest_shock=0.07)
            return {
                "diagnosis": _DIAGNOSIS_LABELS[cls],
                "confidence": conf,
                "details": (
                    "Both MQ-2 and MQ-3 have risen more than 20% above the captured baseline. "
                    "Co-elevation of combustible gas and alcohol vapour is a strong indicator "
                    "of active fermentation or tissue decay. Remove affected material promptly."
                ),
                "model_version": "rule_dual_sensor",
            }

        # 2. Pineapple ripeness: MQ2 > 5% above baseline (dual-ferm didn't fire)
        if _is_pineapple_crop(crop_label) and mq2 > PINEAPPLE_RIPE_MQ2_FRAC:
            conf = _confidence_payload(healthy=0.15, unripe=0.10, fermentation_rot=0.00)
            conf["fermentation_rot"] = 0.00
            # Overwrite with ripe confidence
            ripe_conf = {label: 0.0 for label in ["healthy", "fungal_blight", "fermentation_rot", "harvest_shock", "unripe"]}
            ripe_conf["healthy"] = 0.25
            return {
                "diagnosis": "Ripe",
                "confidence": ripe_conf,
                "details": "Ripe",
                "model_version": "rule_pineapple_ripe",
            }

    mango_result = _mango_rule_based_result(
        mq2,
        mq3,
        mq135,
        crop_label,
        baseline_applied,
    )
    if mango_result is not None:
        return mango_result

    # Check for active fermentation (overrides all) - MQ-3 is the "breathalyzer"
    if mq3 > RULE_FERMENTATION_MQ3:
        cls = "fermentation_rot"
        conf = _confidence_payload(healthy=0.05, fungal_blight=0.10, fermentation_rot=0.80, harvest_shock=0.05)
        return {
            "diagnosis": _DIAGNOSIS_LABELS[cls],
            "confidence": conf,
            "details": _DETAILS[cls],
            "model_version": "rule_based",
        }

    # Check for fungal/bacterial colonization - MQ-135 detects complex decay VOCs
    if mq135 > RULE_FUNGAL_MQ135:
        cls = "fungal_blight"
        conf = _confidence_payload(healthy=0.05, fungal_blight=0.80, fermentation_rot=0.10, harvest_shock=0.05)
        return {
            "diagnosis": _DIAGNOSIS_LABELS[cls],
            "confidence": conf,
            "details": _DETAILS[cls],
            "model_version": "rule_based",
        }

    # NOTE: RULE_UNRIPE_* are raw PPM thresholds. When baseline_applied=True the
    # values are fractional (e.g. 0.05 for 5% above baseline) and are always below
    # these PPM limits, producing false-positive "Unripe" diagnoses for any crop
    # that has a label set and a baseline captured. Guard the check accordingly.
    if not baseline_applied:
        if (crop_label or harvest_status == "harvested") and mq2 < RULE_UNRIPE_MQ2_MAX and mq3 < RULE_UNRIPE_MQ3_MAX and mq135 < RULE_UNRIPE_MQ135_MAX:
            cls = "unripe"
            return {
                "diagnosis": _DIAGNOSIS_LABELS[cls],
                "confidence": _confidence_payload(healthy=0.18, harvest_shock=0.05, unripe=0.72),
                "details": _DETAILS[cls],
                "model_version": "rule_based",
            }

    # Palm Oil FFB-specific contextual analysis for MQ-2 spikes
    # MQ-2 > 40ppm with normal MQ-3/MQ-135 has different meaning based on harvest_status
    if mq2 > RULE_MQ2_HIGH and mq3 <= RULE_PALM_MQ3_LIMIT and mq135 <= RULE_PALM_MQ135_LIMIT:
        if harvest_status == "harvested":
            # Harvested FFB: MQ-2 spike = bruising/shock causing ethylene surge
            return {
                "diagnosis": _PALM_FFB_DIAGNOSIS["harvest_shock"],
                "confidence": {
                    **_confidence_payload(healthy=0.05, fungal_blight=0.10, fermentation_rot=0.05, harvest_shock=0.80),
                },
                "details": _PALM_FFB_DETAILS["harvest_shock"],
                "model_version": "rule_based_palm_ffb_post_harvest",
            }
        elif harvest_status == "in_soil":
            # In-soil plant: MQ-2 spike = waterlogging/anaerobic soil
            return {
                "diagnosis": _PALM_FFB_DIAGNOSIS["waterlogging"],
                "confidence": {
                    **_confidence_payload(healthy=0.10, fungal_blight=0.10, fermentation_rot=0.05, harvest_shock=0.65),
                },
                "details": _PALM_FFB_DETAILS["waterlogging"],
                "model_version": "rule_based_palm_ffb_in_soil",
            }

    # Standard classification for non-FFB crops or when harvest_status not specified
    if mq2 > RULE_MQ2_HIGH:
        cls = "fungal_blight"
        conf = _confidence_payload(healthy=0.05, fungal_blight=0.80, fermentation_rot=0.10, harvest_shock=0.05)
    else:
        cls = "healthy"
        conf = _confidence_payload(healthy=0.85, fungal_blight=0.05, fermentation_rot=0.05, harvest_shock=0.05)

    return {
        "diagnosis": _DIAGNOSIS_LABELS[cls],
        "confidence": conf,
        "details": _DETAILS[cls],
        "model_version": "rule_based",
    }


def _normalize_baseline(baseline: Optional[dict[str, float]]) -> Optional[dict[str, float]]:
    if not baseline:
        return None

    try:
        return {
            "mq2": max(0.0, float(baseline.get("mq2", 0.0))),
            "mq3": max(0.0, float(baseline.get("mq3", 0.0))),
            "mq135": max(0.0, float(baseline.get("mq135", 0.0))),
        }
    except (TypeError, ValueError, AttributeError):
        return None


def _apply_baseline(
    mq2: float,
    mq3: float,
    mq135: float,
    baseline: Optional[dict[str, float]],
) -> tuple[float, float, float, bool]:
    """
    Apply fractional baseline correction for robust sensor drift compensation.
    
    Uses fractional response: response = (Rs - Rs_baseline) / Rs_baseline
    This is the standard in professional e-nose systems (Vergara et al., UCI Gas Sensor Drift Dataset)
    because it normalizes for sensor-to-sensor variation and drift simultaneously.
    
    The fractional form produces dimensionless values that remain meaningful 
    even as absolute resistance changes with temperature/humidity.
    """
    normalized = _normalize_baseline(baseline)
    if normalized is None:
        return float(mq2), float(mq3), float(mq135), False

    # Fractional response transformation (V3.md Phase 1 fix)
    # Add small epsilon to prevent division by zero
    eps = 1e-6
    
    # Compute fractional response: (raw - baseline) / baseline
    mq2_frac = (float(mq2) - normalized["mq2"]) / (normalized["mq2"] + eps)
    mq3_frac = (float(mq3) - normalized["mq3"]) / (normalized["mq3"] + eps)
    mq135_frac = (float(mq135) - normalized["mq135"]) / (normalized["mq135"] + eps)
    
    # Clip to reasonable bounds to handle outliers
    # Typical fractional response range: -0.5 to 5.0 (50% decrease to 500% increase)
    mq2_frac = max(-0.5, min(mq2_frac, 5.0))
    mq3_frac = max(-0.5, min(mq3_frac, 5.0))
    mq135_frac = max(-0.5, min(mq135_frac, 5.0))
    
    return mq2_frac, mq3_frac, mq135_frac, True


def _is_mango_crop(crop_label: Optional[str]) -> bool:
    if not crop_label:
        return False
    crop = crop_label.strip().lower()
    return "mango" in crop


def _is_pineapple_crop(crop_label: Optional[str]) -> bool:
    if not crop_label:
        return False
    crop = crop_label.strip().lower()
    return "pineapple" in crop or "nanas" in crop


def _mango_rule_based_result(
    mq2: float,
    mq3: float,
    mq135: float,
    crop_label: Optional[str],
    baseline_applied: bool,
) -> Optional[dict]:
    if not _is_mango_crop(crop_label):
        return None

    if baseline_applied:
        fungal_mq135 = MANGO_FUNGAL_MQ135_WITH_BL
        fungal_mq3 = MANGO_FUNGAL_MQ3_WITH_BL
        fungal_mq2 = MANGO_FUNGAL_MQ2_WITH_BL
        fermentation_mq3 = MANGO_FERM_MQ3_WITH_BL
        fermentation_mq135 = MANGO_FERM_MQ135_WITH_BL
    else:
        fungal_mq135 = MANGO_FUNGAL_MQ135_NO_BL
        fungal_mq3 = MANGO_FUNGAL_MQ3_NO_BL
        fungal_mq2 = MANGO_FUNGAL_MQ2_NO_BL
        fermentation_mq3 = MANGO_FERM_MQ3_NO_BL
        fermentation_mq135 = MANGO_FERM_MQ135_NO_BL

    if mq3 >= fermentation_mq3 and mq135 >= fermentation_mq135:
        details = (
            "Mango-specific rot guard triggered. Moderate alcohol vapour together with decay VOCs suggests "
            "active spoilage before the generic extreme thresholds are reached."
        )
        if baseline_applied:
            details += " The rise is measured against the captured ambient baseline."
        return {
            "diagnosis": _DIAGNOSIS_LABELS["fermentation_rot"],
            "confidence": _confidence_payload(healthy=0.08, fungal_blight=0.14, fermentation_rot=0.73, harvest_shock=0.05),
            "details": details,
            "model_version": "rule_based_mango_guard",
        }

    if mq135 >= fungal_mq135 and (mq3 >= fungal_mq3 or mq2 >= fungal_mq2):
        details = (
            "Mango-specific decay guard triggered. Elevated MQ-135 with supporting MQ-2/MQ-3 rise "
            "indicates likely mold growth or tissue breakdown even though the generic thresholds have not "
            "fully crossed yet."
        )
        if baseline_applied:
            details += " Baseline-adjusted readings are above the clean-air reference."
        return {
            "diagnosis": _DIAGNOSIS_LABELS["fungal_blight"],
            "confidence": _confidence_payload(healthy=0.06, fungal_blight=0.76, fermentation_rot=0.13, harvest_shock=0.05),
            "details": details,
            "model_version": "rule_based_mango_guard",
        }

    # Same scale caveat: MANGO_UNRIPE_* are raw PPM thresholds; fractional
    # responses from baseline correction are always below them, so skip when
    # baseline was applied to avoid false "Unripe" results.
    if not baseline_applied and mq2 <= MANGO_UNRIPE_MQ2_MAX and mq3 <= MANGO_UNRIPE_MQ3_MAX and mq135 <= MANGO_UNRIPE_MQ135_MAX:
        details = (
            "Mango ripeness guard triggered. Low MQ-3 ethanol and low MQ-135 VOC output indicate the fruit has not yet "
            "developed a mature ripening signature."
        )
        return {
            "diagnosis": _DIAGNOSIS_LABELS["unripe"],
            "confidence": _confidence_payload(healthy=0.20, unripe=0.72, harvest_shock=0.04),
            "details": details,
            "model_version": "rule_based_mango_guard",
        }

    return None


def _should_override_with_rule_based(model_result: dict, fallback_result: dict) -> bool:
    """
    Determine if rule-based fallback should override model prediction.
    
    Uses case-insensitive comparison to avoid the 0% accuracy bug from
    case mismatch (e.g., "Healthy" vs "healthy") - V3.md Phase 0 fix.
    """
    model_diagnosis = (model_result.get("diagnosis") or "").strip().lower()
    fallback_diagnosis = (fallback_result.get("diagnosis") or "").strip().lower()
    healthy_label_lower = _HEALTHY_LABEL.strip().lower()
    
    return (
        model_diagnosis == healthy_label_lower
        and fallback_diagnosis != healthy_label_lower
    )


def predict(
    mq2: float,
    mq3: float,
    mq135: float,
    baseline: Optional[dict[str, float]] = None,
    temperature: Optional[float] = None,
    humidity: Optional[float] = None,
    pressure: Optional[float] = None,
    harvest_status: Optional[Literal["in_soil", "harvested"]] = None,
    crop_label: Optional[str] = None,
) -> dict:
    """
    Run inference on a single sensor snapshot.

    Uses 6 MQ-derived features, and when model metadata has ``feature_dims`` >= 9,
    appends z-scored temperature, humidity, and pressure (BME280).
    
    For Palm Oil FFB analysis, provide harvest_status:
    - "in_soil" = fruit still attached to tree (root zone analysis)
    - "harvested" = detached fruit bunch (post-harvest quality assessment)
    """
    global _ensemble

    try:
        mq2_eff, mq3_eff, mq135_eff, baseline_applied = _apply_baseline(
            mq2,
            mq3,
            mq135,
            baseline,
        )

        # Hard baseline-relative overrides — must fire regardless of what the ML model predicts
        if baseline_applied:
            if mq2_eff > FERM_DUAL_SENSOR_FRAC and mq3_eff > FERM_DUAL_SENSOR_FRAC:
                cls = "fermentation_rot"
                return {
                    "diagnosis": _DIAGNOSIS_LABELS[cls],
                    "confidence": _confidence_payload(healthy=0.05, fungal_blight=0.10, fermentation_rot=0.78, harvest_shock=0.07),
                    "details": (
                        "Both MQ-2 and MQ-3 have risen more than 20% above the captured baseline. "
                        "Co-elevation of combustible gas and alcohol vapour is a strong indicator "
                        "of active fermentation or tissue decay. Remove affected material promptly."
                    ),
                    "model_version": "rule_dual_sensor",
                }
            if _is_pineapple_crop(crop_label) and mq2_eff > PINEAPPLE_RIPE_MQ2_FRAC:
                ripe_conf = {label: 0.0 for label in _CLASSES}
                ripe_conf["healthy"] = 0.25
                return {
                    "diagnosis": "Ripe",
                    "confidence": ripe_conf,
                    "details": "Ripe",
                    "model_version": "rule_pineapple_ripe",
                }

        if _ensemble is None:
            load_model()

        if _ensemble is None:
            return _rule_based_fallback(
                mq2_eff,
                mq3_eff,
                mq135_eff,
                harvest_status,
                crop_label,
                baseline_applied,
            )

        meta = feat.load_meta()
        X, _dim = feat.vector_nd(
            mq2_eff,
            mq3_eff,
            mq135_eff,
            temperature,
            humidity,
            pressure,
            meta,
        )
        try:
            proba = _ensemble.predict_proba(X)[0]
        except Exception as exc:
            logger.warning("Ensemble inference failed (%s); using rule-based fallback", exc)
            return _rule_based_fallback(
                mq2_eff,
                mq3_eff,
                mq135_eff,
                harvest_status,
                crop_label,
                baseline_applied,
            )

        cls_idx = int(np.argmax(proba))
        cls_name = _CLASSES[cls_idx]
        conf = _confidence_payload(**{name: float(p) for name, p in zip(_CLASSES, proba)})

        result = {
            "diagnosis": _DIAGNOSIS_LABELS[cls_name],
            "confidence": conf,
            "details": _DETAILS[cls_name],
            "model_version": _model_version or "unknown",
        }

        # Palm Oil FFB contextual correction: the ensemble model was trained on
        # general 3-class data and may misclassify palm-specific conditions.
        # Apply post-processing when harvest_status is provided.
        if mq2_eff > RULE_MQ2_HIGH and mq3_eff <= RULE_PALM_MQ3_LIMIT and mq135_eff <= RULE_PALM_MQ135_LIMIT:
            if harvest_status == "harvested":
                result = {
                    "diagnosis": _PALM_FFB_DIAGNOSIS["harvest_shock"],
                    "confidence": {
                        **_confidence_payload(healthy=0.05, fungal_blight=0.10, fermentation_rot=0.05, harvest_shock=0.80),
                    },
                    "details": _PALM_FFB_DETAILS["harvest_shock"],
                    "model_version": _model_version or "unknown",
                }
            elif harvest_status == "in_soil":
                result = {
                    "diagnosis": _PALM_FFB_DIAGNOSIS["waterlogging"],
                    "confidence": {
                        **_confidence_payload(healthy=0.10, fungal_blight=0.10, fermentation_rot=0.05, harvest_shock=0.65),
                    },
                    "details": _PALM_FFB_DETAILS["waterlogging"],
                    "model_version": _model_version or "unknown",
                }

        fallback_result = _rule_based_fallback(
            mq2_eff,
            mq3_eff,
            mq135_eff,
            harvest_status,
            crop_label,
            baseline_applied,
        )
        if _should_override_with_rule_based(result, fallback_result):
            fallback_result["model_version"] = (
                f"{_model_version or 'unknown'}+rule_guard"
            )
            return fallback_result

        # Post-ML pineapple ripe override — mirrors the predict_v2 override block.
        # The legacy ML model was not trained on fractional-scale values and may
        # return "unripe" for low-signal fractional inputs even when MQ-2 is above
        # the pineapple ripeness threshold.
        if baseline_applied and _is_pineapple_crop(crop_label) and mq2_eff > PINEAPPLE_RIPE_MQ2_FRAC:
            ripe_conf = {label: 0.0 for label in _CLASSES}
            ripe_conf["healthy"] = 0.25
            return {
                "diagnosis": "Ripe",
                "confidence": ripe_conf,
                "details": "Ripe",
                "model_version": "rule_pineapple_ripe",
            }

        return result
    except Exception as exc:
        logger.error("Inference error: %s", exc)
        return _rule_based_fallback(mq2, mq3, mq135, harvest_status, crop_label, False)
