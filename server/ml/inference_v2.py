"""
Enhanced ML inference module with environmental compensation.

V3.md Phase 1 & 2 improvements:
- Environmental compensation (T/RH correction)
- Fractional baseline correction
- Enhanced feature extraction
- Proper label normalization for accuracy measurement
"""
import json
import logging
from pathlib import Path
from typing import Optional, Literal

import numpy as np

from server.ml.environmental_compensation import apply_full_compensation
from server.ml import features_v2 as feat
from server.ml.sensor_config import FERM_DUAL_SENSOR_FRAC, PINEAPPLE_RIPE_MQ2_FRAC
from server.ml.inference import _is_pineapple_crop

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

# Module-level model cache
_ensemble = None
_model_version: Optional[str] = None
_feature_names: Optional[list] = None


def load_model() -> bool:
    """Load the ensemble model from disk. Returns True on success."""
    global _ensemble, _model_version, _feature_names
    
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
            _feature_names = meta.get("feature_names")
        
        logger.info("Model v%s loaded from %s", _model_version, ensemble_path)
        return True
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        _ensemble = None
        return False


def _confidence_payload(**overrides: float) -> dict[str, float]:
    payload = {label: 0.0 for label in _CLASSES}
    for key, value in overrides.items():
        if key in payload:
            payload[key] = round(float(value), 4)
    return payload


def _normalize_label(label: Optional[str]) -> Optional[str]:
    """
    Normalize label for case-insensitive comparison.
    
    V3.md Phase 0 fix: Prevents 0% accuracy from case mismatch.
    """
    if label is None:
        return None
    return label.strip().lower()


def predict_v2(
    mq2: float,
    mq3: float,
    mq135: float,
    baseline: Optional[dict[str, float]] = None,
    temperature: Optional[float] = None,
    humidity: Optional[float] = None,
    pressure: Optional[float] = None,
    sensor_history: Optional[list] = None,
    harvest_status: Optional[Literal["in_soil", "harvested"]] = None,
    crop_label: Optional[str] = None,
    use_environmental_compensation: bool = True,
) -> dict:
    """
    Run inference with environmental compensation and enhanced features.
    
    Pipeline:
    1. Environmental compensation (T/RH correction)
    2. Fractional baseline correction
    3. Enhanced feature extraction
    4. Model inference
    
    Args:
        mq2, mq3, mq135: Raw sensor readings
        baseline: Static baseline for fractional correction
        temperature, humidity, pressure: Environmental conditions
        sensor_history: Optional time-series for transient features
        harvest_status: For Palm Oil FFB contextual analysis
        crop_label: Crop type for specialized thresholds
        use_environmental_compensation: Whether to apply T/RH correction
        
    Returns:
        Dictionary with diagnosis, confidence, details, and metadata
    """
    global _ensemble, _model_version, _feature_names
    
    # Ensure model is loaded
    if _ensemble is None:
        load_model()
    
    # Apply environmental compensation and fractional baseline correction
    compensation_result = apply_full_compensation(
        mq2=mq2,
        mq3=mq3,
        mq135=mq135,
        temperature=temperature,
        relative_humidity_pct=humidity,
        baseline=baseline,
        use_environmental_compensation=use_environmental_compensation,
    )
    
    mq2_eff = compensation_result["compensated"]["mq2"]
    mq3_eff = compensation_result["compensated"]["mq3"]
    mq135_eff = compensation_result["compensated"]["mq135"]
    
    # Fallback to rule-based if no model
    if _ensemble is None:
        from server.ml.inference import _rule_based_fallback
        result = _rule_based_fallback(
            mq2_eff, mq3_eff, mq135_eff,
            harvest_status, crop_label,
            baseline_applied=compensation_result["baseline_correction_applied"],
        )
        result["environmental_compensation"] = compensation_result
        return result
    
    # Extract enhanced features
    features = feat.extract_all_features(
        mq2=mq2_eff,
        mq3=mq3_eff,
        mq135=mq135_eff,
        temperature=temperature,
        humidity=humidity,
        pressure=pressure,
        sensor_history=sensor_history,
        baseline=baseline,
    )
    
    # Build feature vector
    if _feature_names:
        # Use saved feature names for consistent ordering
        X = np.array([[features[name] for name in _feature_names]], dtype=np.float32)
    else:
        # Fallback
        X = feat.features_to_vector(features).reshape(1, -1)
    
    try:
        proba = _ensemble.predict_proba(X)[0]
    except Exception as exc:
        logger.warning("Ensemble inference failed (%s); using rule-based fallback", exc)
        from server.ml.inference import _rule_based_fallback
        result = _rule_based_fallback(
            mq2_eff, mq3_eff, mq135_eff,
            harvest_status, crop_label,
            baseline_applied=compensation_result["baseline_correction_applied"],
        )
        result["environmental_compensation"] = compensation_result
        return result
    
    cls_idx = int(np.argmax(proba))
    cls_name = _CLASSES[cls_idx]
    conf = _confidence_payload(**{name: float(p) for name, p in zip(_CLASSES, proba)})
    
    result = {
        "diagnosis": _DIAGNOSIS_LABELS[cls_name],
        "confidence": conf,
        "details": _DETAILS[cls_name],
        "model_version": _model_version or "unknown",
        "environmental_compensation": {
            "applied": compensation_result["environmental_compensation_applied"],
            "baseline_applied": compensation_result["baseline_correction_applied"],
            "correction_factors": compensation_result["correction_factors"],
            "absolute_humidity_g_m3": compensation_result["absolute_humidity_g_m3"],
        },
        "features_used": len(features),
    }

    # Hard baseline-relative overrides — must fire regardless of ML model prediction
    if compensation_result["baseline_correction_applied"]:
        if mq2_eff > FERM_DUAL_SENSOR_FRAC and mq3_eff > FERM_DUAL_SENSOR_FRAC:
            ec = result["environmental_compensation"]
            cls = "fermentation_rot"
            result = {
                "diagnosis": _DIAGNOSIS_LABELS[cls],
                "confidence": _confidence_payload(healthy=0.05, fungal_blight=0.10, fermentation_rot=0.78, harvest_shock=0.07),
                "details": (
                    "Both MQ-2 and MQ-3 have risen more than 20% above the captured baseline. "
                    "Co-elevation of combustible gas and alcohol vapour is a strong indicator "
                    "of active fermentation or tissue decay. Remove affected material promptly."
                ),
                "model_version": "rule_dual_sensor",
                "environmental_compensation": ec,
                "features_used": len(features),
            }
        elif _is_pineapple_crop(crop_label) and mq2_eff > PINEAPPLE_RIPE_MQ2_FRAC:
            ec = result["environmental_compensation"]
            ripe_conf = {label: 0.0 for label in _CLASSES}
            ripe_conf["healthy"] = 0.25
            result = {
                "diagnosis": "Ripe",
                "confidence": ripe_conf,
                "details": "Ripe",
                "model_version": "rule_pineapple_ripe",
                "environmental_compensation": ec,
                "features_used": len(features),
            }

    return result


# Backward compatibility alias
predict = predict_v2
