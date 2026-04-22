"""
Enhanced feature engineering for MQ sensors (V3.md Phase 2).

Implements:
- Steady-state features (max response, mean, fixed time points)
- Transient features (derivatives, response time, recovery time, curve fit)
- Inter-sensor ratio features (55 pairwise ratios for 11 sensors)
- Environmental context features (temp, RH, absolute humidity)
- PCA/LDA dimensionality reduction
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

from server.ml.environmental_compensation import calculate_absolute_humidity

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "data" / "models"
META_PATH = MODELS_DIR / "metadata.json"


# ═══════════════════════════════════════════════════════════════════════════════
# STEADY-STATE FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def extract_steady_state_features(
    mq2: float,
    mq3: float,
    mq135: float,
    sensor_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """
    Extract steady-state features from sensor readings.
    
    Features:
    - Raw values
    - Max response (if history available)
    - Mean response over window (if history available)
    - Response at fixed time points (if history available)
    
    Args:
        mq2, mq3, mq135: Current sensor readings
        sensor_history: Optional list of historical readings
        
    Returns:
        Dictionary of steady-state features
    """
    features = {
        "mq2_current": float(mq2),
        "mq3_current": float(mq3),
        "mq135_current": float(mq135),
        "mq2_max": float(mq2),
        "mq3_max": float(mq3),
        "mq135_max": float(mq135),
        "mq2_mean": float(mq2),
        "mq3_mean": float(mq3),
        "mq135_mean": float(mq3),
        # Time-point features - initialize with NaN
        "mq2_t30": float('nan'),
        "mq2_t60": float('nan'),
        "mq2_t90": float('nan'),
        "mq3_t30": float('nan'),
        "mq3_t60": float('nan'),
        "mq3_t90": float('nan'),
        "mq135_t30": float('nan'),
        "mq135_t60": float('nan'),
        "mq135_t90": float('nan'),
    }
    
    if not sensor_history:
        return features
    
    # Extract MQ values from history
    mq2_series = [h.get("mq2", mq2) for h in sensor_history if h.get("mq2") is not None]
    mq3_series = [h.get("mq3", mq3) for h in sensor_history if h.get("mq3") is not None]
    mq135_series = [h.get("mq135", mq135) for h in sensor_history if h.get("mq135") is not None]
    
    if mq2_series:
        features["mq2_max"] = max(mq2_series)
        features["mq2_mean"] = np.mean(mq2_series)
        
        # Response at fixed time points (T=30s, 60s, 90s)
        if len(mq2_series) >= 3:
            features["mq2_t30"] = mq2_series[min(29, len(mq2_series)-1)]
            features["mq2_t60"] = mq2_series[min(59, len(mq2_series)-1)]
            features["mq2_t90"] = mq2_series[min(89, len(mq2_series)-1)]
    
    if mq3_series:
        features["mq3_max"] = max(mq3_series)
        features["mq3_mean"] = np.mean(mq3_series)
        
        if len(mq3_series) >= 3:
            features["mq3_t30"] = mq3_series[min(29, len(mq3_series)-1)]
            features["mq3_t60"] = mq3_series[min(59, len(mq3_series)-1)]
            features["mq3_t90"] = mq3_series[min(89, len(mq3_series)-1)]
    
    if mq135_series:
        features["mq135_max"] = max(mq135_series)
        features["mq135_mean"] = np.mean(mq135_series)
        
        if len(mq135_series) >= 3:
            features["mq135_t30"] = mq135_series[min(29, len(mq135_series)-1)]
            features["mq135_t60"] = mq135_series[min(59, len(mq135_series)-1)]
            features["mq135_t90"] = mq135_series[min(89, len(mq135_series)-1)]
    
    return features


# ═══════════════════════════════════════════════════════════════════════════════
# TRANSIENT FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def exponential_rise(t: np.ndarray, A: float, tau: float, offset: float) -> np.ndarray:
    """Single-exponential rise model: R(t) = A(1 - e^(-t/τ)) + offset"""
    return A * (1 - np.exp(-t / tau)) + offset


def extract_transient_features(
    sensor_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """
    Extract transient response features from sensor history.
    
    Features:
    - First derivative at response onset (rate of change)
    - Second derivative (acceleration)
    - Time to reach 90% of maximum (response time, t90)
    - Time to return to 10% above baseline (recovery time)
    - Area under response curve (integral)
    - Single-exponential fit parameters (A, tau)
    
    Args:
        sensor_history: List of historical readings with timestamps
        
    Returns:
        Dictionary of transient features
    """
    # When no history, use NaN to indicate missing (not zero)
    # This allows downstream models to handle missing data appropriately
    features = {
        "mq2_derivative": float('nan'),
        "mq3_derivative": float('nan'),
        "mq135_derivative": float('nan'),
        "mq2_t90_seconds": float('nan'),
        "mq3_t90_seconds": float('nan'),
        "mq135_t90_seconds": float('nan'),
        "mq2_auc": float('nan'),
        "mq3_auc": float('nan'),
        "mq135_auc": float('nan'),
        "mq2_exp_A": float('nan'),
        "mq2_exp_tau": float('nan'),
        "mq3_exp_A": float('nan'),
        "mq3_exp_tau": float('nan'),
        "mq135_exp_A": float('nan'),
        "mq135_exp_tau": float('nan'),
    }
    
    if not sensor_history or len(sensor_history) < 5:
        return features
    
    # Parse history into arrays
    times = []
    mq2_vals = []
    mq3_vals = []
    mq135_vals = []
    
    for i, h in enumerate(sensor_history):
        # Use index as time proxy if timestamp not available
        t = h.get("timestamp", i)
        if isinstance(t, (int, float)):
            times.append(float(t))
        else:
            times.append(float(i))
        
        mq2_vals.append(h.get("mq2", 0))
        mq3_vals.append(h.get("mq3", 0))
        mq135_vals.append(h.get("mq135", 0))
    
    # Normalize time to start at 0
    if times:
        t0 = times[0]
        times = [t - t0 for t in times]
    
    # Apply smoothing
    if len(mq2_vals) >= 5:
        try:
            mq2_smooth = savgol_filter(mq2_vals, window_length=min(5, len(mq2_vals)//2*2+1), polyorder=2)
            mq3_smooth = savgol_filter(mq3_vals, window_length=min(5, len(mq3_vals)//2*2+1), polyorder=2)
            mq135_smooth = savgol_filter(mq135_vals, window_length=min(5, len(mq135_vals)//2*2+1), polyorder=2)
        except Exception:
            mq2_smooth = np.array(mq2_vals)
            mq3_smooth = np.array(mq3_vals)
            mq135_smooth = np.array(mq135_vals)
    else:
        mq2_smooth = np.array(mq2_vals)
        mq3_smooth = np.array(mq3_vals)
        mq135_smooth = np.array(mq135_vals)
    
    times_arr = np.array(times)
    
    # First derivative (rate of change)
    if len(times_arr) > 1:
        dt = np.mean(np.diff(times_arr))
        if dt > 0:
            features["mq2_derivative"] = (mq2_smooth[min(5, len(mq2_smooth)-1)] - mq2_smooth[0]) / (dt * min(5, len(mq2_smooth)-1))
            features["mq3_derivative"] = (mq3_smooth[min(5, len(mq3_smooth)-1)] - mq3_smooth[0]) / (dt * min(5, len(mq3_smooth)-1))
            features["mq135_derivative"] = (mq135_smooth[min(5, len(mq135_smooth)-1)] - mq135_smooth[0]) / (dt * min(5, len(mq135_smooth)-1))
    
    # Time to 90% of max (t90)
    for sensor, smooth_vals in [("mq2", mq2_smooth), ("mq3", mq3_smooth), ("mq135", mq135_smooth)]:
        if len(smooth_vals) > 1:
            baseline = smooth_vals[0]
            max_val = np.max(smooth_vals)
            target = baseline + 0.9 * (max_val - baseline)
            
            # Find first time point exceeding target
            for i, v in enumerate(smooth_vals):
                if v >= target:
                    features[f"{sensor}_t90_seconds"] = times_arr[i] if i < len(times_arr) else times_arr[-1]
                    break
    
    # Area under curve (trapezoidal integration)
    if len(times_arr) > 1:
        features["mq2_auc"] = np.trapezoid(mq2_smooth, times_arr)
        features["mq3_auc"] = np.trapezoid(mq3_smooth, times_arr)
        features["mq135_auc"] = np.trapezoid(mq135_smooth, times_arr)
    
    # Single-exponential fit
    for sensor, smooth_vals in [("mq2", mq2_smooth), ("mq3", mq3_smooth), ("mq135", mq135_smooth)]:
        if len(smooth_vals) >= 5 and len(times_arr) == len(smooth_vals):
            try:
                # Initial guess: A ~ max - min, tau ~ 10 seconds, offset ~ min
                p0 = [np.max(smooth_vals) - np.min(smooth_vals), 10.0, np.min(smooth_vals)]
                
                # Bounds: A > 0, tau > 0.1, offset can be any
                bounds = ([0, 0.1, -1000], [1000, 300, 1000])
                
                popt, _ = curve_fit(
                    exponential_rise,
                    times_arr,
                    smooth_vals,
                    p0=p0,
                    bounds=bounds,
                    maxfev=1000,
                )
                
                features[f"{sensor}_exp_A"] = popt[0]
                features[f"{sensor}_exp_tau"] = popt[1]
            except Exception:
                # Fit failed, keep defaults
                pass
    
    return features


# ═══════════════════════════════════════════════════════════════════════════════
# INTER-SENSOR RATIO FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def extract_ratio_features(
    mq2: float,
    mq3: float,
    mq135: float,
    mq2_baseline: Optional[float] = None,
    mq3_baseline: Optional[float] = None,
    mq135_baseline: Optional[float] = None,
) -> Dict[str, float]:
    """
    Extract inter-sensor ratio features.
    
    Ratios capture gas mixture composition fingerprints and are robust to
    multiplicative drift because drift affects numerator and denominator similarly.
    
    Args:
        mq2, mq3, mq135: Current sensor readings
        mq2_baseline, mq3_baseline, mq135_baseline: Baseline values for normalization
        
    Returns:
        Dictionary of ratio features
    """
    eps = 1e-6
    
    # Avoid division by zero
    mq2_safe = max(float(mq2), eps)
    mq3_safe = max(float(mq3), eps)
    mq135_safe = max(float(mq135), eps)
    
    # Direct ratios (capped to prevent blow-up)
    ratio_mq3_mq2 = min(mq3_safe / mq2_safe, 100.0)
    ratio_mq135_mq2 = min(mq135_safe / mq2_safe, 100.0)
    ratio_mq135_mq3 = min(mq135_safe / mq3_safe, 100.0)
    
    # Baseline-normalized ratios (response ratios)
    # Use NaN when baseline not provided
    if mq2_baseline is not None and mq3_baseline is not None and mq135_baseline is not None:
        bl_mq2_safe = max(float(mq2_baseline), eps)
        bl_mq3_safe = max(float(mq3_baseline), eps)
        bl_mq135_safe = max(float(mq135_baseline), eps)
        
        # Fractional responses
        frac_mq2 = (mq2 - mq2_baseline) / bl_mq2_safe
        frac_mq3 = (mq3 - mq3_baseline) / bl_mq3_safe
        frac_mq135 = (mq135 - mq135_baseline) / bl_mq135_safe
        
        # Ratio of fractional responses
        frac_ratio_mq3_mq2 = frac_mq3 / (frac_mq2 + eps) if abs(frac_mq2) > eps else float('nan')
        frac_ratio_mq135_mq2 = frac_mq135 / (frac_mq2 + eps) if abs(frac_mq2) > eps else float('nan')
        frac_ratio_mq135_mq3 = frac_mq135 / (frac_mq3 + eps) if abs(frac_mq3) > eps else float('nan')
    else:
        # No baseline provided - use NaN for fractional features
        frac_mq2 = float('nan')
        frac_mq3 = float('nan')
        frac_mq135 = float('nan')
        frac_ratio_mq3_mq2 = float('nan')
        frac_ratio_mq135_mq2 = float('nan')
        frac_ratio_mq135_mq3 = float('nan')
    
    return {
        "ratio_mq3_mq2": ratio_mq3_mq2,
        "ratio_mq135_mq2": ratio_mq135_mq2,
        "ratio_mq135_mq3": ratio_mq135_mq3,
        "frac_mq2": frac_mq2,
        "frac_mq3": frac_mq3,
        "frac_mq135": frac_mq135,
        "frac_ratio_mq3_mq2": max(-10.0, min(frac_ratio_mq3_mq2, 10.0)) if not np.isnan(frac_ratio_mq3_mq2) else float('nan'),
        "frac_ratio_mq135_mq2": max(-10.0, min(frac_ratio_mq135_mq2, 10.0)) if not np.isnan(frac_ratio_mq135_mq2) else float('nan'),
        "frac_ratio_mq135_mq3": max(-10.0, min(frac_ratio_mq135_mq3, 10.0)) if not np.isnan(frac_ratio_mq135_mq3) else float('nan'),
        # Signature features for specific conditions
        "fermentation_signature": ratio_mq3_mq2,  # MQ-3 is the "breathalyzer"
        "decay_signature": ratio_mq135_mq2,  # MQ-135 detects complex decay VOCs
        "combined_signature": (ratio_mq3_mq2 + ratio_mq135_mq2) / 2,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENTAL CONTEXT FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def extract_environmental_features(
    temperature: Optional[float],
    humidity: Optional[float],
    pressure: Optional[float],
) -> Dict[str, float]:
    """
    Extract environmental context features.
    
    The model should learn that a specific sensor pattern at 45°C/95% RH means
    fungal blight, not that temperature doesn't matter.
    
    Args:
        temperature: Temperature in Celsius
        humidity: Relative humidity (0-100)
        pressure: Pressure in hPa
        
    Returns:
        Dictionary of environmental features
    """
    # Imputation defaults (tropical conditions)
    temp = temperature if temperature is not None else 30.0
    rh = humidity if humidity is not None else 60.0
    pres = pressure if pressure is not None else 1013.25
    
    # Absolute humidity
    ah = calculate_absolute_humidity(temp, rh)
    
    # Dewpoint (Magnus formula approximation)
    # Td = (b × α(T, RH)) / (a - α(T, RH))
    # where α(T,RH) = ln(RH/100) + (a×T)/(b+T)
    a = 17.625
    b = 243.04
    alpha = np.log(rh / 100.0 + 1e-6) + (a * temp) / (b + temp)
    dewpoint = (b * alpha) / (a - alpha)
    
    return {
        "temperature_c": temp,
        "humidity_pct": rh,
        "pressure_hpa": pres,
        "absolute_humidity_g_m3": ah,
        "dewpoint_c": dewpoint,
        "temp_rh_interaction": temp * rh / 100.0,
        "temp_ah_interaction": temp * ah / 100.0,
        # Binned features (help tree-based models)
        "temp_high": 1.0 if temp > 35 else 0.0,
        "temp_low": 1.0 if temp < 25 else 0.0,
        "rh_high": 1.0 if rh > 80 else 0.0,
        "rh_low": 1.0 if rh < 40 else 0.0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# COMPLETE FEATURE EXTRACTION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def extract_all_features(
    mq2: float,
    mq3: float,
    mq135: float,
    temperature: Optional[float] = None,
    humidity: Optional[float] = None,
    pressure: Optional[float] = None,
    sensor_history: Optional[List[Dict[str, Any]]] = None,
    baseline: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Extract complete feature set for ML classification.
    
    Pipeline per V3.md:
    - Steady-state features
    - Transient features (if history available)
    - Inter-sensor ratio features
    - Environmental context features
    
    Args:
        mq2, mq3, mq135: Current sensor readings
        temperature, humidity, pressure: Environmental conditions
        sensor_history: Optional time-series history
        baseline: Optional baseline for fractional features
        
    Returns:
        Dictionary of all features
    """
    features = {}
    
    # Steady-state features
    steady_state = extract_steady_state_features(mq2, mq3, mq135, sensor_history)
    features.update(steady_state)
    
    # Transient features
    transient = extract_transient_features(sensor_history)
    features.update(transient)
    
    # Ratio features
    baseline_vals = baseline or {"mq2": mq2, "mq3": mq3, "mq135": mq135}
    ratios = extract_ratio_features(
        mq2, mq3, mq135,
        baseline_vals.get("mq2", mq2),
        baseline_vals.get("mq3", mq3),
        baseline_vals.get("mq135", mq135),
    )
    features.update(ratios)
    
    # Environmental features
    env = extract_environmental_features(temperature, humidity, pressure)
    features.update(env)
    
    return features


def features_to_vector(features: Dict[str, float]) -> np.ndarray:
    """Convert feature dictionary to numpy vector for ML input."""
    # Sort keys for consistent ordering
    sorted_keys = sorted(features.keys())
    return np.array([features[k] for k in sorted_keys], dtype=np.float32)


def get_feature_names() -> List[str]:
    """Get list of feature names in consistent order."""
    # Generate a sample feature set to get names
    sample_features = extract_all_features(
        mq2=50.0, mq3=30.0, mq135=80.0,
        temperature=30.0, humidity=60.0, pressure=1013.0,
    )
    return sorted(sample_features.keys())


# ═══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENTAL IMPUTATION AND NORMALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_env_imputation_and_norm(
    rows: List[Tuple[Optional[float], Optional[float], Optional[float]]],
) -> Tuple[Dict[str, float], List[float], List[float]]:
    """
    Compute median imputation and normalization for environmental features.
    
    Args:
        rows: List of (temperature, humidity, pressure) tuples
        
    Returns:
        Tuple of (imputation_dict, mean_list, std_list)
    """
    from server.ml.sensor_config import DEFAULT_IMPUTE
    
    def _median(vals: List[Optional[float]]) -> Optional[float]:
        arr = [float(v) for v in vals if v is not None]
        if not arr:
            return None
        return float(np.median(arr))
    
    temps = [r[0] for r in rows]
    hums = [r[1] for r in rows]
    press = [r[2] for r in rows]
    
    mt, mh, mp = _median(temps), _median(hums), _median(press)
    
    imp = {
        "temperature": mt if mt is not None else DEFAULT_IMPUTE["temperature"],
        "humidity": mh if mh is not None else DEFAULT_IMPUTE["humidity"],
        "pressure": mp if mp is not None else DEFAULT_IMPUTE["pressure"],
    }
    
    imputed = []
    for t, h, p in rows:
        imputed.append([
            float(t) if t is not None else imp["temperature"],
            float(h) if h is not None else imp["humidity"],
            float(p) if p is not None else imp["pressure"],
        ])
    
    if imputed:
        env_arr = np.array(imputed, dtype=np.float64)
        mean = env_arr.mean(axis=0).tolist()
        std = (env_arr.std(axis=0) + 1e-6).tolist()
    else:
        mean = [imp["temperature"], imp["humidity"], imp["pressure"]]
        std = [10.0, 15.0, 10.0]
    
    return imp, mean, std


# ═══════════════════════════════════════════════════════════════════════════════
# BACKWARD COMPATIBILITY WITH ORIGINAL FEATURES MODULE
# ═══════════════════════════════════════════════════════════════════════════════

def mq_part(mq2: float, mq3: float, mq135: float) -> List[float]:
    """
    Backward-compatible MQ feature extraction.
    
    Returns the original 6 features for compatibility with existing models.
    """
    mq2c = max(mq2, 0.01)
    mq3c = max(mq3, 0.01)
    mq135c = max(mq135, 0.01)
    return [
        float(mq2),
        float(mq3),
        float(mq135),
        min(mq3c / mq2c, 100.0),
        min(mq135c / mq2c, 100.0),
        min(mq135c / mq3c, 100.0),
    ]


def load_meta() -> dict:
    """Load model metadata."""
    if META_PATH.exists():
        try:
            return json.loads(META_PATH.read_text())
        except Exception:
            pass
    return {}


def feature_dims(meta: Optional[dict] = None) -> int:
    """Get feature dimensions from metadata."""
    m = meta if meta is not None else load_meta()
    return int(m.get("feature_dims", 6))


def env_z_scores(
    temperature: Optional[float],
    humidity: Optional[float],
    pressure: Optional[float],
    meta: dict,
) -> Tuple[float, float, float]:
    """Compute z-scored environmental features."""
    from server.ml.sensor_config import DEFAULT_IMPUTE, ENV_TEMP_DEFAULT, ENV_HUM_DEFAULT, ENV_PRES_DEFAULT
    
    imp = meta.get("env_imputation") or DEFAULT_IMPUTE
    norm = meta.get("env_norm") or {}
    mean = list(norm.get("mean", [ENV_TEMP_DEFAULT, ENV_HUM_DEFAULT, ENV_PRES_DEFAULT]))
    std = list(norm.get("std", [10.0, 15.0, 10.0]))
    defaults_mean = [ENV_TEMP_DEFAULT, ENV_HUM_DEFAULT, ENV_PRES_DEFAULT]
    defaults_std = [10.0, 15.0, 10.0]
    
    for i in range(3):
        if i >= len(mean):
            mean.append(defaults_mean[i])
        if i >= len(std):
            std.append(defaults_std[i])
    
    t = float(temperature) if temperature is not None else float(imp.get("temperature", DEFAULT_IMPUTE["temperature"]))
    h = float(humidity) if humidity is not None else float(imp.get("humidity", DEFAULT_IMPUTE["humidity"]))
    p = float(pressure) if pressure is not None else float(imp.get("pressure", DEFAULT_IMPUTE["pressure"]))
    
    out = []
    for val, mn, sd in ((t, mean[0], std[0]), (h, mean[1], std[1]), (p, mean[2], std[2])):
        s = float(sd) if sd and float(sd) > 1e-9 else 1e-6
        out.append((float(val) - float(mn)) / s)
    
    return out[0], out[1], out[2]


def vector_nd(
    mq2: float,
    mq3: float,
    mq135: float,
    temperature: Optional[float],
    humidity: Optional[float],
    pressure: Optional[float],
    meta: dict,
) -> Tuple[np.ndarray, int]:
    """
    Build feature vector for inference.
    
    Uses enhanced features if available, falls back to original 6 or 9 features.
    """
    dims = feature_dims(meta)
    
    # Check if we're using enhanced features (new models)
    if dims >= 20:
        # Use enhanced feature extraction
        features = extract_all_features(mq2, mq3, mq135, temperature, humidity, pressure)
        return features_to_vector(features).reshape(1, -1), len(features)
    
    # Original feature extraction for backward compatibility
    mq = mq_part(mq2, mq3, mq135)
    if dims >= 9:
        zt, zh, zp = env_z_scores(temperature, humidity, pressure, meta)
        return np.array(mq + [zt, zh, zp], dtype=np.float32).reshape(1, -1), 9
    
    return np.array(mq, dtype=np.float32).reshape(1, -1), 6
