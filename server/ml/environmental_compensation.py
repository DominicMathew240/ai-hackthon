"""
Environmental compensation for MQ-series sensors.

Implements temperature and humidity correction based on manufacturer datasheet curves
and absolute humidity calculations per V3.md Phase 1 specifications.
"""
import math
from datetime import datetime, timezone
from typing import Optional, Tuple

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
# ABSOLUTE HUMIDITY CALCULATION (Magnus formula)
# ═══════════════════════════════════════════════════════════════════════════════

def calculate_absolute_humidity(temperature_c: float, relative_humidity_pct: float) -> float:
    """
    Calculate absolute humidity (g/m³) from temperature and relative humidity.
    
    Uses the Magnus formula for vapor pressure, then converts to absolute humidity.
    This collapses the 2D T/RH compensation problem into 1D for better accuracy.
    
    Formula: AH = (6.112 × e^(17.67×T/(T+243.5)) × RH × 2.1674) / (273.15 + T)  [g/m³]
    
    Args:
        temperature_c: Temperature in Celsius
        relative_humidity_pct: Relative humidity (0-100)
        
    Returns:
        Absolute humidity in g/m³
    """
    if temperature_c is None or relative_humidity_pct is None:
        return 15.0  # Default tropical value ~30°C, 50% RH
    
    # Clamp to realistic bounds
    t = max(-20.0, min(float(temperature_c), 60.0))
    rh = max(0.0, min(float(relative_humidity_pct), 100.0))
    
    # Magnus formula for saturation vapor pressure (hPa)
    # Using the more accurate Sonntag (1990) coefficients
    es = 6.112 * math.exp((17.67 * t) / (t + 243.5))
    
    # Actual vapor pressure
    e = es * (rh / 100.0)
    
    # Absolute humidity (g/m³)
    ah = (e * 2.1674) / (273.15 + t)
    
    return ah


# ═══════════════════════════════════════════════════════════════════════════════
# WINSEN SENSOR COMPENSATION CURVES
# ═══════════════════════════════════════════════════════════════════════════════

# Bilinear correction coefficients for MQ-2, MQ-3, MQ-135
# Based on Winsen datasheet curves digitized at 20°C, 55% RH reference
# Format: (aaH, baH, abH, bbH) for correction = (aaH×H×T) + (baH×T) + (abH×H) + bbH

MQ2_WINSEN_COEFFS = {
    # MQ-2: Methane, Butane, LPG, Smoke
    # More sensitive to temperature than humidity
    "aaH": -0.00015,  # H×T interaction
    "baH": -0.008,    # T dependence
    "abH": -0.003,    # H dependence  
    "bbH": 1.25,      # Baseline offset
}

MQ3_WINSEN_COEFFS = {
    # MQ-3: Alcohol, Ethanol (the "breathalyzer" sensor)
    # Strong temperature dependence, moderate humidity
    "aaH": -0.0002,
    "baH": -0.012,
    "abH": -0.004,
    "bbH": 1.35,
}

MQ135_WINSEN_COEFFS = {
    # MQ-135: NH3, NOx, Benzene, Smoke, CO2
    # Balanced T/H sensitivity
    "aaH": -0.00012,
    "baH": -0.006,
    "abH": -0.0025,
    "bbH": 1.15,
}


def compute_winsen_correction(
    temperature_c: float,
    relative_humidity_pct: float,
    coeffs: dict
) -> float:
    """
    Compute Winsen bilinear correction factor.
    
    correction_factor = (aaH × H × T) + (baH × T) + (abH × H) + bbH
    
    Rs_compensated = Rs_measured / correction_factor
    
    Args:
        temperature_c: Temperature in Celsius
        relative_humidity_pct: Relative humidity (0-100)
        coeffs: Dictionary with aaH, baH, abH, bbH coefficients
        
    Returns:
        Correction factor (multiply raw by this, or divide compensated by this)
    """
    t = float(temperature_c)
    h = float(relative_humidity_pct)
    
    correction = (
        coeffs["aaH"] * h * t +
        coeffs["baH"] * t +
        coeffs["abH"] * h +
        coeffs["bbH"]
    )
    
    # Clamp to reasonable bounds
    return max(0.3, min(correction, 3.0))


def compensate_mq_reading(
    raw_value: float,
    temperature_c: Optional[float],
    relative_humidity_pct: Optional[float],
    sensor_type: str = "mq2",
    reference_temp: float = 25.0,
    reference_rh: float = 50.0,
) -> Tuple[float, float]:
    """
    Apply environmental compensation to an MQ sensor reading.
    
    Args:
        raw_value: Raw sensor reading (ppm or ratio)
        temperature_c: Current temperature in Celsius
        relative_humidity_pct: Current relative humidity (0-100)
        sensor_type: 'mq2', 'mq3', or 'mq135'
        reference_temp: Reference temperature for compensation target
        reference_rh: Reference humidity for compensation target
        
    Returns:
        Tuple of (compensated_value, correction_factor_applied)
    """
    if temperature_c is None or relative_humidity_pct is None:
        return raw_value, 1.0
    
    # Select coefficients
    coeffs = MQ2_WINSEN_COEFFS
    if sensor_type == "mq3":
        coeffs = MQ3_WINSEN_COEFFS
    elif sensor_type == "mq135":
        coeffs = MQ135_WINSEN_COEFFS
    
    # Compute correction at current conditions
    current_correction = compute_winsen_correction(temperature_c, relative_humidity_pct, coeffs)
    
    # Compute correction at reference conditions
    reference_correction = compute_winsen_correction(reference_temp, reference_rh, coeffs)
    
    # Normalize: value at reference = value at current × (reference_correction / current_correction)
    correction_ratio = reference_correction / current_correction
    compensated = raw_value * correction_ratio
    
    return compensated, correction_ratio


# ═══════════════════════════════════════════════════════════════════════════════
# GATED EXPONENTIAL MOVING AVERAGE (EMA) BASELINE TRACKING
# ═══════════════════════════════════════════════════════════════════════════════

class GatedEMABaselineTracker:
    """
    Gated EMA baseline tracker for continuous drift compensation.
    
    Updates baseline continuously with: baseline[n+1] = α × reading[n] + (1−α) × baseline[n]
    where α = 0.001–0.005 (time constant ~3–16 minutes at 1 Hz sampling).
    
    The update is gated: only updates when "clean air" conditions are detected
    (low variance across sensors, readings stable for ≥2 minutes).
    """
    
    def __init__(
        self,
        alpha: float = 0.002,  # ~8 minute time constant at 1Hz
        variance_threshold: float = 10.0,  # ppm² - max variance for clean air
        stability_window: int = 120,  # samples (~2 minutes at 1Hz)
        min_baseline: float = 1.0,  # Minimum valid baseline value
    ):
        self.alpha = alpha
        self.variance_threshold = variance_threshold
        self.stability_window = stability_window
        self.min_baseline = min_baseline
        
        # Baseline values
        self.baseline_mq2: Optional[float] = None
        self.baseline_mq3: Optional[float] = None
        self.baseline_mq135: Optional[float] = None
        
        # History for stability detection
        self.mq2_history: list = []
        self.mq3_history: list = []
        self.mq135_history: list = []
        
        # Environmental conditions at last baseline capture
        self.baseline_temp: Optional[float] = None
        self.baseline_rh: Optional[float] = None
        
    def _is_clean_air(self) -> bool:
        """Detect clean air conditions based on sensor stability."""
        if len(self.mq2_history) < self.stability_window:
            return False
        
        # Get recent window
        mq2_window = self.mq2_history[-self.stability_window:]
        mq3_window = self.mq3_history[-self.stability_window:]
        mq135_window = self.mq135_history[-self.stability_window:]
        
        # Check variance
        var_mq2 = np.var(mq2_window) if len(mq2_window) > 1 else 0
        var_mq3 = np.var(mq3_window) if len(mq3_window) > 1 else 0
        var_mq135 = np.var(mq135_window) if len(mq135_window) > 1 else 0
        
        # Clean air = all sensors stable
        max_var = max(var_mq2, var_mq3, var_mq135)
        return max_var < self.variance_threshold
    
    def update(
        self,
        mq2: float,
        mq3: float,
        mq135: float,
        temperature: Optional[float] = None,
        humidity: Optional[float] = None,
    ) -> dict:
        """
        Update tracker with new sensor reading.
        
        Args:
            mq2, mq3, mq135: Current sensor readings
            temperature, humidity: Optional environmental conditions
            
        Returns:
            Dictionary with current baseline values and gate status
        """
        # Add to history
        self.mq2_history.append(mq2)
        self.mq3_history.append(mq3)
        self.mq135_history.append(mq135)
        
        # Trim history
        max_history = self.stability_window * 2
        if len(self.mq2_history) > max_history:
            self.mq2_history = self.mq2_history[-max_history:]
            self.mq3_history = self.mq3_history[-max_history:]
            self.mq135_history = self.mq135_history[-max_history:]
        
        # Initialize baseline on first call
        if self.baseline_mq2 is None:
            self.baseline_mq2 = max(mq2, self.min_baseline)
            self.baseline_mq3 = max(mq3, self.min_baseline)
            self.baseline_mq135 = max(mq135, self.min_baseline)
            self.baseline_temp = temperature
            self.baseline_rh = humidity
            return {
                "mq2": self.baseline_mq2,
                "mq3": self.baseline_mq3,
                "mq135": self.baseline_mq135,
                "updated": True,
                "gated": False,
                "reason": "initialization",
            }
        
        # Check gate condition
        is_clean = self._is_clean_air()
        
        if is_clean:
            # Apply EMA update
            self.baseline_mq2 = (1 - self.alpha) * self.baseline_mq2 + self.alpha * max(mq2, self.min_baseline)
            self.baseline_mq3 = (1 - self.alpha) * self.baseline_mq3 + self.alpha * max(mq3, self.min_baseline)
            self.baseline_mq135 = (1 - self.alpha) * self.baseline_mq135 + self.alpha * max(mq135, self.min_baseline)
            self.baseline_temp = temperature
            self.baseline_rh = humidity
            
            return {
                "mq2": self.baseline_mq2,
                "mq3": self.baseline_mq3,
                "mq135": self.baseline_mq135,
                "updated": True,
                "gated": True,
                "reason": "clean_air_detected",
            }
        
        return {
            "mq2": self.baseline_mq2,
            "mq3": self.baseline_mq3,
            "mq135": self.baseline_mq135,
            "updated": False,
            "gated": True,
            "reason": "gas_event_in_progress",
        }
    
    def get_baseline(self) -> Optional[dict]:
        """Get current baseline values."""
        if self.baseline_mq2 is None:
            return None
        return {
            "mq2": self.baseline_mq2,
            "mq3": self.baseline_mq3,
            "mq135": self.baseline_mq135,
            "temperature": self.baseline_temp,
            "humidity": self.baseline_rh,
        }
    
    def reset(self):
        """Reset tracker to initial state."""
        self.baseline_mq2 = None
        self.baseline_mq3 = None
        self.baseline_mq135 = None
        self.baseline_temp = None
        self.baseline_rh = None
        self.mq2_history.clear()
        self.mq3_history.clear()
        self.mq135_history.clear()
    
    def to_dict(self) -> dict:
        """Convert tracker state to dictionary for serialization."""
        return {
            "alpha": self.alpha,
            "variance_threshold": self.variance_threshold,
            "stability_window": self.stability_window,
            "min_baseline": self.min_baseline,
            "baseline_mq2": self.baseline_mq2,
            "baseline_mq3": self.baseline_mq3,
            "baseline_mq135": self.baseline_mq135,
            "baseline_temp": self.baseline_temp,
            "baseline_rh": self.baseline_rh,
            "mq2_history": self.mq2_history[-self.stability_window:] if self.mq2_history else [],
            "mq3_history": self.mq3_history[-self.stability_window:] if self.mq3_history else [],
            "mq135_history": self.mq135_history[-self.stability_window:] if self.mq135_history else [],
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "GatedEMABaselineTracker":
        """Restore tracker from dictionary."""
        tracker = cls(
            alpha=data.get("alpha", 0.002),
            variance_threshold=data.get("variance_threshold", 10.0),
            stability_window=data.get("stability_window", 120),
            min_baseline=data.get("min_baseline", 1.0),
        )
        
        tracker.baseline_mq2 = data.get("baseline_mq2")
        tracker.baseline_mq3 = data.get("baseline_mq3")
        tracker.baseline_mq135 = data.get("baseline_mq135")
        tracker.baseline_temp = data.get("baseline_temp")
        tracker.baseline_rh = data.get("baseline_rh")
        tracker.mq2_history = data.get("mq2_history", [])
        tracker.mq3_history = data.get("mq3_history", [])
        tracker.mq135_history = data.get("mq135_history", [])
        
        return tracker


# ═══════════════════════════════════════════════════════════════════════════════
# COMPLETE ENVIRONMENTAL COMPENSATION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def apply_full_compensation(
    mq2: float,
    mq3: float,
    mq135: float,
    temperature: Optional[float],
    humidity: Optional[float],
    baseline: Optional[dict] = None,
    use_environmental_compensation: bool = True,
    reference_temp: float = 25.0,
    reference_rh: float = 50.0,
) -> dict:
    """
    Apply complete environmental compensation pipeline.
    
    Pipeline (per V3.md):
    1. Environmental compensation (T/RH correction using Winsen curves)
    2. Fractional baseline correction (response = (Rs - Rs_baseline) / Rs_baseline)
    
    Args:
        mq2, mq3, mq135: Raw sensor readings
        temperature, humidity: Environmental conditions
        baseline: Static baseline for fractional correction (optional)
        use_environmental_compensation: Whether to apply T/RH correction
        reference_temp, reference_rh: Reference conditions
        
    Returns:
        Dictionary with compensated values and metadata
    """
    result = {
        "original": {"mq2": mq2, "mq3": mq3, "mq135": mq135},
        "environmental_compensation_applied": False,
        "baseline_correction_applied": False,
        "compensated": {"mq2": mq2, "mq3": mq3, "mq135": mq135},
        "correction_factors": {"mq2": 1.0, "mq3": 1.0, "mq135": 1.0},
        "absolute_humidity_g_m3": None,
    }
    
    # Step 1: Environmental compensation
    if use_environmental_compensation and temperature is not None and humidity is not None:
        # Calculate absolute humidity for reference
        ah = calculate_absolute_humidity(temperature, humidity)
        result["absolute_humidity_g_m3"] = round(ah, 2)
        
        # Compensate each sensor
        mq2_comp, cf_mq2 = compensate_mq_reading(
            mq2, temperature, humidity, "mq2", reference_temp, reference_rh
        )
        mq3_comp, cf_mq3 = compensate_mq_reading(
            mq3, temperature, humidity, "mq3", reference_temp, reference_rh
        )
        mq135_comp, cf_mq135 = compensate_mq_reading(
            mq135, temperature, humidity, "mq135", reference_temp, reference_rh
        )
        
        result["compensated"]["mq2"] = mq2_comp
        result["compensated"]["mq3"] = mq3_comp
        result["compensated"]["mq135"] = mq135_comp
        result["correction_factors"]["mq2"] = round(cf_mq2, 4)
        result["correction_factors"]["mq3"] = round(cf_mq3, 4)
        result["correction_factors"]["mq135"] = round(cf_mq135, 4)
        result["environmental_compensation_applied"] = True
    
    # Step 2: Fractional baseline correction
    if baseline:
        eps = 1e-6
        
        # Get baseline values (use environmental-compensated values if available)
        mq2_raw = result["compensated"]["mq2"]
        mq3_raw = result["compensated"]["mq3"]
        mq135_raw = result["compensated"]["mq135"]
        
        # Apply fractional correction: (Rs - Rs_baseline) / Rs_baseline
        mq2_frac = (mq2_raw - baseline.get("mq2", mq2_raw)) / (baseline.get("mq2", mq2_raw) + eps)
        mq3_frac = (mq3_raw - baseline.get("mq3", mq3_raw)) / (baseline.get("mq3", mq3_raw) + eps)
        mq135_frac = (mq135_raw - baseline.get("mq135", mq135_raw)) / (baseline.get("mq135", mq135_raw) + eps)
        
        # Clip to reasonable bounds
        mq2_frac = max(-0.5, min(mq2_frac, 5.0))
        mq3_frac = max(-0.5, min(mq3_frac, 5.0))
        mq135_frac = max(-0.5, min(mq135_frac, 5.0))
        
        result["compensated"]["mq2"] = mq2_frac
        result["compensated"]["mq3"] = mq3_frac
        result["compensated"]["mq135"] = mq135_frac
        result["baseline_correction_applied"] = True
    
    return result
