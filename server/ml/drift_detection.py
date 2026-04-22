"""
Drift Detection for Production E-Nose Systems

Implements multiple drift detection algorithms:
1. Population Stability Index (PSI) - distribution shift detection
2. Kolmogorov-Smirnov test - statistical test for distribution changes
3. ADWIN (Adaptive Windowing) - streaming drift detection
4. Rolling F1 monitoring - performance-based drift detection

Drift Triggers:
- PSI > 0.25: Significant drift detected
- KS test p < 0.05: Distribution shift
- F1 drops >10% relative: Performance degradation
- ADWIN: Change in data stream statistics

Retraining Strategy:
1. F1 drops >10% relative → Immediate investigation
2. PSI > 0.2 on any sensor → Schedule retraining
3. Scheduled: Pre-monsoon (October) and pre-dry season (April)
4. Minimum interval: Weekly to avoid model churn

Reference: compass_artifact_wf-92c07cc5-be37-4efe-aef0-61a7916e93a8_text_markdown.md
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Deque, Callable
from collections import deque
from pathlib import Path

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# DRIFT THRESHOLDS (from gold standard)
# ═══════════════════════════════════════════════════════════════════════════════

PSI_THRESHOLDS = {
    "no_change": 0.1,       # PSI < 0.1: No significant change
    "moderate": 0.25,       # 0.1 ≤ PSI < 0.25: Moderate drift
    "significant": 0.25,    # PSI ≥ 0.25: Significant drift (action required)
}

KS_THRESHOLD = 0.05         # p-value threshold for KS test

F1_DROP_THRESHOLD = 0.10    # 10% relative drop triggers retraining

# Sensor channel names
SENSOR_CHANNELS = ["mq2", "mq3", "mq135", "temperature", "humidity", "pressure"]


@dataclass
class DriftReport:
    """Comprehensive drift detection report."""
    # PSI results
    psi_scores: Dict[str, float] = field(default_factory=dict)
    psi_drift_detected: bool = False
    psi_drift_channels: List[str] = field(default_factory=list)
    
    # KS test results
    ks_stats: Dict[str, float] = field(default_factory=dict)
    ks_pvalues: Dict[str, float] = field(default_factory=dict)
    ks_drift_detected: bool = False
    ks_drift_channels: List[str] = field(default_factory=list)
    
    # ADWIN results
    adwin_drift_detected: bool = False
    adwin_drift_points: List[int] = field(default_factory=list)
    
    # F1 monitoring
    current_f1: Optional[float] = None
    f1_baseline: Optional[float] = None
    f1_drop_detected: bool = False
    f1_relative_drop: float = 0.0
    
    # Overall assessment
    is_drift_detected: bool = False
    drift_sources: List[str] = field(default_factory=list)
    severity: str = "none"  # none, moderate, critical
    
    # Recommendations
    recommend_retraining: bool = False
    recommend_investigation: bool = False
    
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "psi_scores": {k: round(v, 4) for k, v in self.psi_scores.items()},
            "psi_drift_detected": self.psi_drift_detected,
            "psi_drift_channels": self.psi_drift_channels,
            "ks_stats": {k: round(v, 4) for k, v in self.ks_stats.items()},
            "ks_pvalues": {k: round(v, 4) for k, v in self.ks_pvalues.items()},
            "ks_drift_detected": self.ks_drift_detected,
            "ks_drift_channels": self.ks_drift_channels,
            "adwin_drift_detected": self.adwin_drift_detected,
            "adwin_drift_points": self.adwin_drift_points,
            "current_f1": round(self.current_f1, 4) if self.current_f1 else None,
            "f1_baseline": round(self.f1_baseline, 4) if self.f1_baseline else None,
            "f1_drop_detected": self.f1_drop_detected,
            "f1_relative_drop": round(self.f1_relative_drop, 4),
            "is_drift_detected": self.is_drift_detected,
            "drift_sources": self.drift_sources,
            "severity": self.severity,
            "recommend_retraining": self.recommend_retraining,
            "recommend_investigation": self.recommend_investigation,
            "timestamp": self.timestamp,
        }


class PSICalculator:
    """
    Population Stability Index calculator for distribution drift detection.
    
    PSI measures the shift in distribution between a reference (baseline) dataset
    and a current dataset. It's commonly used in credit scoring and is ideal
    for sensor drift detection.
    
    Formula: PSI = Σ (Current% - Reference%) × ln(Current% / Reference%)
    
    Interpretation:
    - PSI < 0.1: No significant change
    - 0.1 ≤ PSI < 0.25: Moderate drift (monitor closely)
    - PSI ≥ 0.25: Significant drift (action required)
    """
    
    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self.bins: Optional[np.ndarray] = None
    
    def fit_reference(self, reference_data: np.ndarray):
        """Fit bins on reference data."""
        # Create percentile-based bins
        self.bins = np.percentile(
            reference_data,
            np.linspace(0, 100, self.n_bins + 1)
        )
        self.bins[0] = -np.inf
        self.bins[-1] = np.inf
    
    def calculate_psi(
        self,
        reference_data: np.ndarray,
        current_data: np.ndarray,
    ) -> float:
        """Calculate PSI between reference and current data."""
        if self.bins is None:
            self.fit_reference(reference_data)
        
        # Calculate distributions
        ref_hist, _ = np.histogram(reference_data, bins=self.bins)
        curr_hist, _ = np.histogram(current_data, bins=self.bins)
        
        # Add epsilon to avoid division by zero
        epsilon = 1e-10
        ref_dist = (ref_hist + epsilon) / (len(reference_data) + epsilon * self.n_bins)
        curr_dist = (curr_hist + epsilon) / (len(current_data) + epsilon * self.n_bins)
        
        # Calculate PSI
        psi = 0.0
        for p_ref, p_curr in zip(ref_dist, curr_dist):
            if p_ref > 0 and p_curr > 0:
                psi += (p_curr - p_ref) * np.log(p_curr / p_ref)
        
        return psi
    
    def calculate_multi_feature(
        self,
        reference_data: np.ndarray,
        current_data: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, float]:
        """Calculate PSI for multiple features."""
        psi_scores = {}
        
        for i, feature_name in enumerate(feature_names):
            ref_values = reference_data[:, i]
            curr_values = current_data[:, i]
            
            # Fit bins on combined data for fair comparison
            combined = np.concatenate([ref_values, curr_values])
            self.fit_reference(combined)
            
            psi = self.calculate_psi(ref_values, curr_values)
            psi_scores[feature_name] = psi
        
        return psi_scores


class KSTestDriftDetector:
    """
    Kolmogorov-Smirnov test for distribution drift detection.
    
    The KS test is a non-parametric test that compares two samples
to determine if they come from the same distribution.
    
    p-value < 0.05: Reject null hypothesis (distributions are different)
    """
    
    def detect(
        self,
        reference_data: np.ndarray,
        current_data: np.ndarray,
        feature_names: List[str],
        threshold: float = KS_THRESHOLD,
    ) -> Tuple[Dict[str, float], Dict[str, float], List[str]]:
        """
        Run KS test on all features.
        
        Returns:
            ks_stats: KS statistic for each feature
            p_values: p-value for each feature
            drift_channels: List of features with significant drift
        """
        ks_stats = {}
        p_values = {}
        drift_channels = []
        
        for i, feature_name in enumerate(feature_names):
            ref_values = reference_data[:, i]
            curr_values = current_data[:, i]
            
            # Perform 2-sample KS test
            ks_stat, p_value = stats.ks_2samp(ref_values, curr_values)
            
            ks_stats[feature_name] = ks_stat
            p_values[feature_name] = p_value
            
            # Flag drift if p < threshold
            if p_value < threshold:
                drift_channels.append(feature_name)
        
        return ks_stats, p_values, drift_channels


class ADWIN:
    """
    ADaptive WINdowing algorithm for streaming drift detection.
    
    ADWIN maintains a variable-size window of recent data and automatically
    shrinks or expands based on whether changes are detected. When two
    sub-windows show statistically significant differences, drift is declared.
    
    Reference: Bifet & Gavalda (2007) "Learning from Time-Changing Data"
    
    Key parameters:
    - delta: Confidence level (default 0.002)
    - min_window_size: Minimum observations before testing (default 30)
    """
    
    def __init__(self, delta: float = 0.002, min_window_size: int = 30):
        self.delta = delta
        self.min_window_size = min_window_size
        self.window: Deque[float] = deque()
        self.variance_window: Deque[float] = deque()
        self.drift_detected: bool = False
        self.drift_points: List[int] = []
        self.n_observations: int = 0
    
    def add_element(self, value: float) -> bool:
        """
        Add a new observation to the window.
        
        Returns:
            True if drift was detected at this observation
        """
        self.n_observations += 1
        self.window.append(value)
        self.variance_window.append(value ** 2)
        
        self.drift_detected = False
        
        # Don't test until we have enough observations
        if len(self.window) < self.min_window_size * 2:
            return False
        
        # Check for drift by testing split points
        for split_idx in range(self.min_window_size, len(self.window) - self.min_window_size):
            w0 = list(self.window)[:split_idx]
            w1 = list(self.window)[split_idx:]
            
            if self._test_windows(w0, w1):
                # Drift detected - truncate window
                self.drift_detected = True
                self.drift_points.append(self.n_observations)
                
                # Keep only recent data
                keep_size = len(w1)
                while len(self.window) > keep_size:
                    self.window.popleft()
                    self.variance_window.popleft()
                
                logger.info(f"ADWIN drift detected at observation {self.n_observations}")
                return True
        
        return False
    
    def _test_windows(self, w0: List[float], w1: List[float]) -> bool:
        """Test if two windows come from different distributions."""
        n0, n1 = len(w0), len(w1)
        
        if n0 < self.min_window_size or n1 < self.min_window_size:
            return False
        
        mean0, mean1 = np.mean(w0), np.mean(w1)
        var0, var1 = np.var(w0, ddof=1), np.var(w1, ddof=1)
        
        # Avoid division by zero
        if var0 == 0 and var1 == 0:
            return False
        
        # Pooled standard error
        se = np.sqrt(var0 / n0 + var1 / n1)
        if se == 0:
            return False
        
        # Test statistic
        t_stat = abs(mean0 - mean1) / se
        
        # Critical value (simplified)
        # More conservative than exact calculation
        critical_value = 2.5  # Approximate for delta=0.002
        
        return t_stat > critical_value
    
    def get_info(self) -> Dict:
        """Get current window statistics."""
        if len(self.window) == 0:
            return {"window_size": 0}
        
        return {
            "window_size": len(self.window),
            "mean": float(np.mean(self.window)),
            "std": float(np.std(self.window)),
            "min": float(np.min(self.window)),
            "max": float(np.max(self.window)),
            "drift_detected": self.drift_detected,
            "n_drift_points": len(self.drift_points),
        }


class MultiChannelADWIN:
    """ADWIN monitoring for multiple sensor channels."""
    
    def __init__(
        self,
        channel_names: List[str],
        delta: float = 0.002,
        min_window_size: int = 30,
    ):
        self.channel_names = channel_names
        self.adwins: Dict[str, ADWIN] = {
            name: ADWIN(delta=delta, min_window_size=min_window_size)
            for name in channel_names
        }
        self.drift_history: List[Dict] = []
    
    def add_observation(self, values: Dict[str, float]) -> Dict[str, bool]:
        """
        Add observation for all channels.
        
        Returns:
            Dict mapping channel name to whether drift was detected
        """
        drift_detected = {}
        
        for channel in self.channel_names:
            if channel in values:
                detected = self.adwins[channel].add_element(values[channel])
                drift_detected[channel] = detected
                
                if detected:
                    self.drift_history.append({
                        "channel": channel,
                        "observation": self.adwins[channel].n_observations,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })
        
        return drift_detected
    
    def get_all_info(self) -> Dict[str, Dict]:
        """Get ADWIN info for all channels."""
        return {name: adwin.get_info() for name, adwin in self.adwins.items()}
    
    def reset_channel(self, channel: str):
        """Reset a specific channel's ADWIN."""
        if channel in self.adwins:
            self.adwins[channel] = ADWIN(
                delta=self.adwins[channel].delta,
                min_window_size=self.adwins[channel].min_window_size,
            )


class F1Monitor:
    """
    Rolling F1 score monitor for performance-based drift detection.
    
    Tracks recent F1 scores and triggers when performance drops significantly.
    """
    
    def __init__(
        self,
        window_size: int = 100,
        drop_threshold: float = F1_DROP_THRESHOLD,
    ):
        self.window_size = window_size
        self.drop_threshold = drop_threshold
        self.f1_history: Deque[float] = deque(maxlen=window_size)
        self.baseline_f1: Optional[float] = None
        self.drops_detected: List[Dict] = []
    
    def set_baseline(self, baseline_f1: float):
        """Set the baseline F1 score for comparison."""
        self.baseline_f1 = baseline_f1
        logger.info(f"F1 baseline set to {baseline_f1:.4f}")
    
    def update(self, f1_score: float) -> bool:
        """
        Add new F1 score and check for drift.
        
        Returns:
            True if significant drop detected
        """
        self.f1_history.append(f1_score)
        
        if self.baseline_f1 is None or self.baseline_f1 <= 0:
            return False
        
        # Calculate rolling F1
        if len(self.f1_history) < 10:
            return False
        
        rolling_f1 = np.mean(self.f1_history)
        relative_drop = (self.baseline_f1 - rolling_f1) / self.baseline_f1
        
        if relative_drop > self.drop_threshold:
            self.drops_detected.append({
                "observation": len(self.f1_history),
                "rolling_f1": rolling_f1,
                "baseline_f1": self.baseline_f1,
                "relative_drop": relative_drop,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            logger.warning(
                f"F1 drop detected: {relative_drop*100:.1f}% "
                f"(baseline={self.baseline_f1:.4f}, current={rolling_f1:.4f})"
            )
            return True
        
        return False
    
    def get_info(self) -> Dict:
        """Get current monitoring status."""
        if len(self.f1_history) == 0:
            return {"status": "no_data"}
        
        current_f1 = np.mean(self.f1_history)
        relative_drop = 0.0
        if self.baseline_f1 and self.baseline_f1 > 0:
            relative_drop = (self.baseline_f1 - current_f1) / self.baseline_f1
        
        return {
            "window_size": len(self.f1_history),
            "current_f1": round(current_f1, 4),
            "baseline_f1": round(self.baseline_f1, 4) if self.baseline_f1 else None,
            "relative_drop": round(relative_drop, 4),
            "drops_detected": len(self.drops_detected),
            "status": "alert" if relative_drop > self.drop_threshold else "normal",
        }


class DriftDetectionPipeline:
    """
    Complete drift detection pipeline combining multiple methods.
    
    This is the main interface for production drift monitoring.
    """
    
    def __init__(
        self,
        reference_data: Optional[np.ndarray] = None,
        feature_names: List[str] = SENSOR_CHANNELS,
        psi_n_bins: int = 10,
        adwin_delta: float = 0.002,
        adwin_min_window: int = 30,
        f1_window_size: int = 100,
    ):
        self.feature_names = feature_names
        self.reference_data = reference_data
        
        # Initialize detectors
        self.psi_calculator = PSICalculator(n_bins=psi_n_bins)
        self.ks_detector = KSTestDriftDetector()
        self.adwin_monitor = MultiChannelADWIN(
            channel_names=feature_names,
            delta=adwin_delta,
            min_window_size=adwin_min_window,
        )
        self.f1_monitor = F1Monitor(window_size=f1_window_size)
        
        # Tracking
        self.detection_history: List[DriftReport] = []
        self.last_check_time: Optional[str] = None
    
    def set_reference_data(self, reference_data: np.ndarray):
        """Set the reference (baseline) dataset."""
        self.reference_data = reference_data
        logger.info(f"Reference data set: {len(reference_data)} samples")
    
    def check_batch_drift(
        self,
        current_data: np.ndarray,
        current_f1: Optional[float] = None,
    ) -> DriftReport:
        """
        Run complete drift detection on a batch of data.
        
        This checks:
        1. PSI for distribution shift
        2. KS test for statistical significance
        3. F1 drop for performance degradation
        """
        report = DriftReport()
        
        if self.reference_data is None:
            logger.warning("No reference data set, skipping batch drift check")
            return report
        
        if len(current_data) == 0:
            logger.warning("Empty current data, skipping drift check")
            return report
        
        # PSI calculation
        report.psi_scores = self.psi_calculator.calculate_multi_feature(
            self.reference_data,
            current_data,
            self.feature_names,
        )
        
        for feature, psi in report.psi_scores.items():
            if psi >= PSI_THRESHOLDS["significant"]:
                report.psi_drift_detected = True
                report.psi_drift_channels.append(feature)
            elif psi >= PSI_THRESHOLDS["no_change"]:
                # Moderate drift - monitor but don't flag as critical
                pass
        
        # KS test
        report.ks_stats, report.ks_pvalues, report.ks_drift_channels = \
            self.ks_detector.detect(
                self.reference_data,
                current_data,
                self.feature_names,
            )
        report.ks_drift_detected = len(report.ks_drift_channels) > 0
        
        # F1 monitoring
        if current_f1 is not None:
            report.current_f1 = current_f1
            report.f1_baseline = self.f1_monitor.baseline_f1
            
            if self.f1_monitor.baseline_f1:
                report.f1_relative_drop = (
                    (self.f1_monitor.baseline_f1 - current_f1) / self.f1_monitor.baseline_f1
                )
                report.f1_drop_detected = report.f1_relative_drop > F1_DROP_THRESHOLD
        
        # Overall assessment
        report.is_drift_detected = (
            report.psi_drift_detected or
            report.ks_drift_detected or
            report.f1_drop_detected
        )
        
        # Collect drift sources
        if report.psi_drift_detected:
            for ch in report.psi_drift_channels:
                report.drift_sources.append(f"{ch} (PSI={report.psi_scores[ch]:.3f})")
        if report.ks_drift_detected:
            for ch in report.ks_drift_channels:
                report.drift_sources.append(f"{ch} (KS p={report.ks_pvalues[ch]:.4f})")
        if report.f1_drop_detected:
            report.drift_sources.append(
                f"F1 drop {report.f1_relative_drop*100:.1f}%"
            )
        
        # Determine severity
        if report.f1_drop_detected or len(report.psi_drift_channels) >= 2:
            report.severity = "critical"
        elif report.psi_drift_detected or report.ks_drift_detected:
            report.severity = "moderate"
        
        # Recommendations
        report.recommend_retraining = (
            report.f1_drop_detected or
            len(report.psi_drift_channels) >= 2
        )
        report.recommend_investigation = report.is_drift_detected
        
        self.detection_history.append(report)
        self.last_check_time = report.timestamp
        
        # Log results
        if report.is_drift_detected:
            logger.warning(
                f"Drift detected (severity={report.severity}): "
                f"{', '.join(report.drift_sources)}"
            )
        else:
            logger.info("No drift detected")
        
        return report
    
    def add_streaming_observation(
        self,
        sensor_values: Dict[str, float],
        prediction_correct: Optional[bool] = None,
    ) -> Dict[str, any]:
        """
        Add a single streaming observation for ADWIN monitoring.
        
        Args:
            sensor_values: Dict of sensor readings
            prediction_correct: Whether the last prediction was correct (for F1)
        
        Returns:
            Dict with drift status for each channel
        """
        # Update ADWIN
        adwin_drift = self.adwin_monitor.add_observation(sensor_values)
        
        # Update F1 monitor if prediction result provided
        if prediction_correct is not None:
            # Convert to binary F1 (simplified)
            self.f1_monitor.update(1.0 if prediction_correct else 0.0)
        
        # Compile results
        results = {
            "adwin_drift": adwin_drift,
            "any_adwin_drift": any(adwin_drift.values()),
            "adwin_info": self.adwin_monitor.get_all_info(),
            "f1_info": self.f1_monitor.get_info(),
        }
        
        return results
    
    def get_summary(self) -> Dict:
        """Get summary of drift detection history."""
        if not self.detection_history:
            return {"status": "no_history"}
        
        recent_reports = self.detection_history[-10:]  # Last 10 checks
        
        return {
            "total_checks": len(self.detection_history),
            "drift_detected_count": sum(1 for r in self.detection_history if r.is_drift_detected),
            "critical_count": sum(1 for r in self.detection_history if r.severity == "critical"),
            "moderate_count": sum(1 for r in self.detection_history if r.severity == "moderate"),
            "recent_drift_rate": sum(1 for r in recent_reports if r.is_drift_detected) / len(recent_reports),
            "last_check": self.last_check_time,
            "current_f1_status": self.f1_monitor.get_info(),
        }


def create_drift_detector_from_scans(
    scans: List[Any],
    feature_names: List[str] = SENSOR_CHANNELS,
) -> DriftDetectionPipeline:
    """
    Create a drift detector from historical scan data.
    
    Args:
        scans: List of Scan objects from database
        feature_names: Sensor feature names to monitor
    
    Returns:
        Configured DriftDetectionPipeline
    """
    # Extract reference data from scans
    reference_data = []
    
    for scan in scans:
        row = []
        for feature in feature_names:
            value = getattr(scan, feature, None)
            if value is None:
                value = 0.0
            row.append(value)
        reference_data.append(row)
    
    reference_array = np.array(reference_data)
    
    pipeline = DriftDetectionPipeline(
        reference_data=reference_array,
        feature_names=feature_names,
    )
    
    logger.info(f"Created drift detector from {len(scans)} scans")
    return pipeline


# Convenience functions for API integration
def check_drift_status(
    pipeline: DriftDetectionPipeline,
    recent_scans: List[Any],
) -> Dict:
    """
    Check drift status for API endpoint.
    
    Args:
        pipeline: Configured DriftDetectionPipeline
        recent_scans: Recent scan data to check
    
    Returns:
        Drift report as dictionary
    """
    # Extract current data
    current_data = []
    for scan in recent_scans:
        row = [getattr(scan, f, 0.0) for f in pipeline.feature_names]
        current_data.append(row)
    
    current_array = np.array(current_data)
    
    # Run drift check
    report = pipeline.check_batch_drift(current_array)
    
    return report.to_dict()


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create synthetic reference data
    np.random.seed(42)
    reference_data = np.random.randn(1000, 6) * [10, 10, 10, 3, 10, 5] + \
                     [18, 16, 55, 28, 75, 1013]
    
    # Create pipeline
    pipeline = DriftDetectionPipeline(
        reference_data=reference_data,
        feature_names=SENSOR_CHANNELS,
    )
    
    # Test with normal data (no drift)
    normal_data = np.random.randn(100, 6) * [10, 10, 10, 3, 10, 5] + \
                  [18, 16, 55, 28, 75, 1013]
    
    report1 = pipeline.check_batch_drift(normal_data)
    print(f"\nNormal data: drift={report1.is_drift_detected}, severity={report1.severity}")
    
    # Test with drift data (shifted distribution)
    drift_data = np.random.randn(100, 6) * [15, 15, 15, 5, 15, 8] + \
                 [30, 30, 100, 35, 90, 1020]
    
    report2 = pipeline.check_batch_drift(drift_data)
    print(f"Drift data: drift={report2.is_drift_detected}, severity={report2.severity}")
    print(f"Drift sources: {report2.drift_sources}")
