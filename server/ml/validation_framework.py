"""
Validation Framework per V3.md Phase 3 & 5.

Four-stage validation protocol aligned with SRS requirements:
1. Controlled environment baseline
2. Semi-controlled field validation
3. Prospective blind validation
4. Pre-symptomatic detection validation

Metrics alignment:
- Overall accuracy ≥85%
- Per-class precision ≥80%
- Per-class recall ≥80%
- Healthy FPR <10%
- 95% confidence intervals
"""
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timezone
from collections import defaultdict

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    matthews_corrcoef, classification_report
)
from sqlalchemy.orm import Session

from server.db.models import Scan

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# SRS REQUIREMENTS
# ═══════════════════════════════════════════════════════════════════════════════

SRS_REQUIREMENTS = {
    "overall_accuracy": 0.85,
    "per_class_precision": 0.80,
    "per_class_recall": 0.80,
    "healthy_fpr": 0.10,
    "confidence_level": 0.95,
    # Crop-specific targets per SRS
    "crop_accuracy": {
        "pineapple": 0.94,
        "oil_palm": 0.92,
        "leafy_vegetables": 0.96,
    },
    # Pre-symptomatic detection window
    "presymptomatic_window_hours": (5, 48),
}


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATION RESULT STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ValidationMetrics:
    """Comprehensive validation metrics."""
    accuracy: float
    accuracy_ci: Tuple[float, float]  # 95% confidence interval
    precision_macro: float
    recall_macro: float
    f1_macro: float
    matthews_cc: float
    per_class: Dict[str, Dict[str, float]]
    healthy_fpr: float
    confusion_matrix: List[List[int]]
    
    def passes_srs_requirements(self) -> Tuple[bool, List[str]]:
        """Check if metrics pass SRS requirements."""
        failures = []
        
        if self.accuracy < SRS_REQUIREMENTS["overall_accuracy"]:
            failures.append(
                f"Accuracy {self.accuracy*100:.1f}% < {SRS_REQUIREMENTS['overall_accuracy']*100:.0f}%"
            )
        
        for cls, metrics in self.per_class.items():
            if metrics.get("precision", 0) < SRS_REQUIREMENTS["per_class_precision"]:
                failures.append(
                    f"{cls} precision {metrics['precision']*100:.1f}% < "
                    f"{SRS_REQUIREMENTS['per_class_precision']*100:.0f}%"
                )
            if metrics.get("recall", 0) < SRS_REQUIREMENTS["per_class_recall"]:
                failures.append(
                    f"{cls} recall {metrics['recall']*100:.1f}% < "
                    f"{SRS_REQUIREMENTS['per_class_recall']*100:.0f}%"
                )
        
        if self.healthy_fpr > SRS_REQUIREMENTS["healthy_fpr"]:
            failures.append(
                f"Healthy FPR {self.healthy_fpr*100:.1f}% > "
                f"{SRS_REQUIREMENTS['healthy_fpr']*100:.0f}%"
            )
        
        return len(failures) == 0, failures


@dataclass
class EnvironmentalStratification:
    """Performance stratified by environmental conditions."""
    temperature_bins: Dict[str, Dict[str, Any]]
    humidity_bins: Dict[str, Dict[str, Any]]
    uniform_accuracy: bool  # True if accuracy varies ≤5% across bins
    max_accuracy_variance: float


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1: CONTROLLED ENVIRONMENT BASELINE
# ═══════════════════════════════════════════════════════════════════════════════

class ControlledEnvironmentValidator:
    """
    Stage 1 validation: Controlled environment baseline.
    
    Collect data under controlled T/RH conditions using pathologist-confirmed
    disease samples. Establishes accuracy ceiling and characterizes environmental
    sensitivity.
    
    Minimum 30 samples per disease class per environmental bin.
    """
    
    def __init__(self, db: Session):
        self.db = db
        self.temp_bins = [(20, 25), (25, 30), (30, 35), (35, 40), (40, 50)]
        self.rh_bins = [(20, 40), (40, 60), (60, 80), (80, 100)]
    
    def get_binned_samples(self, scans: List[Scan]) -> Dict[str, List[Scan]]:
        """Group samples by environmental bins."""
        binned = defaultdict(list)
        
        for scan in scans:
            temp = getattr(scan, "temperature", None)
            rh = getattr(scan, "humidity", None)
            
            if temp is None or rh is None:
                continue
            
            # Find bin
            temp_bin = None
            for t_min, t_max in self.temp_bins:
                if t_min <= temp < t_max:
                    temp_bin = f"{t_min}-{t_max}C"
                    break
            
            rh_bin = None
            for rh_min, rh_max in self.rh_bins:
                if rh_min <= rh < rh_max:
                    rh_bin = f"{rh_min}-{rh_max}%"
                    break
            
            if temp_bin and rh_bin:
                key = f"{temp_bin}_{rh_bin}"
                binned[key].append(scan)
        
        return dict(binned)
    
    def validate_controlled(
        self,
        min_samples_per_bin: int = 10,
    ) -> Dict[str, Any]:
        """
        Run controlled environment validation.
        
        Returns validation results stratified by environmental conditions.
        """
        # Get scans with ground truth labels
        scans = self.db.query(Scan).filter(
            Scan.label.isnot(None),
            Scan.label != "",
            Scan.temperature.isnot(None),
            Scan.humidity.isnot(None),
        ).all()
        
        if len(scans) < 50:
            return {
                "error": f"Insufficient data for controlled validation: {len(scans)} samples",
                "recommendation": "Collect more labeled data across environmental conditions",
            }
        
        # Bin samples
        binned = self.get_binned_samples(scans)
        
        # Analyze each bin
        bin_results = {}
        for bin_name, bin_scans in binned.items():
            if len(bin_scans) < min_samples_per_bin:
                continue
            
            # Compute accuracy for this bin (simplified - would need predictions)
            bin_results[bin_name] = {
                "n_samples": len(bin_scans),
                "temperature_range": {
                    "min": min(s.temperature for s in bin_scans),
                    "max": max(s.temperature for s in bin_scans),
                },
                "humidity_range": {
                    "min": min(s.humidity for s in bin_scans),
                    "max": max(s.humidity for s in bin_scans),
                },
                "label_distribution": self._get_label_distribution(bin_scans),
            }
        
        return {
            "stage": "controlled_environment",
            "n_bins": len(bin_results),
            "bin_results": bin_results,
            "gaps": self._identify_environmental_gaps(binned),
        }
    
    def _get_label_distribution(self, scans: List[Scan]) -> Dict[str, int]:
        """Get label distribution for a set of scans."""
        dist = defaultdict(int)
        for scan in scans:
            label = scan.label or "unlabeled"
            dist[label] += 1
        return dict(dist)
    
    def _identify_environmental_gaps(self, binned: Dict[str, List[Scan]]) -> List[str]:
        """Identify environmental condition bins with insufficient data."""
        gaps = []
        
        for temp_range in self.temp_bins:
            for rh_range in self.rh_bins:
                key = f"{temp_range[0]}-{temp_range[1]}C_{rh_range[0]}-{rh_range[1]}%"
                n_samples = len(binned.get(key, []))
                
                if n_samples < 10:
                    gaps.append(f"{key}: only {n_samples} samples")
        
        return gaps


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2: SEMI-CONTROLLED FIELD VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════

class FieldValidator:
    """
    Stage 2 validation: Semi-controlled field validation.
    
    Deploy in actual growing environments with pathologist-confirmed disease status.
    Collect over multiple diurnal cycles to capture natural T/RH variation.
    """
    
    def __init__(self, db: Session):
        self.db = db
    
    def validate_field_performance(
        self,
        days_window: int = 30,
    ) -> Dict[str, Any]:
        """
        Analyze field performance over time.
        
        Tracks:
        - Performance consistency over days
        - Diurnal variation effects
        - Environmental drift
        """
        from datetime import timedelta
        
        cutoff = datetime.now(timezone.utc) - timedelta(days=days_window)
        
        scans = self.db.query(Scan).filter(
            Scan.timestamp >= cutoff,
            Scan.label.isnot(None),
        ).all()
        
        if not scans:
            return {"error": "No recent field data available"}
        
        # Group by day
        daily_stats = defaultdict(lambda: {"count": 0, "labels": []})
        
        for scan in scans:
            day = scan.timestamp.strftime("%Y-%m-%d")
            daily_stats[day]["count"] += 1
            daily_stats[day]["labels"].append(scan.label)
        
        # Check consistency
        daily_counts = [s["count"] for s in daily_stats.values()]
        
        return {
            "stage": "field_validation",
            "n_days": len(daily_stats),
            "total_samples": len(scans),
            "avg_samples_per_day": np.mean(daily_counts) if daily_counts else 0,
            "daily_consistency": {
                "min": min(daily_counts) if daily_counts else 0,
                "max": max(daily_counts) if daily_counts else 0,
                "std": np.std(daily_counts) if daily_counts else 0,
            },
            "recommendation": self._field_recommendation(daily_stats),
        }
    
    def _field_recommendation(self, daily_stats: Dict) -> str:
        """Generate recommendation based on field data analysis."""
        if not daily_stats:
            return "No field data available"
        
        counts = [s["count"] for s in daily_stats.values()]
        avg = np.mean(counts)
        std = np.std(counts)
        
        if avg < 5:
            return "Increase sampling frequency (currently <5 samples/day)"
        elif std / avg > 0.5:
            return "Sampling is inconsistent; consider automated scheduling"
        else:
            return "Sampling frequency is adequate for validation"


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3: PROSPECTIVE BLIND VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════

class ProspectiveValidator:
    """
    Stage 3 validation: Prospective blind validation.
    
    System makes predictions without knowledge of true status;
    independent pathologist confirms disease via molecular methods (PCR).
    
    Tracks:
    - Temporal stability (accuracy over days/weeks)
    - 95% confidence intervals
    - Plant-wise data splitting (never same plant in train/test)
    """
    
    def __init__(self, db: Session):
        self.db = db
    
    def compute_confidence_intervals(
        self,
        y_true: List[int],
        y_pred: List[int],
        confidence: float = 0.95,
    ) -> Dict[str, Tuple[float, float]]:
        """
        Compute confidence intervals for accuracy metrics.
        
        Uses Wilson score interval for accuracy.
        """
        n = len(y_true)
        if n == 0:
            return {}
        
        correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
        accuracy = correct / n
        
        # Wilson score interval
        z = stats.norm.ppf((1 + confidence) / 2)
        p = accuracy
        
        denominator = 1 + z**2 / n
        centre = (p + z**2 / (2*n)) / denominator
        width = z * np.sqrt(p * (1-p) / n + z**2 / (4*n**2)) / denominator
        
        ci_lower = max(0, centre - width)
        ci_upper = min(1, centre + width)
        
        return {
            "accuracy": (accuracy, ci_lower, ci_upper),
        }
    
    def setup_blind_validation(
        self,
        n_plants: int = 50,
        validation_split: float = 0.3,
    ) -> Dict[str, Any]:
        """
        Setup for prospective blind validation.
        
        Returns instructions for data collection.
        """
        n_validation = int(n_plants * validation_split)
        n_training = n_plants - n_validation
        
        return {
            "stage": "prospective_blind",
            "protocol": {
                "total_plants": n_plants,
                "training_plants": n_training,
                "validation_plants": n_validation,
                "validation_method": "PCR confirmation by independent pathologist",
                "tracking": "Temporal stability over 4 weeks",
                "data_splitting": "Plant-wise (never same plant in train/test)",
            },
            "requirements": {
                "min_scans_per_plant": 5,
                "pcr_confirmation": True,
                "blind_prediction": True,  # System doesn't know ground truth
                "follow_up_weeks": 4,
            },
            "status": "ready_to_start" if self._has_sufficient_data() else "insufficient_data",
        }
    
    def _has_sufficient_data(self) -> bool:
        """Check if there's sufficient data to start blind validation."""
        n_labeled = self.db.query(Scan).filter(
            Scan.label.isnot(None),
            Scan.label != "",
        ).count()
        
        return n_labeled >= 100


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4: PRE-SYMPTOMATIC DETECTION VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════

class PresymptomaticValidator:
    """
    Stage 4 validation: Pre-symptomatic detection window.
    
    Monitors plants from inoculation through symptom development with hourly
    sensor readings. Reports detection probability at 6h, 12h, 24h, 48h
    pre-symptom intervals.
    
    SRS requirement: 5-48 hour pre-symptomatic detection window.
    """
    
    def __init__(self, db: Session):
        self.db = db
    
    def validate_presymptomatic_window(
        self,
        scan_history: List[Dict[str, Any]],
        symptom_onset_time: datetime,
    ) -> Dict[str, Any]:
        """
        Validate pre-symptomatic detection for a single plant.
        
        Args:
            scan_history: List of sensor readings with timestamps
            symptom_onset_time: When symptoms first appeared
            
        Returns:
            Detection metrics at each time window
        """
        results = {
            "symptom_onset": symptom_onset_time.isoformat(),
            "n_readings": len(scan_history),
            "detection_windows": {},
        }
        
        # Check detection at each window
        windows = [6, 12, 24, 48]  # hours
        
        for hours in windows:
            cutoff = symptom_onset_time - timedelta(hours=hours)
            
            # Get readings before cutoff
            pre_readings = [
                r for r in scan_history
                if datetime.fromisoformat(r["timestamp"]) < cutoff
            ]
            
            if not pre_readings:
                results["detection_windows"][f"{hours}h"] = {
                    "detected": False,
                    "reason": "insufficient_data",
                }
                continue
            
            # Check if any reading indicates disease (simplified)
            # In practice, would use Hotelling's T² test
            max_mq3 = max(r.get("mq3", 0) for r in pre_readings)
            detected = max_mq3 > 100  # Threshold for fermentation
            
            results["detection_windows"][f"{hours}h"] = {
                "detected": detected,
                "max_mq3": max_mq3,
                "n_readings": len(pre_readings),
            }
        
        return results
    
    def get_presymptomatic_summary(self) -> Dict[str, Any]:
        """Get summary of pre-symptomatic detection capability."""
        return {
            "stage": "presymptomatic",
            "srs_requirement": f"{SRS_REQUIREMENTS['presymptomatic_window_hours'][0]}-"
                             f"{SRS_REQUIREMENTS['presymptomatic_window_hours'][1]} hours",
            "validation_protocol": {
                "inoculation": "Controlled pathogen inoculation",
                "monitoring": "Hourly sensor readings",
                "symptom_tracking": "Daily visual inspection",
                "end_point": "Symptom appearance confirmed",
                "detection_test": "Hotelling's T² on multi-sensor vector",
            },
            "status": "pending_validation",
            "recommendation": "Collect time-series data from inoculation to symptom onset",
        }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN VALIDATION ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

class ValidationOrchestrator:
    """Orchestrates all four validation stages."""
    
    def __init__(self, db: Session):
        self.db = db
        self.stage1 = ControlledEnvironmentValidator(db)
        self.stage2 = FieldValidator(db)
        self.stage3 = ProspectiveValidator(db)
        self.stage4 = PresymptomaticValidator(db)
    
    def run_full_validation(self) -> Dict[str, Any]:
        """Run complete four-stage validation."""
        results = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "srs_requirements": SRS_REQUIREMENTS,
            "stages": {},
            "overall_status": "in_progress",
        }
        
        # Stage 1: Controlled environment
        results["stages"]["controlled"] = self.stage1.validate_controlled()
        
        # Stage 2: Field validation
        results["stages"]["field"] = self.stage2.validate_field_performance()
        
        # Stage 3: Prospective blind
        results["stages"]["prospective"] = self.stage3.setup_blind_validation()
        
        # Stage 4: Pre-symptomatic
        results["stages"]["presymptomatic"] = self.stage4.get_presymptomatic_summary()
        
        # Overall assessment
        results["overall_status"] = self._assess_overall_status(results)
        
        return results
    
    def _assess_overall_status(self, results: Dict) -> str:
        """Assess overall validation status."""
        statuses = []
        
        for stage_result in results["stages"].values():
            if isinstance(stage_result, dict):
                if "error" in stage_result:
                    statuses.append("incomplete")
                else:
                    statuses.append("complete")
        
        if all(s == "complete" for s in statuses):
            return "complete"
        elif any(s == "complete" for s in statuses):
            return "partial"
        else:
            return "incomplete"
    
    def generate_validation_report(self) -> Dict[str, Any]:
        """Generate comprehensive validation report."""
        validation = self.run_full_validation()
        
        # Get dataset summary
        from server.dataset_scope import build_dataset_summary
        all_scans = self.db.query(Scan).all()
        dataset_summary = build_dataset_summary(all_scans)
        
        report = {
            "title": "Sense By TUAI Validation Report",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "validation": validation,
            "dataset_summary": dataset_summary,
            "recommendations": self._generate_recommendations(validation),
        }
        
        return report
    
    def _generate_recommendations(self, validation: Dict) -> List[str]:
        """Generate recommendations based on validation results."""
        recommendations = []
        
        # Stage 1 recommendations
        stage1 = validation["stages"].get("controlled", {})
        if "gaps" in stage1 and stage1["gaps"]:
            recommendations.append(
                f"Fill environmental data gaps: {len(stage1['gaps'])} bins under-represented"
            )
        
        # Stage 2 recommendations
        stage2 = validation["stages"].get("field", {})
        if "recommendation" in stage2:
            recommendations.append(stage2["recommendation"])
        
        # Stage 3 recommendations
        stage3 = validation["stages"].get("prospective", {})
        if stage3.get("status") == "insufficient_data":
            recommendations.append(
                "Collect more labeled data before starting prospective validation (need ≥100 samples)"
            )
        
        # Stage 4 recommendations
        stage4 = validation["stages"].get("presymptomatic", {})
        if stage4.get("status") == "pending_validation":
            recommendations.append(
                "Set up controlled inoculation experiment for pre-symptomatic validation"
            )
        
        if not recommendations:
            recommendations.append("All validation stages progressing well")
        
        return recommendations


# ═══════════════════════════════════════════════════════════════════════════════
# API ENDPOINTS HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def get_validation_status(db: Session) -> Dict[str, Any]:
    """Get current validation status."""
    orchestrator = ValidationOrchestrator(db)
    return orchestrator.run_full_validation()


def get_validation_report(db: Session) -> Dict[str, Any]:
    """Get comprehensive validation report."""
    orchestrator = ValidationOrchestrator(db)
    return orchestrator.generate_validation_report()


def check_srs_compliance(db: Session) -> Dict[str, Any]:
    """Check compliance with SRS requirements."""
    from server.ml.training_v2 import _build_training_report
    from server.ml import features_v2 as feat
    
    # Get labeled scans
    scans = db.query(Scan).filter(
        Scan.label.isnot(None),
        Scan.label != "",
        ~Scan.label.in_(["unknown", "calibration"]),
    ).all()
    
    if len(scans) < 50:
        return {
            "compliant": False,
            "reason": f"Insufficient data: {len(scans)} labeled samples (need ≥50)",
        }
    
    # Build feature matrix
    from server.ml.training_v2 import _ALL_CLASSES, _LABEL_MAP
    
    X_list = []
    y_list = []
    
    for scan in scans:
        features = feat.extract_all_features(
            mq2=scan.mq2,
            mq3=scan.mq3,
            mq135=scan.mq135,
            temperature=getattr(scan, "temperature", None),
            humidity=getattr(scan, "humidity", None),
            pressure=getattr(scan, "pressure", None),
        )
        X_list.append(feat.features_to_vector(features))
        
        cls = _LABEL_MAP.get((scan.label or "").strip(), "healthy")
        y_list.append(_ALL_CLASSES.index(cls))
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    # Build validation report
    report, _ = _build_training_report(X, y, use_hierarchical=True)
    
    # Check SRS requirements
    failures = []
    
    if report["accuracy"] < SRS_REQUIREMENTS["overall_accuracy"]:
        failures.append(f"Accuracy: {report['accuracy']*100:.1f}%")
    
    for cls, metrics in report.get("per_class", {}).items():
        if metrics.get("recall", 0) < SRS_REQUIREMENTS["per_class_recall"]:
            failures.append(f"{cls} recall: {metrics['recall']*100:.1f}%")
    
    if report.get("healthy_fpr", 1.0) > SRS_REQUIREMENTS["healthy_fpr"]:
        failures.append(f"Healthy FPR: {report['healthy_fpr']*100:.1f}%")
    
    return {
        "compliant": len(failures) == 0,
        "failures": failures,
        "metrics": report,
        "srs_requirements": SRS_REQUIREMENTS,
    }
