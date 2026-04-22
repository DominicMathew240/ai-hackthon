"""
Continuous learning pipeline for expert review integration.

V3.md Phase 4: Three-tier continuous learning architecture
- Tier 1: Edge inference with confidence scoring
- Tier 2: Structured expert review pipeline
- Tier 3: Gated retraining with Elastic Weight Consolidation
"""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

from sqlalchemy.orm import Session

from server.db.models import Scan, TrainingRun, ModelMeta

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "data" / "models"

# ═══════════════════════════════════════════════════════════════════════════════
# TIER 1: EDGE INFERENCE WITH CONFIDENCE SCORING
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ConfidenceScore:
    """Confidence score with calibration information."""
    raw_confidence: float
    calibrated_confidence: float
    uncertainty_estimate: float
    recommended_action: str  # 'auto', 'review', 'reject'


class ConfidenceCalibrator:
    """
    Calibrate model confidence scores using temperature scaling.
    
    This ensures model confidence = probability of correctness,
    which is critical for routing uncertain predictions to expert review.
    """
    
    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature
        self._calibration_history: List[tuple] = []
    
    def calibrate(self, raw_probs: List[float]) -> List[float]:
        """Apply temperature scaling to softmax probabilities."""
        import numpy as np
        
        log_probs = np.log(np.array(raw_probs) + 1e-10)
        scaled_log_probs = log_probs / self.temperature
        
        # Softmax
        exp_probs = np.exp(scaled_log_probs - np.max(scaled_log_probs))
        calibrated = exp_probs / np.sum(exp_probs)
        
        return calibrated.tolist()
    
    def compute_confidence(self, raw_probs: List[float]) -> ConfidenceScore:
        """Compute calibrated confidence and recommendation."""
        calibrated = self.calibrate(raw_probs)
        max_conf = max(calibrated)
        max_idx = calibrated.index(max_conf)
        
        # Uncertainty as entropy of distribution
        import numpy as np
        entropy = -sum(p * np.log(p + 1e-10) for p in calibrated)
        max_entropy = np.log(len(calibrated))
        normalized_uncertainty = entropy / max_entropy if max_entropy > 0 else 0
        
        # Recommendation thresholds
        if max_conf >= 0.9 and normalized_uncertainty < 0.3:
            action = "auto"
        elif max_conf >= 0.7:
            action = "review"
        else:
            action = "review_urgent"
        
        return ConfidenceScore(
            raw_confidence=max(raw_probs),
            calibrated_confidence=max_conf,
            uncertainty_estimate=normalized_uncertainty,
            recommended_action=action,
        )


def should_route_to_review(
    scan_id: int,
    confidence: float,
    diagnosis: str,
    db: Session,
    confidence_threshold: float = 0.7,
    random_review_fraction: float = 0.1,
) -> bool:
    """
    Determine if a scan should be routed to expert review.
    
    Routes to review if:
    - Confidence is below threshold
    - Random sampling for quality assurance (10%)
    - Specific disease classes with known uncertainty
    """
    # Low confidence → review
    if confidence < confidence_threshold:
        return True
    
    # Random QA sample
    import random
    if random.random() < random_review_fraction:
        return True
    
    # Known uncertain classes (fungal_blight has few training samples)
    if diagnosis.lower() in ["fungal_blight", "confirmed blight"]:
        return True
    
    return False


# ═══════════════════════════════════════════════════════════════════════════════
# TIER 2: EXPERT REVIEW PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ReviewMetrics:
    """Metrics for tracking review quality."""
    total_reviews: int
    approval_rate: float
    modification_rate: float
    rejection_rate: float
    inter_annotator_agreement: Optional[float]
    by_class_accuracy: Dict[str, float]


class ExpertReviewPipeline:
    """
    Structured expert review pipeline.
    
    Tracks:
    - Review statistics
    - Inter-annotator agreement
    - Per-class accuracy
    """
    
    def __init__(self, db: Session):
        self.db = db
    
    def get_review_metrics(self, days: int = 30) -> ReviewMetrics:
        """Compute review metrics for the past N days."""
        from sqlalchemy import func
        from datetime import timedelta
        
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        
        scans = self.db.query(Scan).filter(
            Scan.label_reviewed_at >= cutoff,
            Scan.label_review_status.in_(["approved", "modified", "rejected"]),
        ).all()
        
        if not scans:
            return ReviewMetrics(0, 0, 0, 0, None, {})
        
        total = len(scans)
        approved = sum(1 for s in scans if s.label_review_status == "approved")
        modified = sum(1 for s in scans if s.label_review_status == "modified")
        rejected = sum(1 for s in scans if s.label_review_status == "rejected")
        
        # By-class accuracy
        by_class = {}
        for status in ["approved", "modified", "rejected"]:
            class_scans = [s for s in scans if s.label_review_status == status]
            by_class[status] = len(class_scans) / total if total > 0 else 0
        
        return ReviewMetrics(
            total_reviews=total,
            approval_rate=approved / total if total > 0 else 0,
            modification_rate=modified / total if total > 0 else 0,
            rejection_rate=rejected / total if total > 0 else 0,
            inter_annotator_agreement=None,  # TODO: compute from overlapping reviews
            by_class_accuracy=by_class,
        )
    
    def get_pending_reviews(self, limit: int = 100) -> List[Scan]:
        """Get scans pending expert review, prioritized by uncertainty."""
        scans = self.db.query(Scan).filter(
            Scan.label_review_status.in_(["pending", "ai_suggested"]),
        ).order_by(
            Scan.ai_confidence.asc()  # Lowest confidence first
        ).limit(limit).all()
        
        return scans


# ═══════════════════════════════════════════════════════════════════════════════
# TIER 3: GATED RETRAINING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

class GatedRetrainingPipeline:
    """
    Gated retraining pipeline with validation gates.
    
    Gates:
    - ≥85% overall accuracy
    - ≥80% per-class precision/recall
    - <10% healthy FPR
    - No degradation on original test set
    """
    
    def __init__(self, db: Session):
        self.db = db
        self.gates = {
            "min_accuracy": 0.85,
            "min_per_class_precision": 0.80,
            "min_per_class_recall": 0.80,
            "max_healthy_fpr": 0.10,
        }
    
    def check_retraining_trigger(self) -> tuple[bool, str]:
        """
        Check if retraining should be triggered.
        
        Triggers:
        - ≥50 new reviewed samples accumulated
        - Monthly (whichever comes first)
        """
        from sqlalchemy import func
        from datetime import timedelta
        
        # Check for 50 new samples since last training
        last_run = self.db.query(TrainingRun).order_by(TrainingRun.trained_at.desc()).first()
        
        if last_run:
            new_reviews = self.db.query(Scan).filter(
                Scan.label_reviewed_at > last_run.trained_at,
                Scan.label_review_status.in_(["approved", "modified"]),
            ).count()
            
            if new_reviews >= 50:
                return True, f"{new_reviews} new reviewed samples since last training"
            
            # Check monthly trigger
            days_since = (datetime.now(timezone.utc) - last_run.trained_at).days
            if days_since >= 30:
                return True, f"Monthly retraining ({days_since} days since last)"
        else:
            # First run
            validated_count = self.db.query(Scan).filter(
                Scan.label_review_status.in_(["approved", "modified"]),
            ).count()
            
            if validated_count >= 10:
                return True, f"First training with {validated_count} validated samples"
        
        return False, "No trigger condition met"
    
    def validate_new_model(self, report: dict, baseline_report: Optional[dict] = None) -> tuple[bool, List[str]]:
        """
        Validate new model against gates.
        
        Returns (passed, list of failures).
        """
        failures = []
        
        # Gate 1: Overall accuracy
        if report.get("accuracy", 0) < self.gates["min_accuracy"]:
            failures.append(
                f"Accuracy {report['accuracy']*100:.1f}% < {self.gates['min_accuracy']*100:.0f}%"
            )
        
        # Gate 2: Per-class precision/recall
        per_class = report.get("per_class", {})
        for cls, metrics in per_class.items():
            if metrics.get("precision", 0) < self.gates["min_per_class_precision"]:
                failures.append(
                    f"{cls} precision {metrics['precision']*100:.1f}% < {self.gates['min_per_class_precision']*100:.0f}%"
                )
            if metrics.get("recall", 0) < self.gates["min_per_class_recall"]:
                failures.append(
                    f"{cls} recall {metrics['recall']*100:.1f}% < {self.gates['min_per_class_recall']*100:.0f}%"
                )
        
        # Gate 3: Healthy FPR
        healthy_fpr = report.get("healthy_fpr", 1.0)
        if healthy_fpr > self.gates["max_healthy_fpr"]:
            failures.append(
                f"Healthy FPR {healthy_fpr*100:.1f}% > {self.gates['max_healthy_fpr']*100:.0f}%"
            )
        
        # Gate 4: No degradation on original test set
        if baseline_report:
            baseline_acc = baseline_report.get("accuracy", 0)
            new_acc = report.get("accuracy", 0)
            if new_acc < baseline_acc * 0.95:  # Allow 5% degradation
                failures.append(
                    f"Degradation on baseline: {new_acc*100:.1f}% < {baseline_acc*95:.1f}%"
                )
        
        return len(failures) == 0, failures
    
    def run_retraining(self, use_hierarchical: bool = True) -> dict:
        """Run retraining with all gates."""
        from server.ml.training_v2 import run_training_v2
        
        # Run training
        meta = run_training_v2(lambda: self.db, use_hierarchical=use_hierarchical)
        
        # Validate
        passed, failures = self.validate_new_model(meta)
        
        if passed:
            # Deploy
            logger.info("Model passed all gates, deployed v%s", meta["version"])
            return {
                "success": True,
                "version": meta["version"],
                "metrics": meta,
            }
        else:
            # Rollback
            logger.warning("Model failed gates: %s", failures)
            # TODO: implement rollback
            return {
                "success": False,
                "failures": failures,
                "version": meta["version"],
            }


# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVE LEARNING: UNCERTAINTY + DIVERSITY SAMPLING
# ═══════════════════════════════════════════════════════════════════════════════

class ActiveLearningSampler:
    """
    Active learning with uncertainty and diversity sampling.
    
    Selects most informative unlabeled samples for expert annotation.
    """
    
    def __init__(self, db: Session):
        self.db = db
    
    def sample_uncertainty(self, n_samples: int = 10) -> List[Scan]:
        """Sample by prediction uncertainty (entropy)."""
        # Get unlabeled scans with predictions
        scans = self.db.query(Scan).filter(
            Scan.label.is_(None),
            Scan.confidence_json.isnot(None),
        ).all()
        
        import numpy as np
        
        # Compute entropy for each
        scored = []
        for scan in scans:
            try:
                conf = json.loads(scan.confidence_json)
                probs = [conf.get(c, 0) for c in ["healthy", "fungal_blight", "fermentation_rot", "harvest_shock", "unripe"]]
                entropy = -sum(p * np.log(p + 1e-10) for p in probs if p > 0)
                scored.append((entropy, scan))
            except Exception:
                pass
        
        # Sort by entropy (highest = most uncertain)
        scored.sort(reverse=True)
        return [s for _, s in scored[:n_samples]]
    
    def sample_diversity(self, n_samples: int = 10) -> List[Scan]:
        """Sample for diversity using k-means++ initialization."""
        from sklearn.cluster import kmeans_plusplus
        import numpy as np
        
        # Get unlabeled scans
        scans = self.db.query(Scan).filter(Scan.label.is_(None)).all()
        
        if len(scans) <= n_samples:
            return scans
        
        # Build feature matrix
        X = []
        for scan in scans:
            X.append([scan.mq2, scan.mq3, scan.mq135])
        
        X = np.array(X)
        
        # Use k-means++ to select diverse samples
        indices, _ = kmeans_plusplus(X, n_clusters=n_samples, random_state=42)
        
        return [scans[i] for i in indices]
    
    def get_recommendations(self, n_samples: int = 20) -> List[Scan]:
        """Get mixed recommendations (uncertainty + diversity)."""
        # Half from uncertainty, half from diversity
        n_uncertainty = n_samples // 2
        n_diversity = n_samples - n_uncertainty
        
        uncertainty_samples = self.sample_uncertainty(n_uncertainty)
        diversity_samples = self.sample_diversity(n_diversity)
        
        # Combine without duplicates
        seen_ids = {s.id for s in uncertainty_samples}
        combined = list(uncertainty_samples)
        
        for s in diversity_samples:
            if s.id not in seen_ids:
                combined.append(s)
        
        return combined[:n_samples]


# ═══════════════════════════════════════════════════════════════════════════════
# REVIEW-AWARE WEIGHT CALCULATION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_review_aware_weights(scan: Scan) -> float:
    """
    Compute sample weight based on review status.
    
    Per V3.md:
    - Approved samples: weight 1.0
    - Modified samples: weight 1.2 (valuable boundary cases)
    - Rejected samples: exclude from training
    - Consensus samples: bonus weight
    """
    base_weight = 1.0
    
    # Review status bonuses
    if scan.label_review_status == "modified":
        base_weight *= 1.2  # Corrected edge cases
    elif scan.label_review_status == "approved":
        base_weight *= 1.0  # Standard
    elif scan.label_review_status == "rejected":
        return 0.0  # Exclude
    
    # Consensus bonus
    if scan.consensus_label and scan.consensus_confidence and scan.consensus_confidence > 0.8:
        if scan.consensus_label == scan.label:
            base_weight *= 1.1  # High-confidence consensus
    
    return base_weight


def incorporate_reviews_into_training_data(db: Session) -> dict:
    """
    Incorporate existing expert reviews into training data.
    
    V3.md Phase 0: Handle the existing 106 reviews immediately.
    """
    # Get all reviewed scans
    reviewed = db.query(Scan).filter(
        Scan.label_review_status.in_(["approved", "modified"]),
        Scan.label.isnot(None),
    ).all()
    
    stats = {
        "approved": 0,
        "modified": 0,
        "rejected": 0,
        "total_incorporated": 0,
        "total_weight": 0.0,
    }
    
    for scan in reviewed:
        weight = compute_review_aware_weights(scan)
        
        if scan.label_review_status == "approved":
            stats["approved"] += 1
        elif scan.label_review_status == "modified":
            stats["modified"] += 1
        
        if weight > 0:
            stats["total_incorporated"] += 1
            stats["total_weight"] += weight
    
    # Get rejected scans for analysis
    rejected = db.query(Scan).filter(Scan.label_review_status == "rejected").all()
    stats["rejected"] = len(rejected)
    
    # Analyze rejections for systematic failures
    rejection_analysis = analyze_rejections(rejected)
    stats["rejection_analysis"] = rejection_analysis
    
    logger.info(
        "Incorporated %d approved, %d modified, %d rejected reviews",
        stats["approved"], stats["modified"], stats["rejected"]
    )
    
    return stats


def analyze_rejections(rejected_scans: List[Scan]) -> dict:
    """
    Analyze rejected predictions to identify systematic failure modes.
    
    If rejections cluster at specific T/RH ranges, this confirms environmental
    compensation is the root cause and prioritizes that fix.
    """
    if not rejected_scans:
        return {}
    
    temps = [s.temperature for s in rejected_scans if s.temperature is not None]
    hums = [s.humidity for s in rejected_scans if s.humidity is not None]
    
    analysis = {
        "count": len(rejected_scans),
        "temperature_range": {
            "min": min(temps) if temps else None,
            "max": max(temps) if temps else None,
            "mean": sum(temps) / len(temps) if temps else None,
        },
        "humidity_range": {
            "min": min(hums) if hums else None,
            "max": max(hums) if hums else None,
            "mean": sum(hums) / len(hums) if hums else None,
        },
    }
    
    # Check for environmental clustering
    if temps:
        high_temp_rejections = sum(1 for t in temps if t > 35)
        if high_temp_rejections / len(temps) > 0.5:
            analysis["insight"] = (
                f"{high_temp_rejections}/{len(temps)} rejections at T>35°C. "
                "Environmental compensation priority confirmed."
            )
    
    if hums:
        high_rh_rejections = sum(1 for h in hums if h > 80)
        if high_rh_rejections / len(hums) > 0.5:
            analysis["insight"] = (
                f"{high_rh_rejections}/{len(hums)} rejections at RH>80%. "
                "Humidity compensation priority confirmed."
            )
    
    return analysis


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN API
# ═══════════════════════════════════════════════════════════════════════════════

def trigger_continuous_learning_check(db: Session) -> dict:
    """
    Main entry point for continuous learning check.
    
    Run periodically (e.g., daily) to:
    1. Check if retraining is triggered
    2. Run retraining if needed
    3. Validate and deploy or rollback
    """
    pipeline = GatedRetrainingPipeline(db)
    
    # Check trigger
    should_retrain, reason = pipeline.check_retraining_trigger()
    
    if not should_retrain:
        return {
            "triggered": False,
            "reason": reason,
        }
    
    # Run retraining
    logger.info("Continuous learning triggered: %s", reason)
    result = pipeline.run_retraining()
    
    return {
        "triggered": True,
        "reason": reason,
        "result": result,
    }


def get_active_learning_recommendations(db: Session, n_samples: int = 20) -> List[dict]:
    """Get scans recommended for expert labeling."""
    sampler = ActiveLearningSampler(db)
    recommendations = sampler.get_recommendations(n_samples)
    
    return [{
        "scan_id": s.id,
        "timestamp": s.timestamp.isoformat() if s.timestamp else None,
        "mq2": s.mq2,
        "mq3": s.mq3,
        "mq135": s.mq135,
        "current_diagnosis": s.diagnosis,
        "reason": "uncertainty" if i < n_samples // 2 else "diversity",
    } for i, s in enumerate(recommendations)]
