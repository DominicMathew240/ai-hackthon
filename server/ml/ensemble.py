"""
Ensemble learning utilities for combining multiple AI model predictions
and reviewer votes to create consensus labels.
"""
import json
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from server.db.models import Scan, EnsembleSuggestion, ReviewVote, ReviewerStats

logger = logging.getLogger(__name__)


@dataclass
class ConsensusResult:
    """Result of consensus calculation."""
    consensus_label: str
    confidence: float
    vote_distribution: Dict[str, float]
    reviewer_count: int
    ai_model_count: int
    agreement_level: str  # 'high', 'medium', 'low'


@dataclass
class ModelPrediction:
    """Single model prediction."""
    model_name: str
    label: str
    confidence: float
    weight: float


class EnsembleTracker:
    """Tracks and combines multiple model predictions and reviewer votes."""
    
    # Model weights based on historical accuracy
    DEFAULT_MODEL_WEIGHTS = {
        "ensemble": 1.0,
        "rule_based": 0.7,
        "ai_suggestion": 0.8,
    }
    
    # Reviewer reputation thresholds
    REPUTATION_TIERS = {
        "expert": 2.0,      # High accuracy + many reviews
        "experienced": 1.5, # Moderate accuracy
        "novice": 1.0,      # New or lower accuracy
    }
    
    def __init__(self, db: Session):
        self.db = db
    
    def store_model_prediction(
        self,
        scan_id: int,
        model_name: str,
        suggested_label: str,
        confidence: float,
        model_version: Optional[str] = None
    ) -> EnsembleSuggestion:
        """Store a model prediction for ensemble learning."""
        # Check if prediction already exists
        existing = self.db.query(EnsembleSuggestion).filter(
            EnsembleSuggestion.scan_id == scan_id,
            EnsembleSuggestion.model_name == model_name
        ).first()
        
        if existing:
            # Update existing
            existing.suggested_label = suggested_label
            existing.confidence = confidence
            existing.model_version = model_version
        else:
            # Create new
            existing = EnsembleSuggestion(
                scan_id=scan_id,
                model_name=model_name,
                suggested_label=suggested_label,
                confidence=confidence,
                model_version=model_version
            )
            self.db.add(existing)
        
        self.db.commit()
        return existing
    
    def get_model_predictions(self, scan_id: int) -> List[ModelPrediction]:
        """Get all model predictions for a scan."""
        suggestions = self.db.query(EnsembleSuggestion).filter(
            EnsembleSuggestion.scan_id == scan_id
        ).all()
        
        return [
            ModelPrediction(
                model_name=s.model_name,
                label=s.suggested_label,
                confidence=s.confidence,
                weight=self.DEFAULT_MODEL_WEIGHTS.get(s.model_name, 0.5)
            )
            for s in suggestions
        ]
    
    def get_reviewer_votes(self, scan_id: int) -> List[Tuple[str, str, float]]:
        """
        Get reviewer votes with their weights.
        Returns list of (reviewer_id, vote_label, weight).
        """
        votes = self.db.query(ReviewVote).filter(
            ReviewVote.scan_id == scan_id
        ).all()
        
        result = []
        for vote in votes:
            weight = self._get_reviewer_weight(vote.reviewer_id)
            result.append((vote.reviewer_id, vote.vote_label, weight))
        
        return result
    
    def _get_reviewer_weight(self, reviewer_id: str) -> float:
        """Calculate weight based on reviewer reputation."""
        reviewer = self.db.query(ReviewerStats).filter(
            ReviewerStats.reviewer_id == reviewer_id
        ).first()
        
        if not reviewer:
            return self.REPUTATION_TIERS["novice"]
        
        # High accuracy + substantial reviews = expert
        if reviewer.accuracy_score >= 0.9 and reviewer.total_reviews >= 50:
            return self.REPUTATION_TIERS["expert"]
        # Moderate accuracy or fewer reviews = experienced
        elif reviewer.accuracy_score >= 0.8 and reviewer.total_reviews >= 10:
            return self.REPUTATION_TIERS["experienced"]
        
        return self.REPUTATION_TIERS["novice"]
    
    def calculate_consensus(self, scan_id: int) -> Optional[ConsensusResult]:
        """
        Calculate consensus label from model predictions and reviewer votes.
        
        Uses weighted voting:
        - Model predictions weighted by model accuracy
        - Reviewer votes weighted by reviewer reputation
        """
        # Get all predictions and votes
        model_preds = self.get_model_predictions(scan_id)
        reviewer_votes = self.get_reviewer_votes(scan_id)
        
        if not model_preds and not reviewer_votes:
            return None
        
        # Aggregate weighted votes
        weighted_votes: Dict[str, float] = {}
        
        # Add model predictions
        for pred in model_preds:
            weight = pred.weight * pred.confidence
            weighted_votes[pred.label] = weighted_votes.get(pred.label, 0) + weight
        
        # Add reviewer votes
        for reviewer_id, label, weight in reviewer_votes:
            weighted_votes[label] = weighted_votes.get(label, 0) + weight
        
        if not weighted_votes:
            return None
        
        # Find consensus (highest weighted vote)
        consensus_label = max(weighted_votes, key=weighted_votes.get)
        total_weight = sum(weighted_votes.values())
        consensus_confidence = weighted_votes[consensus_label] / total_weight if total_weight > 0 else 0
        
        # Normalize vote distribution
        vote_distribution = {
            label: round(weight / total_weight, 3) 
            for label, weight in weighted_votes.items()
        }
        
        # Determine agreement level
        if consensus_confidence >= 0.7:
            agreement_level = "high"
        elif consensus_confidence >= 0.5:
            agreement_level = "medium"
        else:
            agreement_level = "low"
        
        return ConsensusResult(
            consensus_label=consensus_label,
            confidence=consensus_confidence,
            vote_distribution=vote_distribution,
            reviewer_count=len(reviewer_votes),
            ai_model_count=len(model_preds),
            agreement_level=agreement_level
        )
    
    def update_scan_consensus(self, scan_id: int) -> Optional[ConsensusResult]:
        """Calculate and store consensus for a scan."""
        consensus = self.calculate_consensus(scan_id)
        
        if not consensus:
            return None
        
        # Update scan record
        scan = self.db.query(Scan).filter(Scan.id == scan_id).first()
        if scan:
            scan.consensus_label = consensus.consensus_label
            scan.consensus_confidence = consensus.confidence
            scan.reviewer_count = consensus.reviewer_count

        # Update reviewer vote correctness
        self._update_vote_correctness(scan_id, consensus.consensus_label)
        
        return consensus
    
    def _update_vote_correctness(self, scan_id: int, consensus_label: str):
        """Update is_correct flag for all votes on this scan."""
        votes = self.db.query(ReviewVote).filter(
            ReviewVote.scan_id == scan_id
        ).all()
        
        for vote in votes:
            vote.consensus_label = consensus_label
            vote.is_correct = vote.vote_label == consensus_label
    
    def get_ensemble_data(self, scan_id: int) -> Dict:
        """Get complete ensemble data for a scan."""
        consensus = self.calculate_consensus(scan_id)
        model_preds = self.get_model_predictions(scan_id)
        reviewer_votes = self.get_reviewer_votes(scan_id)
        
        # Get detailed vote info
        votes_detail = []
        vote_records = self.db.query(ReviewVote).filter(
            ReviewVote.scan_id == scan_id
        ).all()
        
        for vote in vote_records:
            reviewer = self.db.query(ReviewerStats).filter(
                ReviewerStats.reviewer_id == vote.reviewer_id
            ).first()
            
            votes_detail.append({
                "reviewer_id": vote.reviewer_id,
                "display_name": reviewer.display_name if reviewer else vote.reviewer_id,
                "vote_label": vote.vote_label,
                "vote_type": vote.vote_type,
                "agreed_with_ai": vote.ai_agreement,
                "is_correct": vote.is_correct,
                "points_earned": vote.points_earned,
            })
        
        return {
            "scan_id": scan_id,
            "consensus": {
                "label": consensus.consensus_label if consensus else None,
                "confidence": round(consensus.confidence, 3) if consensus else 0,
                "agreement_level": consensus.agreement_level if consensus else None,
            },
            "models": [
                {
                    "name": p.model_name,
                    "label": p.label,
                    "confidence": round(p.confidence, 3),
                    "weight": p.weight,
                }
                for p in model_preds
            ],
            "reviewer_votes": votes_detail,
            "vote_distribution": consensus.vote_distribution if consensus else {},
            "total_votes": len(reviewer_votes),
        }
    
    def get_high_quality_scans(self, min_confidence: float = 0.7, min_reviewers: int = 1) -> List[int]:
        """
        Get scan IDs with high consensus confidence for training.
        
        Args:
            min_confidence: Minimum consensus confidence (0-1)
            min_reviewers: Minimum number of reviewer votes required
        
        Returns:
            List of scan IDs suitable for training data
        """
        # Get scans with consensus data
        scans = self.db.query(Scan).filter(
            Scan.consensus_label.isnot(None),
            Scan.consensus_confidence >= min_confidence,
            Scan.reviewer_count >= min_reviewers
        ).all()
        
        return [s.id for s in scans]
    
    def get_disputed_scans(self, max_confidence: float = 0.5) -> List[int]:
        """
        Get scan IDs with low consensus (high disagreement).
        These may need expert review.
        """
        scans = self.db.query(Scan).filter(
            Scan.consensus_label.isnot(None),
            Scan.consensus_confidence <= max_confidence,
            Scan.reviewer_count >= 2  # Need at least 2 reviewers to disagree
        ).all()
        
        return [s.id for s in scans]


def store_predictions_for_scan(
    db: Session,
    scan_id: int,
    ml_prediction: Dict,
    ai_suggestion: Optional[Dict] = None
):
    """
    Convenience function to store all predictions for a scan.
    
    Args:
        db: Database session
        scan_id: Scan ID
        ml_prediction: Dict with 'diagnosis', 'confidence', 'model_version'
        ai_suggestion: Optional dict from AI label suggestion
    """
    tracker = EnsembleTracker(db)
    
    # Store ML ensemble prediction
    if ml_prediction:
        # Map diagnosis to label
        diagnosis = ml_prediction.get('diagnosis', '')
        label_map = {
            'Healthy': 'healthy',
            'Confirmed Blight': 'fungal_blight',
            'High Ethanol - Fermentation/Rot': 'fermentation_rot',
            'Accelerated Post-Harvest Degradation (Bruising)': 'harvest_shock',
            'Unripe': 'unripe',
        }
        label = label_map.get(diagnosis, diagnosis.lower().replace(' ', '_'))
        
        # Get confidence for the predicted class
        conf_dict = ml_prediction.get('confidence', {})
        confidence = max(conf_dict.values()) if conf_dict else 0.5
        
        tracker.store_model_prediction(
            scan_id=scan_id,
            model_name="ensemble",
            suggested_label=label,
            confidence=confidence,
            model_version=ml_prediction.get('model_version')
        )
    
    # Store AI suggestion
    if ai_suggestion:
        tracker.store_model_prediction(
            scan_id=scan_id,
            model_name="ai_suggestion",
            suggested_label=ai_suggestion.get('suggested_label', 'unknown'),
            confidence=ai_suggestion.get('confidence', 0.5),
            model_version="ai_vision"
        )
