"""
Reward system for label reviewers.
Handles points calculation, streak tracking, and reviewer statistics.
"""
import json
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

from sqlalchemy.orm import Session

from server.db.models import ReviewerStats, ReviewVote
from server.rewards.badges import check_badges_eligible, get_badge

logger = logging.getLogger(__name__)


# Points configuration
POINTS = {
    "base": {
        "approve": 10,
        "reject": 8,
        "modify": 15,
    },
    "bonus": {
        "ai_agreement": 5,        # Agreed with AI suggestion
        "consensus_agreement": 10, # Agreed with consensus
        "first_review": 20,       # First review ever
        "streak_3": 15,          # 3-day streak bonus
        "streak_7": 30,          # 7-day streak bonus
        "streak_30": 100,        # 30-day streak bonus
        "milestone_10": 50,      # 10 reviews milestone
        "milestone_50": 100,     # 50 reviews milestone
        "milestone_100": 250,    # 100 reviews milestone
        "milestone_500": 1000,   # 500 reviews milestone
    }
}


@dataclass
class ReviewResult:
    """Result of processing a review."""
    points_earned: int
    badges_unlocked: List[str]
    new_streak: int
    total_points: int
    accuracy: Optional[float]
    message: str


@dataclass
class PendingReview:
    """Review state captured before consensus is finalized."""
    reviewer: ReviewerStats
    vote: ReviewVote
    is_first_review: bool
    new_streak: int
    streak_bonus: int
    milestone_bonus: int
    agreed_with_ai: bool


class RewardSystem:
    """Main reward system class."""
    
    def __init__(self, db: Session):
        self.db = db
    
    def get_or_create_reviewer(self, reviewer_id: str, display_name: Optional[str] = None) -> ReviewerStats:
        """Get existing reviewer or create new one."""
        reviewer = self.db.query(ReviewerStats).filter(
            ReviewerStats.reviewer_id == reviewer_id
        ).first()
        clean_display_name = (display_name or "").strip()[:100]
        resolved_display_name = clean_display_name or reviewer_id
        
        if not reviewer:
            reviewer = ReviewerStats(
                reviewer_id=reviewer_id,
                display_name=resolved_display_name,
                total_reviews=0,
                approved_count=0,
                rejected_count=0,
                modified_count=0,
                accuracy_score=0.0,
                reputation_score=0.0,
                points=0,
                streak_days=0,
                longest_streak=0,
                badges="[]"
            )
            self.db.add(reviewer)
            self.db.flush()
            logger.info(f"Created new reviewer: {reviewer_id}")
        elif clean_display_name and reviewer.display_name != clean_display_name:
            reviewer.display_name = clean_display_name
        
        return reviewer

    def _update_reputation(self, reviewer: ReviewerStats):
        """Recalculate reputation after points or accuracy changes."""
        reviewer.reputation_score = reviewer.points * (0.5 + 0.5 * reviewer.accuracy_score)
    
    def calculate_points(
        self,
        vote_type: str,
        agreed_with_ai: bool,
        agreed_with_consensus: bool,
        is_first_review: bool,
        streak_bonus: int
    ) -> int:
        """Calculate points for a review action."""
        points = POINTS["base"].get(vote_type, 5)
        
        if agreed_with_ai:
            points += POINTS["bonus"]["ai_agreement"]
        
        if agreed_with_consensus:
            points += POINTS["bonus"]["consensus_agreement"]
        
        if is_first_review:
            points += POINTS["bonus"]["first_review"]
        
        points += streak_bonus
        
        return points
    
    def get_streak_bonus(self, current_streak: int) -> int:
        """Calculate streak bonus based on current streak."""
        if current_streak >= 30:
            return POINTS["bonus"]["streak_30"]
        elif current_streak >= 7:
            return POINTS["bonus"]["streak_7"]
        elif current_streak >= 3:
            return POINTS["bonus"]["streak_3"]
        return 0
    
    def update_streak(self, reviewer: ReviewerStats) -> int:
        """Update reviewer's streak. Returns new streak count."""
        now = datetime.now(timezone.utc)
        today = now.date()
        
        if reviewer.last_active:
            last_date = reviewer.last_active.date()
            
            if last_date == today:
                # Already active today, no change
                return reviewer.streak_days
            elif last_date == today - timedelta(days=1):
                # Consecutive day, increment streak
                reviewer.streak_days += 1
            else:
                # Streak broken, reset
                reviewer.streak_days = 1
        else:
            # First activity
            reviewer.streak_days = 1
        
        # Update longest streak
        if reviewer.streak_days > reviewer.longest_streak:
            reviewer.longest_streak = reviewer.streak_days
        
        reviewer.last_active = now
        return reviewer.streak_days
    
    def check_milestone_bonus(self, total_reviews: int) -> int:
        """Check if reviewer hit a milestone and return bonus."""
        milestones = {
            10: POINTS["bonus"]["milestone_10"],
            50: POINTS["bonus"]["milestone_50"],
            100: POINTS["bonus"]["milestone_100"],
            500: POINTS["bonus"]["milestone_500"],
        }
        
        if total_reviews in milestones:
            return milestones[total_reviews]
        return 0
    
    def check_new_badges(self, reviewer: ReviewerStats) -> List[str]:
        """Check for newly unlocked badges."""
        current_badges = json.loads(reviewer.badges or "[]")
        
        # Build stats dict for badge checking
        stats = {
            'total_reviews': reviewer.total_reviews,
            'approved_count': reviewer.approved_count,
            'accuracy_score': reviewer.accuracy_score,
            'streak_days': reviewer.streak_days,
            'badges': current_badges,
            # Get consensus agreements from review votes
            'consensus_agreements': self._get_consensus_agreements(reviewer.reviewer_id),
            # Get label-specific correct counts
            'fungal_correct': self._get_correct_count(reviewer.reviewer_id, 'fungal_blight'),
            'harvest_correct': self._get_correct_count(reviewer.reviewer_id, 'harvest_shock'),
            'rot_correct': self._get_correct_count(reviewer.reviewer_id, 'fermentation_rot'),
            'healthy_correct': self._get_correct_count(reviewer.reviewer_id, 'healthy'),
        }
        
        eligible = check_badges_eligible(stats)
        new_badges = []
        
        for badge in eligible:
            if badge.id not in current_badges:
                current_badges.append(badge.id)
                new_badges.append(badge.id)
        
        if new_badges:
            reviewer.badges = json.dumps(current_badges)
        
        return new_badges
    
    def _get_consensus_agreements(self, reviewer_id: str) -> int:
        """Count how many times reviewer agreed with consensus."""
        count = self.db.query(ReviewVote).filter(
            ReviewVote.reviewer_id == reviewer_id,
            ReviewVote.is_correct == True
        ).count()
        return count
    
    def _get_correct_count(self, reviewer_id: str, label: str) -> int:
        """Count correct reviews for a specific label."""
        count = self.db.query(ReviewVote).filter(
            ReviewVote.reviewer_id == reviewer_id,
            ReviewVote.vote_label == label,
            ReviewVote.is_correct == True
        ).count()
        return count
    
    def update_accuracy(self, reviewer: ReviewerStats):
        """Recalculate reviewer's accuracy score."""
        self.db.flush()
        votes = self.db.query(ReviewVote).filter(
            ReviewVote.reviewer_id == reviewer.reviewer_id,
            ReviewVote.consensus_label.isnot(None)
        ).all()
        
        if not votes:
            reviewer.accuracy_score = 0.0
            return
        
        correct = sum(1 for v in votes if v.is_correct)
        reviewer.accuracy_score = correct / len(votes)

    def register_review(
        self,
        reviewer_id: str,
        scan_id: int,
        vote_type: str,
        vote_label: str,
        ai_suggested_label: Optional[str],
        display_name: Optional[str] = None
    ) -> PendingReview:
        """Create the vote record and reviewer counters before consensus finalization."""
        reviewer = self.get_or_create_reviewer(reviewer_id, display_name)

        is_first_review = reviewer.total_reviews == 0
        new_streak = self.update_streak(reviewer)
        streak_bonus = self.get_streak_bonus(new_streak)
        agreed_with_ai = bool(ai_suggested_label and vote_label == ai_suggested_label)

        reviewer.total_reviews += 1
        if vote_type == 'approve':
            reviewer.approved_count += 1
        elif vote_type == 'reject':
            reviewer.rejected_count += 1
        elif vote_type == 'modify':
            reviewer.modified_count += 1

        milestone_bonus = self.check_milestone_bonus(reviewer.total_reviews)

        vote = ReviewVote(
            scan_id=scan_id,
            reviewer_id=reviewer_id,
            vote_label=vote_label,
            vote_type=vote_type,
            ai_suggested_label=ai_suggested_label,
            ai_agreement=agreed_with_ai,
            points_earned=0
        )
        self.db.add(vote)
        self.db.flush()

        return PendingReview(
            reviewer=reviewer,
            vote=vote,
            is_first_review=is_first_review,
            new_streak=new_streak,
            streak_bonus=streak_bonus,
            milestone_bonus=milestone_bonus,
            agreed_with_ai=agreed_with_ai,
        )

    def finalize_review(
        self,
        pending_review: PendingReview,
        consensus_label: Optional[str],
    ) -> ReviewResult:
        """Finalize points, correctness, and reviewer stats after consensus is known."""
        reviewer = pending_review.reviewer
        vote = pending_review.vote
        agreed_with_consensus = bool(consensus_label and vote.vote_label == consensus_label)

        points = self.calculate_points(
            vote_type=vote.vote_type,
            agreed_with_ai=pending_review.agreed_with_ai,
            agreed_with_consensus=agreed_with_consensus,
            is_first_review=pending_review.is_first_review,
            streak_bonus=pending_review.streak_bonus
        )
        points += pending_review.milestone_bonus

        vote.consensus_label = consensus_label
        vote.is_correct = agreed_with_consensus if consensus_label else None
        vote.points_earned = points

        self.update_accuracy(reviewer)

        new_badges = self.check_new_badges(reviewer)
        if new_badges:
            vote.badge_unlocked = new_badges[0]

        reviewer.points += points
        self._update_reputation(reviewer)

        parts = [f"+{POINTS['base'].get(vote.vote_type, 5)} base points"]
        if pending_review.agreed_with_ai:
            parts.append(f"+{POINTS['bonus']['ai_agreement']} AI agreement bonus")
        if agreed_with_consensus:
            parts.append(f"+{POINTS['bonus']['consensus_agreement']} consensus bonus")
        if pending_review.is_first_review:
            parts.append(f"+{POINTS['bonus']['first_review']} first review bonus")
        if pending_review.streak_bonus > 0:
            parts.append(f"+{pending_review.streak_bonus} streak bonus")
        if pending_review.milestone_bonus > 0:
            parts.append(f"+{pending_review.milestone_bonus} milestone bonus")

        return ReviewResult(
            points_earned=points,
            badges_unlocked=new_badges,
            new_streak=pending_review.new_streak,
            total_points=reviewer.points,
            accuracy=reviewer.accuracy_score,
            message=" | ".join(parts)
        )

    def refresh_scan_reviewer_metrics(
        self,
        scan_id: int,
        exclude_reviewer_ids: Optional[set[str]] = None,
    ):
        """Refresh accuracy and reputation for reviewers impacted by a scan consensus change."""
        exclude_reviewer_ids = exclude_reviewer_ids or set()
        reviewer_rows = self.db.query(ReviewVote.reviewer_id).filter(
            ReviewVote.scan_id == scan_id
        ).distinct().all()

        for (reviewer_id,) in reviewer_rows:
            if reviewer_id in exclude_reviewer_ids:
                continue
            reviewer = self.db.query(ReviewerStats).filter(
                ReviewerStats.reviewer_id == reviewer_id
            ).first()
            if not reviewer:
                continue
            self.update_accuracy(reviewer)
            self._update_reputation(reviewer)
    
    def process_review(
        self,
        reviewer_id: str,
        scan_id: int,
        vote_type: str,
        vote_label: str,
        ai_suggested_label: Optional[str],
        consensus_label: Optional[str],
        display_name: Optional[str] = None
    ) -> ReviewResult:
        """
        Process a review and calculate rewards.
        
        Args:
            reviewer_id: Unique identifier for the reviewer
            scan_id: ID of the scan being reviewed
            vote_type: 'approve', 'reject', or 'modify'
            vote_label: The label the reviewer chose
            ai_suggested_label: What AI suggested (for agreement check)
            consensus_label: Current consensus label (for agreement check)
            display_name: Optional display name for the reviewer
        
        Returns:
            ReviewResult with points, badges, and stats
        """
        pending_review = self.register_review(
            reviewer_id=reviewer_id,
            scan_id=scan_id,
            vote_type=vote_type,
            vote_label=vote_label,
            ai_suggested_label=ai_suggested_label,
            display_name=display_name,
        )
        result = self.finalize_review(pending_review, consensus_label)
        self.db.commit()
        return result
    
    def get_leaderboard(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get top reviewers by points."""
        reviewers = self.db.query(ReviewerStats).order_by(
            ReviewerStats.points.desc()
        ).limit(limit).all()
        
        return [
            {
                "rank": i + 1,
                "reviewer_id": r.reviewer_id,
                "display_name": r.display_name,
                "points": r.points,
                "total_reviews": r.total_reviews,
                "accuracy": round(r.accuracy_score * 100, 1),
                "streak": r.streak_days,
                "badges": json.loads(r.badges or "[]"),
            }
            for i, r in enumerate(reviewers)
        ]
    
    def get_reviewer_stats(self, reviewer_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed stats for a reviewer."""
        reviewer = self.db.query(ReviewerStats).filter(
            ReviewerStats.reviewer_id == reviewer_id
        ).first()
        
        if not reviewer:
            return None
        
        badges = json.loads(reviewer.badges or "[]")
        badge_details = [get_badge(b) for b in badges if get_badge(b)]
        
        return {
            "reviewer_id": reviewer.reviewer_id,
            "display_name": reviewer.display_name,
            "total_reviews": reviewer.total_reviews,
            "approved_count": reviewer.approved_count,
            "rejected_count": reviewer.rejected_count,
            "modified_count": reviewer.modified_count,
            "accuracy": round(reviewer.accuracy_score * 100, 1),
            "reputation": round(reviewer.reputation_score, 1),
            "points": reviewer.points,
            "streak_days": reviewer.streak_days,
            "longest_streak": reviewer.longest_streak,
            "last_active": reviewer.last_active.isoformat() if reviewer.last_active else None,
            "badges": badges,
            "badge_details": [
                {
                    "id": b.id,
                    "name": b.name,
                    "description": b.description,
                    "icon": b.icon,
                    "color": b.color,
                }
                for b in badge_details
            ],
        }
