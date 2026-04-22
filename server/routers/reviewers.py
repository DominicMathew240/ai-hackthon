"""
API endpoints for reviewer reward system and leaderboard.
"""
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from server.db.database import get_db
from server.rewards import RewardSystem, get_all_badges, get_badge
from server.ml.ensemble import EnsembleTracker

router = APIRouter(prefix="/api/reviewers", tags=["reviewers"])


class ReviewerProfileResponse(BaseModel):
    reviewer_id: str
    display_name: Optional[str]
    total_reviews: int
    approved_count: int
    rejected_count: int
    modified_count: int
    accuracy: float
    reputation: float
    points: int
    streak_days: int
    longest_streak: int
    last_active: Optional[str]
    badges: List[str]
    badge_details: List[dict]


class LeaderboardEntry(BaseModel):
    rank: int
    reviewer_id: str
    display_name: Optional[str]
    points: int
    total_reviews: int
    accuracy: float
    streak: int
    badges: List[str]


class BadgeInfo(BaseModel):
    id: str
    name: str
    description: str
    icon: str
    color: str
    requirement_type: str
    requirement_value: int


@router.get("/profile/{reviewer_id}", response_model=ReviewerProfileResponse)
def get_reviewer_profile(reviewer_id: str, db: Session = Depends(get_db)):
    """Get detailed profile and stats for a reviewer."""
    reward_system = RewardSystem(db)
    stats = reward_system.get_reviewer_stats(reviewer_id)
    
    if not stats:
        # Return empty profile for new reviewers
        return ReviewerProfileResponse(
            reviewer_id=reviewer_id,
            display_name=reviewer_id,
            total_reviews=0,
            approved_count=0,
            rejected_count=0,
            modified_count=0,
            accuracy=0.0,
            reputation=0.0,
            points=0,
            streak_days=0,
            longest_streak=0,
            last_active=None,
            badges=[],
            badge_details=[]
        )
    
    return ReviewerProfileResponse(**stats)


@router.get("/leaderboard", response_model=List[LeaderboardEntry])
def get_leaderboard(
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """Get top reviewers leaderboard."""
    reward_system = RewardSystem(db)
    leaderboard = reward_system.get_leaderboard(limit)
    return leaderboard


@router.get("/badges", response_model=List[BadgeInfo])
def get_available_badges():
    """Get all available badges and their requirements."""
    badges = get_all_badges()
    return [
        BadgeInfo(
            id=b.id,
            name=b.name,
            description=b.description,
            icon=b.icon,
            color=b.color,
            requirement_type=b.requirement_type,
            requirement_value=b.requirement_value,
        )
        for b in badges
    ]


@router.get("/badges/{badge_id}")
def get_badge_details(badge_id: str):
    """Get details for a specific badge."""
    badge = get_badge(badge_id)
    if not badge:
        raise HTTPException(status_code=404, detail="Badge not found")
    
    return {
        "id": badge.id,
        "name": badge.name,
        "description": badge.description,
        "icon": badge.icon,
        "color": badge.color,
        "requirement_type": badge.requirement_type,
        "requirement_value": badge.requirement_value,
        "requirement_threshold": badge.requirement_threshold,
    }


@router.get("/{reviewer_id}/history")
def get_reviewer_history(
    reviewer_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db)
):
    """Get review history for a reviewer."""
    from server.db.models import ReviewVote, Scan
    
    votes = db.query(ReviewVote).filter(
        ReviewVote.reviewer_id == reviewer_id
    ).order_by(
        ReviewVote.created_at.desc()
    ).offset(offset).limit(limit).all()
    
    # Get scan details for each vote
    history = []
    for vote in votes:
        scan = db.query(Scan).filter(Scan.id == vote.scan_id).first()
        history.append({
            "vote_id": vote.id,
            "scan_id": vote.scan_id,
            "timestamp": vote.created_at.isoformat() if vote.created_at else None,
            "vote_type": vote.vote_type,
            "vote_label": vote.vote_label,
            "ai_suggested_label": vote.ai_suggested_label,
            "ai_agreement": vote.ai_agreement,
            "consensus_label": vote.consensus_label,
            "is_correct": vote.is_correct,
            "points_earned": vote.points_earned,
            "badge_unlocked": vote.badge_unlocked,
            "scan": {
                "crop_label": scan.crop_label if scan else None,
                "harvest_status": scan.harvest_status if scan else None,
                "mq2": scan.mq2 if scan else None,
                "mq3": scan.mq3 if scan else None,
                "mq135": scan.mq135 if scan else None,
            } if scan else None
        })
    
    total = db.query(ReviewVote).filter(
        ReviewVote.reviewer_id == reviewer_id
    ).count()
    
    return {
        "reviewer_id": reviewer_id,
        "total": total,
        "limit": limit,
        "offset": offset,
        "history": history
    }


@router.get("/{reviewer_id}/stats/summary")
def get_reviewer_summary(reviewer_id: str, db: Session = Depends(get_db)):
    """Get quick summary stats for a reviewer (for UI header)."""
    from server.db.models import ReviewerStats
    
    reviewer = db.query(ReviewerStats).filter(
        ReviewerStats.reviewer_id == reviewer_id
    ).first()
    
    if not reviewer:
        return {
            "reviewer_id": reviewer_id,
            "points": 0,
            "total_reviews": 0,
            "accuracy": 0.0,
            "streak": 0,
            "badge_count": 0,
        }
    
    import json
    badges = json.loads(reviewer.badges or "[]")
    
    return {
        "reviewer_id": reviewer.reviewer_id,
        "display_name": reviewer.display_name,
        "points": reviewer.points,
        "total_reviews": reviewer.total_reviews,
        "accuracy": round(reviewer.accuracy_score * 100, 1),
        "streak": reviewer.streak_days,
        "badge_count": len(badges),
    }


@router.post("/{reviewer_id}/display-name")
def update_display_name(
    reviewer_id: str,
    display_name: str,
    db: Session = Depends(get_db)
):
    """Update reviewer's display name."""
    reward_system = RewardSystem(db)
    reviewer = reward_system.get_or_create_reviewer(reviewer_id)
    clean_display_name = display_name.strip()[:100] or reviewer_id
    reviewer.display_name = clean_display_name
    db.commit()
    
    return {"success": True, "display_name": clean_display_name}


@router.get("/ensemble/{scan_id}")
def get_ensemble_data(scan_id: int, db: Session = Depends(get_db)):
    """Get ensemble learning data for a scan."""
    tracker = EnsembleTracker(db)
    data = tracker.get_ensemble_data(scan_id)
    
    if not data or not data.get("consensus", {}).get("label"):
        raise HTTPException(status_code=404, detail="No ensemble data found for this scan")
    
    return data
