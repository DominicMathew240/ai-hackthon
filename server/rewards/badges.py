"""
Badge definitions for the reviewer reward system.
"""
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class Badge:
    id: str
    name: str
    description: str
    icon: str  # Lucide icon name
    color: str  # Tailwind color class
    requirement_type: str  # 'count', 'accuracy', 'streak', 'consensus', 'special'
    requirement_value: int
    requirement_threshold: Optional[float] = None  # For accuracy badges


# Badge registry
BADGES = {
    # Count-based badges
    "first_review": Badge(
        id="first_review",
        name="First Steps",
        description="Complete your first label review",
        icon="Footprints",
        color="text-zinc-400",
        requirement_type="count",
        requirement_value=1
    ),
    "reviewer_10": Badge(
        id="reviewer_10",
        name="Getting Started",
        description="Complete 10 label reviews",
        icon="Star",
        color="text-amber-400",
        requirement_type="count",
        requirement_value=10
    ),
    "reviewer_50": Badge(
        id="reviewer_50",
        name="Dedicated Reviewer",
        description="Complete 50 label reviews",
        icon="Award",
        color="text-blue-400",
        requirement_type="count",
        requirement_value=50
    ),
    "reviewer_100": Badge(
        id="reviewer_100",
        name="Century Club",
        description="Complete 100 label reviews",
        icon="Trophy",
        color="text-emerald-400",
        requirement_type="count",
        requirement_value=100
    ),
    "reviewer_500": Badge(
        id="reviewer_500",
        name="Legendary Reviewer",
        description="Complete 500 label reviews",
        icon="Crown",
        color="text-purple-400",
        requirement_type="count",
        requirement_value=500
    ),
    
    # Accuracy-based badges
    "quality_keeper": Badge(
        id="quality_keeper",
        name="Quality Keeper",
        description="Achieve 80% accuracy across 10+ reviews",
        icon="ShieldCheck",
        color="text-emerald-400",
        requirement_type="accuracy",
        requirement_value=10,
        requirement_threshold=0.80
    ),
    "expert_reviewer": Badge(
        id="expert_reviewer",
        name="Expert Reviewer",
        description="Achieve 90% accuracy across 50+ reviews",
        icon="BadgeCheck",
        color="text-blue-400",
        requirement_type="accuracy",
        requirement_value=50,
        requirement_threshold=0.90
    ),
    "master_reviewer": Badge(
        id="master_reviewer",
        name="Master Reviewer",
        description="Achieve 95% accuracy across 100+ reviews",
        icon="Medal",
        color="text-amber-400",
        requirement_type="accuracy",
        requirement_value=100,
        requirement_threshold=0.95
    ),
    
    # Streak badges
    "streak_3": Badge(
        id="streak_3",
        name="On a Roll",
        description="3-day review streak",
        icon="Flame",
        color="text-orange-400",
        requirement_type="streak",
        requirement_value=3
    ),
    "streak_7": Badge(
        id="streak_7",
        name="Streak Master",
        description="7-day review streak",
        icon="Flame",
        color="text-red-400",
        requirement_type="streak",
        requirement_value=7
    ),
    "streak_30": Badge(
        id="streak_30",
        name="Monthly Master",
        description="30-day review streak",
        icon="Calendar",
        color="text-purple-400",
        requirement_type="streak",
        requirement_value=30
    ),
    
    # Consensus badges
    "consensus_builder": Badge(
        id="consensus_builder",
        name="Consensus Builder",
        description="Agree with consensus 25 times",
        icon="Users",
        color="text-teal-400",
        requirement_type="consensus",
        requirement_value=25
    ),
    "consensus_expert": Badge(
        id="consensus_expert",
        name="Consensus Expert",
        description="Agree with consensus 100 times",
        icon="Users",
        color="text-emerald-400",
        requirement_type="consensus",
        requirement_value=100
    ),
    
    # Special badges
    "fungal_fighter": Badge(
        id="fungal_fighter",
        name="Fungal Fighter",
        description="Correctly identify 20 fungal blight cases",
        icon="Sprout",
        color="text-green-400",
        requirement_type="special",
        requirement_value=20
    ),
    "harvest_hero": Badge(
        id="harvest_hero",
        name="Harvest Hero",
        description="Correctly review 50 post-harvest scans",
        icon="Wheat",
        color="text-amber-500",
        requirement_type="special",
        requirement_value=50
    ),
    "rot_detector": Badge(
        id="rot_detector",
        name="Rot Detector",
        description="Correctly identify 30 fermentation/rot cases",
        icon="AlertTriangle",
        color="text-red-400",
        requirement_type="special",
        requirement_value=30
    ),
    "healthy_checker": Badge(
        id="healthy_checker",
        name="Healthy Checker",
        description="Correctly confirm 40 healthy scans",
        icon="Heart",
        color="text-rose-400",
        requirement_type="special",
        requirement_value=40
    ),
    "night_owl": Badge(
        id="night_owl",
        name="Night Owl",
        description="Review 10 scans between 10 PM and 6 AM",
        icon="Moon",
        color="text-indigo-400",
        requirement_type="special",
        requirement_value=10
    ),
    "early_bird": Badge(
        id="early_bird",
        name="Early Bird",
        description="Review 10 scans before 8 AM",
        icon="Sun",
        color="text-yellow-400",
        requirement_type="special",
        requirement_value=10
    ),
    "speed_demon": Badge(
        id="speed_demon",
        name="Speed Demon",
        description="Review 5 scans in under 1 minute each",
        icon="Zap",
        color="text-cyan-400",
        requirement_type="special",
        requirement_value=5
    ),
}


def get_badge(badge_id: str) -> Optional[Badge]:
    """Get a badge by its ID."""
    return BADGES.get(badge_id)


def get_all_badges() -> List[Badge]:
    """Get all available badges."""
    return list(BADGES.values())


def check_badges_eligible(reviewer_stats: dict) -> List[Badge]:
    """
    Check which badges a reviewer is eligible for based on their stats.
    
    reviewer_stats dict should contain:
    - total_reviews (int)
    - approved_count (int)
    - accuracy_score (float)
    - streak_days (int)
    - consensus_agreements (int)
    - fungal_correct (int)
    - harvest_correct (int)
    - rot_correct (int)
    - healthy_correct (int)
    """
    eligible = []
    earned_badges = set(reviewer_stats.get('badges', []))
    
    for badge in BADGES.values():
        if badge.id in earned_badges:
            continue  # Already earned
            
        if badge.requirement_type == "count":
            if reviewer_stats.get('total_reviews', 0) >= badge.requirement_value:
                eligible.append(badge)
                
        elif badge.requirement_type == "accuracy":
            if (reviewer_stats.get('total_reviews', 0) >= badge.requirement_value and
                reviewer_stats.get('accuracy_score', 0) >= badge.requirement_threshold):
                eligible.append(badge)
                
        elif badge.requirement_type == "streak":
            if reviewer_stats.get('streak_days', 0) >= badge.requirement_value:
                eligible.append(badge)
                
        elif badge.requirement_type == "consensus":
            if reviewer_stats.get('consensus_agreements', 0) >= badge.requirement_value:
                eligible.append(badge)
                
        elif badge.requirement_type == "special":
            # Check specific counters
            if badge.id == "fungal_fighter":
                if reviewer_stats.get('fungal_correct', 0) >= badge.requirement_value:
                    eligible.append(badge)
            elif badge.id == "harvest_hero":
                if reviewer_stats.get('harvest_correct', 0) >= badge.requirement_value:
                    eligible.append(badge)
            elif badge.id == "rot_detector":
                if reviewer_stats.get('rot_correct', 0) >= badge.requirement_value:
                    eligible.append(badge)
            elif badge.id == "healthy_checker":
                if reviewer_stats.get('healthy_correct', 0) >= badge.requirement_value:
                    eligible.append(badge)
    
    return eligible
