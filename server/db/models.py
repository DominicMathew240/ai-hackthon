from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, Boolean, CheckConstraint

from .database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SensorReading(Base):
    __tablename__ = "sensor_readings"
    __table_args__ = (
        CheckConstraint("source IN ('wifi','usb','simulation','mqtt')", name="chk_source_enum"),
    )

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=_utcnow, nullable=False)
    mq2 = Column(Float, nullable=False)
    mq3 = Column(Float, nullable=False)
    mq135 = Column(Float, nullable=False)
    temperature = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    pressure = Column(Float, nullable=True)
    source = Column(String(20), nullable=False, default="simulation")


class Scan(Base):
    __tablename__ = "scans"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=_utcnow, nullable=False)
    mq2 = Column(Float, nullable=False)
    mq3 = Column(Float, nullable=False)
    mq135 = Column(Float, nullable=False)
    temperature = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    pressure = Column(Float, nullable=True)
    diagnosis = Column(String(100), nullable=False)
    confidence_json = Column(Text, nullable=True)   # JSON string {"healthy": 0.9, ...}
    details = Column(Text, nullable=True)
    label = Column(String(100), nullable=True)       # Ground-truth label from user
    severity = Column(Integer, nullable=True)        # 0-5 scale
    notes = Column(Text, nullable=True)
    # Optional baseline metadata captured by the client (stored as JSON)
    baseline_json = Column(Text, nullable=True)
    baseline_name = Column(String(100), nullable=True)   # name of the named baseline profile used
    baseline_last_captured = Column(DateTime, nullable=True)
    image_data = Column(Text, nullable=True)
    image_file = Column(String(255), nullable=True)
    # Project/location metadata
    project_name = Column(String(100), nullable=True, index=True)
    location_name = Column(String(150), nullable=True, index=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    source = Column(String(20), nullable=True, index=True)  # wifi, usb, simulation
    crop_label = Column(String(150), nullable=True)
    reading_context = Column(String(32), nullable=True)
    harvest_status = Column(String(32), nullable=True)  # "in_soil" or "harvested" (for palm oil FFB)
    # New: time-series sensor data (JSON array of {timestamp, mq2, mq3, mq135, ...})
    sensor_history = Column(Text, nullable=True)  # JSON string (list of dicts)
    
    # Label Review System columns
    label_review_status = Column(String(20), nullable=True, default="pending")  # 'pending', 'ai_suggested', 'approved', 'rejected', 'modified'
    ai_suggested_label = Column(String(100), nullable=True)   # AI's suggestion
    ai_confidence = Column(Float, nullable=True)               # 0-1 confidence score
    ai_reasoning = Column(Text, nullable=True)                 # Full AI explanation
    ai_used_image = Column(String(10), nullable=True)          # 'yes', 'no', 'uncertain'
    ai_visual_analysis = Column(Text, nullable=True)           # AI's visual analysis of image
    ai_thought_process = Column(Text, nullable=True)           # AI's detailed thought process/reasoning
    ai_detected_crop_type = Column(String(100), nullable=True) # Crop type detected by vision model
    ai_detection_confidence = Column(Float, nullable=True)     # Vision model's confidence in crop detection
    visual_detection_failed = Column(Integer, nullable=True, default=0)  # 1 if vision couldn't detect crop
    ai_analysis_started_at = Column(DateTime, nullable=True)   # When the AI pipeline started
    ai_analysis_completed_at = Column(DateTime, nullable=True) # When the AI pipeline finished
    ai_analysis_duration_ms = Column(Integer, nullable=True)   # End-to-end AI analysis duration in milliseconds
    ai_used_knowledge_base = Column(Boolean, default=True, nullable=True)  # Whether KB was injected
    ai_used_reference_images = Column(Boolean, default=False, nullable=True) # Whether reference images were included
    
    # Dataset tracking for ML training
    user_corrected_label = Column(String(100), nullable=True)  # User's corrected label (for training data)
    correction_type = Column(String(20), nullable=True)        # 'approve', 'reject', 'modify', 'manual_crop'
    raw_ai_suggestion = Column(Text, nullable=True)            # JSON of original AI suggestion before any corrections
    dataset_status = Column(String(20), nullable=True, default="raw")  # 'raw', 'validated', 'training_set', 'excluded'
    
    label_reviewed_at = Column(DateTime, nullable=True)        # When user reviewed
    label_reviewed_by = Column(String(100), nullable=True)     # User who reviewed
    label_review_notes = Column(Text, nullable=True)           # User's notes during review
    
    # Manual crop identification
    user_identified_crop = Column(String(100), nullable=True)  # Crop type manually identified by user
    crop_selection_coords = Column(Text, nullable=True)        # JSON crop region, preferred shape: {x, y, width, height}
    image_context = Column(Text, nullable=True)                # User-provided context for vision model
    
    # Ensemble learning fields
    consensus_label = Column(String(100), nullable=True)       # Aggregated from multiple reviewers
    consensus_confidence = Column(Float, nullable=True)        # Confidence in consensus
    reviewer_count = Column(Integer, default=0, nullable=False) # How many people reviewed this
    use_thinking_mode = Column(Boolean, default=True, nullable=True)  # Whether AI used thinking mode


class ModelMeta(Base):
    __tablename__ = "model_meta"

    id = Column(Integer, primary_key=True, index=True)
    version = Column(String(20), nullable=False, default="0.0.0")
    accuracy = Column(Float, nullable=True)
    training_samples = Column(Integer, nullable=False, default=0)
    last_trained = Column(DateTime, nullable=True)
    status = Column(String(20), nullable=False, default="idle")
    message = Column(Text, nullable=True)
    # V3.md: EMA baseline state persistence for environmental compensation
    ema_baseline_state_json = Column(Text, nullable=True)  # JSON: {mq2, mq3, mq135, temp, rh, timestamp}
    ema_baseline_updated_at = Column(DateTime, nullable=True)
    # Gold standard: drift detection metrics
    drift_metrics_json = Column(Text, nullable=True)  # JSON: PSI, KS test results
    drift_last_checked = Column(DateTime, nullable=True)
    # Gold standard: champion-challenger status
    champion_status = Column(Boolean, default=True, nullable=True)  # True = champion, False = challenger
    model_quality_metrics_json = Column(Text, nullable=True)  # JSON: full validation metrics


class TrainingRun(Base):
    """Persisted record of each completed training run for historical tracking."""
    __tablename__ = "training_runs"

    id = Column(Integer, primary_key=True, index=True)
    version = Column(String(20), nullable=False)
    trained_at = Column(DateTime, nullable=False, default=_utcnow)
    accuracy = Column(Float, nullable=True)
    precision_macro = Column(Float, nullable=True)
    recall_macro = Column(Float, nullable=True)
    f1_macro = Column(Float, nullable=True)
    # Gold standard: additional metrics
    cohens_kappa = Column(Float, nullable=True)          # Inter-rater agreement metric
    matthews_cc = Column(Float, nullable=True)           # Matthews Correlation Coefficient
    auc_roc = Column(Float, nullable=True)               # Area Under ROC Curve
    validation_method = Column(String(50), nullable=True)  # e.g., "stratified_group_kfold_5"
    training_samples = Column(Integer, nullable=True)
    real_training_samples = Column(Integer, nullable=True)
    cv_scores_json = Column(Text, nullable=True)         # JSON array of CV fold accuracies
    per_class_json = Column(Text, nullable=True)         # JSON dict label→{precision,recall,f1,support}
    label_breakdown_json = Column(Text, nullable=True)   # JSON dict label→count
    source_breakdown_json = Column(Text, nullable=True)  # JSON dict bucket→count
    evaluation_mode = Column(String(50), nullable=True)
    lineage_hash = Column(String(64), nullable=True)
    notes = Column(Text, nullable=True)
    # Gold standard: training configuration
    training_config_json = Column(Text, nullable=True)   # JSON: {use_xgboost, use_smote, etc.}
    voc_signature_stats_json = Column(Text, nullable=True)  # JSON: VOC biomarker statistics
    passes_gold_standard = Column(Boolean, nullable=True)  # Whether model meets gold standard targets


class Baseline(Base):
    __tablename__ = "baselines"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    baseline_json = Column(Text, nullable=False)
    mq2 = Column(Float, nullable=True)
    mq3 = Column(Float, nullable=True)
    mq135 = Column(Float, nullable=True)
    temperature = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    baseline_last_captured = Column(DateTime, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_utcnow, nullable=False)


class ChatConversation(Base):
    __tablename__ = "chat_conversations"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(200), nullable=False, default="New Chat")
    created_at = Column(DateTime, default=_utcnow, nullable=False)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow, nullable=False)


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, nullable=False, index=True)
    role = Column(String(20), nullable=False)  # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    thinking = Column(Text, nullable=True)  # Model's reasoning/thinking process
    scan_ids = Column(Text, nullable=True)  # JSON array of scan IDs referenced
    research_mode = Column(Integer, nullable=False, default=0)  # 0 or 1
    timestamp = Column(DateTime, default=_utcnow, nullable=False)


# ═══════════════════════════════════════════════════════════════════════════════
# REWARD SYSTEM & ENSEMBLE LEARNING TABLES
# ═══════════════════════════════════════════════════════════════════════════════

class ReviewerStats(Base):
    """Tracks reviewer reputation, accuracy, and gamification stats."""
    __tablename__ = "reviewer_stats"

    reviewer_id = Column(String(100), primary_key=True, index=True)
    display_name = Column(String(100), nullable=True)
    total_reviews = Column(Integer, default=0, nullable=False)
    approved_count = Column(Integer, default=0, nullable=False)
    rejected_count = Column(Integer, default=0, nullable=False)
    modified_count = Column(Integer, default=0, nullable=False)
    accuracy_score = Column(Float, default=0.0, nullable=False)  # 0-1 scale
    reputation_score = Column(Float, default=0.0, nullable=False)  # weighted score
    points = Column(Integer, default=0, nullable=False)
    streak_days = Column(Integer, default=0, nullable=False)
    longest_streak = Column(Integer, default=0, nullable=False)
    last_active = Column(DateTime, nullable=True)
    badges = Column(Text, nullable=True)  # JSON array of earned badge IDs
    created_at = Column(DateTime, default=_utcnow, nullable=False)


class ReviewVote(Base):
    """Individual reviewer votes for ensemble learning."""
    __tablename__ = "review_votes"

    id = Column(Integer, primary_key=True, index=True)
    scan_id = Column(Integer, nullable=False, index=True)
    reviewer_id = Column(String(100), nullable=False, index=True)
    vote_label = Column(String(100), nullable=False)  # the label they chose
    vote_type = Column(String(20), nullable=False)  # 'approve', 'reject', 'modify'
    ai_suggested_label = Column(String(100), nullable=True)  # what AI suggested
    ai_agreement = Column(Boolean, nullable=True)  # did they agree with AI?
    consensus_label = Column(String(100), nullable=True)  # final consensus label
    is_correct = Column(Boolean, nullable=True)  # was their vote correct vs consensus?
    points_earned = Column(Integer, default=0, nullable=False)
    badge_unlocked = Column(String(50), nullable=True)  # badge earned this review
    created_at = Column(DateTime, default=_utcnow, nullable=False)


class EnsembleSuggestion(Base):
    """Stores multiple AI model predictions for ensemble learning."""
    __tablename__ = "ensemble_suggestions"

    id = Column(Integer, primary_key=True, index=True)
    scan_id = Column(Integer, nullable=False, index=True)
    model_name = Column(String(50), nullable=False)  # 'ensemble', 'rule_based', 'ai_suggestion'
    suggested_label = Column(String(100), nullable=False)
    confidence = Column(Float, nullable=False)
    model_version = Column(String(20), nullable=True)
    created_at = Column(DateTime, default=_utcnow, nullable=False)
