/**
 * V3.md ML Pipeline Enhancement Types
 * 
 * These types support the enhanced ML pipeline features from V3.md:
 * - Environmental compensation
 * - Model diagnostics
 * - Continuous learning
 * - Semi-supervised learning
 * - Validation framework
 */

// ═══════════════════════════════════════════════════════════════════════════════
// Environmental Compensation
// ═══════════════════════════════════════════════════════════════════════════════

export type EnvironmentalCompensation = {
  temperature: number;
  humidity: number;
  absolute_humidity: number;
  correction_applied: boolean;
  compensation_factor: number;
};

export type SensorCompensationStatus = {
  mq2_compensated: number;
  mq3_compensated: number;
  mq135_compensated: number;
  raw_values: {
    mq2: number;
    mq3: number;
    mq135: number;
  };
  compensation_factors: {
    mq2: number;
    mq3: number;
    mq135: number;
  };
};

// ═══════════════════════════════════════════════════════════════════════════════
// Model Diagnostics
// ═══════════════════════════════════════════════════════════════════════════════

export type ReviewMetrics = {
  total_reviews: number;
  approval_rate: number;
  modification_rate: number;
  rejection_rate: number;
};

export type EnvironmentalDistribution = {
  temperature: {
    min: number | null;
    max: number | null;
    mean: number | null;
    bins: Record<string, number>;
  };
  humidity: {
    min: number | null;
    max: number | null;
    mean: number | null;
    bins: Record<string, number>;
  };
};

export type ModelDiagnostics = {
  dataset_summary: {
    total_scans: number;
    labeled_scans: number;
    unlabeled_scans: number;
    reviewed_scans: number;
    training_ready_scans: number;
  };
  review_metrics: ReviewMetrics;
  label_distribution: Record<string, number>;
  environmental_distribution: EnvironmentalDistribution;
  recommendations: (string | null)[];
};

// ═══════════════════════════════════════════════════════════════════════════════
// Semi-Supervised Learning
// ═══════════════════════════════════════════════════════════════════════════════

export type SemiSupervisedResult = {
  success: boolean;
  result: {
    autoencoder?: {
      latent_dim: number;
      trained_samples: number;
      reconstruction_error: number;
    };
    self_training?: {
      pseudo_labeled_count: number;
      high_confidence_threshold: number;
      per_class_counts: Record<string, number>;
    };
    label_propagation?: {
      propagated_count: number;
      diffusion_iterations: number;
      per_class_counts: Record<string, number>;
    };
    error?: string;
  };
};

export type SemiSupervisedStats = {
  labeled_count: number;
  unlabeled_count: number;
  potential_pseudo_labels: number;
  estimated_accuracy_improvement: string;
};

// ═══════════════════════════════════════════════════════════════════════════════
// Validation Framework
// ═══════════════════════════════════════════════════════════════════════════════

export type ValidationStage = {
  stage: number;
  name: string;
  description: string;
  status: 'not_started' | 'in_progress' | 'completed' | 'failed';
  samples_collected: number;
  target_samples: number;
};

export type SRSCompliance = {
  overall_accuracy: {
    current: number | null;
    target: number;
    compliant: boolean;
  };
  per_class_precision: {
    classes: Record<string, { current: number | null; target: number; compliant: boolean }>;
    overall_compliant: boolean;
  };
  per_class_recall: {
    classes: Record<string, { current: number | null; target: number; compliant: boolean }>;
    overall_compliant: boolean;
  };
  healthy_fpr: {
    current: number | null;
    target: number;
    compliant: boolean;
  };
  pre_symptomatic_window: {
    current_hours: number | null;
    target_min: number;
    target_max: number;
    compliant: boolean;
  };
  all_compliant: boolean;
};

export type ValidationReport = {
  stages: ValidationStage[];
  srs_compliance: SRSCompliance;
  recommendations: string[];
};

export type ProspectiveProtocol = {
  n_plants: number;
  validation_split: number;
  train_plants: number;
  test_plants: number;
  protocol_id: string;
  status: string;
};

// ═══════════════════════════════════════════════════════════════════════════════
// Continuous Learning
// ═══════════════════════════════════════════════════════════════════════════════

export type ContinuousLearningCheck = {
  triggered: boolean;
  reason?: string;
  new_reviews_since_last_training: number;
  days_since_last_training: number | null;
  recommended_action?: string;
};

export type ActiveLearningRecommendation = {
  scan_id: number;
  current_prediction: string;
  confidence: number;
  uncertainty_score: number;
  reason: string;
};

export type ReviewIncorporationStats = {
  approved: number;
  modified: number;
  rejected: number;
  total: number;
};

// ═══════════════════════════════════════════════════════════════════════════════
// Enhanced Training (V2)
// ═══════════════════════════════════════════════════════════════════════════════

export type EnhancedTrainingRequest = {
  use_hierarchical: boolean;
  use_smote: boolean;
};

export type EnhancedTrainingResponse = {
  message: string;
  use_hierarchical: boolean;
  use_smote: boolean;
};

// ═══════════════════════════════════════════════════════════════════════════════
// Feature Engineering V2
// ═══════════════════════════════════════════════════════════════════════════════

export type FeatureExtractionV2 = {
  steady_state_features: {
    max_fractional_response: number;
    mean_response: number;
    response_at_30s: number;
    response_at_60s: number;
    response_at_90s: number;
  };
  transient_features: {
    first_derivative: number;
    second_derivative: number;
    time_to_90_percent: number;
    time_to_10_percent_recovery: number;
    area_under_curve: number;
    exponential_amplitude: number;
    exponential_time_constant: number;
  };
  inter_sensor_ratios: Record<string, number>;
  environmental_context: {
    temperature: number;
    humidity: number;
    absolute_humidity: number;
    dewpoint: number;
  };
  pca_components: number[];
};

// ═══════════════════════════════════════════════════════════════════════════════
// Hierarchical Classification
// ═══════════════════════════════════════════════════════════════════════════════

export type HierarchicalPrediction = {
  stage1: {
    is_healthy: boolean;
    confidence: number;
  };
  stage2?: {
    disease_class: string;
    confidence: number;
  };
  overall_confidence: number;
};

// ═══════════════════════════════════════════════════════════════════════════════
// Baseline EMA Tracking
// ═══════════════════════════════════════════════════════════════════════════════

export type EMABaselineStatus = {
  current_baseline: {
    mq2: number;
    mq3: number;
    mq135: number;
  };
  ema_alpha: number;
  last_update: string;
  samples_since_update: number;
  gated: boolean;
  drift_detected: boolean;
};

export type FractionalResponse = {
  mq2_response: number;
  mq3_response: number;
  mq135_response: number;
  baseline_subtracted: boolean;
};
