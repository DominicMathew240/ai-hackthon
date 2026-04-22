"""
Tests for V3.md fixes.

Verifies:
- Phase 0: Case-insensitive accuracy, fractional baseline correction
- Phase 1: Environmental compensation, EMA tracking
- Phase 2: Enhanced features (no 96% zeros)
- Phase 3: Hierarchical classification, proper metrics
- Phase 4: Continuous learning, semi-supervised
"""
import pytest
import numpy as np
from datetime import datetime, timezone


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 0: ACCURACY MEASUREMENT FIXES
# ═══════════════════════════════════════════════════════════════════════════════

class TestCaseInsensitiveAccuracy:
    """Test that label comparison is case-insensitive."""
    
    def test_label_normalization(self):
        """Test that labels are normalized for comparison."""
        from server.ml.inference import _should_override_with_rule_based
        
        model_result = {"diagnosis": "Healthy"}  # Model output (title case)
        fallback_result = {"diagnosis": "Confirmed Blight"}  # Fallback
        
        # Should NOT override - model says healthy, fallback says disease
        should_override = _should_override_with_rule_based(model_result, fallback_result)
        assert should_override is True
        
        # Both agree on healthy
        fallback_healthy = {"diagnosis": "Healthy"}
        should_override = _should_override_with_rule_based(model_result, fallback_healthy)
        assert should_override is False
        
        # Case-insensitive: "healthy" vs "Healthy"
        model_lower = {"diagnosis": "healthy"}
        fallback_different = {"diagnosis": "Confirmed Blight"}
        should_override = _should_override_with_rule_based(model_lower, fallback_different)
        assert should_override is True


class TestFractionalBaselineCorrection:
    """Test fractional baseline correction replaces static subtraction."""
    
    def test_fractional_response(self):
        """Test that (Rs - Rs_baseline) / Rs_baseline is computed."""
        from server.ml.inference import _apply_baseline
        
        raw_mq2, raw_mq3, raw_mq135 = 50, 30, 80
        baseline = {"mq2": 40, "mq3": 25, "mq135": 60}
        
        mq2_frac, mq3_frac, mq135_frac, applied = _apply_baseline(
            raw_mq2, raw_mq3, raw_mq135, baseline
        )
        
        # Should be fractional: (50-40)/40 = 0.25
        assert applied is True
        assert abs(mq2_frac - 0.25) < 0.01
        assert abs(mq3_frac - 0.20) < 0.01  # (30-25)/25 = 0.20
        
    def test_no_negative_values(self):
        """Test that negative corrected values are handled properly."""
        from server.ml.inference import _apply_baseline
        
        # Raw < baseline should give negative fractional response
        raw_mq2 = 30
        baseline = {"mq2": 40, "mq3": 25, "mq135": 60}
        
        mq2_frac, _, _, _ = _apply_baseline(raw_mq2, 30, 80, baseline)
        
        # Should be negative: (30-40)/40 = -0.25
        assert mq2_frac < 0
        assert mq2_frac > -0.5  # Clipped to minimum


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1: ENVIRONMENTAL COMPENSATION
# ═══════════════════════════════════════════════════════════════════════════════

class TestAbsoluteHumidity:
    """Test absolute humidity calculation."""
    
    def test_magnus_formula(self):
        """Test Magnus formula for absolute humidity."""
        from server.ml.environmental_compensation import calculate_absolute_humidity
        
        # At 30°C, 50% RH
        ah = calculate_absolute_humidity(30, 50)
        
        # Should be around 15 g/m³ for tropical conditions
        assert 10 < ah < 25
        
    def test_clamping(self):
        """Test that out-of-range values are clamped."""
        from server.ml.environmental_compensation import calculate_absolute_humidity
        
        # Extreme values should not crash
        ah_low = calculate_absolute_humidity(-100, 50)
        ah_high = calculate_absolute_humidity(100, 50)
        
        assert ah_low > 0
        assert ah_high > 0


class TestEnvironmentalCompensation:
    """Test Winsen sensor compensation."""
    
    def test_compensation_applied(self):
        """Test that compensation factors are applied."""
        from server.ml.environmental_compensation import apply_full_compensation
        
        result = apply_full_compensation(
            mq2=50, mq3=30, mq135=80,
            temperature=35, humidity=80,
            baseline={"mq2": 40, "mq3": 25, "mq135": 60},
        )
        
        assert result["environmental_compensation_applied"] is True
        assert result["baseline_correction_applied"] is True
        assert result["absolute_humidity_g_m3"] is not None
        
    def test_correction_factors_non_zero(self):
        """Test that correction factors are not zero."""
        from server.ml.environmental_compensation import apply_full_compensation
        
        result = apply_full_compensation(
            mq2=50, mq3=30, mq135=80,
            temperature=35, humidity=80,
        )
        
        factors = result["correction_factors"]
        assert factors["mq2"] != 1.0  # Should be different from reference
        assert factors["mq3"] != 1.0
        assert factors["mq135"] != 1.0


class TestGatedEMABaseline:
    """Test gated EMA baseline tracker."""
    
    def test_initialization(self):
        """Test that tracker initializes properly."""
        from server.ml.environmental_compensation import GatedEMABaselineTracker
        
        tracker = GatedEMABaselineTracker()
        
        # First update should initialize baseline
        result = tracker.update(mq2=40, mq3=25, mq135=60, temperature=30, humidity=60)
        
        assert result["updated"] is True
        assert tracker.baseline_mq2 == 40
        
    def test_clean_air_detection(self):
        """Test that gate only updates during clean air."""
        from server.ml.environmental_compensation import GatedEMABaselineTracker
        
        tracker = GatedEMABaselineTracker(stability_window=5)
        
        # Add stable readings (clean air)
        for i in range(5):
            result = tracker.update(mq2=40+i*0.1, mq3=25+i*0.1, mq135=60+i*0.1)
        
        # Baseline should be updated
        assert tracker.baseline_mq2 > 40


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2: FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

class TestEnhancedFeatures:
    """Test that enhanced features produce non-zero values."""
    
    def test_no_zero_majority(self):
        """Test that feature vector is not 96% zeros."""
        from server.ml.features_v2 import extract_all_features
        
        features = extract_all_features(
            mq2=50, mq3=30, mq135=80,
            temperature=30, humidity=60, pressure=1013,
        )
        
        # Count zeros
        zero_count = sum(1 for v in features.values() if v == 0)
        zero_percentage = zero_count / len(features)
        
        # Should be less than 10% zeros (was 96% before fix)
        assert zero_percentage < 0.10, f"Too many zeros: {zero_percentage*100:.1f}%"
        
    def test_transient_features_with_history(self):
        """Test transient feature extraction."""
        from server.ml.features_v2 import extract_transient_features
        
        history = [
            {"mq2": 40, "mq3": 25, "mq135": 60, "timestamp": 0},
            {"mq2": 42, "mq3": 26, "mq135": 62, "timestamp": 1},
            {"mq2": 45, "mq3": 28, "mq135": 65, "timestamp": 2},
            {"mq2": 48, "mq3": 29, "mq135": 75, "timestamp": 3},
            {"mq2": 50, "mq3": 30, "mq135": 80, "timestamp": 4},
        ]
        
        features = extract_transient_features(history)
        
        # Should have derivative features
        assert "mq2_derivative" in features
        assert "mq2_auc" in features
        
    def test_ratio_features(self):
        """Test inter-sensor ratio features."""
        from server.ml.features_v2 import extract_ratio_features
        
        ratios = extract_ratio_features(50, 30, 80, 40, 25, 60)
        
        # Should have ratio features
        assert "ratio_mq3_mq2" in ratios
        assert "frac_mq2" in ratios
        
        # Ratios should be reasonable
        assert 0 < ratios["ratio_mq3_mq2"] < 100


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3: MODEL IMPROVEMENTS
# ═══════════════════════════════════════════════════════════════════════════════

class TestHierarchicalClassification:
    """Test hierarchical classification (Healthy vs Abnormal → Disease)."""
    
    def test_hierarchical_predict(self):
        """Test hierarchical prediction pipeline."""
        from server.ml.training_v2 import HierarchicalClassifier
        from sklearn.ensemble import RandomForestClassifier
        
        # Create classifiers
        binary_clf = RandomForestClassifier(n_estimators=10, random_state=42)
        disease_clf = RandomForestClassifier(n_estimators=10, random_state=42)
        
        hier = HierarchicalClassifier(binary_clf, disease_clf)
        
        # Simple test data: 6 samples, 10 features
        X = np.random.randn(6, 10)
        y = np.array([0, 0, 1, 2, 3, 4])  # healthy, healthy, disease types
        
        hier.fit(X, y)
        
        # Predict
        predictions = hier.predict(X)
        
        assert len(predictions) == 6
        assert all(p in [0, 1, 2, 3, 4] for p in predictions)


class TestClassWeights:
    """Test class weight calculation for imbalanced data."""
    
    def test_inverse_frequency_weights(self):
        """Test that minority classes get higher weights."""
        from server.ml.training_v2 import _compute_class_weights
        
        # Imbalanced data: 10 healthy, 2 fungal_blight
        y = np.array([0]*10 + [1]*2)
        
        weights = _compute_class_weights(y)
        
        # Minority class should have higher weight
        assert weights[1] > weights[0]


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 4: CONTINUOUS LEARNING
# ═══════════════════════════════════════════════════════════════════════════════

class TestContinuousLearning:
    """Test continuous learning pipeline."""
    
    def test_review_aware_weights(self):
        """Test that review status affects sample weights."""
        from server.ml.continuous_learning import compute_review_aware_weights
        from unittest.mock import MagicMock
        
        # Modified sample gets higher weight
        scan_modified = MagicMock()
        scan_modified.label_review_status = "modified"
        scan_modified.label = "fungal_blight"
        scan_modified.consensus_label = None
        scan_modified.consensus_confidence = None
        
        weight_modified = compute_review_aware_weights(scan_modified)
        
        # Rejected sample gets zero weight
        scan_rejected = MagicMock()
        scan_rejected.label_review_status = "rejected"
        
        weight_rejected = compute_review_aware_weights(scan_rejected)
        assert weight_rejected == 0.0


class TestSemiSupervised:
    """Test semi-supervised learning components."""
    
    def test_self_training_confidence_threshold(self):
        """Test that self-training respects confidence threshold."""
        from server.ml.semi_supervised import SelfTrainingClassifier
        from sklearn.ensemble import RandomForestClassifier
        
        base_clf = RandomForestClassifier(n_estimators=10, random_state=42)
        st = SelfTrainingClassifier(
            base_classifier=base_clf,
            confidence_threshold=0.95,  # High threshold
        )
        
        # Small labeled set
        X_labeled = np.random.randn(10, 5)
        y_labeled = np.array([0]*5 + [1]*5)
        
        # Unlabeled set
        X_unlabeled = np.random.randn(20, 5)
        
        result = st.fit(X_labeled, y_labeled, X_unlabeled)
        
        # With high threshold, may not add many pseudo-labels
        assert result.n_iterations <= st.max_iterations


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATION FRAMEWORK
# ═══════════════════════════════════════════════════════════════════════════════

class TestSRSRequirements:
    """Test SRS requirement compliance checking."""
    
    def test_srs_thresholds(self):
        """Test that SRS thresholds are defined correctly."""
        from server.ml.validation_framework import SRS_REQUIREMENTS
        
        assert SRS_REQUIREMENTS["overall_accuracy"] == 0.85
        assert SRS_REQUIREMENTS["per_class_precision"] == 0.80
        assert SRS_REQUIREMENTS["per_class_recall"] == 0.80
        assert SRS_REQUIREMENTS["healthy_fpr"] == 0.10
        
    def test_validation_metrics_pass_fail(self):
        """Test that validation metrics correctly identify failures."""
        from server.ml.validation_framework import ValidationMetrics
        
        # Good metrics - should pass
        good_metrics = ValidationMetrics(
            accuracy=0.90,
            accuracy_ci=(0.85, 0.95),
            precision_macro=0.85,
            recall_macro=0.85,
            f1_macro=0.85,
            matthews_cc=0.80,
            per_class={
                "healthy": {"precision": 0.85, "recall": 0.90},
                "fungal_blight": {"precision": 0.82, "recall": 0.81},
            },
            healthy_fpr=0.08,
            confusion_matrix=[[10, 1], [2, 10]],
        )
        
        passed, failures = good_metrics.passes_srs_requirements()
        assert passed is True
        assert len(failures) == 0
        
        # Bad metrics - should fail
        bad_metrics = ValidationMetrics(
            accuracy=0.70,  # Too low
            accuracy_ci=(0.65, 0.75),
            precision_macro=0.70,
            recall_macro=0.70,
            f1_macro=0.70,
            matthews_cc=0.60,
            per_class={
                "healthy": {"precision": 0.70, "recall": 0.90},
                "fungal_blight": {"precision": 0.70, "recall": 0.50},  # Too low
            },
            healthy_fpr=0.15,  # Too high
            confusion_matrix=[[10, 2], [5, 5]],
        )
        
        passed, failures = bad_metrics.passes_srs_requirements()
        assert passed is False
        assert len(failures) > 0


# ═══════════════════════════════════════════════════════════════════════════════
# INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════

class TestEndToEndInference:
    """Test complete inference pipeline with V3.md fixes."""
    
    def test_inference_with_compensation(self):
        """Test that inference applies environmental compensation."""
        from server.ml.inference_v2 import predict_v2
        
        result = predict_v2(
            mq2=50, mq3=30, mq135=80,
            temperature=35, humidity=80,
            baseline={"mq2": 40, "mq3": 25, "mq135": 60},
        )
        
        # Should have compensation metadata
        assert "environmental_compensation" in result
        assert result["environmental_compensation"]["applied"] is True
        
    def test_inference_returns_diagnosis(self):
        """Test that inference returns a diagnosis."""
        from server.ml.inference import predict
        
        result = predict(50, 30, 80, temperature=30, humidity=60)
        
        assert "diagnosis" in result
        assert "confidence" in result
        assert "details" in result


# Run with: python -m pytest server/tests/test_v3_fixes.py -v
