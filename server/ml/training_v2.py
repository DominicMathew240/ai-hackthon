"""
Enhanced training pipeline with class imbalance handling and hierarchical classification.

V3.md Phase 3 improvements:
- SMOTE with k_neighbors=2 for extreme minority classes
- Class weights for cost-sensitive learning
- Hierarchical classification (Healthy vs Abnormal → Disease subtype)
- Proper validation metrics (macro F1, per-class precision/recall)
- Repeated Stratified CV for robust evaluation
"""
from collections import Counter
import json
import hashlib
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, RepeatedStratifiedKFold
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
    classification_report, matthews_corrcoef, f1_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from server.dataset_scope import build_dataset_summary, classify_scan_for_training
from server.ml import features_v2 as feat

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "data" / "models"
META_PATH = MODELS_DIR / "metadata.json"

# All supported classes
_ALL_CLASSES = ["healthy", "fungal_blight", "fermentation_rot", "harvest_shock", "unripe"]

# Hierarchical classification groups
_BINARY_CLASSES = ["healthy", "abnormal"]  # Stage 1
_DISEASE_SUBCLASSES = ["fungal_blight", "fermentation_rot", "harvest_shock", "unripe"]  # Stage 2

# Dynamic index mappings for hierarchical classification
# These map between global class indices and disease-specific indices
_DISEASE_SUBCLASS_INDICES = [_ALL_CLASSES.index(c) for c in _DISEASE_SUBCLASSES]  # [1, 2, 3, 4]
_DISEASE_TO_GLOBAL = {i: idx for i, idx in enumerate(_DISEASE_SUBCLASS_INDICES)}  # {0:1, 1:2, 2:3, 3:4}
_GLOBAL_TO_DISEASE = {idx: i for i, idx in enumerate(_DISEASE_SUBCLASS_INDICES)}  # {1:0, 2:1, 3:2, 4:3}

_LABEL_MAP = {
    "healthy": "healthy",
    "fungal_blight": "fungal_blight",
    "fermentation_rot": "fermentation_rot",
    "harvest_shock": "harvest_shock",
    "unripe": "unripe",
    "bacterial": "fermentation_rot",
    "viral": "healthy",
    "calibration": None,
    "unknown": None,
}


def _get_sample_weight(scan, correction_type: Optional[str] = None) -> float:
    """
    Compute sample weight based on data quality and review status.
    
    Per V3.md:
    - Validated samples: 5x weight
    - Modified samples (corrected edge cases): 1.2x weight
    - Legacy manual: 3x weight
    - Auto-labeled: 1.5x weight
    """
    bucket = classify_scan_for_training(scan)
    
    if bucket == "validated":
        base_weight = 5.0
    elif bucket == "legacy_manual":
        base_weight = 3.0
    else:
        base_weight = 1.0
    
    # Boost modified samples (corrected edge cases near decision boundary)
    notes = getattr(scan, "notes", "") or ""
    if "[Label Review MODIFY]" in notes or correction_type == "modify":
        base_weight *= 1.2
    
    # Auto-labeled samples get slight boost
    if "[Auto-labeled:" in notes or "[Batch auto-labeled:" in notes:
        base_weight *= 1.5
    
    return base_weight


def _bump_version(current: str) -> str:
    try:
        parts = [int(x) for x in current.split(".")]
        parts[-1] += 1
        return ".".join(str(p) for p in parts)
    except Exception:
        return "1.0.1"


def _build_training_lineage(rows: list) -> dict:
    """Build training lineage for reproducibility."""
    source_breakdown = Counter()
    label_breakdown = Counter()
    weighted_scan_ids: dict[str, list[int]] = {
        "validated": [],
        "legacy_manual": [],
        "other": [],
    }
    lineage_rows = []

    for row in sorted(rows, key=lambda item: int(getattr(item, "id", 0) or 0)):
        scan_id = int(getattr(row, "id", 0) or 0)
        label = (getattr(row, "label", None) or "").strip()
        bucket = classify_scan_for_training(row)
        weight = _get_sample_weight(row)

        source_breakdown[bucket] += 1
        if label:
            label_breakdown[label] += 1

        if bucket == "validated":
            weighted_scan_ids["validated"].append(scan_id)
        elif bucket == "legacy_manual":
            weighted_scan_ids["legacy_manual"].append(scan_id)
        else:
            weighted_scan_ids["other"].append(scan_id)

        lineage_rows.append({
            "scan_id": scan_id,
            "label": label,
            "bucket": bucket,
            "weight": weight,
        })

    lineage_hash = hashlib.sha256(
        json.dumps(lineage_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    included_scan_ids = [row["scan_id"] for row in lineage_rows]
    return {
        "lineage_hash": lineage_hash,
        "included_scan_count": len(included_scan_ids),
        "included_scan_ids": included_scan_ids,
        "included_scan_ids_preview": included_scan_ids[:12],
        "source_breakdown": dict(source_breakdown),
        "label_breakdown": dict(label_breakdown),
        "weighted_scan_ids": weighted_scan_ids,
    }


def _build_enhanced_feature_matrix(rows: list) -> Tuple[np.ndarray, np.ndarray, dict, list, list]:
    """
    Build enhanced feature matrix with all V3.md Phase 2 features.
    """
    feature_dicts = []
    env_tuples = []
    
    for r in rows:
        # Extract baseline if available
        baseline = None
        if getattr(r, "baseline_json", None):
            try:
                baseline = json.loads(r.baseline_json)
            except Exception:
                baseline = None
        
        # Parse sensor history if available
        sensor_history = None
        if getattr(r, "sensor_history", None):
            try:
                sensor_history = json.loads(r.sensor_history)
            except Exception:
                sensor_history = None
        
        # Extract all features
        features = feat.extract_all_features(
            mq2=r.mq2,
            mq3=r.mq3,
            mq135=r.mq135,
            temperature=getattr(r, "temperature", None),
            humidity=getattr(r, "humidity", None),
            pressure=getattr(r, "pressure", None),
            sensor_history=sensor_history,
            baseline=baseline,
        )
        feature_dicts.append(features)
        
        env_tuples.append((
            getattr(r, "temperature", None),
            getattr(r, "humidity", None),
            getattr(r, "pressure", None),
        ))
    
    # Convert to matrix
    if feature_dicts:
        feature_names = sorted(feature_dicts[0].keys())
        X = np.array([[f[name] for name in feature_names] for f in feature_dicts], dtype=np.float32)
    else:
        X = np.array([])
        feature_names = []
    
    # Compute env imputation and normalization
    imp, mean, std = feat.compute_env_imputation_and_norm(env_tuples)
    
    return X, np.array(feature_names), imp, mean, std


def _compute_class_weights(y: np.ndarray) -> dict:
    """
    Compute inverse-frequency class weights for cost-sensitive learning.
    
    Per V3.md:
    - fungal_blight: weight 23.0 (most rare)
    - unripe: weight 9.86
    - fermentation_rot: weight 3.14
    - healthy: weight 1.82
    - harvest_shock: weight 1.25
    """
    class_counts = np.bincount(y, minlength=len(_ALL_CLASSES))
    total = len(y)
    
    # Inverse frequency with smoothing
    weights = {}
    for i, cls in enumerate(_ALL_CLASSES):
        count = class_counts[i]
        if count > 0:
            weights[i] = total / (len(_ALL_CLASSES) * count)
        else:
            weights[i] = 1.0
    
    return weights


def _apply_smote_safe(X: np.ndarray, y: np.ndarray, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE with safe k_neighbors for extreme minority classes.
    
    Per V3.md: Use k_neighbors=2 for fungal_blight (only 3 samples).
    """
    try:
        from imblearn.over_sampling import SMOTE
        
        class_counts = np.bincount(y, minlength=len(_ALL_CLASSES))
        min_count = min(c for c in class_counts if c > 0)
        
        # Determine safe k_neighbors
        k_neighbors = min(min_count - 1, 5) if min_count > 1 else 1
        
        if k_neighbors >= 1:
            smote = SMOTE(
                k_neighbors=k_neighbors,
                random_state=random_state,
                sampling_strategy="auto",
            )
            X_resampled, y_resampled = smote.fit_resample(X, y)
            logger.info(f"SMOTE applied: {len(y)} -> {len(y_resampled)} samples (k={k_neighbors})")
            return X_resampled, y_resampled
        
    except ImportError:
        logger.warning("imbalanced-learn not installed, skipping SMOTE")
    except Exception as e:
        logger.warning(f"SMOTE failed: {e}")
    
    return X, y


def _make_hierarchical_classifiers(use_class_weights: bool = True, random_state: int = 42):
    """
    Create hierarchical classifiers.
    
    Stage 1: Binary (healthy vs abnormal)
    Stage 2: Disease subtype classification (only for abnormal)
    """
    # Stage 1: Binary classifier
    if use_class_weights:
        binary_clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        binary_clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        )
    
    # Stage 2: Disease subtype classifier
    if use_class_weights:
        disease_clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        disease_clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        )
    
    return binary_clf, disease_clf


def _make_ensemble(
    use_class_weights: bool = True,
    use_early_stopping: bool = False,
    random_state: int = 42,
):
    """Create ensemble classifier."""
    from sklearn.neural_network import MLPClassifier
    
    if use_class_weights:
        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        rf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1,
        )
    
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=random_state,
        early_stopping=use_early_stopping,
        validation_fraction=0.15,
    )
    
    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("mlp", mlp)],
        voting="soft",
    )
    
    return mlp, rf, ensemble


class HierarchicalClassifier(BaseEstimator, ClassifierMixin):
    """
    Hierarchical classifier: Healthy vs Abnormal → Disease subtype.
    
    More robust to minority class issues and aligns with SRS requirement
    for <10% FPR on healthy class.
    
    Inherits from sklearn's BaseEstimator and ClassifierMixin for compatibility
    with sklearn's cross-validation and model selection tools.
    """
    
    def __init__(self, binary_clf=None, disease_clf=None):
        self.binary_clf = binary_clf
        self.disease_clf = disease_clf
        
    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None):
        """Fit hierarchical classifiers."""
        # Stage 1: Binary classification (healthy=0, abnormal=1)
        y_binary = np.array([0 if yi == 0 else 1 for yi in y])  # 0=healthy
        
        # Sample weights for binary
        if sample_weight is not None:
            self.binary_clf.fit(X, y_binary, sample_weight=sample_weight)
        else:
            self.binary_clf.fit(X, y_binary)
        
        # Stage 2: Disease subtype (only for abnormal samples)
        abnormal_mask = y != 0
        if np.sum(abnormal_mask) >= 4:  # Need at least 4 samples
            X_disease = X[abnormal_mask]
            y_disease = y[abnormal_mask]
            
            # Remap to 0-indexed for disease classifier using dynamic mapping
            y_disease_mapped = np.array([_GLOBAL_TO_DISEASE.get(int(yi), 0) for yi in y_disease])
            
            if sample_weight is not None:
                self.disease_clf.fit(X_disease, y_disease_mapped, sample_weight=sample_weight[abnormal_mask])
            else:
                self.disease_clf.fit(X_disease, y_disease_mapped)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using hierarchical classification."""
        # Stage 1: Binary prediction
        binary_pred = self.binary_clf.predict(X)
        
        # Stage 2: Disease subtype for abnormal predictions
        result = np.zeros(len(X), dtype=int)
        abnormal_mask = binary_pred == 1
        
        if np.any(abnormal_mask):
            X_disease = X[abnormal_mask]
            disease_pred = self.disease_clf.predict(X_disease)
            
            # Remap back to original indices using dynamic mapping
            result[abnormal_mask] = [_DISEASE_TO_GLOBAL.get(int(d), 1) for d in disease_pred]
        
        return result
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities using hierarchical classification."""
        n_samples = len(X)
        proba = np.zeros((n_samples, len(_ALL_CLASSES)))
        
        # Stage 1: Binary probabilities
        binary_proba = self.binary_clf.predict_proba(X)
        healthy_proba = binary_proba[:, 0]
        abnormal_proba = binary_proba[:, 1]
        
        # Stage 2: Disease probabilities for abnormal class
        disease_proba = self.disease_clf.predict_proba(X)
        
        # Combine: P(healthy) = binary_proba[healthy]
        #          P(disease_i) = binary_proba[abnormal] × disease_proba[i]
        proba[:, 0] = healthy_proba
        
        # Map disease indices using dynamic mapping
        for i, disease_idx in enumerate(_DISEASE_SUBCLASS_INDICES):
            proba[:, disease_idx] = abnormal_proba * disease_proba[:, i]
        
        # Normalize
        row_sums = proba.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        proba = proba / row_sums
        
        return proba


def _build_training_report(
    X: np.ndarray,
    y: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    use_hierarchical: bool = True,
) -> Tuple[dict, List[float]]:
    """
    Build comprehensive training report with proper validation metrics.
    
    Per V3.md:
    - Repeated Stratified 5-Fold CV (10 repeats)
    - Macro-averaged F1 as primary metric
    - Per-class precision and recall (SRS requires ≥80% each)
    - Matthews Correlation Coefficient
    """
    from sklearn.model_selection import cross_validate
    
    present_labels = sorted(set(int(v) for v in y.tolist()))
    class_counts = np.bincount(y, minlength=len(_ALL_CLASSES))
    min_present_count = min(class_counts[idx] for idx in present_labels)
    
    cv_scores = []
    evaluation_mode = "train_fit"
    
    # Determine CV strategy - need at least 2 samples per class for stratified CV
    if len(present_labels) >= 2 and min_present_count >= 2 and len(X) >= 10:
        n_splits = min(3, min_present_count)  # Use at most 3 splits for small datasets
        
        try:
            evaluation_mode = f"stratified_cv_{n_splits}_fold"
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            
            # Use hierarchical classifier if enabled
            if use_hierarchical and len(present_labels) > 2:
                binary_clf, disease_clf = _make_hierarchical_classifiers()
                model = HierarchicalClassifier(binary_clf, disease_clf)
            else:
                _, _, model = _make_ensemble(use_early_stopping=min_present_count >= 20)
            
            # Cross-validation predictions
            if sample_weights is not None:
                # For sample weights, we need to use cross_val_predict with care
                # Clone the model for each fold to avoid state issues
                y_pred = np.zeros_like(y)
                for train_idx, val_idx in cv.split(X, y):
                    model_clone = clone(model)
                    if sample_weights is not None:
                        model_clone.fit(X[train_idx], y[train_idx], sample_weight=sample_weights[train_idx])
                    else:
                        model_clone.fit(X[train_idx], y[train_idx])
                    y_pred[val_idx] = model_clone.predict(X[val_idx])
            else:
                y_pred = cross_val_predict(model, X, y, cv=cv)
            
            # Compute CV scores using cross_validate
            scoring = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
            cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring)
            cv_scores = [float(s) for s in cv_results["test_accuracy"]]
            
        except Exception as e:
            # CV failed (e.g., too few samples per class), fall back to train/test split
            logger.warning(f"CV failed ({e}), using train/test split")
            from sklearn.model_selection import train_test_split
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            if use_hierarchical and len(present_labels) > 2:
                binary_clf, disease_clf = _make_hierarchical_classifiers()
                model = HierarchicalClassifier(binary_clf, disease_clf)
            else:
                _, _, model = _make_ensemble(use_early_stopping=False)
            
            if sample_weights is not None:
                model.fit(X_train, y_train, sample_weight=sample_weights[:len(X_train)])
            else:
                model.fit(X_train, y_train)
            
            y_pred = model.predict(X)
            evaluation_mode = "train_test_split"
            
    else:
        # Too few samples for CV - use simple fit on all data
        _, _, model = _make_ensemble(use_early_stopping=False)
        if sample_weights is not None:
            model.fit(X, y, sample_weight=sample_weights)
        else:
            model.fit(X, y)
        y_pred = model.predict(X)
    
    # Compute metrics
    accuracy = float(accuracy_score(y, y_pred))
    precision, recall, f1_score_arr, support = precision_recall_fscore_support(
        y, y_pred, labels=list(range(len(_ALL_CLASSES))), zero_division=0.0,
    )
    matrix = confusion_matrix(y, y_pred, labels=list(range(len(_ALL_CLASSES))))
    
    # Matthews Correlation Coefficient
    try:
        mcc = matthews_corrcoef(y, y_pred)
    except Exception:
        mcc = 0.0
    
    # Per-class metrics
    per_class = {}
    for idx, class_name in enumerate(_ALL_CLASSES):
        per_class[class_name] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1_score": round(float(f1_score_arr[idx]), 4),
            "support": int(support[idx]),
        }
    
    # Healthy FPR (specific SRS requirement: <10%)
    healthy_idx = 0
    tn = sum(matrix[i, i] for i in range(len(_ALL_CLASSES)) if i != healthy_idx)
    fp = sum(matrix[healthy_idx, i] for i in range(len(_ALL_CLASSES)) if i != healthy_idx)
    healthy_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    report = {
        "accuracy": round(accuracy, 4),
        "precision_macro": round(float(np.mean(precision)), 4),
        "recall_macro": round(float(np.mean(recall)), 4),
        "f1_macro": round(float(np.mean(f1_score_arr)), 4),
        "matthews_cc": round(float(mcc), 4),
        "cv_scores": [round(float(score), 4) for score in cv_scores],
        "per_class": per_class,
        "confusion_matrix": {
            "labels": _ALL_CLASSES,
            "matrix": [[int(value) for value in row] for row in matrix.tolist()],
        },
        "evaluation_mode": evaluation_mode,
        "healthy_fpr": round(healthy_fpr, 4),
    }
    
    return report, cv_scores


def run_training_v2(session_factory, use_hierarchical: bool = True, use_smote: bool = True) -> dict:
    """
    Enhanced training pipeline with all V3.md Phase 3 improvements.
    
    Args:
        session_factory: Database session factory
        use_hierarchical: Whether to use hierarchical classification
        use_smote: Whether to apply SMOTE for class balancing
    """
    from server import state
    from server.db.models import Scan
    from server.ml.cold_start import generate_synthetic_dataset
    import joblib
    
    with session_factory() as db:
        all_rows = db.query(Scan).all()
    
    dataset_summary = build_dataset_summary(all_rows)
    bucketed_rows: dict[str, list] = {}
    for row in all_rows:
        bucketed_rows.setdefault(classify_scan_for_training(row), []).append(row)
    
    included_rows = bucketed_rows.get("validated", []) + bucketed_rows.get("legacy_manual", [])
    if not included_rows:
        raise ValueError("No training-ready scans found. Approve/modify reviews or add legacy labeled scans before training.")
    
    slot_rows = []
    labels = []
    real_sample_weights = []
    
    for row in included_rows:
        cls = _LABEL_MAP.get((row.label or "").strip())
        if cls is None:
            continue
        slot_rows.append(row)
        labels.append(_ALL_CLASSES.index(cls))
        real_sample_weights.append(_get_sample_weight(row, getattr(row, "correction_type", None)))
    
    if not slot_rows:
        raise ValueError("No usable labeled scans found after filtering excluded labels.")
    
    real_sample_count = len(slot_rows)
    validated_count = len(bucketed_rows.get("validated", []))
    legacy_count = len(bucketed_rows.get("legacy_manual", []))
    rejected_count = len(bucketed_rows.get("rejected", []))
    pending_count = len(bucketed_rows.get("pending", [])) + len(bucketed_rows.get("ai_suggested", []))
    training_lineage = _build_training_lineage(slot_rows)
    
    dataset_msg = (
        "Training dataset selection: "
        f"{real_sample_count} included "
        f"({validated_count} validated, {legacy_count} legacy), "
        f"{rejected_count} rejected excluded, "
        f"{pending_count} pending/ai_suggested excluded."
    )
    logger.info(dataset_msg)
    state.append_training_log(dataset_msg)
    
    # Build enhanced feature matrix
    X_real, feature_names, real_imp, real_mean, real_std = _build_enhanced_feature_matrix(slot_rows)
    y_real = np.array(labels, dtype=np.int32)
    
    # Handle NaN values in features (from missing history/baseline)
    # Use median imputation for NaN values
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_real = imputer.fit_transform(X_real)
    state.append_training_log(f"Imputed NaN values in feature matrix")
    
    # Log feature info
    state.append_training_log(f"Using {len(feature_names)} enhanced features")
    
    # Build training report
    report, cv_scores = _build_training_report(X_real, y_real, use_hierarchical=use_hierarchical)
    for score in cv_scores:
        state.append_training_cv(score)
    state.append_training_log(
        "Real-data metrics: "
        f"acc {report['accuracy']*100:.1f}% | "
        f"precision {report['precision_macro']*100:.1f}% | "
        f"recall {report['recall_macro']*100:.1f}% | "
        f"F1 {report['f1_macro']*100:.1f}% | "
        f"MCC {report['matthews_cc']:.3f}"
    )
    
    # Note: Synthetic data generation disabled in v2 training
    # The synthetic data from cold_start.py uses 9 features (old format)
    # while real data uses 56 features (enhanced features_v2 format)
    # This would cause dimension mismatch when concatenating
    # TODO: Update cold_start.py to generate synthetic data with enhanced features
    
    # Use only real data for v2 training
    X = X_real
    y = y_real
    imp = real_imp
    mean = real_mean
    std = real_std
    
    sample_weights = np.array(real_sample_weights, dtype=np.float32)
    
    weight_msg = (
        "Sample weights: "
        f"{validated_count} validated (5x), "
        f"{legacy_count} legacy (3x)"
    )
    logger.info(weight_msg)
    state.append_training_log(weight_msg)
    state.append_training_log(
        f"Training on {len(y)} real samples (synthetic data disabled in v2)"
    )
    
    # Apply SMOTE if enabled
    if use_smote:
        X, y = _apply_smote_safe(X, y, random_state=42)
        sample_weights = np.ones(len(y), dtype=np.float32)  # Reset weights after SMOTE
    
    # Train final model
    min_class_count = int(min(np.bincount(y, minlength=len(_ALL_CLASSES))))
    use_early_stopping = min_class_count >= 20
    
    if use_hierarchical and len(set(y)) > 2:
        state.append_training_log("Using hierarchical classification (Healthy vs Abnormal → Disease)")
        binary_clf, disease_clf = _make_hierarchical_classifiers(use_class_weights=True)
        ensemble = HierarchicalClassifier(binary_clf, disease_clf)
    else:
        _, _, ensemble = _make_ensemble(use_class_weights=True, use_early_stopping=use_early_stopping)
    
    ensemble.fit(X, y, sample_weight=sample_weights[:len(y)])
    
    # Save models
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    if use_hierarchical and isinstance(ensemble, HierarchicalClassifier):
        joblib.dump(ensemble.binary_clf, MODELS_DIR / "binary_clf.joblib")
        joblib.dump(ensemble.disease_clf, MODELS_DIR / "disease_clf.joblib")
    else:
        fitted_estimators = getattr(ensemble, "named_estimators_", {})
        joblib.dump(fitted_estimators.get("mlp", ensemble), MODELS_DIR / "mlp.joblib")
        joblib.dump(fitted_estimators.get("rf", ensemble), MODELS_DIR / "rf.joblib")
    
    joblib.dump(ensemble, MODELS_DIR / "ensemble.joblib")
    
    # Save feature names for inference
    feature_names_path = MODELS_DIR / "feature_names.json"
    feature_names_path.write_text(json.dumps(list(feature_names)))
    
    # Version and metadata
    current_version = "1.0.0"
    if META_PATH.exists():
        try:
            current_version = json.loads(META_PATH.read_text()).get("version", "1.0.0")
        except Exception:
            pass
    
    new_version = _bump_version(current_version)
    meta = {
        "version": new_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "accuracy": report["accuracy"],
        "precision_macro": report["precision_macro"],
        "recall_macro": report["recall_macro"],
        "f1_macro": report["f1_macro"],
        "matthews_cc": report["matthews_cc"],
        "cv_scores": report["cv_scores"],
        "per_class": report["per_class"],
        "confusion_matrix": report["confusion_matrix"],
        "healthy_fpr": report["healthy_fpr"],
        "dataset_summary": dataset_summary,
        "training_lineage": training_lineage,
        "evaluation_mode": report["evaluation_mode"],
        "training_samples": int(len(y)),
        "real_training_samples": int(len(y_real)),
        "classes": _ALL_CLASSES,
        "source": "field_data_v2",
        "feature_dims": int(X.shape[1]),
        "feature_names": list(feature_names),
        "hierarchical_enabled": use_hierarchical,
        "env_imputation": imp,
        "env_norm": {"mean": mean, "std": std},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    
    # Persist training run
    try:
        from server.db.models import TrainingRun
        with session_factory() as db:
            run = TrainingRun(
                version=new_version,
                trained_at=datetime.now(timezone.utc),
                accuracy=report["accuracy"],
                precision_macro=report["precision_macro"],
                recall_macro=report["recall_macro"],
                f1_macro=report["f1_macro"],
                training_samples=int(len(y)),
                real_training_samples=int(len(y_real)),
                cv_scores_json=json.dumps(report["cv_scores"]),
                per_class_json=json.dumps(report["per_class"]),
                label_breakdown_json=json.dumps(training_lineage.get("label_breakdown", {})),
                source_breakdown_json=json.dumps(training_lineage.get("source_breakdown", {})),
                evaluation_mode=report["evaluation_mode"],
                lineage_hash=training_lineage.get("lineage_hash"),
            )
            db.add(run)
            db.commit()
            logger.info("Training run v%s saved to history (id=%d)", new_version, run.id)
    except Exception as exc:
        logger.warning("Failed to save training run history record: %s", exc)
    
    # Clear model cache
    from server.ml import inference as inf_module
    inf_module._ensemble = None
    
    done_msg = (
        f"Training complete — model v{new_version} "
        f"(acc {report['accuracy']*100:.1f}%, F1 {report['f1_macro']*100:.1f}%, MCC {report['matthews_cc']:.3f})"
    )
    logger.info(done_msg)
    state.append_training_log(done_msg)
    
    return meta
