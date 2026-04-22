"""
Semi-supervised learning for unlabeled sensor data.

V3.md Phase 4 - Layer 1: Exploit 956 unlabeled scans through:
1. Self-training with high-confidence pseudo-labeling
2. Label propagation with k-NN graph
3. Autoencoder pre-training for representation learning

Expected yield: 200-400 additional pseudo-labeled samples.
Expected impact: 5-15 percentage points accuracy improvement.
"""
import json
import logging
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.semi_supervised import LabelPropagation
from sqlalchemy.orm import Session

from server.db.models import Scan
from server.ml import features_v2 as feat

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# AUTOENCODER FOR REPRESENTATION LEARNING
# ═══════════════════════════════════════════════════════════════════════════════

class DenoisingAutoencoder:
    """
    Denoising autoencoder for learning robust sensor representations.
    
    Architecture per V3.md:
    Input(n_features) → Dense(32) → Dense(16) → Dense(8) → 
    Dense(16) → Dense(32) → Output(n_features)
    
    The 8-dimensional latent representation captures sensor response patterns
    regardless of label availability.
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        hidden_dims: Tuple[int, ...] = (32, 16),
        noise_factor: float = 0.1,
    ):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.noise_factor = noise_factor
        self._is_fitted = False
        
        # Initialize MLP using sklearn
        from sklearn.neural_network import MLPRegressor
        
        # Encoder: input_dim → hidden_dims → latent_dim
        encoder_layers = list(hidden_dims) + [latent_dim]
        
        # Decoder: latent_dim → reversed(hidden_dims) → input_dim
        decoder_layers = list(reversed(hidden_dims)) + [input_dim]
        
        # Full autoencoder
        all_layers = encoder_layers + decoder_layers
        
        self.model = MLPRegressor(
            hidden_layer_sizes=all_layers,
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
        )
    
    def _add_noise(self, X: np.ndarray) -> np.ndarray:
        """Add Gaussian noise for denoising autoencoder."""
        noise = np.random.normal(0, self.noise_factor, X.shape)
        return X + noise
    
    def fit(self, X: np.ndarray) -> 'DenoisingAutoencoder':
        """Train autoencoder on all data (labeled + unlabeled)."""
        logger.info(f"Training autoencoder on {len(X)} samples")
        
        # Add noise to input (denoising objective)
        X_noisy = self._add_noise(X)
        
        # Fit model to reconstruct clean from noisy
        self.model.fit(X_noisy, X)
        
        # Compute reconstruction error
        X_pred = self.model.predict(X)
        mse = np.mean((X - X_pred) ** 2)
        logger.info(f"Autoencoder trained, reconstruction MSE: {mse:.4f}")
        
        self._is_fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Extract latent representation.
        
        Note: sklearn MLP doesn't expose intermediate layers directly,
        so we use the hidden activations from the fitted model.
        """
        if not self._is_fitted:
            raise RuntimeError("Autoencoder must be fitted before transform")
        
        # Get activations from the layer before output
        # For simplicity, we use the output of the encoder (first half of layers)
        activations = X
        for i, (coef, intercept) in enumerate(zip(
            self.model.coefs_[:len(self.hidden_dims)+1],
            self.model.intercepts_[:len(self.hidden_dims)+1]
        )):
            activations = np.maximum(0, activations @ coef + intercept)  # ReLU
        
        return activations
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform in one call."""
        self.fit(X)
        return self.transform(X)


# ═══════════════════════════════════════════════════════════════════════════════
# SELF-TRAINING CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SelfTrainingResult:
    """Result of self-training process."""
    n_iterations: int
    n_pseudo_labeled: int
    pseudo_label_stats: Dict[str, int]
    final_accuracy: Optional[float]
    X_combined: np.ndarray
    y_combined: np.ndarray
    sample_weights: np.ndarray
    selected_indices: List[int]  # Indices of unlabeled samples that were pseudo-labeled
    pseudo_labels: List[int]  # Labels assigned to selected indices
    pseudo_confidences: List[float]  # Confidence scores for selected samples


class SelfTrainingClassifier:
    """
    Self-training classifier for semi-supervised learning.
    
    Algorithm:
    1. Train on labeled data
    2. Predict on unlabeled data
    3. Add high-confidence predictions (threshold ≥ 0.90) to training set
    4. Repeat for 5-8 iterations
    
    Uses class-balanced confidence thresholds to avoid reinforcing imbalance.
    """
    
    def __init__(
        self,
        base_classifier,
        confidence_threshold: float = 0.90,
        max_iterations: int = 8,
        min_samples_per_class: int = 5,
        class_balance_factor: float = 1.2,  # Higher threshold for majority classes
    ):
        self.base_classifier = base_classifier
        self.confidence_threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.min_samples_per_class = min_samples_per_class
        self.class_balance_factor = class_balance_factor
        self.classes_ = None
    
    def _get_class_thresholds(
        self,
        y_labeled: np.ndarray,
        base_threshold: float,
    ) -> Dict[int, float]:
        """
        Compute class-balanced confidence thresholds.
        
        Higher threshold for majority classes to avoid reinforcing imbalance.
        """
        class_counts = np.bincount(y_labeled)
        max_count = max(class_counts)
        
        thresholds = {}
        for cls, count in enumerate(class_counts):
            if count > 0:
                # Scale threshold by inverse frequency
                ratio = max_count / count
                thresholds[cls] = min(0.99, base_threshold * (1 + (ratio - 1) * 0.1))
            else:
                thresholds[cls] = 0.99  # Very high threshold for unseen classes
        
        return thresholds
    
    def fit(
        self,
        X_labeled: np.ndarray,
        y_labeled: np.ndarray,
        X_unlabeled: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> SelfTrainingResult:
        """
        Run self-training process.
        
        Args:
            X_labeled: Labeled feature matrix
            y_labeled: Labels for labeled data
            X_unlabeled: Unlabeled feature matrix
            sample_weights: Sample weights for labeled data
            
        Returns:
            SelfTrainingResult with combined dataset and statistics
        """
        self.classes_ = np.unique(y_labeled)
        
        # Track pseudo-labeled samples
        X_combined = list(X_labeled)
        y_combined = list(y_labeled)
        weights_combined = list(sample_weights) if sample_weights is not None else [1.0] * len(y_labeled)
        
        pseudo_label_stats = {int(cls): 0 for cls in self.classes_}
        total_pseudo_labeled = 0
        
        # Track which original unlabeled indices were selected
        # Start with all indices [0, 1, 2, ..., n_unlabeled-1]
        original_unlabeled_indices = np.arange(len(X_unlabeled))
        selected_original_indices = []
        selected_labels = []
        selected_confidences = []
        
        # Class-balanced thresholds
        class_thresholds = self._get_class_thresholds(y_labeled, self.confidence_threshold)
        logger.info(f"Self-training class thresholds: {class_thresholds}")
        
        for iteration in range(self.max_iterations):
            if len(X_unlabeled) == 0:
                logger.info(f"Iteration {iteration + 1}: No unlabeled samples remaining")
                break
            
            # Train on current labeled set
            current_weights = np.array(weights_combined)
            self.base_classifier.fit(np.array(X_combined), np.array(y_combined), sample_weight=current_weights)
            
            # Predict on unlabeled
            proba = self.base_classifier.predict_proba(X_unlabeled)
            predictions = np.argmax(proba, axis=1)
            confidences = np.max(proba, axis=1)
            
            # Select high-confidence samples with class-balanced thresholds
            selected_mask = np.zeros(len(X_unlabeled), dtype=bool)
            for cls in self.classes_:
                cls_mask = predictions == cls
                threshold = class_thresholds[int(cls)]
                confident_mask = confidences >= threshold
                selected_mask |= (cls_mask & confident_mask)
            
            n_selected = np.sum(selected_mask)
            
            if n_selected == 0:
                logger.info(f"Iteration {iteration + 1}: No high-confidence samples found")
                break
            
            # Track which original indices were selected BEFORE removing them
            current_selected_indices = original_unlabeled_indices[selected_mask]
            selected_original_indices.extend(current_selected_indices.tolist())
            selected_labels.extend(predictions[selected_mask].tolist())
            selected_confidences.extend(confidences[selected_mask].tolist())
            
            # Add selected samples to training set
            selected_X = X_unlabeled[selected_mask]
            selected_y = predictions[selected_mask]
            selected_conf = confidences[selected_mask]
            
            X_combined.extend(selected_X)
            y_combined.extend(selected_y)
            # Pseudo-labeled samples get weight based on confidence
            weights_combined.extend(selected_conf.tolist())
            
            # Update statistics
            for cls in self.classes_:
                count = np.sum(selected_y == cls)
                pseudo_label_stats[int(cls)] += int(count)
                total_pseudo_labeled += int(count)
            
            # Remove selected from unlabeled pool AND from original indices tracking
            X_unlabeled = X_unlabeled[~selected_mask]
            original_unlabeled_indices = original_unlabeled_indices[~selected_mask]
            
            logger.info(
                f"Iteration {iteration + 1}: Added {n_selected} pseudo-labeled samples, "
                f"{len(X_unlabeled)} remaining unlabeled"
            )
        
        # Final training
        final_weights = np.array(weights_combined)
        self.base_classifier.fit(np.array(X_combined), np.array(y_combined), sample_weight=final_weights)
        
        return SelfTrainingResult(
            n_iterations=iteration + 1,
            n_pseudo_labeled=total_pseudo_labeled,
            pseudo_label_stats=pseudo_label_stats,
            final_accuracy=None,  # Would need validation set
            X_combined=np.array(X_combined),
            y_combined=np.array(y_combined),
            sample_weights=final_weights,
            selected_indices=selected_original_indices,
            pseudo_labels=selected_labels,
            pseudo_confidences=selected_confidences,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# LABEL PROPAGATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_label_propagation(
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    n_neighbors: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run label propagation for semi-supervised learning.
    
    Uses graph-based approach that diffuses labels proportionally to
    sample similarity in feature space.
    
    Args:
        X_labeled: Labeled feature matrix
        y_labeled: Labels (0 to n_classes-1)
        X_unlabeled: Unlabeled feature matrix
        n_neighbors: Number of neighbors for k-NN graph
        
    Returns:
        Tuple of (propagated_labels, label_distributions)
    """
    logger.info(f"Running label propagation on {len(X_labeled)} labeled, {len(X_unlabeled)} unlabeled")
    
    # Combine labeled and unlabeled
    X_combined = np.vstack([X_labeled, X_unlabeled])
    
    # Create label array (-1 = unlabeled)
    y_combined = np.concatenate([
        y_labeled,
        np.full(len(X_unlabeled), -1)
    ])
    
    # Run label propagation
    lp = LabelPropagation(
        kernel='knn',
        n_neighbors=n_neighbors,
        max_iter=100,
    )
    lp.fit(X_combined, y_combined)
    
    # Extract predictions for unlabeled samples
    y_propagated = lp.transduction_[len(X_labeled):]
    
    # Get label distributions (probabilities)
    label_distributions = lp.label_distributions_[len(X_labeled):]
    
    logger.info(f"Label propagation complete: {len(set(y_propagated))} classes assigned")
    
    return y_propagated, label_distributions


# ═══════════════════════════════════════════════════════════════════════════════
# SEMI-SUPERVISED PIPELINE FOR SCANS
# ═══════════════════════════════════════════════════════════════════════════════

def extract_features_from_scans(scans: List[Scan]) -> np.ndarray:
    """Extract features from a list of scans."""
    features_list = []
    
    for scan in scans:
        # Parse baseline
        baseline = None
        if getattr(scan, "baseline_json", None):
            try:
                baseline = json.loads(scan.baseline_json)
            except Exception:
                baseline = None
        
        # Parse sensor history
        sensor_history = None
        if getattr(scan, "sensor_history", None):
            try:
                sensor_history = json.loads(scan.sensor_history)
            except Exception:
                sensor_history = None
        
        # Extract features
        features = feat.extract_all_features(
            mq2=scan.mq2,
            mq3=scan.mq3,
            mq135=scan.mq135,
            temperature=getattr(scan, "temperature", None),
            humidity=getattr(scan, "humidity", None),
            pressure=getattr(scan, "pressure", None),
            sensor_history=sensor_history,
            baseline=baseline,
        )
        features_list.append(features)
    
    # Convert to matrix
    if features_list:
        feature_names = sorted(features_list[0].keys())
        X = np.array([[f[name] for name in feature_names] for f in features_list], dtype=np.float32)
    else:
        X = np.array([])
    
    return X


def run_semi_supervised_pipeline(
    db: Session,
    use_autoencoder: bool = True,
    use_self_training: bool = True,
    use_label_propagation: bool = True,
) -> Dict[str, Any]:
    """
    Run complete semi-supervised learning pipeline.
    
    Args:
        db: Database session
        use_autoencoder: Whether to use autoencoder pre-training
        use_self_training: Whether to use self-training
        use_label_propagation: Whether to use label propagation
        
    Returns:
        Dictionary with results and statistics
    """
    from server.ml.training_v2 import _LABEL_MAP, _ALL_CLASSES
    
    # Get labeled scans
    labeled_scans = db.query(Scan).filter(
        Scan.label.isnot(None),
        Scan.label != "",
        ~Scan.label.in_(["unknown", "calibration"]),
    ).all()
    
    # Get unlabeled scans
    unlabeled_scans = db.query(Scan).filter(
        Scan.label.is_(None) | (Scan.label == ""),
    ).all()
    
    logger.info(f"Semi-supervised: {len(labeled_scans)} labeled, {len(unlabeled_scans)} unlabeled")
    
    if len(labeled_scans) < 10:
        return {"error": "Insufficient labeled data for semi-supervised learning", "n_labeled": len(labeled_scans)}
    
    if len(unlabeled_scans) == 0:
        return {"error": "No unlabeled data available", "n_labeled": len(labeled_scans)}
    
    # Extract features
    X_labeled = extract_features_from_scans(labeled_scans)
    X_unlabeled = extract_features_from_scans(unlabeled_scans)
    
    # Get labels
    y_labeled = []
    for scan in labeled_scans:
        cls = _LABEL_MAP.get((scan.label or "").strip())
        if cls:
            y_labeled.append(_ALL_CLASSES.index(cls))
        else:
            y_labeled.append(0)  # Default to healthy
    
    y_labeled = np.array(y_labeled)
    
    results = {
        "n_labeled": len(labeled_scans),
        "n_unlabeled": len(unlabeled_scans),
        "n_features": X_labeled.shape[1],
    }
    
    # Step 1: Autoencoder pre-training
    if use_autoencoder:
        logger.info("Step 1: Autoencoder pre-training")
        X_all = np.vstack([X_labeled, X_unlabeled])
        
        autoencoder = DenoisingAutoencoder(
            input_dim=X_all.shape[1],
            latent_dim=8,
            noise_factor=0.1,
        )
        
        try:
            X_latent = autoencoder.fit_transform(X_all)
            
            # Split back into labeled/unlabeled
            X_labeled_latent = X_latent[:len(X_labeled)]
            X_unlabeled_latent = X_latent[len(X_labeled):]
            
            results["autoencoder"] = {
                "latent_dim": 8,
                "reconstruction_mse": float(np.mean((X_all - autoencoder.model.predict(X_all)) ** 2)),
            }
            
            # Use latent representations for downstream tasks
            X_labeled = X_labeled_latent
            X_unlabeled = X_unlabeled_latent
            
        except Exception as e:
            logger.warning(f"Autoencoder failed: {e}, using original features")
            results["autoencoder"] = {"error": str(e)}
    
    # Step 2: Self-training
    if use_self_training and len(X_unlabeled) > 0:
        logger.info("Step 2: Self-training")
        
        from sklearn.ensemble import RandomForestClassifier
        
        base_clf = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        
        self_trainer = SelfTrainingClassifier(
            base_classifier=base_clf,
            confidence_threshold=0.90,
            max_iterations=8,
        )
        
        sample_weights = np.array([
            5.0 if scan.label_review_status in ["approved", "modified"] else 1.0
            for scan in labeled_scans
        ])
        
        try:
            st_result = self_trainer.fit(X_labeled, y_labeled, X_unlabeled, sample_weights)
            
            results["self_training"] = {
                "n_iterations": st_result.n_iterations,
                "n_pseudo_labeled": st_result.n_pseudo_labeled,
                "pseudo_label_stats": st_result.pseudo_label_stats,
            }
            
            # Save pseudo-labeled samples to database
            # Use selected_indices to map back to original unlabeled_scans
            pseudo_labeled_count = 0
            for idx_in_selected, original_idx in enumerate(st_result.selected_indices):
                if original_idx < len(unlabeled_scans):
                    scan = unlabeled_scans[original_idx]
                    pseudo_label_idx = st_result.pseudo_labels[idx_in_selected]
                    pseudo_label = _ALL_CLASSES[pseudo_label_idx]
                    confidence = st_result.pseudo_confidences[idx_in_selected]
                    
                    # Store as ai_suggested_label for review
                    scan.ai_suggested_label = pseudo_label
                    scan.label_review_status = "ai_suggested"
                    scan.ai_confidence = float(confidence)
                    scan.ai_reasoning = f"[Semi-supervised pseudo-label] Confidence: {confidence:.3f}"
                    
                    pseudo_labeled_count += 1
            
            db.commit()
            results["self_training"]["saved_to_db"] = pseudo_labeled_count
            results["self_training"]["selected_indices_count"] = len(st_result.selected_indices)
            
        except Exception as e:
            logger.error(f"Self-training failed: {e}")
            results["self_training"] = {"error": str(e)}
    
    # Step 3: Label propagation
    if use_label_propagation and len(X_unlabeled) > 0:
        logger.info("Step 3: Label propagation")
        
        try:
            y_propagated, label_dists = run_label_propagation(
                X_labeled, y_labeled, X_unlabeled, n_neighbors=7
            )
            
            # Get confidence from label distributions
            confidences = np.max(label_dists, axis=1)
            high_conf_mask = confidences >= 0.8
            
            results["label_propagation"] = {
                "n_propagated": len(y_propagated),
                "n_high_confidence": int(np.sum(high_conf_mask)),
                "mean_confidence": float(np.mean(confidences)),
            }
            
        except Exception as e:
            logger.error(f"Label propagation failed: {e}")
            results["label_propagation"] = {"error": str(e)}
    
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

def get_semi_supervised_stats(db: Session) -> Dict[str, Any]:
    """Get statistics on semi-supervised learning potential."""
    n_labeled = db.query(Scan).filter(
        Scan.label.isnot(None),
        Scan.label != "",
        ~Scan.label.in_(["unknown", "calibration"]),
    ).count()
    
    n_unlabeled = db.query(Scan).filter(
        Scan.label.is_(None) | (Scan.label == ""),
    ).count()
    
    n_pseudo_labeled = db.query(Scan).filter(
        Scan.label_review_status == "ai_suggested",
        Scan.ai_reasoning.like("%Semi-supervised%"),
    ).count()
    
    expected_yield = int(n_unlabeled * 0.25)  # ~25% of unlabeled typically usable
    # Estimated improvement: 5-15 percentage points based on V3.md
    # Scale with expected yield (more unlabeled = potentially more improvement)
    estimated_improvement = min(15, 5 + (expected_yield / 100))  # Cap at 15%
    
    return {
        "labeled_count": n_labeled,
        "unlabeled_count": n_unlabeled,
        "potential_pseudo_labels": expected_yield,
        "estimated_accuracy_improvement": f"+{estimated_improvement:.1f}%",
        # Legacy field names for backward compatibility
        "n_labeled": n_labeled,
        "n_unlabeled": n_unlabeled,
        "n_pseudo_labeled": n_pseudo_labeled,
        "utilization_rate": n_pseudo_labeled / max(n_unlabeled, 1),
        "expected_yield": expected_yield,
    }
