"""
Cold-start: generate a synthetic training dataset and train the initial
ensemble model so the app works with zero real field data.

Diagnosis classes:
    0 - healthy
    1 - fungal_blight
    2 - fermentation_rot
    3 - harvest_shock
    4 - unripe

Sensor baselines and disease multipliers are derived from:
    docs/kimi-docs/config/disease_signatures.json
    docs/kimi-docs/config/sensor_profiles.json
"""
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import numpy as np

from server.ml import features as feat

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "data" / "models"
META_PATH = MODELS_DIR / "metadata.json"

# ── Synthetic generation parameters ──────────────────────────────────────────
# Values are in the 0-500 ppm display scale used by the app.

_CLASSES = ["healthy", "fungal_blight", "fermentation_rot", "harvest_shock", "unripe"]

# (mean_mq2, std_mq2, mean_mq3, std_mq3, mean_mq135, std_mq135)
_PROFILES = {
    "healthy": (18, 8, 16, 6, 55, 15),
    "fungal_blight": (60, 20, 55, 18, 270, 50),
    "fermentation_rot": (25, 10, 310, 60, 130, 30),
    "harvest_shock": (45, 10, 20, 6, 55, 12),
    "unripe": (12, 5, 8, 4, 35, 10),
}


def generate_synthetic_dataset(
    n_per_class: int = 500,
    noise_frac: float = 0.08,
    rng_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, dict, list, list]:
    """
    Generate a balanced synthetic dataset (MQ features + z-scored synthetic BME env).

    Returns X (n, 9), y, env_imputation dict, mean list, std list for metadata.
    """
    rng = np.random.default_rng(rng_seed)
    mq_rows = []
    env_raw = []
    labels = []

    for cls_idx, cls_name in enumerate(_CLASSES):
        m2, s2, m3, s3, m135, s135 = _PROFILES[cls_name]
        for _ in range(n_per_class):
            mq2 = max(1.0, rng.normal(m2, s2))
            mq3 = max(1.0, rng.normal(m3, s3))
            mq135 = max(1.0, rng.normal(m135, s135))
            noise = lambda v: v * (1 + rng.uniform(-noise_frac, noise_frac))
            mq2, mq3, mq135 = noise(mq2), noise(mq3), noise(mq135)
            mq_rows.append(feat.mq_part(mq2, mq3, mq135))
            env_raw.append(
                [
                    float(rng.normal(25.0, 6.0)),
                    float(rng.normal(60.0, 12.0)),
                    float(rng.normal(1013.0, 8.0)),
                ]
            )
            labels.append(cls_idx)

    env_arr = np.array(env_raw, dtype=np.float64)
    imp = {
        "temperature": float(np.median(env_arr[:, 0])),
        "humidity": float(np.median(env_arr[:, 1])),
        "pressure": float(np.median(env_arr[:, 2])),
    }
    mean = env_arr.mean(axis=0).tolist()
    std = (env_arr.std(axis=0) + 1e-6).tolist()
    z = (env_arr - np.array(mean)) / np.array(std)
    X = np.hstack([np.array(mq_rows, dtype=np.float32), z.astype(np.float32)])
    y = np.array(labels, dtype=np.int32)
    idx = rng.permutation(len(y))
    return X[idx], y[idx], imp, mean, std


# Backwards compatibility alias
_generate_dataset = generate_synthetic_dataset


def run_cold_start() -> dict:
    """
    Generate synthetic data, train the ensemble, persist models + metadata.
    Returns a summary dict with accuracy and sample count.
    
    NOW USES GOLD STANDARD IMPLEMENTATION with VOC-biomarker-informed synthetic data.
    """
    from server.ml.cold_start_gold import run_gold_standard_cold_start
    
    logger.info("Delegating to gold standard cold start implementation...")
    return run_gold_standard_cold_start(
        n_per_class=500,
        use_xgboost=True,
        use_smote=True,
    )


def run_cold_start_legacy() -> dict:
    """
    LEGACY: Original cold start implementation.
    Kept for backwards compatibility. Use run_cold_start() for gold standard.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
    import joblib

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Cold start (LEGACY): generating synthetic training data…")
    X, y, env_imp, env_mean, env_std = generate_synthetic_dataset(n_per_class=500)
    logger.info("Generated %d samples across %d classes", len(y), len(_CLASSES))

    # Train MLP (early stopping safe with n_per_class=200, but disable if too few samples)
    use_early_stopping = True  # Safe with 500 samples per class
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42,
        early_stopping=use_early_stopping,
        validation_fraction=0.1 if use_early_stopping else 0.1,
    )
    mlp.fit(X, y)

    # Train Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X, y)

    # Cross-validated accuracy of the soft-vote ensemble
    from sklearn.ensemble import VotingClassifier

    ensemble = VotingClassifier(
        estimators=[("mlp", mlp), ("rf", rf)], voting="soft"
    )
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(ensemble, X, y, cv=splitter, scoring="accuracy")
    y_pred = cross_val_predict(ensemble, X, y, cv=splitter)
    accuracy = float(accuracy_score(y, y_pred))
    precision, recall, f1_score, support = precision_recall_fscore_support(
        y,
        y_pred,
        labels=list(range(len(_CLASSES))),
        zero_division=0.0,
    )
    matrix = confusion_matrix(y, y_pred, labels=list(range(len(_CLASSES))))
    logger.info("Cold-start CV accuracy: %.1f%%", accuracy * 100)

    # Refit ensemble on full data
    ensemble.fit(X, y)

    # Persist models
    joblib.dump(mlp, MODELS_DIR / "mlp.joblib")
    joblib.dump(rf, MODELS_DIR / "rf.joblib")
    joblib.dump(ensemble, MODELS_DIR / "ensemble.joblib")

    meta = {
        "version": "1.0.0-legacy",
        "accuracy": round(accuracy, 4),
        "precision_macro": round(float(np.mean(precision)), 4),
        "recall_macro": round(float(np.mean(recall)), 4),
        "f1_macro": round(float(np.mean(f1_score)), 4),
        "cv_scores": [round(float(score), 4) for score in cv_scores],
        "per_class": {
            class_name: {
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1_score": round(float(f1_score[idx]), 4),
                "support": int(support[idx]),
            }
            for idx, class_name in enumerate(_CLASSES)
        },
        "confusion_matrix": {
            "labels": _CLASSES,
            "matrix": [[int(value) for value in row] for row in matrix.tolist()],
        },
        "dataset_summary": {
            "reviewed_total": 0,
            "validated_total": 0,
            "rejected_total": 0,
            "training_ready_total": 0,
            "labeled_total": 0,
            "included_total": 0,
            "included_breakdown": {"validated": 0, "legacy_manual": 0},
            "excluded_breakdown": {
                "rejected": 0,
                "pending": 0,
                "ai_suggested": 0,
                "unlabeled": 0,
                "unknown_label": 0,
                "calibration_label": 0,
                "other_excluded": 0,
                "synthetic": int(len(y)),
            },
        },
        "training_samples": int(len(y)),
        "classes": _CLASSES,
        "source": "cold_start_synthetic_legacy",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_dims": 9,
        "env_imputation": env_imp,
        "env_norm": {"mean": env_mean, "std": env_std},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    logger.info("Cold-start (LEGACY) complete. Models saved to %s", MODELS_DIR)
    return meta
