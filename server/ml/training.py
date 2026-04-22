"""
Retraining pipeline: pulls labeled scans from SQLite, extracts features,
trains a new ensemble, persists models + metadata, and increments the version.
"""
from collections import Counter
import json
import hashlib
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from server.dataset_scope import build_dataset_summary, classify_scan_for_training
from server.ml import features as feat

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "data" / "models"
META_PATH = MODELS_DIR / "metadata.json"
_CLASSES = ["healthy", "fungal_blight", "fermentation_rot", "harvest_shock", "unripe"]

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


def _get_sample_weight(scan) -> float:
    bucket = classify_scan_for_training(scan)
    if bucket == "validated":
        return 5.0

    notes = getattr(scan, "notes", "") or ""
    if "[Auto-labeled:" in notes or "[Batch auto-labeled:" in notes:
        return 1.5

    if bucket == "legacy_manual":
        return 3.0

    return 1.0


def _bump_version(current: str) -> str:
    try:
        parts = [int(x) for x in current.split(".")]
        parts[-1] += 1
        return ".".join(str(p) for p in parts)
    except Exception:
        return "1.0.1"


def _build_training_lineage(rows: list) -> dict:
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

        lineage_rows.append(
            {
                "scan_id": scan_id,
                "label": label,
                "bucket": bucket,
                "weight": weight,
            }
        )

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


def _build_feature_matrix(rows: list) -> tuple[np.ndarray, np.ndarray, dict, list, list]:
    env_tuples = [
        (
            getattr(r, "temperature", None),
            getattr(r, "humidity", None),
            getattr(r, "pressure", None),
        )
        for r in rows
    ]
    imp, mean, std = feat.compute_env_imputation_and_norm(env_tuples)
    mq_feats = np.array(
        [feat.mq_part(r.mq2, r.mq3, r.mq135) for r in rows],
        dtype=np.float32,
    )
    env_imp = np.array(
        [
            [
                float(t) if t is not None else imp["temperature"],
                float(h) if h is not None else imp["humidity"],
                float(p) if p is not None else imp["pressure"],
            ]
            for (t, h, p) in env_tuples
        ],
        dtype=np.float64,
    )
    z = (env_imp - np.array(mean)) / np.array(std)
    return np.hstack([mq_feats, z.astype(np.float32)]), env_imp, imp, mean, std


def _make_ensemble(use_early_stopping: bool):
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.neural_network import MLPClassifier

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42,
        early_stopping=use_early_stopping,
        validation_fraction=0.15,
    )
    rf = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    ensemble = VotingClassifier(
        estimators=[("mlp", mlp), ("rf", rf)],
        voting="soft",
    )
    return mlp, rf, ensemble


def _build_training_report(X_real: np.ndarray, y_real: np.ndarray) -> tuple[dict, list[float]]:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score

    present_labels = sorted(set(int(v) for v in y_real.tolist()))
    class_counts = np.bincount(y_real, minlength=len(_CLASSES))
    min_present_count = min(class_counts[idx] for idx in present_labels)
    cv_scores: list[float] = []
    evaluation_mode = "train_fit"

    if len(present_labels) >= 2 and min_present_count >= 2:
        n_splits = min(5, min_present_count)
        evaluation_mode = f"stratified_cv_{n_splits}_fold"
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        _, _, cv_model = _make_ensemble(use_early_stopping=min_present_count >= 20)
        cv_scores = [float(score) for score in cross_val_score(cv_model, X_real, y_real, cv=splitter, scoring="accuracy")]
        _, _, pred_model = _make_ensemble(use_early_stopping=min_present_count >= 20)
        y_pred = cross_val_predict(pred_model, X_real, y_real, cv=splitter)
    else:
        _, _, eval_model = _make_ensemble(use_early_stopping=False)
        eval_model.fit(X_real, y_real)
        y_pred = eval_model.predict(X_real)

    accuracy = float(accuracy_score(y_real, y_pred))
    precision, recall, f1_score, support = precision_recall_fscore_support(
        y_real,
        y_pred,
        labels=list(range(len(_CLASSES))),
        zero_division=0.0,
    )
    matrix = confusion_matrix(y_real, y_pred, labels=list(range(len(_CLASSES))))

    per_class = {}
    for idx, class_name in enumerate(_CLASSES):
        per_class[class_name] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1_score": round(float(f1_score[idx]), 4),
            "support": int(support[idx]),
        }

    report = {
        "accuracy": round(accuracy, 4),
        "precision_macro": round(float(np.mean(precision)), 4),
        "recall_macro": round(float(np.mean(recall)), 4),
        "f1_macro": round(float(np.mean(f1_score)), 4),
        "cv_scores": [round(float(score), 4) for score in cv_scores],
        "per_class": per_class,
        "confusion_matrix": {
            "labels": _CLASSES,
            "matrix": [[int(value) for value in row] for row in matrix.tolist()],
        },
        "evaluation_mode": evaluation_mode,
    }
    return report, cv_scores


def run_training(session_factory) -> dict:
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
        labels.append(_CLASSES.index(cls))
        real_sample_weights.append(_get_sample_weight(row))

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

    X_real, _, real_imp, real_mean, real_std = _build_feature_matrix(slot_rows)
    y_real = np.array(labels, dtype=np.int32)

    report, cv_scores = _build_training_report(X_real, y_real)
    for score in cv_scores:
        state.append_training_cv(score)
    state.append_training_log(
        "Real-data metrics: "
        f"acc {report['accuracy']*100:.1f}% | "
        f"precision {report['precision_macro']*100:.1f}% | "
        f"recall {report['recall_macro']*100:.1f}% | "
        f"F1 {report['f1_macro']*100:.1f}%"
    )

    X_syn, y_syn, env_imp_syn, env_mean_syn, env_std_syn = generate_synthetic_dataset(
        n_per_class=500,
        noise_frac=0.08,
        rng_seed=42,
    )
    state.append_training_log(f"Loaded {len(y_syn)} synthetic samples for hybrid training")

    X = np.vstack([X_real, X_syn])
    y = np.concatenate([y_real, y_syn])
    imp = env_imp_syn or real_imp
    mean = env_mean_syn or real_mean
    std = env_std_syn or real_std

    sample_weights = np.ones(len(y), dtype=np.float32)
    for index, weight in enumerate(real_sample_weights):
        sample_weights[index] = weight

    weight_msg = (
        "Sample weights: "
        f"{validated_count} validated (5x), "
        f"{legacy_count} legacy (3x), "
        f"{len(y_syn)} synthetic (1x)"
    )
    logger.info(weight_msg)
    state.append_training_log(weight_msg)
    state.append_training_log(
        f"Hybrid training: {len(y_real)} real + {len(y_syn)} synthetic = {len(y)} total samples"
    )

    try:
        default_aug = "true" if real_sample_count < 50 else "false"
        train_aug_enabled = os.getenv("TRAIN_AUGMENTATION", default_aug).lower() in ("1", "true", "yes")
        augment_copies = int(os.getenv("AUGMENT_COPIES", "2"))
    except Exception:
        train_aug_enabled = real_sample_count < 50
        augment_copies = 2

    if train_aug_enabled and augment_copies > 0:
        try:
            from server.ml.augmentation import create_augmenter

            noise_scale = float(os.getenv("AUGMENT_NOISE_SCALE", "0.05"))
            augmenter = create_augmenter({"noise_scale": noise_scale, "seed": os.getenv("AUGMENT_SEED")})
            original_total = len(y)
            X, y = augmenter.augment(X, y, n_copies=augment_copies)
            sample_weights = np.tile(sample_weights[:original_total], augment_copies + 1)[: len(y)]
            state.append_training_log(
                f"Data augmentation applied: copies={augment_copies} -> total samples={len(y)}"
            )
        except Exception as exc:
            logger.warning("Augmentation requested but failed: %s", exc)
            state.append_training_log(f"Augmentation skipped: {exc}")

    min_class_count = int(min(np.bincount(y, minlength=len(_CLASSES))))
    use_early_stopping = min_class_count >= 20
    mlp, rf, ensemble = _make_ensemble(use_early_stopping=use_early_stopping)
    ensemble.fit(X, y, sample_weight=sample_weights[: len(y)])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fitted_estimators = getattr(ensemble, "named_estimators_", {})
    joblib.dump(fitted_estimators.get("mlp", mlp), MODELS_DIR / "mlp.joblib")
    joblib.dump(fitted_estimators.get("rf", rf), MODELS_DIR / "rf.joblib")
    joblib.dump(ensemble, MODELS_DIR / "ensemble.joblib")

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
        "cv_scores": report["cv_scores"],
        "per_class": report["per_class"],
        "confusion_matrix": report["confusion_matrix"],
        "dataset_summary": dataset_summary,
        "training_lineage": training_lineage,
        "evaluation_mode": report["evaluation_mode"],
        "training_samples": int(len(y)),
        "real_training_samples": int(len(y_real)),
        "classes": _CLASSES,
        "source": "field_data",
        "feature_dims": 9,
        "env_imputation": imp,
        "env_norm": {"mean": mean, "std": std},
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    # Persist this training run to the database for historical tracking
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

    from server.ml import inference as inf_module

    inf_module._ensemble = None

    done_msg = (
        f"Training complete — model v{new_version} "
        f"(acc {report['accuracy']*100:.1f}%, F1 {report['f1_macro']*100:.1f}%)"
    )
    logger.info(done_msg)
    state.append_training_log(done_msg)
    return meta
