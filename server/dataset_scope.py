from __future__ import annotations

from collections import Counter
from typing import Literal

from sqlalchemy import and_, or_

from server.db.models import Scan

DatasetScope = Literal["all", "reviewed_db", "training_ready"]

DEFAULT_DATASET_SCOPE: DatasetScope = "reviewed_db"
REVIEWED_DB_SCOPE: DatasetScope = "reviewed_db"
TRAINING_READY_SCOPE: DatasetScope = "training_ready"

REVIEWED_STATUSES = ("approved", "modified", "rejected")
VALIDATED_STATUSES = ("approved", "modified")
PENDING_STATUSES = ("pending", "ai_suggested")
EXCLUDED_LABELS = frozenset({"unknown", "calibration"})


def normalize_dataset_scope(scope: str | None, default: DatasetScope = DEFAULT_DATASET_SCOPE) -> DatasetScope:
    if scope in {"all", REVIEWED_DB_SCOPE, TRAINING_READY_SCOPE}:
        return scope
    return default


def reviewed_db_expression():
    return Scan.label_review_status.in_(REVIEWED_STATUSES)


def training_ready_expression():
    has_usable_label = and_(
        Scan.label.isnot(None),
        Scan.label != "",
        Scan.label.notin_(tuple(EXCLUDED_LABELS)),
    )
    reviewed_validated = and_(
        has_usable_label,
        or_(
            Scan.dataset_status == "validated",
            Scan.label_review_status.in_(VALIDATED_STATUSES),
        ),
    )
    legacy_manual = and_(
        has_usable_label,
        or_(Scan.label_review_status.is_(None), Scan.label_review_status == ""),
        or_(
            Scan.dataset_status.is_(None),
            Scan.dataset_status == "",
            Scan.dataset_status == "raw",
        ),
    )
    return or_(reviewed_validated, legacy_manual)


def apply_scan_dataset_scope(query, scope: str | None, default: DatasetScope = DEFAULT_DATASET_SCOPE):
    dataset_scope = normalize_dataset_scope(scope, default=default)
    if dataset_scope == REVIEWED_DB_SCOPE:
        return query.filter(reviewed_db_expression())
    if dataset_scope == TRAINING_READY_SCOPE:
        return query.filter(training_ready_expression())
    return query


def classify_scan_for_training(scan: Scan) -> str:
    label = (getattr(scan, "label", None) or "").strip()
    review_status = (getattr(scan, "label_review_status", None) or "").strip()
    dataset_status = (getattr(scan, "dataset_status", None) or "").strip()

    if review_status == "rejected" or dataset_status == "excluded":
        return "rejected"
    if not label:
        return "unlabeled"
    if label in EXCLUDED_LABELS:
        return f"excluded_label:{label}"
    if review_status in PENDING_STATUSES:
        return review_status
    if dataset_status == "validated" or review_status in VALIDATED_STATUSES:
        return "validated"
    if (not review_status) and dataset_status in {"", "raw"}:
        return "legacy_manual"
    return "other_excluded"


def is_training_ready_scan(scan: Scan) -> bool:
    return classify_scan_for_training(scan) in {"validated", "legacy_manual"}


def build_dataset_summary(scans: list[Scan]) -> dict:
    bucket_counts = Counter(classify_scan_for_training(scan) for scan in scans)
    reviewed_total = sum(
        1 for scan in scans if (getattr(scan, "label_review_status", None) or "") in REVIEWED_STATUSES
    )
    validated_total = bucket_counts.get("validated", 0)
    training_ready_total = validated_total + bucket_counts.get("legacy_manual", 0)
    rejected_total = bucket_counts.get("rejected", 0)
    labeled_total = sum(1 for scan in scans if (getattr(scan, "label", None) or "").strip())

    included_breakdown = {
        "validated": validated_total,
        "legacy_manual": bucket_counts.get("legacy_manual", 0),
    }
    excluded_breakdown = {
        "rejected": rejected_total,
        "pending": bucket_counts.get("pending", 0),
        "ai_suggested": bucket_counts.get("ai_suggested", 0),
        "unlabeled": bucket_counts.get("unlabeled", 0),
        "unknown_label": bucket_counts.get("excluded_label:unknown", 0),
        "calibration_label": bucket_counts.get("excluded_label:calibration", 0),
        "other_excluded": bucket_counts.get("other_excluded", 0),
    }

    return {
        "reviewed_total": reviewed_total,
        "validated_total": validated_total,
        "rejected_total": rejected_total,
        "training_ready_total": training_ready_total,
        "labeled_total": labeled_total,
        "included_total": training_ready_total,
        "included_breakdown": included_breakdown,
        "excluded_breakdown": excluded_breakdown,
    }
