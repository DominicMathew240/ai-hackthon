import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from server.dataset_scope import apply_scan_dataset_scope, build_dataset_summary, classify_scan_for_training
from server.db.database import Base
from server.db.models import ModelMeta, Scan
from server.ml import training as training_module
from server.routers import ml as ml_router
from server.routers.scans import export_scans


def _make_scan(**overrides):
    base = {
        "mq2": 10.0,
        "mq3": 20.0,
        "mq135": 30.0,
        "diagnosis": "Healthy",
        "label": "healthy",
        "source": "wifi",
    }
    base.update(overrides)
    return Scan(**base)


async def _collect_stream(response) -> str:
    chunks = []
    async for chunk in response.body_iterator:
        chunks.append(chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk))
    return "".join(chunks)


class DummyEstimator:
    pass


class DummyEnsemble:
    def __init__(self):
        self.named_estimators_ = {"mlp": DummyEstimator(), "rf": DummyEstimator()}

    def fit(self, X, y, sample_weight=None):
        return self


class ReviewAwareTrainingExportTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "test.db"
        engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        self.db = TestingSessionLocal()

        scans = [
            _make_scan(id=1, label_review_status="approved", dataset_status="validated"),
            _make_scan(id=2, label_review_status="modified", dataset_status="validated", label="harvest_shock"),
            _make_scan(id=3, label_review_status="rejected", dataset_status="excluded"),
            _make_scan(id=4, label_review_status="pending", dataset_status="raw"),
            _make_scan(id=5, label_review_status="ai_suggested", dataset_status="raw"),
            _make_scan(id=6, label_review_status=None, dataset_status=None, label="healthy"),
            _make_scan(id=7, label_review_status=None, dataset_status=None, label="unknown"),
        ]
        self.db.add_all(scans)
        self.db.add(ModelMeta(version="1.0.0", accuracy=0.8, training_samples=10, status="done"))
        self.db.commit()
        self.db.query(Scan).filter(Scan.id.in_([6, 7])).update(
            {"label_review_status": None, "dataset_status": None},
            synchronize_session=False,
        )
        self.db.commit()

    def tearDown(self):
        self.db.close()
        self.temp_dir.cleanup()

    def test_reviewed_db_scope_includes_reviewed_rows_for_export(self):
        query = apply_scan_dataset_scope(self.db.query(Scan), "reviewed_db")
        ids = [row.id for row in query.order_by(Scan.id).all()]
        self.assertEqual(ids, [1, 2, 3])

        response = export_scans(
            format="csv",
            project=None,
            location=None,
            label=None,
            label_search=None,
            has_label=True,
            dataset_scope="reviewed_db",
            review_status=None,
            db=self.db,
        )
        csv_text = asyncio.run(_collect_stream(response))
        self.assertIn("label_review_status", csv_text)
        self.assertIn("dataset_status", csv_text)
        self.assertIn(",approved,validated,", csv_text)
        self.assertIn(",modified,validated,", csv_text)
        self.assertIn(",rejected,excluded,", csv_text)
        self.assertNotIn("\n4,", csv_text)
        self.assertNotIn("\n5,", csv_text)

    def test_training_ready_scope_excludes_rejected_and_pending(self):
        query = apply_scan_dataset_scope(self.db.query(Scan), "training_ready")
        ids = [row.id for row in query.order_by(Scan.id).all()]
        self.assertEqual(ids, [1, 2, 6])

        classifications = {
            row.id: classify_scan_for_training(row)
            for row in self.db.query(Scan).order_by(Scan.id).all()
        }
        self.assertEqual(classifications[1], "validated")
        self.assertEqual(classifications[2], "validated")
        self.assertEqual(classifications[3], "rejected")
        self.assertEqual(classifications[4], "pending")
        self.assertEqual(classifications[5], "ai_suggested")
        self.assertEqual(classifications[6], "legacy_manual")
        self.assertEqual(classifications[7], "excluded_label:unknown")

        summary = build_dataset_summary(self.db.query(Scan).all())
        self.assertEqual(summary["reviewed_total"], 3)
        self.assertEqual(summary["rejected_total"], 1)
        self.assertEqual(summary["training_ready_total"], 3)
        self.assertEqual(summary["included_breakdown"]["validated"], 2)
        self.assertEqual(summary["included_breakdown"]["legacy_manual"], 1)

    def test_model_status_reads_full_report_from_metadata(self):
        metadata_path = Path(self.temp_dir.name) / "metadata.json"
        metadata_path.write_text(json.dumps({
            "version": "1.0.9",
            "accuracy": 0.91,
            "precision_macro": 0.88,
            "recall_macro": 0.87,
            "f1_macro": 0.86,
            "training_samples": 123,
            "trained_at": "2026-04-05T08:00:00+00:00",
            "cv_scores": [0.9, 0.92, 0.91],
            "per_class": {
                "healthy": {"precision": 0.9, "recall": 0.95, "f1_score": 0.92, "support": 10}
            },
            "confusion_matrix": {"labels": ["healthy"], "matrix": [[10]]},
            "dataset_summary": {"training_ready_total": 3, "rejected_total": 1},
            "real_training_samples": 3,
            "training_lineage": {
                "lineage_hash": "abc123",
                "included_scan_count": 3,
                "included_scan_ids": [1, 2, 6],
                "included_scan_ids_preview": [1, 2, 6],
                "source_breakdown": {"validated": 2, "legacy_manual": 1},
                "label_breakdown": {"healthy": 2, "harvest_shock": 1},
                "weighted_scan_ids": {"validated": [1, 2], "legacy_manual": [6], "other": []},
            },
        }))

        old_path = ml_router.META_PATH
        try:
            ml_router.META_PATH = metadata_path
            payload = ml_router.get_model_status(db=self.db)
        finally:
            ml_router.META_PATH = old_path

        self.assertEqual(payload["version"], "1.0.9")
        self.assertEqual(payload["precision"], 0.88)
        self.assertEqual(payload["recall"], 0.87)
        self.assertEqual(payload["f1_score"], 0.86)
        self.assertEqual(payload["cv_scores"], [0.9, 0.92, 0.91])
        self.assertEqual(payload["per_class_metrics"]["healthy"]["support"], 10)
        self.assertEqual(payload["confusion_matrix"]["matrix"], [[10]])
        self.assertEqual(payload["dataset_summary"]["training_ready_total"], 3)
        self.assertEqual(payload["real_training_samples"], 3)
        self.assertEqual(payload["training_lineage"]["included_scan_ids"], [1, 2, 6])

    @patch("server.ml.training._build_training_report")
    @patch("server.ml.training._make_ensemble")
    @patch("server.ml.cold_start.generate_synthetic_dataset")
    def test_run_training_writes_training_lineage_metadata(self, mock_synthetic, mock_make_ensemble, mock_report):
        mock_synthetic.return_value = (
            np.array([[0.1] * 9, [0.2] * 9], dtype=np.float32),
            np.array([0, 1], dtype=np.int32),
            {"temperature": 0.0, "humidity": 0.0, "pressure": 0.0},
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        )
        mock_make_ensemble.return_value = (DummyEstimator(), DummyEstimator(), DummyEnsemble())
        mock_report.return_value = (
            {
                "accuracy": 0.75,
                "precision_macro": 0.7,
                "recall_macro": 0.72,
                "f1_macro": 0.71,
                "cv_scores": [],
                "per_class": {
                    "healthy": {"precision": 1.0, "recall": 1.0, "f1_score": 1.0, "support": 1},
                    "fungal_blight": {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "support": 0},
                    "fermentation_rot": {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "support": 0},
                    "harvest_shock": {"precision": 1.0, "recall": 1.0, "f1_score": 1.0, "support": 1},
                    "unripe": {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "support": 0},
                },
                "confusion_matrix": {"labels": ["healthy", "harvest_shock"], "matrix": [[1, 0], [0, 1]]},
                "evaluation_mode": "train_fit",
            },
            [],
        )

        model_dir = Path(self.temp_dir.name) / "models"
        metadata_path = model_dir / "metadata.json"
        old_models_dir = training_module.MODELS_DIR
        old_meta_path = training_module.META_PATH
        old_train_augmentation = training_module.os.environ.get("TRAIN_AUGMENTATION")

        try:
            training_module.MODELS_DIR = model_dir
            training_module.META_PATH = metadata_path
            training_module.os.environ["TRAIN_AUGMENTATION"] = "false"
            result = training_module.run_training(sessionmaker(bind=self.db.get_bind(), autocommit=False, autoflush=False))
        finally:
            training_module.MODELS_DIR = old_models_dir
            training_module.META_PATH = old_meta_path
            if old_train_augmentation is None:
                training_module.os.environ.pop("TRAIN_AUGMENTATION", None)
            else:
                training_module.os.environ["TRAIN_AUGMENTATION"] = old_train_augmentation

        written_meta = json.loads(metadata_path.read_text())
        lineage = written_meta["training_lineage"]

        self.assertEqual(result["real_training_samples"], 3)
        self.assertEqual(lineage["included_scan_count"], 3)
        self.assertEqual(lineage["included_scan_ids"], [1, 2, 6])
        self.assertEqual(lineage["source_breakdown"]["validated"], 2)
        self.assertEqual(lineage["source_breakdown"]["legacy_manual"], 1)
        self.assertEqual(lineage["label_breakdown"]["healthy"], 2)
        self.assertEqual(lineage["label_breakdown"]["harvest_shock"], 1)
        self.assertEqual(len(lineage["lineage_hash"]), 64)


if __name__ == "__main__":
    unittest.main()
