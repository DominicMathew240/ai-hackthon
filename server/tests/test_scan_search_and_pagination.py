#!/usr/bin/env python3
import pathlib
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure repository root is on sys.path so `server` package can be imported.
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.db.database import Base
from server.db.models import Scan
from server.routers.scans import get_pending_reviews, list_scans


def _make_scan(
    scan_id: int,
    *,
    label: str | None = None,
    crop_label: str | None = None,
    user_identified_crop: str | None = None,
    ai_detected_crop_type: str | None = None,
    ai_suggested_label: str | None = None,
    label_review_status: str | None = "pending",
) -> Scan:
    return Scan(
        id=scan_id,
        timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=scan_id),
        mq2=10.0,
        mq3=20.0,
        mq135=30.0,
        diagnosis="Healthy",
        source="wifi",
        label=label,
        crop_label=crop_label,
        user_identified_crop=user_identified_crop,
        ai_detected_crop_type=ai_detected_crop_type,
        ai_suggested_label=ai_suggested_label,
        label_review_status=label_review_status,
    )


class ScanSearchAndPaginationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "test.db"
        engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        testing_session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        self.db = testing_session_local()

    def tearDown(self):
        self.db.close()
        self.temp_dir.cleanup()

    def test_list_scans_combined_search_matches_id_label_and_crop(self):
        self.db.add_all([
            _make_scan(10, label="healthy", crop_label="Mango"),
            _make_scan(25, label="fungal_blight", user_identified_crop="Dragon Fruit"),
            _make_scan(40, label="harvest_shock", ai_detected_crop_type="Oil Palm Fruit"),
        ])
        self.db.commit()

        by_id = list_scans(
            limit=100,
            offset=0,
            project=None,
            location=None,
            search="25",
            label=None,
            label_search=None,
            source=None,
            has_label=None,
            db=self.db,
        )
        by_label = list_scans(
            limit=100,
            offset=0,
            project=None,
            location=None,
            search="fungal",
            label=None,
            label_search=None,
            source=None,
            has_label=None,
            db=self.db,
        )
        by_crop = list_scans(
            limit=100,
            offset=0,
            project=None,
            location=None,
            search="dragon",
            label=None,
            label_search=None,
            source=None,
            has_label=None,
            db=self.db,
        )

        self.assertEqual([scan.id for scan in by_id], [25])
        self.assertEqual([scan.id for scan in by_label], [25])
        self.assertEqual([scan.id for scan in by_crop], [25])

    def test_pending_review_combined_search_matches_label_and_crop_fields(self):
        self.db.add_all([
            _make_scan(1, ai_suggested_label="healthy", crop_label="Mango"),
            _make_scan(2, ai_suggested_label="fungal_blight", user_identified_crop="Dragon Fruit"),
            _make_scan(3, ai_suggested_label="harvest_shock", ai_detected_crop_type="Oil Palm Fruit"),
        ])
        self.db.commit()

        by_label = get_pending_reviews(search="fungal", db=self.db)
        by_crop = get_pending_reviews(search="dragon", db=self.db)

        self.assertEqual(by_label["total"], 1)
        self.assertEqual(by_label["scans"][0]["scan_id"], 2)
        self.assertEqual(by_crop["total"], 1)
        self.assertEqual(by_crop["scans"][0]["scan_id"], 2)

    def test_pending_review_paginates_past_first_hundred_rows(self):
        self.db.add_all([_make_scan(scan_id) for scan_id in range(1, 106)])
        self.db.commit()

        first_page = get_pending_reviews(limit=100, offset=0, db=self.db)
        second_page = get_pending_reviews(limit=100, offset=100, db=self.db)

        self.assertEqual(first_page["total"], 105)
        self.assertEqual(len(first_page["scans"]), 100)
        self.assertEqual(first_page["scans"][0]["scan_id"], 105)
        self.assertEqual(first_page["scans"][-1]["scan_id"], 6)

        self.assertEqual(second_page["total"], 105)
        self.assertEqual(len(second_page["scans"]), 5)
        self.assertEqual([scan["scan_id"] for scan in second_page["scans"]], [5, 4, 3, 2, 1])


if __name__ == "__main__":
    unittest.main()