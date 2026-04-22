#!/usr/bin/env python3
import sys
import pathlib
import tempfile
import unittest
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from pydantic import ValidationError

# Ensure repository root is on sys.path so `server` package can be imported
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.db.database import Base
from server.db.models import Scan
from server.routers.scans import CropIdentificationRequest, get_pending_reviews, list_crop_options


def _make_scan(scan_id: int, crop_label: str | None = None, user_identified_crop: str | None = None) -> Scan:
    return Scan(
        id=scan_id,
        mq2=10.0,
        mq3=20.0,
        mq135=30.0,
        diagnosis="Healthy",
        source="wifi",
        crop_label=crop_label,
        user_identified_crop=user_identified_crop,
    )


class CropOptionsTests(unittest.TestCase):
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

    def test_list_crop_options_merges_normalizes_and_deduplicates(self):
        self.db.add_all([
            _make_scan(1, crop_label=" Mango "),
            _make_scan(2, crop_label="mango"),
            _make_scan(3, crop_label="Coconut"),
            _make_scan(4, user_identified_crop=" Papaya "),
            _make_scan(5, crop_label="", user_identified_crop="   "),
            _make_scan(6, crop_label=None, user_identified_crop="dragon   fruit"),
        ])
        self.db.commit()

        result = list_crop_options(db=self.db)

        self.assertEqual(result, {"crops": ["Coconut", "dragon fruit", "Mango", "Papaya"]})

    def test_list_crop_options_returns_empty_list_when_no_crops_exist(self):
        self.db.add(_make_scan(1))
        self.db.commit()

        result = list_crop_options(db=self.db)

        self.assertEqual(result, {"crops": []})

    def test_crop_identification_request_normalizes_crop_type(self):
        request = CropIdentificationRequest(crop_type="  dragon   fruit  ")

        self.assertEqual(request.crop_type, "dragon fruit")

    def test_crop_identification_request_rejects_blank_crop_type(self):
        with self.assertRaises(ValidationError):
            CropIdentificationRequest(crop_type="   ")

    def test_pending_review_crop_filter_matches_user_identified_crop(self):
        self.db.add_all([
            _make_scan(1, crop_label="Mango"),
            _make_scan(2, crop_label=None, user_identified_crop="Dragon Fruit"),
            _make_scan(3, crop_label="Papaya", user_identified_crop="Banana"),
        ])
        self.db.commit()

        result = get_pending_reviews(crop_filter="dragon", db=self.db)

        self.assertEqual(result["total"], 1)
        self.assertEqual(len(result["scans"]), 1)
        self.assertEqual(result["scans"][0]["scan_id"], 2)


if __name__ == "__main__":
    unittest.main()