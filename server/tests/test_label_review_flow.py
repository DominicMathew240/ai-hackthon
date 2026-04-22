import tempfile
import unittest
import json
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from server.db.database import Base
from server.db.models import ReviewVote, ReviewerStats, Scan
from server.routers.reviewers import get_reviewer_profile, update_display_name
from server.routers.scans import BulkReviewRequest, LabelReviewAction, bulk_review_labels, review_label


def _make_scan(scan_id: int, ai_suggested_label: str) -> Scan:
    raw_ai_suggestion = None
    if ai_suggested_label == "unripe":
        raw_ai_suggestion = json.dumps({
            "suggested_label": "unripe",
            "suggested_label_canonical": "unripe",
            "suggested_label_supported": True,
            "observed_condition": None,
        })
    elif ai_suggested_label == "overripe":
        raw_ai_suggestion = json.dumps({
            "suggested_label": "overripe",
            "suggested_label_canonical": "unripe",
            "suggested_label_supported": False,
            "observed_condition": "overripe",
        })

    return Scan(
        id=scan_id,
        mq2=10.0,
        mq3=20.0,
        mq135=30.0,
        diagnosis="Healthy",
        source="wifi",
        ai_suggested_label=ai_suggested_label,
        raw_ai_suggestion=raw_ai_suggestion,
        label_review_status="pending",
        dataset_status="raw",
    )


class LabelReviewFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self.temp_dir.name) / "test.db"
        engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        self.db = TestingSessionLocal()

        self.db.add_all([
            _make_scan(1, "healthy"),
            _make_scan(2, "fungal_blight"),
            _make_scan(3, "unripe"),
            _make_scan(4, "overripe"),
        ])
        self.db.commit()

    def tearDown(self):
        self.db.close()
        self.temp_dir.cleanup()

    def test_review_uses_final_consensus_for_rewards(self):
        response = review_label(
            scan_id=1,
            body=LabelReviewAction(action="approve", reviewer_id="owner"),
            db=self.db,
        )

        vote = self.db.query(ReviewVote).filter(ReviewVote.scan_id == 1).one()
        reviewer = self.db.query(ReviewerStats).filter(ReviewerStats.reviewer_id == "owner").one()
        scan = self.db.query(Scan).filter(Scan.id == 1).one()

        self.assertEqual(scan.consensus_label, "healthy")
        self.assertEqual(scan.reviewer_count, 1)
        self.assertTrue(vote.is_correct)
        self.assertEqual(vote.consensus_label, "healthy")
        self.assertEqual(vote.points_earned, 45)
        self.assertEqual(response["rewards"]["points_earned"], 45)
        self.assertEqual(response["rewards"]["accuracy"], 100.0)
        self.assertEqual(reviewer.points, 45)
        self.assertEqual(reviewer.total_reviews, 1)
        self.assertEqual(reviewer.accuracy_score, 1.0)
        self.assertEqual(scan.label_reviewed_by, "owner")

    def test_display_name_update_keeps_single_reviewer_identity(self):
        review_label(
            scan_id=1,
            body=LabelReviewAction(action="approve", reviewer_id="owner"),
            db=self.db,
        )

        update_display_name("owner", "Athena", db=self.db)

        review_label(
            scan_id=2,
            body=LabelReviewAction(action="approve", reviewer_id="owner"),
            db=self.db,
        )

        reviewers = self.db.query(ReviewerStats).all()
        profile = get_reviewer_profile("owner", db=self.db)

        self.assertEqual(len(reviewers), 1)
        self.assertEqual(reviewers[0].reviewer_id, "owner")
        self.assertEqual(reviewers[0].display_name, "Athena")
        self.assertEqual(reviewers[0].total_reviews, 2)
        self.assertEqual(profile.display_name, "Athena")
        self.assertEqual(profile.total_reviews, 2)

    def test_approve_accepts_unripe_ai_label(self):
        response = review_label(
            scan_id=3,
            body=LabelReviewAction(action="approve", reviewer_id="owner"),
            db=self.db,
        )

        scan = self.db.query(Scan).filter(Scan.id == 3).one()

        self.assertEqual(response["final_label"], "unripe")
        self.assertTrue(response["ai_suggested_label_supported"])
        self.assertEqual(response["ai_suggested_label_canonical"], "unripe")
        self.assertEqual(scan.label, "unripe")
        self.assertEqual(scan.user_corrected_label, "unripe")
        self.assertEqual(scan.label_review_status, "approved")
        self.assertEqual(scan.dataset_status, "validated")

    def test_approve_rejects_truly_unsupported_ai_label(self):
        with self.assertRaises(HTTPException) as ctx:
            review_label(
                scan_id=4,
                body=LabelReviewAction(action="approve", reviewer_id="owner"),
                db=self.db,
            )

        scan = self.db.query(Scan).filter(Scan.id == 4).one()

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("unsupported label 'overripe'", ctx.exception.detail)
        self.assertIsNone(scan.label)
        self.assertEqual(scan.label_review_status, "pending")
        self.assertEqual(scan.dataset_status, "raw")

    def test_modify_accepts_supported_label_when_ai_label_is_unsupported(self):
        response = review_label(
            scan_id=4,
            body=LabelReviewAction(action="modify", label="healthy", reviewer_id="owner"),
            db=self.db,
        )

        scan = self.db.query(Scan).filter(Scan.id == 4).one()

        self.assertEqual(response["final_label"], "healthy")
        self.assertFalse(response["ai_suggested_label_supported"])
        self.assertEqual(response["ai_suggested_label_canonical"], "unripe")
        self.assertEqual(scan.label, "healthy")
        self.assertEqual(scan.user_corrected_label, "healthy")
        self.assertEqual(scan.label_review_status, "modified")
        self.assertEqual(scan.dataset_status, "validated")

    def test_bulk_approve_skips_unsupported_ai_labels(self):
        response = bulk_review_labels(
            body=BulkReviewRequest(scan_ids=[1, 4], action="approve", reviewer_id="owner"),
            db=self.db,
        )

        approved_scan = self.db.query(Scan).filter(Scan.id == 1).one()
        unsupported_scan = self.db.query(Scan).filter(Scan.id == 4).one()

        self.assertEqual(response["processed"], 1)
        self.assertEqual(response["approved"], [1])
        self.assertEqual(len(response["errors"]), 1)
        self.assertEqual(response["errors"][0]["scan_id"], 4)
        self.assertIn("unsupported label 'overripe'", response["errors"][0]["error"])
        self.assertEqual(approved_scan.label, "healthy")
        self.assertIsNone(unsupported_scan.label)
        self.assertEqual(unsupported_scan.label_review_status, "pending")


if __name__ == "__main__":
    unittest.main()