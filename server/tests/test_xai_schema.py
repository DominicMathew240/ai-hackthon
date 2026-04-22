#!/usr/bin/env python3
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.db.schemas import ScanXAIOut


class XaiSchemaTests(unittest.TestCase):
    def test_accepts_harvest_shock_predicted_class(self):
        payload = ScanXAIOut(
            scan_id=1047,
            diagnosis="Accelerated Post-Harvest Degradation (Bruising)",
            predicted_class="harvest_shock",
            confidence={
                "healthy": 0.05,
                "fungal_blight": 0.1,
                "fermentation_rot": 0.05,
                "harvest_shock": 0.8,
                "unripe": 0.0,
            },
            summary="Prediction summary",
            evidence=[
                {
                    "feature": "mq2",
                    "original_value": 88.0,
                    "occluded_value": 18.0,
                    "predicted_class": "harvest_shock",
                    "predicted_prob_base": 0.8,
                    "predicted_prob_occluded": 0.15,
                    "delta": 0.65,
                }
            ],
            experts={
                "biologist": "bio",
                "chemist": "chem",
                "agronomist": "agro",
                "ml_expert": "ml",
                "image_processing": "img",
                "full_stack": "fs",
            },
            disclaimers=["local explanation"],
        )

        self.assertEqual(payload.predicted_class, "harvest_shock")
        self.assertEqual(payload.evidence[0].predicted_class, "harvest_shock")

    def test_accepts_unripe_predicted_class(self):
        payload = ScanXAIOut(
            scan_id=2048,
            diagnosis="Unripe",
            predicted_class="unripe",
            confidence={
                "healthy": 0.2,
                "fungal_blight": 0.0,
                "fermentation_rot": 0.0,
                "harvest_shock": 0.02,
                "unripe": 0.78,
            },
            summary="Prediction summary",
            evidence=[
                {
                    "feature": "mq3",
                    "original_value": 9.0,
                    "occluded_value": 16.0,
                    "predicted_class": "unripe",
                    "predicted_prob_base": 0.78,
                    "predicted_prob_occluded": 0.25,
                    "delta": 0.53,
                }
            ],
            experts={
                "biologist": "bio",
                "chemist": "chem",
                "agronomist": "agro",
                "ml_expert": "ml",
                "image_processing": "img",
                "full_stack": "fs",
            },
            disclaimers=["local explanation"],
        )

        self.assertEqual(payload.predicted_class, "unripe")
        self.assertEqual(payload.confidence.unripe, 0.78)


if __name__ == "__main__":
    unittest.main()