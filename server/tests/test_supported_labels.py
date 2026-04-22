#!/usr/bin/env python3
import json
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.db.schemas import validate_supported_label
from server.routers.scans import _get_supported_label_metadata


class SupportedLabelTests(unittest.TestCase):
    def test_validate_supported_label_accepts_unripe(self):
        self.assertEqual(validate_supported_label(" Unripe "), "unripe")

    def test_validate_supported_label_rejects_overripe(self):
        with self.assertRaises(ValueError):
            validate_supported_label("overripe")

    def test_supported_label_metadata_prefers_direct_supported_label(self):
        supported, canonical = _get_supported_label_metadata(
            "unripe",
            json.dumps({"suggested_label_canonical": "healthy"}),
        )

        self.assertTrue(supported)
        self.assertEqual(canonical, "unripe")

    def test_supported_label_metadata_falls_back_to_raw_canonical_for_unsupported_value(self):
        supported, canonical = _get_supported_label_metadata(
            "overripe",
            json.dumps({"suggested_label_canonical": "unripe"}),
        )

        self.assertFalse(supported)
        self.assertEqual(canonical, "unripe")


if __name__ == "__main__":
    unittest.main()