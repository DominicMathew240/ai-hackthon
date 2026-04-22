#!/usr/bin/env python3
import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.ml import inference


class HealthyStubEnsemble:
    def predict_proba(self, X):
        return [[0.92, 0.03, 0.03, 0.02]]


class InferenceBaselineMangoTests(unittest.TestCase):
    def test_baseline_adjusted_mango_rot_is_not_healthy(self):
        previous_ensemble = inference._ensemble
        previous_version = inference._model_version
        previous_load_model = inference.load_model
        inference._ensemble = None
        inference._model_version = None
        inference.load_model = lambda: False

        try:
            result = inference.predict(
                50,
                120,
                140,
                baseline={"mq2": 20, "mq3": 30, "mq135": 50},
                crop_label="Mango",
            )
        finally:
            inference._ensemble = previous_ensemble
            inference._model_version = previous_version
            inference.load_model = previous_load_model

        self.assertEqual(result["diagnosis"], "High Ethanol - Fermentation/Rot")
        self.assertIn("baseline", result["details"].lower())

    def test_mango_guard_overrides_healthy_model_prediction(self):
        previous_ensemble = inference._ensemble
        previous_version = inference._model_version
        inference._ensemble = HealthyStubEnsemble()
        inference._model_version = "test-model"

        try:
            result = inference.predict(
                50,
                120,
                140,
                baseline={"mq2": 20, "mq3": 30, "mq135": 50},
                crop_label="Mango",
            )
        finally:
            inference._ensemble = previous_ensemble
            inference._model_version = previous_version

        self.assertEqual(result["diagnosis"], "High Ethanol - Fermentation/Rot")
        self.assertIn("rule_guard", result["model_version"])

    def test_non_mango_same_reading_keeps_generic_result(self):
        previous_ensemble = inference._ensemble
        previous_version = inference._model_version
        inference._ensemble = HealthyStubEnsemble()
        inference._model_version = "test-model"

        try:
            result = inference.predict(
                50,
                120,
                140,
                baseline={"mq2": 20, "mq3": 30, "mq135": 50},
                crop_label="Banana",
            )
        finally:
            inference._ensemble = previous_ensemble
            inference._model_version = previous_version

        self.assertEqual(result["diagnosis"], "Healthy")

    def test_low_signal_mango_uses_unripe_guard(self):
        previous_ensemble = inference._ensemble
        previous_version = inference._model_version
        previous_load_model = inference.load_model
        inference._ensemble = None
        inference._model_version = None
        inference.load_model = lambda: False

        try:
            result = inference.predict(
                14,
                9,
                32,
                crop_label="Mango",
            )
        finally:
            inference._ensemble = previous_ensemble
            inference._model_version = previous_version
            inference.load_model = previous_load_model

        self.assertEqual(result["diagnosis"], "Unripe")
        self.assertGreater(result["confidence"]["unripe"], result["confidence"]["healthy"])


if __name__ == "__main__":
    unittest.main()