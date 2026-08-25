import unittest

import numpy as np

from hybrid_rejection import FEATURE_NAMES, HybridRejectionPredictor
from simulate_removal import OmniMembraneSimulator


class ConstantResidualModel:
    def __init__(self, residual):
        self.residual = residual

    def predict(self, features):
        return np.full(len(features), self.residual, dtype=float)


def payload(residual=10.0, gates=None):
    simulator = OmniMembraneSimulator(learnable_params={})
    count = len(FEATURE_NAMES)
    return {
        "model": ConstantResidualModel(residual),
        "feature_names": FEATURE_NAMES,
        "physics_params": dict(simulator.p),
        "empirical_conditions": dict(simulator.empirical),
        "feature_lower": np.zeros(count),
        "feature_upper": np.zeros(count),
        "feature_availability": np.ones(count),
        "band_edges": np.array([0.0, 40.0, 60.0, 80.0, 101.0]),
        "band_gates": np.asarray(gates or [1.0, 1.0, 1.0, 1.0]),
        "correction_cap": 45.0,
    }


class HybridRejectionTests(unittest.TestCase):
    def test_parameter_confidence_gate_is_bounded_and_auditable(self):
        item = payload(residual=10.0)
        item.update({
            "missing_parameter_policy": "infer",
            "confidence_parameters": ["defect_fraction", "pore_scale"],
            "parameter_gate_floor": 0.5,
        })
        predictor = HybridRejectionPredictor(item)
        details = predictor.predict("CCO", return_details=True)
        self.assertGreaterEqual(details["parameter_confidence_gate"], 0.5)
        self.assertLessEqual(details["parameter_confidence_gate"], 1.0)
        self.assertAlmostEqual(
            details["situation_gate"],
            details["domain_regime_gate"]
            * details["parameter_confidence_gate"],
        )

    def test_prediction_and_correction_are_bounded(self):
        predictor = HybridRejectionPredictor(payload(residual=100.0))
        details = predictor.predict("CCO", return_details=True)
        self.assertGreaterEqual(details["prediction"], 0.0)
        self.assertLessEqual(details["prediction"], 100.0)
        self.assertLessEqual(abs(details["raw_residual_correction"]), 45.0)
        self.assertEqual(
            details["applied_ml_correction"], details["applied_correction"]
        )

    def test_constant_feature_ood_distance_remains_finite(self):
        predictor = HybridRejectionPredictor(payload())
        details = predictor.predict("CCO", return_details=True)
        self.assertTrue(np.isfinite(details["ood_distance"]))
        self.assertGreaterEqual(details["situation_gate"], 0.0)
        self.assertLessEqual(details["situation_gate"], 1.0)

    def test_disabled_regime_falls_back_to_physics(self):
        predictor = HybridRejectionPredictor(
            payload(residual=20.0, gates=[0.0, 0.0, 0.0, 0.0])
        )
        details = predictor.predict("CCO", return_details=True)
        self.assertAlmostEqual(
            details["prediction"], details["physics_prediction"]
        )
        self.assertEqual(details["applied_correction"], 0.0)


if __name__ == "__main__":
    unittest.main()
