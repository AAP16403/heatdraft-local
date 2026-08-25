import unittest

from parameter_resolution import MissingParameterError, ParameterResolver
from inverse_calibration import BoundedInverseCalibrator
from simulate_removal import OmniMembraneSimulator


class ParameterResolverTests(unittest.TestCase):
    class ReferenceProvider:
        def lookup_parameter(self, name, context):
            if name == "contact_angle_deg" and context.get("membrane_name") == "M1":
                return {"value": 72.0, "low": 70.0, "high": 74.0,
                        "confidence": 0.85, "source": "exact_membrane_match"}
            return None

    def test_explicit_value_has_priority_and_full_confidence(self):
        resolver = ParameterResolver(policy="infer")
        resolved = resolver.resolve(
            {"pore_radius_nm": 0.34},
            context={"C_feed": 5.0, "default_membrane_thickness_m": 100e-9},
        )
        self.assertEqual(resolved["pore_radius_nm"].value, 0.34)
        self.assertEqual(resolved["pore_radius_nm"].source, "explicit")
        self.assertEqual(resolved["pore_radius_nm"].confidence, 1.0)

    def test_inferred_values_are_bounded_and_tagged(self):
        resolver = ParameterResolver(policy="infer")
        resolved = resolver.resolve(
            {}, context={"C_feed": 10.0, "default_membrane_thickness_m": 100e-9}
        )
        for item in resolved.values():
            self.assertLessEqual(item.low, item.value)
            self.assertLessEqual(item.value, item.high)
            self.assertTrue(item.source)
        self.assertTrue(resolved["contact_angle_deg"].inferred)

    def test_reference_value_precedes_theory_prior(self):
        resolver = ParameterResolver(
            policy="infer", reference_provider=self.ReferenceProvider()
        )
        resolved = resolver.resolve({}, context={"membrane_name": "M1"})
        self.assertEqual(resolved["contact_angle_deg"].value, 72.0)
        self.assertEqual(resolved["contact_angle_deg"].source, "exact_membrane_match")

    def test_strict_policy_reports_missing_parameters(self):
        with self.assertRaises(MissingParameterError):
            ParameterResolver(policy="strict").resolve({})

    def test_distribution_is_deterministic_and_bounded(self):
        sim = OmniMembraneSimulator(
            learnable_params={}, missing_parameter_policy="infer", n_quad=8
        )
        first = sim.simulate_mode_RO_distribution("CCO", samples=8)
        second = sim.simulate_mode_RO_distribution("CCO", samples=8)
        self.assertAlmostEqual(first["prediction"], second["prediction"])
        self.assertEqual(first["prediction_interval"], second["prediction_interval"])
        self.assertGreaterEqual(first["prediction"], 0.0)
        self.assertLessEqual(first["prediction"], 100.0)
        self.assertLessEqual(
            first["prediction_interval"]["lower"],
            first["prediction_interval"]["upper"],
        )

    def test_defect_fraction_relaxes_rejection(self):
        sim = OmniMembraneSimulator(learnable_params={})
        base = sim.simulate_mode_RO("CCO", defect_fraction=0.0, verbose=False)
        defect = sim.simulate_mode_RO("CCO", defect_fraction=0.1, verbose=False)
        self.assertLessEqual(defect, base)

    def test_inverse_calibration_recovers_synthetic_defect_fraction(self):
        sim = OmniMembraneSimulator(learnable_params={}, n_quad=6)
        conditions = {"pore_radius_nm": 0.45, "pressure_bar": 8.0}
        actual = sim.simulate_mode_RO(
            "CCO", defect_fraction=0.12, verbose=False, **conditions
        )
        calibrator = BoundedInverseCalibrator(
            sim, parameter_names=["defect_fraction"], seed=7
        )
        result = calibrator.fit(
            [{"smiles": "CCO", "actual": actual, "uncertainty": 1.0,
              "conditions": conditions}],
            sobol_candidates=16,
            starts=3,
            maxiter=30,
        )
        self.assertAlmostEqual(result.parameters["defect_fraction"], 0.12, delta=0.02)
        self.assertLess(result.mae, 1.0)


if __name__ == "__main__":
    unittest.main()
