import unittest

import numpy as np

from gated_hybrid_simulator import (
    COUPLED_PARAMETERS, CoupledPhysicsHybrid, GatedTransportSimulator,
    HYBRID_FEATURES, IndependentGatedHybrid, PARAMETER_BOUNDS,
    canonical_membrane_name, input_completeness_gate,
)


class ConstantModel:
    def predict(self, features):
        return np.full(len(features), -10.0)


class ModifierModel:
    def predict(self, features):
        return np.full((len(features), len(COUPLED_PARAMETERS)), 0.5)


class GatedTransportSimulatorTests(unittest.TestCase):
    def setUp(self):
        self.simulator = GatedTransportSimulator()
        self.conditions = {
            "pore_radius_nm": 0.45,
            "pressure_bar": 8.0,
            "membrane_type": "NF",
            "membrane_zeta_mv": -20.0,
            "solute_charge": 0.0,
            "pH": 7.0,
            "measurement_time_min": 120.0,
        }

    def test_parallel_passages_reconcile(self):
        result = self.simulator.simulate("CCO", **self.conditions)
        passage = sum(
            result.mechanisms[name].applied_passage
            for name in ("pore", "solution_diffusion", "hydrophobic", "defect")
        )
        sorption = result.mechanisms["sorption"].applied_passage
        expected = min(max(passage, 0.0), 1.0) * (1.0 - sorption)
        self.assertAlmostEqual(result.total_passage, expected)

    def test_solution_diffusion_survives_steric_saturation(self):
        result = self.simulator.simulate(
            "CCCCCCCCCCCCCCCC", pore_radius_nm=0.10, pressure_bar=10.0,
            membrane_type="RO", solute_charge=0.0, pH=7.0,
        )
        self.assertGreater(
            result.mechanisms["solution_diffusion"].applied_passage, 0.0
        )

    def test_effective_charge_is_not_respeciated(self):
        result = self.simulator.simulate(
            "O=C(O)c1ccccc1", **{
                **self.conditions, "solute_charge": -0.25, "pka": 4.2,
                "solute_charge_is_effective": True,
            }
        )
        self.assertAlmostEqual(result.resolved_state["effective_charge"], -0.25)
        self.assertGreater(result.resolved_state["pka_proximity"], 0.0)

    def test_contact_angle_is_wired_into_pore_and_partition_state(self):
        hydrophilic = self.simulator.simulate(
            "CCOc1ccccc1", **{**self.conditions, "contact_angle_deg": 25.0}
        )
        hydrophobic = self.simulator.simulate(
            "CCOc1ccccc1", **{**self.conditions, "contact_angle_deg": 85.0}
        )
        self.assertNotAlmostEqual(
            hydrophilic.mechanisms["pore"].raw_passage,
            hydrophobic.mechanisms["pore"].raw_passage,
        )
        self.assertNotAlmostEqual(
            hydrophilic.mechanisms["hydrophobic"].raw_passage,
            hydrophobic.mechanisms["hydrophobic"].raw_passage,
        )

    def test_train_supported_membrane_offset_has_expected_direction(self):
        selective = GatedTransportSimulator(membrane_registry={
            "M1": {"passage_logit_offset": -1.0, "confidence": 1.0}
        })
        permeable = GatedTransportSimulator(membrane_registry={
            "M1": {"passage_logit_offset": 1.0, "confidence": 1.0}
        })
        conditions = {**self.conditions, "membrane_name": "M1"}
        high_rejection = selective.simulate("CCO", **conditions)
        low_rejection = permeable.simulate("CCO", **conditions)
        self.assertGreater(
            high_rejection.physics_prediction, low_rejection.physics_prediction
        )

    def test_high_rejection_and_clash_gates_are_bounded(self):
        result = self.simulator.simulate(
            "O=S(=O)(O)c1ccc(cc1)C(F)(F)F",
            **{**self.conditions, "pore_radius_nm": 0.16,
               "solute_charge": -1.0, "contact_angle_deg": 70.0},
        )
        for name in ("high_rejection", "mechanism_clash"):
            self.assertGreaterEqual(result.mechanisms[name].gate.weight, 0.0)
            self.assertLessEqual(result.mechanisms[name].gate.weight, 1.0)

    def test_upper_tail_guard_reduces_negative_ml_reversal(self):
        common = {
            "feature_names": HYBRID_FEATURES,
            "physics_parameters": {},
            "membrane_registry": {
                "M1": {"passage_logit_offset": -2.0, "confidence": 1.0}
            },
            "model": ConstantModel(),
            "feature_lower": np.full(len(HYBRID_FEATURES), -100.0),
            "feature_upper": np.full(len(HYBRID_FEATURES), 100.0),
            "residual_gate_floor": 1.0,
            "correction_cap": 80.0,
        }
        unprotected = IndependentGatedHybrid({
            **common, "upper_tail_residual_protection": 0.0,
        })
        protected = IndependentGatedHybrid({
            **common, "upper_tail_residual_protection": 1.0,
        })
        conditions = {**self.conditions, "membrane_name": "M1"}
        self.assertGreater(
            protected.predict("CCO", **conditions),
            unprotected.predict("CCO", **conditions),
        )

    def test_missing_inputs_reduce_ml_completeness_gate(self):
        complete = self.simulator.simulate(
            "CCO", **{**self.conditions, "ionic_strength_mM": 10.0,
                       "log_d": -0.2, "min_projection_nm": 0.2,
                       "contact_angle_deg": 50.0}
        )
        incomplete = self.simulator.simulate(
            "CCO", pore_radius_nm=0.45, pressure_bar=8.0,
            membrane_type="NF", membrane_name="UNKNOWN",
        )
        self.assertLess(
            input_completeness_gate(incomplete),
            input_completeness_gate(complete),
        )

    def test_membrane_alias_is_canonicalized(self):
        self.assertEqual(canonical_membrane_name("BW30-RO"), "BW30")

    def test_equation_overrides_are_range_checked(self):
        with self.assertRaises(ValueError):
            self.simulator.simulate(
                "CCO", **{**self.conditions,
                           "equation_parameter_overrides": {
                               "pore_scale": 999.0,
                           }}
            )

    def test_coupled_hybrid_finishes_with_equation_output(self):
        payload = {
            "version": "coupled-test",
            "parameter_model": ModifierModel(),
            "feature_names": HYBRID_FEATURES,
            "coupled_parameters": COUPLED_PARAMETERS,
            "physics_parameters": {},
            "membrane_registry": {},
            "feature_lower": np.full(len(HYBRID_FEATURES), -100.0),
            "feature_upper": np.full(len(HYBRID_FEATURES), 100.0),
            "coupling_strength": 1.0,
            "log_delta_limits": {name: 0.5 for name in COUPLED_PARAMETERS},
        }
        predictor = CoupledPhysicsHybrid(payload)
        details = predictor.predict(
            "CCO", return_details=True,
            **{**self.conditions, "contact_angle_deg": 50.0,
               "ionic_strength_mM": 10.0, "log_d": -0.2,
               "min_projection_nm": 0.2},
        )
        self.assertTrue(details["no_additive_residual"])
        self.assertEqual(details["prediction"], details["physics_prediction"])
        self.assertNotIn("applied_correction", details)
        for name, value in details["equation_parameter_overrides"].items():
            low, high = PARAMETER_BOUNDS[name]
            self.assertGreaterEqual(value, low)
            self.assertLessEqual(value, high)

    def test_molecular_weight_mismatch_is_guarded(self):
        result = self.simulator.simulate(
            "CCO", supplied_mw=250.0, **self.conditions
        )
        self.assertIn("IDENTITY_SMILES_MW_MISMATCH", result.guards)
        self.assertEqual(result.equation_status, "invalid_input")

    def test_larger_pore_does_not_increase_steric_exclusion(self):
        small = self.simulator.simulate(
            "CCOC(=O)c1ccc(O)cc1", **{**self.conditions, "pore_radius_nm": 0.25}
        )
        large = self.simulator.simulate(
            "CCOC(=O)c1ccc(O)cc1", **{**self.conditions, "pore_radius_nm": 0.80}
        )
        self.assertLessEqual(
            large.mechanisms["steric"].applied_passage,
            small.mechanisms["steric"].applied_passage,
        )

    def test_constant_feature_mismatch_has_bounded_ood_penalty(self):
        payload = {
            "feature_names": HYBRID_FEATURES,
            "physics_parameters": {},
            "model": ConstantModel(),
            "feature_lower": np.zeros(len(HYBRID_FEATURES)),
            "feature_upper": np.zeros(len(HYBRID_FEATURES)),
            "residual_gate_floor": 0.5,
            "correction_cap": 80.0,
        }
        predictor = IndependentGatedHybrid(payload)
        details = predictor.predict("CCO", return_details=True, **self.conditions)
        self.assertLessEqual(details["ood_distance"], 1.0)
        self.assertGreater(details["residual_gate"], 0.0)


if __name__ == "__main__":
    unittest.main()
