import unittest

from simulate_removal import OmniMembraneSimulator


class EmpiricalConditionTests(unittest.TestCase):
    def test_unknown_empirical_condition_is_rejected(self):
        with self.assertRaises(KeyError):
            OmniMembraneSimulator(
                learnable_params={},
                empirical_conditions={"made_up_coefficient": 1.0},
            )

    def test_out_of_range_empirical_condition_is_rejected(self):
        with self.assertRaises(ValueError):
            OmniMembraneSimulator(
                learnable_params={},
                empirical_conditions={"picard_relaxation": 1.5},
            )

    def test_clip_policy_is_explicit_and_bounded(self):
        sim = OmniMembraneSimulator(
            learnable_params={},
            empirical_conditions={"module_steps": 500},
            bounds_policy="clip",
        )
        self.assertEqual(sim.empirical["module_steps"], 100)

    def test_invalid_operating_condition_is_rejected(self):
        with self.assertRaises(ValueError):
            OmniMembraneSimulator(
                learnable_params={},
                feed_pressure_bar=500.0,
            )

    def test_per_call_operating_condition_is_bounded(self):
        sim = OmniMembraneSimulator(learnable_params={})
        with self.assertRaises(ValueError):
            sim.simulate_mode_RO(
                "CCO",
                pressure_bar=500.0,
                verbose=False,
            )

    def test_empirical_override_changes_result_without_breaking_bounds(self):
        baseline = OmniMembraneSimulator(learnable_params={})
        adjusted = OmniMembraneSimulator(
            learnable_params={},
            empirical_conditions={
                "sherwood_laminar_coeff": 3.0,
                "module_steps": 20,
            },
        )
        base_prediction = baseline.simulate_mode_RO("CC(=O)O", verbose=False)
        adjusted_prediction = adjusted.simulate_mode_RO("CC(=O)O", verbose=False)
        self.assertGreaterEqual(adjusted_prediction, 0.0)
        self.assertLessEqual(adjusted_prediction, 100.0)
        self.assertNotAlmostEqual(base_prediction, adjusted_prediction, places=8)

    def test_default_mass_transfer_matches_legacy_correlation(self):
        sim = OmniMembraneSimulator(learnable_params={})
        diffusivity = 1e-9
        re, sc, sh, friction, _, shear = sim.mass_transfer_correlations(
            sim.u_0, diffusivity
        )
        expected_sh = 1.85 * ((sim.d_h / sim.L) * re * sc) ** 0.33
        self.assertAlmostEqual(sh, expected_sh, places=12)
        self.assertAlmostEqual(friction, 96.0 / re, places=12)
        self.assertAlmostEqual(shear, 8.0 * sim.u_0 / sim.d_h, places=12)

    def test_runtime_update_refreshes_derived_solvent_state(self):
        sim = OmniMembraneSimulator(learnable_params={})
        original_viscosity = sim.mu
        sim.set_empirical_conditions({"viscosity_ref_pa_s": 0.0012})
        self.assertNotEqual(sim.mu, original_viscosity)
        self.assertAlmostEqual(sim.mu, 0.0012, places=12)


if __name__ == "__main__":
    unittest.main()
