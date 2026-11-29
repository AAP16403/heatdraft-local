import unittest

from simulate_removal import OmniMembraneSimulator


class ChargeSpeciationTests(unittest.TestCase):
    def setUp(self):
        self.sim = OmniMembraneSimulator(learnable_params={})

    def test_henderson_hasselbalch_preserves_multivalent_magnitude(self):
        charge = self.sim.effective_ionization(-2.0, pka=4.0, pH=7.0)
        self.assertAlmostEqual(charge, -2.0 / 1.001, places=6)

    def test_effective_fractional_charge_is_not_respeciated(self):
        features = self.sim.extract_physics_features(
            "CC(=O)O",
            solute_charge=-0.5,
            pka=4.0,
            pH=7.0,
            solute_charge_is_effective=True,
        )
        self.assertAlmostEqual(features["PHYS_Ionized_Charge"], -0.5)

    def test_nominal_charge_can_be_explicitly_speciated(self):
        features = self.sim.extract_physics_features(
            "CC(=O)O",
            solute_charge=-1.0,
            pka=4.0,
            pH=7.0,
            solute_charge_is_effective=False,
        )
        self.assertAlmostEqual(
            features["PHYS_Ionized_Charge"],
            -1.0 / 1.001,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
