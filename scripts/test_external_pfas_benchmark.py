import unittest

import pandas as pd

from benchmark_pfas_external import (
    PORE_BOUNDS_NM,
    _actual_band,
    _censored_metrics,
    _pore_proxy,
)


class ExternalPfasBenchmarkTests(unittest.TestCase):
    def test_censored_rows_use_one_sided_lower_bound_error(self):
        frame = pd.DataFrame(
            {
                "actual_rejection": [90.0, 90.0, 50.0],
                "prediction": [95.0, 70.0, 40.0],
                "right_censored": [True, True, False],
            }
        )
        metrics = _censored_metrics(frame, "prediction")
        self.assertAlmostEqual(metrics["one_sided_mae"], 10.0)

    def test_pore_proxy_is_monotonic_and_class_bounded(self):
        frame = pd.DataFrame(
            {
                "mem_class": ["RO", "RO", "NF", "NF"],
                "pwp_LMH/bar": [1.0, 20.0, 2.0, 50.0],
            }
        )
        proxy = _pore_proxy(frame)
        for membrane_class, indices in {"RO": [0, 1], "NF": [2, 3]}.items():
            low, high = PORE_BOUNDS_NM[membrane_class]
            values = proxy.iloc[indices]
            self.assertTrue(values.between(low, high).all())
            self.assertLessEqual(values.iloc[0], values.iloc[1])

    def test_actual_rejection_bands_cover_boundaries(self):
        self.assertEqual(_actual_band(0), "0-20")
        self.assertEqual(_actual_band(20), "20-40")
        self.assertEqual(_actual_band(80), "80-100")


if __name__ == "__main__":
    unittest.main()
