"""Unit tests for heatdraft/closures/zone_calibrator.py (fixes P-152, P-153, P-160, P-167, P-169)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.zone_calibrator import (
    MonotoneBandRemovalCalibrator,
    ZonePermeanceCalibrator,
    compute_20pct_band_diagnostics,
)
from heatdraft.engine import SimulationOutput


def _dummy_out(r_vals: list[float]) -> SimulationOutput:
    r = torch.tensor(r_vals, dtype=torch.float32)
    b = len(r_vals)
    w6 = torch.zeros(b, 6)
    w6[:, 2] = 1.0  # R3
    return SimulationOutput(
        rejection_frac=r,
        rejection_pct=100.0 * r,
        abstain=torch.zeros(b, dtype=torch.bool),
        route_weights=w6,
        dominant_route_idx=torch.full((b,), 2, dtype=torch.long),
        ledger={
            "z_bar": torch.full((b,), -1.0),
            "X_d": torch.full((b,), -20.0),
            "lambda": torch.full((b,), 0.7),
            "log_d_ph": torch.full((b,), 1.0),
        },
        closures=LiteratureClosures(False)(
            {
                "rp_registry_m": torch.full((b,), 4e-10),
                "sigma_star_prior": torch.full((b,), 1.25),
                "mem_class_id": torch.ones(b, dtype=torch.long),
                "has_abraham": torch.zeros(b),
                "abraham_E": torch.zeros(b),
                "abraham_S": torch.zeros(b),
                "abraham_A": torch.zeros(b),
                "abraham_B": torch.zeros(b),
                "abraham_V": torch.ones(b),
                "contact_angle_deg": torch.full((b,), 50.0),
                "log_d_ph": torch.ones(b),
                "molar_volume_cm3_mol": torch.full((b,), 180.0),
            }
        ),
    )


def test_conditioned_zpc_enforces_physical_signs_and_requires_batch():
    """Verify P-152 (signed w_lam >= 0, co-ion w_logI <= 0, counter-ion w_logI >= 0) & P-160 (batch=None raises)."""
    cal = ZonePermeanceCalibrator(mode="conditioned_zpc")
    with torch.no_grad():
        # Push all raw weights wildly negative and positive to test sign constraints
        cal.raw_phys_w.fill_(5.0)
    pw = cal.constrained_phys_weights()
    assert pw is not None
    pw = pw.detach()
    # All zones: w_lam >= 0 strictly!
    assert (pw[:, 0] >= 0.0).all()
    # Z3_CO (idx 2) & Z6_PFAS (idx 5): w_logI <= 0 (salt screening reduces co-ion exclusion)
    assert float(pw[2, 1]) < 0.0 and float(pw[5, 1]) < 0.0
    # Z4_CI (idx 3): w_logI >= 0 (salt screening suppresses counter-ion enrichment)
    assert float(pw[3, 1]) > 0.0
    # Neutral zones (0, 1, 4, 6): w_logI == 0
    assert torch.allclose(pw[[0, 1, 4, 6], 1], torch.zeros(4))

    # P-160: conditioned_zpc MUST NOT silently degrade when batch is None!
    out = _dummy_out([0.2, 0.5, 0.8])
    with pytest.raises(ValueError, match="requires `batch`"):
        cal(out, batch=None)


def test_monotone_band_calibrator_general_nbands_exact_identity_and_negative_band():
    """Verify P-153 (n_bands != 5 works, exact identity init, .sum() reg) and P-167 (negative yt included)."""
    cal4 = MonotoneBandRemovalCalibrator(per_zone=True, n_bands=4)
    out = _dummy_out([0.05, 0.25, 0.50, 0.75, 0.95])
    with torch.no_grad():
        r_cal = cal4(out)
    # Exact identity at init (< 1e-4!)
    assert torch.allclose(r_cal, out.rejection_frac, atol=1e-4)
    knots = cal4.export_knot_table()
    assert all(len(v) == 5 for v in knots.values())

    # .sum() reg scales proportionally with active zones (not 7x diluted!)
    with torch.no_grad():
        cal4.raw_logits.add_(1.0)
    cal1 = MonotoneBandRemovalCalibrator(per_zone=False, n_bands=4)
    with torch.no_grad():
        cal1.raw_logits.add_(1.0)
    assert float(cal4.reg_loss().detach()) > 5.0 * float(cal1.reg_loss().detach())

    # P-167: Negative rejection (-15%) is captured in "0-20%" band (zero rows dropped!)
    diag = compute_20pct_band_diagnostics(np.array([-15.0, 10.0, 50.0, 100.0]), np.array([0.0, 12.0, 48.0, 99.0]))
    assert sum(d["n"] for d in diag.values()) == 4
    assert diag["0-20%"]["n"] == 2
    assert diag["80-100%"]["n"] == 1
