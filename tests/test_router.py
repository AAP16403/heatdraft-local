"""Unit tests for heatdraft/routing/router.py (fixes P-042, P-045, P-046, P-049, P-054)."""

from __future__ import annotations

import torch

from heatdraft.routing.router import MEM_LOOSE_NF, MEM_RO, RegimeRouter


def test_router_zero_inactive_leakage_across_all_six_routes():
    """Verify P-042, P-045, P-046: physically ineligible routes receive < 1e-6 weight (no 27.5% leakage!)."""
    router = RegimeRouter(temperature=0.5, learnable_sharpness=False)
    # 6 canonical archetypes:
    # [0]=RO small neutral (lam=0.5 < 0.8) -> R1
    # [1]=NF small neutral (lam=0.5) -> R2
    # [2]=NF large charged (z=-1, lam=1.5) -> R3 (MUST NOT leak into R7 or R6!)
    # [3]=NF zwitterion (z=0, f_zw=0.98) -> R5
    # [4]=PFAS (is_pfas=True, z=-1, lam=1.5) -> R6 (100% R6, 0% R7!)
    # [5]=NF large neutral sieve-limited (z=0, lam=1.6) -> R7
    out = router(
        lam=torch.tensor([0.5, 0.5, 1.5, 0.7, 1.5, 1.6]),
        xi=torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
        z_bar=torch.tensor([0.0, 0.0, -1.0, 0.0, -1.0, 0.0]),
        f_zw=torch.tensor([0.0, 0.0, 0.0, 0.98, 0.0, 0.0]),
        mem_class_id=torch.tensor([MEM_RO, MEM_LOOSE_NF, MEM_LOOSE_NF, MEM_LOOSE_NF, MEM_LOOSE_NF, MEM_LOOSE_NF]),
        is_pfas=torch.tensor([False, False, False, False, True, False]),
        identity_valid=torch.ones(6, dtype=torch.bool),
        is_tier_t3=torch.zeros(6, dtype=torch.bool),
    )
    w = out["weights"]
    dom = out["dominant_idx"]
    assert dom.tolist() == [0, 1, 2, 3, 4, 5]

    # Zero leakage into PFAS (R6) on all 5 non-PFAS rows (indices 0, 1, 2, 3, 5)
    assert float(w[[0, 1, 2, 3, 5], 4].max()) < 1e-6
    # Zero leakage into R1 on NF rows
    assert float(w[1:, 0].max()) < 1e-6
    # Pure small neutral NF gets ~100% R2
    assert float(w[1, 1]) > 0.9999
    # Large charged non-PFAS gets > 99% R3 and < 1e-6 R7! (P-046)
    assert float(w[2, 2]) > 0.99 and float(w[2, 5]) < 1e-6
    # PFAS gets > 99.99% R6 and < 1e-6 R7! (P-046)
    assert float(w[4, 4]) > 0.9999 and float(w[4, 5]) < 1e-6
    # Large neutral sieve-limited gets > 95% R7!
    assert float(w[5, 5]) > 0.95


def test_router_ro_lambda_080_threshold_ood_abstain_and_smooth_beta_grad():
    """Verify P-045 (R1/R2 crossover at lam=0.80), P-049 (OOD abstention), P-054 (non-zero tanh grad)."""
    router = RegimeRouter(temperature=0.5, learnable_sharpness=True)
    # Push log_beta past old hard clamp 0.5 -> gradient must remain strictly non-zero! (P-054)
    with torch.no_grad():
        router.log_beta.fill_(1.0)

    out = router(
        lam=torch.tensor([0.5, 1.0, float("nan"), 25.0]),
        xi=torch.tensor([2.0, 2.0, 2.0, 2.0]),
        z_bar=torch.tensor([0.0, 0.0, 0.0, 0.0]),
        f_zw=torch.tensor([0.0, 0.0, 0.0, 0.0]),
        mem_class_id=torch.tensor([MEM_RO, MEM_RO, MEM_RO, MEM_RO]),
        is_pfas=torch.zeros(4, dtype=torch.bool),
        identity_valid=torch.ones(4, dtype=torch.bool),
        is_tier_t3=torch.zeros(4, dtype=torch.bool),
        domain_ood=torch.tensor([False, False, False, False]),
    )
    # P-045: at lam=0.5 R1 dominates; at lam=1.0 (> 0.80!) R2/R7 take over from R1!
    assert float(out["weights"][0, 0].detach()) > 0.90
    assert float(out["weights"][1, 0].detach()) < 0.50
    # P-049: NaN lam & lam=25 (> 20) both abstain cleanly without producing NaN weights!
    assert out["abstain"].tolist() == [False, False, True, True]
    assert torch.isfinite(out["weights"]).all()

    # P-054: Non-zero gradient on log_beta even at log_beta = 1.0 (past old +/-0.5 clamp!)
    loss = out["weights"][:2, 0].sum()
    loss.backward()
    assert router.log_beta.grad is not None and float(router.log_beta.grad[0].abs()) > 1e-5
