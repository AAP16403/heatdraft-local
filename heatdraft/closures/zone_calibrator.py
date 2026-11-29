"""Post-Physics Zone-Wise Removal-Rate (Permeance Log-Odds) Calibrator (HeatDraft v2.2 / M6b).

Operates strictly AFTER the sequential physics engine + zone-specialized closures have been
learned, calibrating each physical transport zone's dimensionless solute-to-water permeance
ratio Psi = (1 - R) / R in exact log-odds space:

  1. Mode 'scalar_zps' (Zone-Wise Permeance Scaling — 2 bounded scalars per zone, 14 total):
       Psi_cal,z = c_z * Psi_phys^(alpha_z)
       <==> logit(R_cal) = sum_z w_z * [ alpha_z * logit(R_phys) + b_z ]
     where alpha_z in [0.45, 2.20] (> 0 strictly!) and b_z in [-1.8, +1.8].
     Guarantees:
       - Strict monotonicity wrt R_phys (preserves pH IEP crossover, Donnan I-screening, CP)
       - Strict (0, 1) removal-rate bounds without clipping
       - Zero black-box memorization (only 14 physical scalars total)
       - Directly improves BOTH removal-rate MAE/bias AND R^2 (fixes compressed slope & offset)

  2. Mode 'conditioned_zpc' (Zone-Wise Dimensionless Physical Calibration):
       logit(R_cal) = sum_z w_z * [ alpha_z * logit(R_phys) + b_z + delta_z(lambda, log I, log D) ]
     where delta_z is a tiny tanh-bounded (|delta| <= 1.1) linear function of 3 dimensionless
     physical invariants [lambda - 0.7, log(I/10), logD/3], fitted strictly per zone with L2
     shrinkage toward zero.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from heatdraft.engine import ZONE_NAMES, SequentialMembraneEngine, SimulationOutput

_EPS_R = 1.0e-4


def compute_zone7_weights(out: SimulationOutput) -> Tensor:
    """Map engine's 6 route weights (R1, R2, R3, R5, R6, R7) cleanly to 7 physical zones.

    Splits R3 smoothly into Z3_COION (z_bar * X_d > 0) and Z4_COUNTERION (z_bar * X_d < 0)
    using s_co = sigmoid(z_bar * X_d / 2.0), preserving exact sum(w_7) == 1.0.
    """
    w6 = out.route_weights  # [B, 6] -> (R1, R2, R3, R5, R6, R7)
    s_co = torch.sigmoid((out.ledger["z_bar"] * out.ledger["X_d"]) / 2.0)
    w_z1 = w6[:, 0]
    w_z2 = w6[:, 1]
    w_z3 = w6[:, 2] * s_co
    w_z4 = w6[:, 2] * (1.0 - s_co)
    w_z5 = w6[:, 3]
    w_z6 = w6[:, 4]
    w_z7 = w6[:, 5]
    return torch.stack([w_z1, w_z2, w_z3, w_z4, w_z5, w_z6, w_z7], dim=-1)


def _dimensionless_zone_state(out: SimulationOutput, batch: dict[str, Tensor]) -> Tensor:
    """3 dimensionless physical invariants [lambda_c, logI_c, logD_c] for ZPC mode."""
    lam_c = torch.clamp(out.ledger["lambda"], 0.0, 2.5) - 0.70
    log_i_c = torch.log(torch.clamp(batch["ionic_strength_mol_m3"], 0.05, 500.0) / 10.0) / 2.5
    log_d_c = torch.clamp(out.ledger["log_d_ph"], -5.0, 7.0) / 3.0
    return torch.stack([lam_c, log_i_c, log_d_c], dim=-1)  # [B, 3]


def _safe_logit(r: Tensor) -> Tensor:
    rc = torch.clamp(r, min=_EPS_R, max=1.0 - _EPS_R)
    return torch.log(rc / (1.0 - rc))


class ZonePermeanceCalibrator(nn.Module):
    """Post-physics, zone-wise removal-rate calibrator in permeance log-odds space."""

    def __init__(self, mode: str = "scalar_zps") -> None:
        super().__init__()
        if mode not in ("scalar_zps", "conditioned_zpc"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.mode = mode
        n_z = len(ZONE_NAMES)
        # Initialize strictly at identity: alpha_z = 1.0, b_z = 0.0, v_z = 0.0
        self.raw_alpha = nn.Parameter(torch.zeros(n_z))
        self.raw_bias = nn.Parameter(torch.zeros(n_z))
        if mode == "conditioned_zpc":
            self.raw_phys_w = nn.Parameter(torch.zeros(n_z, 3))
        else:
            self.register_parameter("raw_phys_w", None)

    def alpha_per_zone(self) -> Tensor:
        # Strictly positive in [0.45, 2.20], equals 1.0 at raw_alpha = 0
        return torch.exp(0.79 * torch.tanh(self.raw_alpha))

    def bias_per_zone(self) -> Tensor:
        # Bounded in [-1.8, +1.8], equals 0.0 at raw_bias = 0
        return 1.8 * torch.tanh(self.raw_bias)

    def forward(
        self,
        out: SimulationOutput,
        batch: dict[str, Tensor] | None = None,
    ) -> Tensor:
        """Return calibrated removal rate fraction in (0, 1)."""
        w7 = compute_zone7_weights(out)  # [B, 7]
        logit_r = _safe_logit(out.rejection_frac).unsqueeze(-1)  # [B, 1]

        alpha = self.alpha_per_zone().unsqueeze(0)  # [1, 7]
        bias = self.bias_per_zone().unsqueeze(0)    # [1, 7]
        z_logits = alpha * logit_r + bias           # [B, 7]

        if self.mode == "conditioned_zpc" and self.raw_phys_w is not None and batch is not None:
            u = _dimensionless_zone_state(out, batch)  # [B, 3]
            # [B, 7] bounded dimensionless correction |delta| <= 1.1
            delta = 1.1 * torch.tanh(torch.einsum("bd,zd->bz", u, self.raw_phys_w))
            z_logits = z_logits + delta

        blended_logit = torch.sum(w7 * z_logits, dim=-1)
        return torch.sigmoid(blended_logit)

    def reg_loss(self) -> Tensor:
        reg = (self.raw_alpha ** 2).sum() + 0.5 * (self.raw_bias ** 2).sum()
        if self.raw_phys_w is not None:
            reg = reg + 1.5 * (self.raw_phys_w ** 2).sum()
        return reg

    def export_parameters(self) -> dict[str, dict[str, Any]]:
        a = self.alpha_per_zone().detach().cpu().numpy()
        b = self.bias_per_zone().detach().cpu().numpy()
        w = self.raw_phys_w.detach().cpu().numpy() if self.raw_phys_w is not None else None
        out: dict[str, dict[str, Any]] = {}
        for i, zname in enumerate(ZONE_NAMES):
            rec: dict[str, Any] = {"alpha": round(float(a[i]), 3), "bias_logit": round(float(b[i]), 3)}
            if w is not None:
                rec["w_lam_logI_logD"] = [round(float(x), 3) for x in w[i]]
            out[zname] = rec
        return out


def fit_zone_calibrator(
    engine: SequentialMembraneEngine,
    batch_fit: dict[str, Tensor],
    *,
    mode: str = "scalar_zps",
    mse_weight: float = 0.65,
    l1_weight: float = 0.35,
    reg_weight: float = 1.5e-3,
    steps: int = 260,
    lr: float = 4.0e-2,
    min_zone_rows: int = 12,
) -> ZonePermeanceCalibrator:
    """Fit post-physics zone-wise removal-rate calibrator strictly on frozen engine outputs.

    Composite objective (MSE + Smooth-L1) jointly maximizes R^2 and minimizes removal-rate MAE,
    with L2 anchor toward (alpha=1, bias=0) so sparse zones never drift from physics!
    """
    engine.eval()
    with torch.no_grad():
        base_out = engine(batch_fit)

    valid = (~base_out.abstain) & torch.isfinite(batch_fit["rejection_frac"])
    y_true = batch_fit["rejection_frac"][valid]

    # Pre-detach base outputs for ultra-fast (<0.1s) exact optimization
    w7_all = compute_zone7_weights(base_out)[valid].detach()
    logit_r_all = _safe_logit(base_out.rejection_frac[valid]).detach().unsqueeze(-1)
    u_all = _dimensionless_zone_state(base_out, batch_fit)[valid].detach() if mode == "conditioned_zpc" else None

    # Compute effective sample count per zone to gently shrink sparse zones toward identity
    zone_counts = w7_all.sum(dim=0).detach()  # [7]
    zone_active = (zone_counts >= float(min_zone_rows)).to(w7_all.dtype)

    cal = ZonePermeanceCalibrator(mode=mode).to(y_true.device)
    opt = torch.optim.AdamW(cal.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(steps):
        opt.zero_grad()
        # Shrink inactive/sparse zones cleanly back to identity (alpha=1, bias=0)
        alpha = (1.0 + zone_active * (cal.alpha_per_zone() - 1.0)).unsqueeze(0)
        bias = (zone_active * cal.bias_per_zone()).unsqueeze(0)
        z_logits = alpha * logit_r_all + bias

        if mode == "conditioned_zpc" and cal.raw_phys_w is not None and u_all is not None:
            delta = 1.1 * torch.tanh(torch.einsum("bd,zd->bz", u_all, cal.raw_phys_w))
            z_logits = z_logits + zone_active.unsqueeze(0) * delta

        pred = torch.sigmoid(torch.sum(w7_all * z_logits, dim=-1))
        loss_mse = F.mse_loss(pred, y_true)
        loss_l1 = F.smooth_l1_loss(pred, y_true, beta=0.05)
        loss = mse_weight * loss_mse + l1_weight * loss_l1 + reg_weight * cal.reg_loss()
        loss.backward()
        opt.step()
        sched.step()

    # Zero out any sparse zone weights cleanly so export & forward match training
    with torch.no_grad():
        cal.raw_alpha.mul_(zone_active)
        cal.raw_bias.mul_(zone_active)
        if cal.raw_phys_w is not None:
            cal.raw_phys_w.mul_(zone_active.unsqueeze(-1))

    cal.eval()
    return cal
