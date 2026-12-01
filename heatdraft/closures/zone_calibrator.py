"""Post-Physics Zone-Wise Removal-Rate (Permeance Log-Odds) & 20%-Band Calibrators (HeatDraft v2.2 / M6b).

Operates strictly AFTER the sequential physics engine + zone-specialized closures have been
learned, calibrating each physical transport zone's dimensionless solute-to-water permeance
ratio Psi = (1 - R) / R in exact log-odds space:

  1. Mode 'scalar_zps' (Zone-Wise Permeance Scaling — 2 bounded scalars per zone, 14 total):
       logit(R_cal) = sum_z w_z * [ alpha_z * logit(R_phys) + b_z ]
     where alpha_z in [0.45, 2.20] (> 0 strictly!) and b_z in [-1.8, +1.8].
  2. Mode 'conditioned_zpc' (Sign-Constrained Dimensionless Physical Calibration; fixes P-152):
       logit(R_cal) = sum_z w_z * [ alpha_z * logit(R_phys) + b_z + delta_z(lambda, log I, log D) ]
     with physically constrained signs: w_lambda >= 0 (never inverts size exclusion!),
     w_logI <= 0 for co-ion/PFAS screening, w_logI >= 0 for counter-ion suppression, and
     w_logI == 0 for neutral zones!
  3. MonotoneBandRemovalCalibrator (general n_bands >= 2, exact identity init, smooth softmax
     increments, strictly positive slope everywhere; fixes P-153).

IMPORTANT (P-149): Calibrators MUST be fitted on held-out out-of-fold / calibration predictions
(NEVER in-sample on compressed training-fold predictions!).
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
    """Map engine's 6 route weights (R1, R2, R3, R5, R6, R7) cleanly to 7 physical zones."""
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
    """Post-physics, zone-wise removal-rate calibrator in permeance log-odds space (P-152, P-160)."""

    # Physical sign mask for ionic strength log(I/10) per zone:
    # (Z1_RO:0, Z2_NF:0, Z3_CO:-1 screening, Z4_CI:+1 suppresses enrichment, Z5_ZW:0, Z6_PFAS:-1 screening, Z7:0)
    _LOG_I_SIGN: tuple[float, ...] = (0.0, 0.0, -1.0, +1.0, 0.0, -1.0, 0.0)

    def __init__(self, mode: str = "scalar_zps") -> None:
        super().__init__()
        if mode not in ("scalar_zps", "conditioned_zpc"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.mode = mode
        n_z = len(ZONE_NAMES)
        self.raw_alpha = nn.Parameter(torch.zeros(n_z))
        self.raw_bias = nn.Parameter(torch.zeros(n_z))
        self.register_buffer("_log_i_sign", torch.tensor(self._LOG_I_SIGN, dtype=torch.float32))
        if mode == "conditioned_zpc":
            # Init sign-constrained cols (lam, logI) at -6.0 (softplus(-6) ~ 0.0025 -> ~0) and logD at 0.0
            init_pw = torch.zeros(n_z, 3)
            init_pw[:, 0:2] = -6.0
            self.raw_phys_w = nn.Parameter(init_pw.clone())
            self.register_buffer("_init_phys_w", init_pw)
        else:
            self.register_parameter("raw_phys_w", None)
            self.register_buffer("_init_phys_w", None)

    def alpha_per_zone(self) -> Tensor:
        return torch.exp(0.79 * torch.tanh(self.raw_alpha))

    def bias_per_zone(self) -> Tensor:
        return 1.8 * torch.tanh(self.raw_bias)

    def constrained_phys_weights(self) -> Tensor | None:
        """Return physically sign-constrained [7, 3] weights for [lambda, logI, logD] (fixes P-152!).

        - w_lam >= 0 strictly via C^inf softplus (larger lambda never lowers rejection; non-zero grad everywhere!)
        - w_logI signed per zone (- for Z3_CO/Z6_PFAS, + for Z4_CI, 0 for neutral zones)
        - w_logD bounded in (-0.8, +0.8).
        """
        if self.raw_phys_w is None:
            return None
        w_lam = 0.8 * torch.tanh(F.softplus(self.raw_phys_w[:, 0]))
        w_i_mag = 0.8 * torch.tanh(F.softplus(self.raw_phys_w[:, 1]))
        w_i = self._log_i_sign.to(w_i_mag.dtype) * w_i_mag
        w_logd = 0.8 * torch.tanh(self.raw_phys_w[:, 2])
        return torch.stack([w_lam, w_i, w_logd], dim=-1)

    def forward(
        self,
        out: SimulationOutput,
        batch: dict[str, Tensor] | None = None,
    ) -> Tensor:
        """Return calibrated removal rate fraction in (0, 1)."""
        w7 = compute_zone7_weights(out)  # [B, 7]
        logit_r = _safe_logit(out.rejection_frac).unsqueeze(-1)  # [B, 1]

        alpha = self.alpha_per_zone().to(logit_r.dtype).unsqueeze(0)  # [1, 7]
        bias = self.bias_per_zone().to(logit_r.dtype).unsqueeze(0)    # [1, 7]
        z_logits = alpha * logit_r + bias                             # [B, 7]

        if self.mode == "conditioned_zpc":
            if batch is None:
                # Never silently degrade conditioned_zpc to scalar_zps! (fixes P-160!)
                raise ValueError("ZonePermeanceCalibrator(mode='conditioned_zpc') requires `batch` in forward().")
            phys_w = self.constrained_phys_weights()
            assert phys_w is not None
            u = _dimensionless_zone_state(out, batch).to(logit_r.dtype)  # [B, 3]
            delta = 0.8 * torch.tanh(torch.einsum("bd,zd->bz", u, phys_w.to(logit_r.dtype)))
            z_logits = z_logits + delta

        blended_logit = torch.sum(w7 * z_logits, dim=-1)
        return torch.sigmoid(blended_logit)

    def reg_loss(self, zone_active: Tensor | None = None) -> Tensor:
        mask = zone_active.to(self.raw_alpha.dtype) if zone_active is not None else torch.ones_like(self.raw_alpha)
        reg = (mask * (self.raw_alpha ** 2)).sum() + 0.5 * (mask * (self.raw_bias ** 2)).sum()
        if self.raw_phys_w is not None and self._init_phys_w is not None:
            diff_pw = self.raw_phys_w - self._init_phys_w.to(self.raw_phys_w.dtype)
            reg = reg + 1.5 * (mask.unsqueeze(-1) * (diff_pw ** 2)).sum()
        return reg

    def export_parameters(self) -> dict[str, dict[str, Any]]:
        a = self.alpha_per_zone().detach().cpu().numpy()
        b = self.bias_per_zone().detach().cpu().numpy()
        pw = self.constrained_phys_weights()
        w = pw.detach().cpu().numpy() if pw is not None else None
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
    seed: int = 42,
) -> ZonePermeanceCalibrator:
    """Fit post-physics zone-wise removal-rate calibrator strictly on frozen engine outputs (P-167, P-169)."""
    torch.manual_seed(seed)
    engine.eval()
    with torch.no_grad():
        base_out = engine(batch_fit)

    valid = (~base_out.abstain) & torch.isfinite(batch_fit["rejection_frac"])
    y_true = batch_fit["rejection_frac"][valid]
    if len(y_true) == 0:
        return ZonePermeanceCalibrator(mode=mode).to(device=y_true.device, dtype=y_true.dtype).eval()

    w7_all = compute_zone7_weights(base_out)[valid].detach()
    logit_r_all = _safe_logit(base_out.rejection_frac[valid]).detach().unsqueeze(-1)
    u_all = _dimensionless_zone_state(base_out, batch_fit)[valid].detach() if mode == "conditioned_zpc" else None

    zone_counts = w7_all.sum(dim=0).detach()  # [7]
    zone_active = (zone_counts >= float(min_zone_rows)).to(w7_all.dtype)

    cal = ZonePermeanceCalibrator(mode=mode).to(device=y_true.device, dtype=y_true.dtype)
    opt = torch.optim.AdamW(cal.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    for _ in range(steps):
        opt.zero_grad()
        alpha = (1.0 + zone_active * (cal.alpha_per_zone() - 1.0)).unsqueeze(0)
        bias = (zone_active * cal.bias_per_zone()).unsqueeze(0)
        z_logits = alpha * logit_r_all + bias

        if mode == "conditioned_zpc" and u_all is not None:
            phys_w = cal.constrained_phys_weights()
            assert phys_w is not None
            delta = 0.8 * torch.tanh(torch.einsum("bd,zd->bz", u_all, phys_w))
            z_logits = z_logits + zone_active.unsqueeze(0) * delta

        pred = torch.sigmoid(torch.sum(w7_all * z_logits, dim=-1))
        loss_mse = F.mse_loss(pred, y_true)
        loss_l1 = F.smooth_l1_loss(pred, y_true, beta=0.05)
        loss = mse_weight * loss_mse + l1_weight * loss_l1 + reg_weight * cal.reg_loss(zone_active)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        cal.raw_alpha.mul_(zone_active)
        cal.raw_bias.mul_(zone_active)
        if cal.raw_phys_w is not None and cal._init_phys_w is not None:
            za = zone_active.unsqueeze(-1)
            cal.raw_phys_w.copy_(za * cal.raw_phys_w + (1.0 - za) * cal._init_phys_w.to(cal.raw_phys_w.dtype))

    cal.eval()
    return cal


# ==============================================================================
# Equal 20%-Wide Removal-Rate Band Calibration (0-20%, 20-40%, 40-60%, 60-80%, 80-100%)
# ==============================================================================
REMOVAL_BANDS_20PCT: tuple[tuple[str, float, float], ...] = (
    ("0-20%", -100.0001, 20.0),    # Includes negative rejections (< 0%) so zero rows are silently dropped (P-167)
    ("20-40%", 20.0, 40.0),
    ("40-60%", 40.0, 60.0),
    ("60-80%", 60.0, 80.0),
    ("80-100%", 80.0, 100.0001),
)


class MonotoneBandRemovalCalibrator(nn.Module):
    """Strictly monotonic N-band piecewise removal-rate calibrator (fixes P-153 & P-169).

    Supports any `n_bands >= 2` (default 5 -> equal 20%-wide bands [0-20, ..., 80-100]%):
      - Exact identity initialization (|R_cal - R_phys| < 1e-5 at epoch 0)
      - Smooth softmax increments (zero d_raw.sum() clamp discontinuity!)
      - Minimum band slope >= 0.20 * avail >= 0.12 (strictly positive everywhere!)
      - `.sum()` L2 regularization (consistent across per_zone=True and per_zone=False!).
    """

    def __init__(self, per_zone: bool = True, n_bands: int = 5) -> None:
        super().__init__()
        if n_bands < 2:
            raise ValueError(f"n_bands must be >= 2, got {n_bands}")
        self.per_zone = bool(per_zone)
        self.n_bands = int(n_bands)
        n_curves = len(ZONE_NAMES) if self.per_zone else 1
        # Parameterize [r_low_logit, d_1..d_n_bands logits, r_slack_logit] dynamically for any n_bands!
        # At -12.0, sigmoid(-12) = 6.1e-6 -> r_low ~ 1.5e-6, r_slack ~ 9e-7, d_i = 1/n_bands -> exact identity!
        init_logits = torch.tensor([-12.0] + [0.0] * self.n_bands + [-12.0], dtype=torch.float32)
        self.raw_logits = nn.Parameter(init_logits.unsqueeze(0).repeat(n_curves, 1))
        self.register_buffer("_init_logits", init_logits.unsqueeze(0).clone())

    def _band_increments(self) -> tuple[Tensor, Tensor]:
        """Return (r_low [C, 1], deltas [C, n_bands]) strictly positive with r_low + sum(deltas) <= 1."""
        r_low = 0.25 * torch.sigmoid(self.raw_logits[:, 0:1])       # lower anchor in (0, 0.25)
        r_slack = 0.15 * torch.sigmoid(self.raw_logits[:, -1:])     # upper slack in (0, 0.15)
        avail = 1.0 - r_low - r_slack                               # strictly in (0.60, 1.0)
        # Smooth softmax over the n_bands increments (sums to 1.0 identically, zero clamp kink!)
        d_norm = F.softmax(self.raw_logits[:, 1 : 1 + self.n_bands], dim=-1)
        # Floor each band increment at 0.20 * avail / n_bands -> minimum slope = 0.20 * avail >= 0.12 > 0!
        deltas = avail * (0.20 * (1.0 / self.n_bands) + 0.80 * d_norm)
        return r_low, deltas

    def _eval_curves(self, r_phys: Tensor) -> Tensor:
        """Evaluate all C curves at r_phys [B] -> [B, C]."""
        r_low, deltas = self._band_increments()
        r_low = r_low.to(r_phys.dtype)
        deltas = deltas.to(r_phys.dtype)
        width = 1.0 / self.n_bands
        starts = torch.arange(self.n_bands, device=r_phys.device, dtype=r_phys.dtype) * width
        phi = torch.clamp((r_phys.unsqueeze(-1) - starts.unsqueeze(0)) / width, min=0.0, max=1.0)
        return torch.clamp(r_low.T + torch.matmul(phi, deltas.T), min=0.0, max=1.0)

    def forward(self, out: SimulationOutput, batch: dict[str, Tensor] | None = None) -> Tensor:
        curves = self._eval_curves(out.rejection_frac)
        if self.per_zone:
            w7 = compute_zone7_weights(out).to(curves.dtype)
            return torch.clamp(torch.sum(w7 * curves, dim=-1), min=0.0, max=1.0)
        return curves[:, 0]

    def reg_loss(self, zone_active: Tensor | None = None) -> Tensor:
        diff2 = (self.raw_logits - self._init_logits.to(self.raw_logits.dtype)) ** 2
        if self.per_zone and zone_active is not None:
            return (zone_active.to(diff2.dtype).unsqueeze(-1) * diff2).sum()
        return diff2.sum()

    def export_knot_table(self) -> dict[str, list[float]]:
        """Export calibrated output (%) at knots [0, 100/n_bands, ..., 100]% for interpretability."""
        knots = torch.linspace(0.0, 1.0, self.n_bands + 1, device=self.raw_logits.device, dtype=self.raw_logits.dtype)
        with torch.no_grad():
            vals = (100.0 * self._eval_curves(knots)).cpu().numpy()
        names = list(ZONE_NAMES) if self.per_zone else ["GLOBAL"]
        return {name: [round(float(vals[k, i]), 1) for k in range(self.n_bands + 1)] for i, name in enumerate(names)}


def fit_monotone_band_calibrator(
    engine: SequentialMembraneEngine,
    batch_fit: dict[str, Tensor],
    *,
    per_zone: bool = True,
    n_bands: int = 5,
    mse_weight: float = 0.70,
    l1_weight: float = 0.30,
    reg_weight: float = 1.0e-3,
    steps: int = 300,
    lr: float = 5.0e-2,
    min_zone_rows: int = 20,
    seed: int = 42,
) -> MonotoneBandRemovalCalibrator:
    """Fit N-band strictly monotonic piecewise removal-rate calibrator on frozen physics (P-153, P-167, P-169)."""
    torch.manual_seed(seed)
    engine.eval()
    with torch.no_grad():
        base_out = engine(batch_fit)

    valid = (~base_out.abstain) & torch.isfinite(batch_fit["rejection_frac"])
    y_true = batch_fit["rejection_frac"][valid]
    if len(y_true) == 0:
        return MonotoneBandRemovalCalibrator(per_zone=per_zone, n_bands=n_bands).to(
            device=y_true.device, dtype=y_true.dtype
        ).eval()

    r_phys = base_out.rejection_frac[valid].detach()
    w7 = compute_zone7_weights(base_out)[valid].detach()

    cal = MonotoneBandRemovalCalibrator(per_zone=per_zone, n_bands=n_bands).to(
        device=y_true.device, dtype=y_true.dtype
    )
    zone_active = (w7.sum(dim=0) >= float(min_zone_rows)).to(y_true.dtype) if per_zone else None

    opt = torch.optim.AdamW(cal.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    for _ in range(steps):
        opt.zero_grad()
        curves = cal._eval_curves(r_phys)
        if per_zone and zone_active is not None:
            curves = zone_active.unsqueeze(0) * curves + (1.0 - zone_active.unsqueeze(0)) * r_phys.unsqueeze(-1)
            pred = torch.sum(w7 * curves, dim=-1)
        else:
            pred = curves[:, 0]

        loss = (
            mse_weight * F.mse_loss(pred, y_true)
            + l1_weight * F.smooth_l1_loss(pred, y_true, beta=0.05)
            + reg_weight * cal.reg_loss(zone_active)
        )
        loss.backward()
        opt.step()
        sched.step()

    if per_zone and zone_active is not None:
        with torch.no_grad():
            for z_i in range(len(ZONE_NAMES)):
                if zone_active[z_i].item() < 0.5:
                    cal.raw_logits[z_i].copy_(cal._init_logits[0].to(cal.raw_logits.dtype))

    cal.eval()
    return cal


def compute_20pct_band_diagnostics(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute surgical 5-band (<=20%, 20-40%, 40-60%, 60-80%, 80-100%) error diagnostics (fixes P-167)."""
    yt_in = np.asarray(y_true_pct, dtype=np.float64).ravel()
    yp_in = np.asarray(y_pred_pct, dtype=np.float64).ravel()
    m_fin = np.isfinite(yt_in) & np.isfinite(yp_in)
    yt = yt_in[m_fin]
    yp = yp_in[m_fin]
    out: dict[str, dict[str, Any]] = {}
    for label, lo, hi in REMOVAL_BANDS_20PCT:
        m = (yt >= lo) & (yt < hi)
        n = int(np.sum(m))
        if n == 0:
            out[label] = {
                "n": 0, "mae": None, "bias": None, "rmse": None,
                "within_10pp": None, "within_20pp": None, "mean_true": None, "mean_pred": None,
            }
            continue
        err = yp[m] - yt[m]
        abs_e = np.abs(err)
        out[label] = {
            "n": n,
            "mae": round(float(np.mean(abs_e)), 2),
            "bias": round(float(np.mean(err)), 2),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "within_10pp": round(float(100.0 * np.mean(abs_e <= 10.0)), 1),
            "within_20pp": round(float(100.0 * np.mean(abs_e <= 20.0)), 1),
            "mean_true": round(float(np.mean(yt[m])), 1),
            "mean_pred": round(float(np.mean(yp[m])), 1),
        }
    return out
