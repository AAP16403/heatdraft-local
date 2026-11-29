"""Staged Zone-Wise Gate-Conditioned Trainer for HeatDraft v2.1 / M6.

Implements genuine 3-phase physics-preserving optimization:
  Phase 1: Zone-balanced + gate-exactness-weighted warm-start of shared membrane invariants
           (#1A pore geometry, #5C defect floor, #4 Sherwood) and all zone experts.
  Phase 2: Isolated per-zone constitutive expert refinement — freezes shared membrane invariants
           (guaranteeing membrane r_p and p_defect stay consistent across all zones!) and optimizes
           each zone expert strictly on rows physically routed to that zone (zero cross-zone
           gradient interference!).
  Phase 3: Low-LR joint co-adaptation polish to harmonize smooth transitions between zones.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from heatdraft.closures.zone_closures import ZoneSpecializedClosures
from heatdraft.engine import ZONE_NAMES, SequentialMembraneEngine, dataframe_to_batch
from heatdraft.routing.router import RegimeRouter

# Map ledger zone_id (0..6) -> ZoneSpecializedClosures expert key
_ZONE_ID_TO_EXPERT: dict[int, str] = {
    0: "Z1_RO",
    1: "Z2_NF",
    2: "Z3_CO",
    3: "Z4_CI",
    4: "Z5_ZW",
    5: "Z6_PFAS",
}


def compute_gate_confidence_weights(df: pd.DataFrame) -> np.ndarray:
    """Compute academic gate-exactness confidence weight per row (never uses target!).

    Rows with real measured T, I, J_w, zeta, and verified crossflow velocity u carry higher
    physical information for constitutive closure identification than missing-input rows.
    """
    n = len(df)
    w = np.ones(n, dtype=np.float32)

    if "temperature_source" in df.columns:
        w += 0.20 * (df["temperature_source"].astype(str).str.lower() == "measured").to_numpy(dtype=np.float32)
    if "ionic_strength_source" in df.columns:
        w += 0.30 * (df["ionic_strength_source"].astype(str).str.lower() == "measured").to_numpy(dtype=np.float32)
    if "flux_measured_m_s" in df.columns:
        w += 0.25 * np.isfinite(pd.to_numeric(df["flux_measured_m_s"], errors="coerce").to_numpy(dtype=np.float64)).astype(np.float32)
    if "crossflow_u_source" in df.columns:
        w += 0.20 * (df["crossflow_u_source"].astype(str).str.lower() == "measured").to_numpy(dtype=np.float32)
    if "zeta_mV" in df.columns:
        w += 0.15 * np.isfinite(pd.to_numeric(df["zeta_mV"], errors="coerce").to_numpy(dtype=np.float64)).astype(np.float32)
    if "divalent_cation_mol_m3" in df.columns:
        ca = pd.to_numeric(df["divalent_cation_mol_m3"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        w += 0.20 * (ca > 0.05).astype(np.float32)

    return w / float(np.mean(w))


def compute_zone_balanced_weights(zone_ids: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Damped inverse-frequency zone balancing so rare zones (Z1, Z2, Z4, Z5) aren't drowned out."""
    counts = np.bincount(zone_ids, minlength=len(ZONE_NAMES)).astype(np.float64)
    w = np.ones(len(zone_ids), dtype=np.float64)
    for z in range(len(ZONE_NAMES)):
        if counts[z] > 0:
            w[zone_ids == z] = counts[z] ** (-alpha)
    w = w / np.mean(w)
    return np.clip(w, 0.35, 3.5).astype(np.float32)


def _slice_batch(batch: dict[str, Tensor], idx: Tensor) -> dict[str, Tensor]:
    return {k: v[idx] for k, v in batch.items()}


def train_zone_specialized_engine(
    df_train: pd.DataFrame,
    *,
    staged: bool = True,
    enable_dual_pathway_nf: bool = True,
    abraham_dropout_p: float = 0.50,
    use_gate_weights: bool = True,
    use_zone_balance: bool = True,
    hidden_dim: int = 16,
    dropout: float = 0.15,
    epochs_p1: int = 80,
    epochs_p2: int = 55,
    epochs_p3: int = 25,
    lr: float = 2.0e-2,
    prior_reg_weight: float = 1.5e-4,
    seed: int = 42,
    device: str = "cpu",
) -> SequentialMembraneEngine:
    """Train HeatDraft v2.1 Zone-Specialized Physics Engine."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    closures = ZoneSpecializedClosures(
        hidden_dim=hidden_dim,
        dropout=dropout,
        abraham_dropout_p=abraham_dropout_p,
        enable_dual_pathway_nf=enable_dual_pathway_nf,
    ).to(device)
    router = RegimeRouter(learnable_sharpness=False).to(device)
    engine = SequentialMembraneEngine(closures=closures, router=router).to(device)

    batch = dataframe_to_batch(df_train, device=device)
    valid = (~batch["is_tier_t3"]) & batch["identity_valid"] & torch.isfinite(batch["rejection_frac"])
    idx_valid = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    batch = _slice_batch(batch, idx_valid)
    y_true = batch["rejection_frac"]

    # Determine physical zone assignments at pure-physics initialization (zero target leakage!)
    engine.eval()
    with torch.no_grad():
        init_out = engine(batch)
        zone_ids_np = init_out.ledger["zone_id"].cpu().numpy()

    df_valid = df_train.iloc[idx_valid.cpu().numpy()].reset_index(drop=True)
    w_gate = compute_gate_confidence_weights(df_valid) if use_gate_weights else np.ones(len(df_valid), dtype=np.float32)
    w_zone = compute_zone_balanced_weights(zone_ids_np) if use_zone_balance else np.ones(len(df_valid), dtype=np.float32)
    w_joint = torch.tensor((w_gate * w_zone) / float(np.mean(w_gate * w_zone)), device=device, dtype=torch.float32)
    w_gate_t = torch.tensor(w_gate, device=device, dtype=torch.float32)

    # ---------------------------------------------------------------- Phase 1: Joint Warm-Start
    total_joint_epochs = epochs_p1 if staged else (epochs_p1 + epochs_p2)
    opt_p1 = torch.optim.AdamW(closures.parameters(), lr=lr, weight_decay=5e-4)
    sched_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p1, T_max=total_joint_epochs, eta_min=lr * 0.08)

    engine.train()
    for _ in range(total_joint_epochs):
        opt_p1.zero_grad()
        out = engine(batch)
        err = F.smooth_l1_loss(out.rejection_frac, y_true, beta=0.07, reduction="none")
        loss = (w_joint * err).mean() + prior_reg_weight * closures.prior_regularization()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(closures.parameters(), 2.0)
        opt_p1.step()
        sched_p1.step()

    if not staged:
        engine.eval()
        return engine

    # ---------------------------------------------------------------- Phase 2: Isolated Zone Expert Refinement
    # Re-evaluate physical zones after warm-start (still purely physical routing, zero target leakage)
    engine.eval()
    with torch.no_grad():
        mid_zones = engine(batch).ledger["zone_id"].cpu().numpy()

    # Freeze shared membrane invariants (#1A, #5C, #4) so membrane pore radius & defect floor remain consistent!
    for p in closures.parameters():
        p.requires_grad_(False)

    for z_id, z_key in _ZONE_ID_TO_EXPERT.items():
        z_mask = np.where(mid_zones == z_id)[0]
        if len(z_mask) < 15:
            continue
        z_idx = torch.tensor(z_mask, device=device, dtype=torch.long)
        sub_batch = _slice_batch(batch, z_idx)
        sub_y = y_true[z_idx]
        sub_w = w_gate_t[z_idx]
        sub_w = sub_w / torch.clamp(sub_w.mean(), min=1e-6)

        z_params = closures.zone_expert_parameters(z_key)
        for p in z_params:
            p.requires_grad_(True)

        opt_z = torch.optim.AdamW(z_params, lr=lr * 0.65, weight_decay=6e-4)
        sched_z = torch.optim.lr_scheduler.CosineAnnealingLR(opt_z, T_max=epochs_p2, eta_min=lr * 0.05)

        engine.train()
        for _ in range(epochs_p2):
            opt_z.zero_grad()
            out_z = engine(sub_batch)
            err_z = F.smooth_l1_loss(out_z.rejection_frac, sub_y, beta=0.06, reduction="none")
            loss_z = (sub_w * err_z).mean() + (prior_reg_weight * 1.2) * closures.prior_regularization(z_params)
            loss_z.backward()
            torch.nn.utils.clip_grad_norm_(z_params, 2.0)
            opt_z.step()
            sched_z.step()

        for p in z_params:
            p.requires_grad_(False)

    # ---------------------------------------------------------------- Phase 3: Low-LR Co-Adaptation Polish
    for p in closures.parameters():
        p.requires_grad_(True)

    opt_p3 = torch.optim.AdamW(closures.parameters(), lr=lr * 0.22, weight_decay=5e-4)
    sched_p3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p3, T_max=epochs_p3, eta_min=lr * 0.02)

    engine.train()
    for _ in range(epochs_p3):
        opt_p3.zero_grad()
        out = engine(batch)
        err = F.smooth_l1_loss(out.rejection_frac, y_true, beta=0.07, reduction="none")
        loss = (w_joint * err).mean() + prior_reg_weight * closures.prior_regularization()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(closures.parameters(), 2.0)
        opt_p3.step()
        sched_p3.step()

    engine.eval()
    return engine


def evaluate_by_zone(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    zone_ids: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute crisp zone-by-zone (Z1-Z7) MAE, bias, within-10/20pp, and R2 breakdown."""
    out: dict[str, dict[str, Any]] = {}
    for zid, zname in enumerate(ZONE_NAMES):
        m = (zone_ids == zid) & np.isfinite(y_true_pct) & np.isfinite(y_pred_pct)
        n = int(np.sum(m))
        if n == 0:
            continue
        yt = y_true_pct[m]
        yp = y_pred_pct[m]
        err = yp - yt
        mae = float(np.mean(np.abs(err)))
        bias = float(np.mean(err))
        w10 = float(100.0 * np.mean(np.abs(err) <= 10.0))
        w20 = float(100.0 * np.mean(np.abs(err) <= 20.0))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-6 else float("nan")
        out[zname] = {
            "n": n,
            "mae": round(mae, 2),
            "bias": round(bias, 2),
            "within_10pp": round(w10, 1),
            "within_20pp": round(w20, 1),
            "r2": round(r2, 3) if np.isfinite(r2) else None,
        }
    return out


def calibrate_zone_conformal(
    y_cal_pct: np.ndarray,
    pred_cal_pct: np.ndarray,
    zone_cal: np.ndarray,
    alpha: float = 0.20,
    min_zone_n: int = 15,
) -> dict[str, Any]:
    """Per-zone split conformal calibration (tighter, honest intervals per physical zone)."""
    res = np.abs(y_cal_pct - pred_cal_pct)
    global_q = float(np.quantile(res, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(len(res), 1)))))
    zone_q: dict[str, float] = {}
    for zid, zname in enumerate(ZONE_NAMES):
        m = zone_cal == zid
        if int(np.sum(m)) >= min_zone_n:
            r_z = res[m]
            lvl = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / len(r_z)))
            zone_q[zname] = round(float(np.quantile(r_z, lvl)), 2)
        else:
            zone_q[zname] = round(global_q, 2)
    return {"alpha": alpha, "global_half_width_pp": round(global_q, 2), "per_zone_half_width_pp": zone_q}


def evaluate_zone_conformal(
    y_test_pct: np.ndarray,
    pred_test_pct: np.ndarray,
    zone_test: np.ndarray,
    cal: dict[str, Any],
) -> dict[str, Any]:
    z_hw = cal["per_zone_half_width_pp"]
    hws = np.array([z_hw[ZONE_NAMES[int(z)]] for z in zone_test], dtype=np.float64)
    covered = np.abs(y_test_pct - pred_test_pct) <= hws
    per_zone_cov: dict[str, dict[str, Any]] = {}
    for zid, zname in enumerate(ZONE_NAMES):
        m = zone_test == zid
        if int(np.sum(m)) > 0:
            per_zone_cov[zname] = {
                "n": int(np.sum(m)),
                "half_width_pp": z_hw[zname],
                "empirical_coverage_pct": round(float(100.0 * np.mean(covered[m])), 1),
            }
    return {
        "nominal_coverage_pct": round(100.0 * (1.0 - cal["alpha"]), 1),
        "empirical_coverage_pct": round(float(100.0 * np.mean(covered)), 1),
        "mean_half_width_pp": round(float(np.mean(hws)), 2),
        "per_zone": per_zone_cov,
    }
