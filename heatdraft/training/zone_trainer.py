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

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch import Tensor

from heatdraft.closures.zone_closures import ZoneSpecializedClosures
from heatdraft.engine import ZONE_NAMES, SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.conformal import split_conformal_quantile
from heatdraft.eval.metrics import cv_group_labels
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
    if n == 0:
        return np.ones(0, dtype=np.float32)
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
    z_arr = np.asarray(zone_ids)
    if len(z_arr) == 0:
        return np.ones(0, dtype=np.float32)
    z_int = z_arr.astype(int)
    valid_z = (z_int >= 0) & (z_int < len(ZONE_NAMES))
    if not np.any(valid_z):
        return np.ones(len(z_arr), dtype=np.float32)
    counts = np.bincount(z_int[valid_z], minlength=len(ZONE_NAMES)).astype(np.float64)
    w = np.ones(len(z_arr), dtype=np.float64)
    for z in range(len(ZONE_NAMES)):
        if counts[z] > 0:
            w[z_int == z] = counts[z] ** (-alpha)
    w[valid_z] = w[valid_z] / float(np.mean(w[valid_z]))
    w[valid_z] = np.clip(w[valid_z], 0.35, 3.5)
    return w.astype(np.float32)


def compute_5band_weights(y_frac: np.ndarray, gamma: float = 0.55) -> np.ndarray:
    """Strictly training-fold-only inverse-frequency weights across all 5 equal 20% removal bands.

    Prevents the 65-83% majority in 80-100% from drowning out 0-20%, 20-40%, and 40-60%.
    Never touched at validation/test time (standard cost-sensitive imbalanced regression).
    """
    y_arr = np.asarray(y_frac, dtype=np.float64)
    if gamma <= 0.0 or len(y_arr) == 0:
        return np.ones(len(y_arr), dtype=np.float32)
    finite = np.isfinite(y_arr)
    if not np.any(finite):
        return np.ones(len(y_arr), dtype=np.float32)
    bins = np.full(len(y_arr), -1, dtype=int)
    bins[finite] = np.clip(np.floor(y_arr[finite] * 5.0).astype(int), 0, 4)
    counts = np.bincount(bins[finite], minlength=5).astype(np.float64)
    w = np.ones(len(y_arr), dtype=np.float64)
    for b in range(5):
        if counts[b] > 0:
            w[bins == b] = counts[b] ** (-gamma)
    w[finite] = w[finite] / float(np.mean(w[finite]))
    w[finite] = np.clip(w[finite], 0.25, 5.5)
    return w.astype(np.float32)


def _slice_batch(batch: dict[str, Tensor], idx: Tensor) -> dict[str, Tensor]:
    return {k: v[idx] for k, v in batch.items()}


def _composite_loss(pred: Tensor, target: Tensor, weights: Tensor, mse_blend: float = 0.30) -> Tensor:
    l_huber = F.smooth_l1_loss(pred, target, beta=0.06, reduction="none")
    if mse_blend <= 0.0:
        return (weights * l_huber).mean()
    l_mse = (pred - target) ** 2
    return (weights * ((1.0 - mse_blend) * l_huber + mse_blend * l_mse)).mean()


def _validation_loss(
    engine: SequentialMembraneEngine,
    batch: dict[str, Tensor],
    weights: Tensor,
    mse_blend: float,
) -> float:
    engine.eval()
    with torch.no_grad():
        out = engine(batch)
        return _composite_loss(out.rejection_frac, batch["rejection_frac"], weights, mse_blend).item()


def train_zone_specialized_engine(
    df_train: pd.DataFrame,
    *,
    staged: bool = True,
    enable_dual_pathway_nf: bool = True,
    abraham_dropout_p: float = 0.50,
    use_gate_weights: bool = True,
    use_zone_balance: bool = True,
    band_balance_gamma: float = 0.0,
    val_early_stop: bool = False,
    val_group_col: str = "reference",
    mse_blend: float = 0.30,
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
    """Train HeatDraft v2.3 Zone-Specialized Physics Engine with optional per-zone early stopping."""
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

    full_batch = dataframe_to_batch(df_train, device=device)
    valid = (~full_batch["is_tier_t3"]) & full_batch["identity_valid"] & torch.isfinite(full_batch["rejection_frac"])
    idx_valid = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    full_batch = _slice_batch(full_batch, idx_valid)
    df_valid = df_train.iloc[idx_valid.cpu().numpy()].reset_index(drop=True)

    # Optional leak-free internal group split for early stopping inside Phase 1, Phase 2 (per zone), & Phase 3
    use_es = False
    if val_early_stop and len(df_valid) >= 120:
        groups = cv_group_labels(df_valid, val_group_col)
        if len(np.unique(groups)) < 2:
            raise ValueError(f"Early stopping requires at least two groups in {val_group_col!r}")
        gss = GroupShuffleSplit(n_splits=1, test_size=0.16, random_state=seed)
        sub_tr, sub_va = next(gss.split(np.arange(len(df_valid)), groups=groups))
        batch = _slice_batch(full_batch, torch.tensor(sub_tr, device=device, dtype=torch.long))
        val_batch = _slice_batch(full_batch, torch.tensor(sub_va, device=device, dtype=torch.long))
        df_fit = df_valid.iloc[sub_tr].reset_index(drop=True)
        use_es = True
    else:
        batch, val_batch, df_fit = full_batch, None, df_valid

    y_true = batch["rejection_frac"]

    # Determine physical zone assignments at pure-physics initialization (zero target leakage!)
    engine.eval()
    with torch.no_grad():
        init_out = engine(batch)
        zone_ids_np = init_out.ledger["zone_id"].cpu().numpy()

    w_gate = compute_gate_confidence_weights(df_fit) if use_gate_weights else np.ones(len(df_fit), dtype=np.float32)
    w_zone = compute_zone_balanced_weights(zone_ids_np) if use_zone_balance else np.ones(len(df_fit), dtype=np.float32)
    w_band = compute_5band_weights(y_true.cpu().numpy(), gamma=band_balance_gamma)
    w_raw = w_gate * w_zone * w_band
    w_joint = torch.tensor(w_raw / float(np.mean(w_raw)), device=device, dtype=torch.float32)
    w_gate_band = w_gate * w_band
    w_gate_t = torch.tensor(w_gate_band / float(np.mean(w_gate_band)), device=device, dtype=torch.float32)
    w_val_t = (
        torch.tensor(compute_5band_weights(val_batch["rejection_frac"].cpu().numpy(), gamma=band_balance_gamma * 0.6), device=device, dtype=torch.float32)
        if (use_es and val_batch is not None)
        else None
    )

    # ---------------------------------------------------------------- Phase 1: Joint Warm-Start
    total_joint_epochs = epochs_p1 if staged else (epochs_p1 + epochs_p2 + epochs_p3)
    opt_p1 = torch.optim.AdamW(closures.parameters(), lr=lr, weight_decay=5e-4)
    sched_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p1, T_max=max(total_joint_epochs, 1), eta_min=lr * 0.08)

    best_p1_val = float("inf")
    best_p1_state = copy.deepcopy(closures.state_dict()) if use_es else None
    if use_es and val_batch is not None:
        best_p1_val = _validation_loss(engine, val_batch, w_val_t, mse_blend)

    for ep in range(total_joint_epochs):
        engine.train()
        opt_p1.zero_grad()
        out = engine(batch)
        loss = _composite_loss(out.rejection_frac, y_true, w_joint, mse_blend=mse_blend) + prior_reg_weight * closures.prior_regularization()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(closures.parameters(), 2.0)
        opt_p1.step()
        sched_p1.step()

        if use_es and val_batch is not None and ((ep + 1) % 5 == 0 or ep == total_joint_epochs - 1):
            vloss = _validation_loss(engine, val_batch, w_val_t, mse_blend)
            if vloss < best_p1_val:
                best_p1_val = vloss
                best_p1_state = copy.deepcopy(closures.state_dict())

    if use_es and best_p1_state is not None:
        closures.load_state_dict(best_p1_state)

    if not staged:
        engine.eval()
        return engine

    # ---------------------------------------------------------------- Phase 2: Validated Isolated Zone Expert Refinement
    engine.eval()
    with torch.no_grad():
        mid_zones = engine(batch).ledger["zone_id"].cpu().numpy()
        val_zones = engine(val_batch).ledger["zone_id"].cpu().numpy() if (use_es and val_batch is not None) else None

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

        sub_val_batch = sub_val_weights = None
        if val_batch is not None and val_zones is not None and w_val_t is not None:
            zv_mask = np.where(val_zones == z_id)[0]
            if len(zv_mask) >= 6:
                val_idx = torch.tensor(zv_mask, device=device, dtype=torch.long)
                sub_val_batch = _slice_batch(val_batch, val_idx)
                sub_val_weights = w_val_t[val_idx]

        z_params = closures.zone_expert_parameters(z_key)
        for p in z_params:
            p.requires_grad_(True)

        # Save pre-Phase-2 zone weights so Phase 2 ONLY commits if it improves zone validation!
        best_z_state = [p.detach().clone() for p in z_params]
        best_z_val = float("inf")
        if sub_val_batch is not None:
            best_z_val = _validation_loss(engine, sub_val_batch, sub_val_weights, mse_blend)

        opt_z = torch.optim.AdamW(z_params, lr=lr * 0.65, weight_decay=6e-4)
        sched_z = torch.optim.lr_scheduler.CosineAnnealingLR(opt_z, T_max=max(epochs_p2, 1), eta_min=lr * 0.05)

        for ep in range(epochs_p2):
            engine.train()
            opt_z.zero_grad()
            out_z = engine(sub_batch)
            loss_z = _composite_loss(out_z.rejection_frac, sub_y, sub_w, mse_blend=mse_blend) + (prior_reg_weight * 1.2) * closures.prior_regularization(z_params)
            loss_z.backward()
            torch.nn.utils.clip_grad_norm_(z_params, 2.0)
            opt_z.step()
            sched_z.step()

            if sub_val_batch is not None and ((ep + 1) % 5 == 0 or ep == epochs_p2 - 1):
                vz = _validation_loss(engine, sub_val_batch, sub_val_weights, mse_blend)
                if vz < best_z_val:
                    best_z_val = vz
                    best_z_state = [p.detach().clone() for p in z_params]

        if sub_val_batch is not None:
            with torch.no_grad():
                for p, s in zip(z_params, best_z_state):
                    p.copy_(s)

        for p in z_params:
            p.requires_grad_(False)

    # ---------------------------------------------------------------- Phase 3: Low-LR Co-Adaptation Polish
    for p in closures.parameters():
        p.requires_grad_(True)

    best_p3_val = float("inf")
    best_p3_state = copy.deepcopy(closures.state_dict()) if use_es else None
    if use_es and val_batch is not None:
        best_p3_val = _validation_loss(engine, val_batch, w_val_t, mse_blend)

    opt_p3 = torch.optim.AdamW(closures.parameters(), lr=lr * 0.22, weight_decay=5e-4)
    sched_p3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p3, T_max=max(epochs_p3, 1), eta_min=lr * 0.02)

    for ep in range(epochs_p3):
        engine.train()
        opt_p3.zero_grad()
        out = engine(batch)
        loss = _composite_loss(out.rejection_frac, y_true, w_joint, mse_blend=mse_blend) + prior_reg_weight * closures.prior_regularization()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(closures.parameters(), 2.0)
        opt_p3.step()
        sched_p3.step()

        if use_es and val_batch is not None and ((ep + 1) % 5 == 0 or ep == epochs_p3 - 1):
            vloss = _validation_loss(engine, val_batch, w_val_t, mse_blend)
            if vloss < best_p3_val:
                best_p3_val = vloss
                best_p3_state = copy.deepcopy(closures.state_dict())

    if use_es and best_p3_state is not None:
        closures.load_state_dict(best_p3_state)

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
    """Calibrate on held-out residuals and retain the exact fitted radii."""
    if min_zone_n < 1:
        raise ValueError("min_zone_n must be positive")
    if y_cal_pct.shape != pred_cal_pct.shape or y_cal_pct.shape != zone_cal.shape or y_cal_pct.ndim != 1:
        raise ValueError("Calibration targets, predictions and zone IDs must be aligned 1-D arrays")

    valid = np.isfinite(y_cal_pct) & np.isfinite(pred_cal_pct)
    res = np.abs(y_cal_pct[valid] - pred_cal_pct[valid])
    zone_cal = zone_cal[valid]
    # Both the observed and predicted rejection can span [-100, 100] percent.
    full_range = 200.0
    global_q = split_conformal_quantile(res, alpha, fallback=full_range)
    zone_q: dict[str, float] = {}
    for zid, zname in enumerate(ZONE_NAMES):
        zone_res = res[zone_cal == zid]
        q = split_conformal_quantile(zone_res, alpha, fallback=full_range)
        # The pooled radius can widen a thin zone's interval while preserving its own residual rank.
        zone_q[zname] = max(q, global_q) if len(zone_res) < min_zone_n else q
    return {"alpha": alpha, "global_half_width_pp": global_q, "per_zone_half_width_pp": zone_q}


def evaluate_zone_conformal(
    y_test_pct: np.ndarray,
    pred_test_pct: np.ndarray,
    zone_test: np.ndarray,
    cal: dict[str, Any],
) -> dict[str, Any]:
    y_arr = np.asarray(y_test_pct, dtype=np.float64)
    p_arr = np.asarray(pred_test_pct, dtype=np.float64)
    z_arr = np.asarray(zone_test)
    if y_arr.shape != p_arr.shape or y_arr.shape != z_arr.shape or y_arr.ndim != 1:
        raise ValueError("Test targets, predictions and zone IDs must be aligned 1-D arrays")
    valid = np.isfinite(y_arr) & np.isfinite(p_arr)
    y_arr, p_arr, z_arr = y_arr[valid], p_arr[valid], z_arr[valid]
    if len(y_arr) == 0:
        return {
            "n": 0,
            "nominal_coverage_pct": round(100.0 * (1.0 - cal["alpha"]), 1),
            "empirical_coverage_pct": None,
            "mean_half_width_pp": None,
            "per_zone": {},
        }
    z_int = z_arr.astype(int)
    if np.any((z_int < 0) | (z_int >= len(ZONE_NAMES))):
        raise ValueError(f"zone_test contains out-of-range zone IDs outside [0, {len(ZONE_NAMES) - 1}]")
    z_hw = cal["per_zone_half_width_pp"]
    hws = np.array([z_hw[ZONE_NAMES[int(z)]] for z in z_int], dtype=np.float64)
    covered = np.abs(y_arr - p_arr) <= hws
    per_zone_cov: dict[str, dict[str, Any]] = {}
    for zid, zname in enumerate(ZONE_NAMES):
        m = z_int == zid
        if int(np.sum(m)) > 0:
            per_zone_cov[zname] = {
                "n": int(np.sum(m)),
                "half_width_pp": z_hw[zname],
                "empirical_coverage_pct": round(float(100.0 * np.mean(covered[m])), 1),
            }
    return {
        "n": int(len(y_arr)),
        "nominal_coverage_pct": round(100.0 * (1.0 - cal["alpha"]), 1),
        "empirical_coverage_pct": round(float(100.0 * np.mean(covered)), 1),
        "mean_half_width_pp": round(float(np.mean(hws)), 2),
        "per_zone": per_zone_cov,
    }
