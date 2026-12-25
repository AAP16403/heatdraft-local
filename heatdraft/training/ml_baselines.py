"""Fair, leak-free Q1 ML baseline models on exact same physical descriptors and folds (fixes P-175, P-202).

Provides:
  1. XGBoostRegressorBaseline            (xgboost.XGBRegressor)
  2. RandomForestBaseline                (sklearn.ensemble.RandomForestRegressor)
  3. BlackBoxMLPBaseline                 (PyTorch standardized 2-layer SiLU MLP with cosine LR + early stopping)
  4. UnconstrainedResidualHybridBaseline (R_pred = clip(R_pure_physics + f_ML(x), 0, 100))
     — directly tests the value of HeatDraft v2's NO_ADDITIVE_RESIDUAL = True invariant!

Parity guarantees (fixes P-175 & P-202):
  - Includes EVERY physical column accessible to SequentialMembraneEngine (zero omitted cols!)
  - Log10-transforms skewed positive SI variables before scaling
  - One-hot encodes membrane_class, membrane_material, cell_type, pfas_headgroup, acid_base_type
  - Explicit missingness masks for all optional descriptors
  - Filters T3 / invalid-identity / non-finite target training rows identically to physics trainers.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBRegressor

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.schema import parse_strict_bool_series
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.routing.router import RegimeRouter

BASELINE_NUM_COLS: tuple[str, ...] = (
    "mw_g_mol",
    "molar_volume_cm3_mol",
    "d_bulk_25_m2_s",
    "r_stokes_25_m",
    "r_min_proj_m",
    "r_max_proj_m",
    "r_bare_m",
    "asphericity",
    "log_kow",
    "log_d_55",
    "log_d_74",
    "pka1",
    "pka2",
    "reported_charge",
    "tpsa_a2",
    "abraham_E",
    "abraham_S",
    "abraham_A",
    "abraham_B",
    "abraham_V",
    "mwco_da",
    "a_pwp_25_m_pa_s",
    "rp_registry_m",
    "sigma_star_prior",
    "delta_m_prior_m",
    "iep_prior",
    "zeta_mV",
    "delta_m_charge_mol_m3",
    "contact_angle_deg",
    "roughness_nm",
    "ph",
    "pressure_pa",
    "flux_measured_m_s",
    "temperature_k",
    "crossflow_u_m_s",
    "ionic_strength_mol_m3",
    "divalent_cation_mol_m3",
    "doc_mg_l",
    "feed_conc_mol_m3",
    "meas_time_s",
    "pfas_n_cf2",
)

# Skewed positive SI columns transformed via log10(max(x, eps)) for fair neural/tree conditioning
_LOG10_COLS: frozenset[str] = frozenset({
    "mw_g_mol",
    "d_bulk_25_m2_s",
    "mwco_da",
    "a_pwp_25_m_pa_s",
    "delta_m_prior_m",
    "pressure_pa",
    "flux_measured_m_s",
    "ionic_strength_mol_m3",
    "divalent_cation_mol_m3",
    "feed_conc_mol_m3",
    "meas_time_s",
})

_MISSING_FLAG_COLS: tuple[str, ...] = (
    "abraham_E",
    "flux_measured_m_s",
    "ionic_strength_mol_m3",
    "zeta_mV",
    "contact_angle_deg",
    "roughness_nm",
    "crossflow_u_m_s",
    "temperature_k",
    "log_d_55",
    "pka1",
    "meas_time_s",
    "doc_mg_l",
    "r_min_proj_m",
)

_MEM_CLASSES: tuple[str, ...] = ("RO", "tight-NF", "loose-NF")
_MEM_MATS: tuple[str, ...] = ("pip_pa", "mpd_pa", "spes", "ca", "rc", "unknown")
_CELL_TYPES: tuple[str, ...] = ("crossflow_flat", "spacer_spiral", "dead_end", "unknown")
_PFAS_HEADS: tuple[str, ...] = ("none", "carboxylate", "sulfonate", "sulfonamide", "ether", "other_pfas")
_AB_TYPES: tuple[str, ...] = ("unknown", "neutral", "acid", "base", "amphoteric", "diacid", "dibasic", "inorganic_ion", "ampholyte_neutral")


def _one_hot_cols(df: pd.DataFrame, col: str, vocab: tuple[str, ...], default: str) -> list[np.ndarray]:
    if col in df.columns:
        vals = [str(x).strip() if pd.notna(x) else default for x in df[col]]
    else:
        vals = [default] * len(df)
    return [np.array([1.0 if v == tok else 0.0 for v in vals], dtype=np.float64) for tok in vocab]


def _valid_train_mask(df: pd.DataFrame) -> np.ndarray:
    """Filter invalid-identity, Tier-T3, and non-finite-target training rows (parity with physics trainer, P-202)."""
    y = pd.to_numeric(df["rejection_frac"], errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(y)
    if "identity_valid" in df.columns:
        id_ok, _ = parse_strict_bool_series(df["identity_valid"])
        mask &= id_ok.to_numpy(dtype=bool)
    if "input_tier" in df.columns:
        mask &= (df["input_tier"].astype(str) != "T3").to_numpy(dtype=bool)
    return mask


def extract_feature_matrix(
    df: pd.DataFrame,
    medians: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 100%-fair leak-free numeric feature matrix with log-scaling, one-hot categoricals, and missingness masks."""
    cols: list[np.ndarray] = []
    raw_by_name: dict[str, np.ndarray] = {}
    for c in BASELINE_NUM_COLS:
        if c in df.columns:
            arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        else:
            arr = np.full(len(df), np.nan, dtype=np.float64)
        raw_by_name[c] = arr
        if c in _LOG10_COLS:
            transformed = np.where(np.isfinite(arr) & (arr >= 0.0), np.log10(np.maximum(arr, 1.0e-15)), np.nan)
            cols.append(transformed)
        else:
            cols.append(arr)

    # Derived physical ratios available to physics engine
    r_s = raw_by_name["r_stokes_25_m"]
    r_p = raw_by_name["rp_registry_m"]
    lam_raw = np.where(np.isfinite(r_s) & np.isfinite(r_p) & (r_p > 0.0), r_s / r_p, np.nan)
    cols.append(lam_raw)
    cols.append(raw_by_name["ph"] - raw_by_name["iep_prior"])

    # Strict boolean indicators
    if "is_pfas" in df.columns:
        is_pf_s, _ = parse_strict_bool_series(df["is_pfas"])
        is_pf = is_pf_s.to_numpy(dtype=np.float64)
    else:
        is_pf = np.zeros(len(df), dtype=np.float64)
    if "is_inorganic" in df.columns:
        is_in_s, _ = parse_strict_bool_series(df["is_inorganic"])
        is_inorg = is_in_s.to_numpy(dtype=np.float64)
    else:
        is_inorg = np.zeros(len(df), dtype=np.float64)
    cols.extend([is_pf, is_inorg])

    # Proper one-hot categorical physical encodings (no arbitrary ordinal integers!)
    cols.extend(_one_hot_cols(df, "membrane_class", _MEM_CLASSES, "tight-NF"))
    cols.extend(_one_hot_cols(df, "membrane_material", _MEM_MATS, "unknown"))
    cols.extend(_one_hot_cols(df, "cell_type", _CELL_TYPES, "unknown"))
    cols.extend(_one_hot_cols(df, "pfas_headgroup", _PFAS_HEADS, "none"))
    cols.extend(_one_hot_cols(df, "acid_base_type", _AB_TYPES, "unknown"))

    # Explicit availability flags for ALL optional descriptors
    for opt in _MISSING_FLAG_COLS:
        arr = raw_by_name.get(opt, np.full(len(df), np.nan, dtype=np.float64))
        cols.append(np.isfinite(arr).astype(np.float64))

    X_raw = np.column_stack(cols)
    if medians is None:
        medians = np.zeros(X_raw.shape[1], dtype=np.float64)
        for j in range(X_raw.shape[1]):
            col = X_raw[:, j]
            fin = col[np.isfinite(col)]
            medians[j] = float(np.median(fin)) if len(fin) > 0 else 0.0
    X_imp = np.where(np.isfinite(X_raw), X_raw, medians[None, :])
    return X_imp.astype(np.float32), medians


def fit_predict_xgboost(
    df_train: pd.DataFrame,
    df_eval_dict: dict[str, pd.DataFrame],
    seed: int = 42,
    sample_weight: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    valid = _valid_train_mask(df_train)
    df_tr = df_train.iloc[valid]
    sw = sample_weight[valid] if sample_weight is not None else None
    X_tr, med = extract_feature_matrix(df_tr)
    y_tr = 100.0 * df_tr["rejection_frac"].to_numpy(dtype=np.float32)
    model = XGBRegressor(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        reg_alpha=0.5,
        random_state=seed,
        n_jobs=4,
        verbosity=0,
    )
    model.fit(X_tr, y_tr, sample_weight=sw)
    out: dict[str, np.ndarray] = {}
    for k, df_e in df_eval_dict.items():
        X_e, _ = extract_feature_matrix(df_e, medians=med)
        out[k] = np.clip(model.predict(X_e), 0.0, 100.0)
    return out


def fit_predict_random_forest(
    df_train: pd.DataFrame,
    df_eval_dict: dict[str, pd.DataFrame],
    seed: int = 42,
    sample_weight: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    valid = _valid_train_mask(df_train)
    df_tr = df_train.iloc[valid]
    sw = sample_weight[valid] if sample_weight is not None else None
    X_tr, med = extract_feature_matrix(df_tr)
    y_tr = 100.0 * df_tr["rejection_frac"].to_numpy(dtype=np.float32)
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=4,
    )
    model.fit(X_tr, y_tr, sample_weight=sw)
    out: dict[str, np.ndarray] = {}
    for k, df_e in df_eval_dict.items():
        X_e, _ = extract_feature_matrix(df_e, medians=med)
        out[k] = np.clip(model.predict(X_e), 0.0, 100.0)
    return out


def _train_torch_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_evals: dict[str, np.ndarray],
    *,
    epochs: int = 180,
    lr: float = 4e-3,
    seed: int = 42,
    residual_scale: float | None = None,
    sample_weight: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Internal 15% validation split for early stopping when n >= 40 (fixes P-202)
    n = len(X_tr)
    use_val = n >= 40
    if use_val:
        perm = rng.permutation(n)
        n_val = max(6, int(0.15 * n))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]
    else:
        tr_idx = np.arange(n)
        va_idx = np.empty(0, dtype=int)

    scaler = StandardScaler()
    X_fit_s = np.clip(scaler.fit_transform(X_tr[tr_idx]), -6.0, 6.0).astype(np.float32)
    xt = torch.tensor(X_fit_s, dtype=torch.float32)
    yt = torch.tensor(y_tr[tr_idx], dtype=torch.float32)
    wt = (
        torch.tensor(sample_weight[tr_idx], dtype=torch.float32)
        if sample_weight is not None
        else torch.ones_like(yt)
    )
    wt = wt / torch.clamp(wt.mean(), min=1e-6)

    if use_val:
        X_va_s = np.clip(scaler.transform(X_tr[va_idx]), -6.0, 6.0).astype(np.float32)
        xv = torch.tensor(X_va_s, dtype=torch.float32)
        yv = torch.tensor(y_tr[va_idx], dtype=torch.float32)

    net = nn.Sequential(
        nn.Linear(xt.shape[1], 48),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(24, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

    best_val = float("inf")
    best_state = copy.deepcopy(net.state_dict())

    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        pred = net(xt).squeeze(-1)
        if residual_scale is not None:
            pred = residual_scale * torch.tanh(pred / residual_scale)
        elem_loss = torch.nn.functional.smooth_l1_loss(pred, yt, beta=5.0, reduction="none")
        loss = (wt * elem_loss).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()

        if use_val and ((ep + 1) % 5 == 0 or ep == epochs - 1):
            net.eval()
            with torch.no_grad():
                pv = net(xv).squeeze(-1)
                if residual_scale is not None:
                    pv = residual_scale * torch.tanh(pv / residual_scale)
                vloss = float(torch.nn.functional.smooth_l1_loss(pv, yv, beta=5.0).item())
                if vloss < best_val:
                    best_val = vloss
                    best_state = copy.deepcopy(net.state_dict())

    if use_val:
        net.load_state_dict(best_state)
    net.eval()
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for k, Xe in X_evals.items():
            Xe_s = np.clip(scaler.transform(Xe), -6.0, 6.0).astype(np.float32)
            p = net(torch.tensor(Xe_s, dtype=torch.float32)).squeeze(-1)
            if residual_scale is not None:
                p = residual_scale * torch.tanh(p / residual_scale)
            out[k] = p.numpy()
    return out


def fit_predict_blackbox_mlp(
    df_train: pd.DataFrame,
    df_eval_dict: dict[str, pd.DataFrame],
    seed: int = 42,
    sample_weight: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    valid = _valid_train_mask(df_train)
    df_tr = df_train.iloc[valid]
    sw = sample_weight[valid] if sample_weight is not None else None
    X_tr, med = extract_feature_matrix(df_tr)
    y_tr = 100.0 * df_tr["rejection_frac"].to_numpy(dtype=np.float32)
    X_es = {k: extract_feature_matrix(d, medians=med)[0] for k, d in df_eval_dict.items()}
    preds = _train_torch_mlp(X_tr, y_tr, X_es, epochs=180, lr=5e-3, seed=seed, sample_weight=sw)
    return {k: np.clip(v, 0.0, 100.0) for k, v in preds.items()}


def fit_predict_unconstrained_residual_hybrid(
    df_train: pd.DataFrame,
    df_eval_dict: dict[str, pd.DataFrame],
    seed: int = 42,
    sample_weight: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Unconstrained R_pred = clip(R_pure_physics + f_ML(x), 0, 100) control baseline.

    Directly contrasts against HeatDraft v2's strict NO_ADDITIVE_RESIDUAL = True invariant.
    """
    valid = _valid_train_mask(df_train)
    df_tr = df_train.iloc[valid]
    sw = sample_weight[valid] if sample_weight is not None else None

    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    eng_pure.eval()
    with torch.no_grad():
        p_tr_phys = eng_pure(dataframe_to_batch(df_tr, "cpu")).rejection_pct.numpy()
        p_ev_phys = {k: eng_pure(dataframe_to_batch(d, "cpu")).rejection_pct.numpy() for k, d in df_eval_dict.items()}

    X_tr, med = extract_feature_matrix(df_tr)
    X_tr_aug = np.column_stack([X_tr, p_tr_phys[:, None] / 100.0])
    y_res_tr = 100.0 * df_tr["rejection_frac"].to_numpy(dtype=np.float32) - p_tr_phys

    X_es_aug = {
        k: np.column_stack([extract_feature_matrix(d, medians=med)[0], p_ev_phys[k][:, None] / 100.0])
        for k, d in df_eval_dict.items()
    }
    res_preds = _train_torch_mlp(
        X_tr_aug, y_res_tr, X_es_aug, epochs=180, lr=4e-3, seed=seed, residual_scale=100.0, sample_weight=sw
    )
    return {k: np.clip(p_ev_phys[k] + res_preds[k], 0.0, 100.0) for k in df_eval_dict}
