"""Fair, leak-free Q1 ML baseline models on exact same physical descriptors and folds.

Provides:
  1. XGBoostRegressorBaseline  (xgboost.XGBRegressor)
  2. RandomForestBaseline      (sklearn.ensemble.RandomForestRegressor)
  3. BlackBoxMLPBaseline       (PyTorch standardized 2-layer SiLU MLP)
  4. UnconstrainedResidualHybridBaseline (R_pred = clip(R_pure_physics + f_ML(x), 0, 1))
     — directly tests the value of HeatDraft v2's NO_ADDITIVE_RESIDUAL = True invariant!
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBRegressor

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.routing.router import RegimeRouter

BASELINE_NUM_COLS: tuple[str, ...] = (
    "mw_g_mol",
    "molar_volume_cm3_mol",
    "d_bulk_25_m2_s",
    "r_stokes_25_m",
    "r_min_proj_m",
    "asphericity",
    "log_kow",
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
    "iep_prior",
    "zeta_mV",
    "contact_angle_deg",
    "roughness_nm",
    "ph",
    "pressure_pa",
    "flux_measured_m_s",
    "temperature_k",
    "ionic_strength_mol_m3",
    "divalent_cation_mol_m3",
    "pfas_n_cf2",
)

_MEM_CLASS_IDS = {"RO": 0.0, "tight-NF": 1.0, "loose-NF": 2.0}
_MEM_MAT_IDS = {"pip_pa": 0.0, "mpd_pa": 1.0, "spes": 2.0, "ca": 3.0, "rc": 4.0, "unknown": 5.0}


def extract_feature_matrix(
    df: pd.DataFrame,
    medians: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build leak-free numeric feature matrix (with explicit missingness indicators for key vars)."""
    cols: list[np.ndarray] = []
    for c in BASELINE_NUM_COLS:
        if c in df.columns:
            arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        else:
            arr = np.full(len(df), np.nan, dtype=np.float64)
        cols.append(arr)

    # Derived physical ratios (available to physics engine as well)
    r_s = cols[BASELINE_NUM_COLS.index("r_stokes_25_m")]
    r_p = cols[BASELINE_NUM_COLS.index("rp_registry_m")]
    lam_raw = np.where(np.isfinite(r_s) & np.isfinite(r_p) & (r_p > 0), r_s / r_p, np.nan)
    cols.append(lam_raw)
    ph_arr = cols[BASELINE_NUM_COLS.index("ph")]
    iep_arr = cols[BASELINE_NUM_COLS.index("iep_prior")]
    cols.append(ph_arr - iep_arr)

    # Categorical physical encodings (class, material, is_pfas)
    mc = np.array([_MEM_CLASS_IDS.get(str(x), 1.0) for x in df["membrane_class"]], dtype=np.float64)
    mm = np.array([_MEM_MAT_IDS.get(str(x), 5.0) for x in df["membrane_material"]], dtype=np.float64)
    is_pf = df["is_pfas"].astype(float).to_numpy(dtype=np.float64) if "is_pfas" in df.columns else np.zeros(len(df))
    cols.extend([mc, mm, is_pf])

    # Explicit availability flags for key optional descriptors
    for opt in ("abraham_E", "flux_measured_m_s", "ionic_strength_mol_m3", "zeta_mV"):
        arr = pd.to_numeric(df[opt], errors="coerce").to_numpy(dtype=np.float64) if opt in df.columns else np.full(len(df), np.nan)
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
    X_tr, med = extract_feature_matrix(df_train)
    y_tr = 100.0 * df_train["rejection_frac"].to_numpy(dtype=np.float32)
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
    model.fit(X_tr, y_tr, sample_weight=sample_weight)
    out: dict[str, np.ndarray] = {}
    for k, df_e in df_eval_dict.items():
        X_e, _ = extract_feature_matrix(df_e, medians=med)
        out[k] = np.clip(model.predict(X_e), 0.0, 100.0)
    return out


def fit_predict_random_forest(
    df_train: pd.DataFrame,
    df_eval_dict: dict[str, pd.DataFrame],
    seed: int = 42,
) -> dict[str, np.ndarray]:
    X_tr, med = extract_feature_matrix(df_train)
    y_tr = 100.0 * df_train["rejection_frac"].to_numpy(dtype=np.float32)
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=4,
    )
    model.fit(X_tr, y_tr)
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
    epochs: int = 160,
    lr: float = 4e-3,
    seed: int = 42,
    residual_scale: float | None = None,
) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    scaler = StandardScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), -6.0, 6.0).astype(np.float32)
    xt = torch.tensor(X_tr_s, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)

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
    loss_fn = nn.SmoothL1Loss(beta=5.0)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = net(xt).squeeze(-1)
        if residual_scale is not None:
            pred = residual_scale * torch.tanh(pred / residual_scale)
        loss = loss_fn(pred, yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()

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
) -> dict[str, np.ndarray]:
    X_tr, med = extract_feature_matrix(df_train)
    y_tr = 100.0 * df_train["rejection_frac"].to_numpy(dtype=np.float32)
    X_es = {k: extract_feature_matrix(d, medians=med)[0] for k, d in df_eval_dict.items()}
    preds = _train_torch_mlp(X_tr, y_tr, X_es, epochs=160, lr=5e-3, seed=seed)
    return {k: np.clip(v, 0.0, 100.0) for k, v in preds.items()}


def fit_predict_unconstrained_residual_hybrid(
    df_train: pd.DataFrame,
    df_eval_dict: dict[str, pd.DataFrame],
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Unconstrained R_pred = clip(R_pure_physics + f_ML(x), 0, 100) control baseline.

    Directly contrasts against HeatDraft v2's strict NO_ADDITIVE_RESIDUAL = True invariant.
    """
    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    eng_pure.eval()
    with torch.no_grad():
        p_tr_phys = eng_pure(dataframe_to_batch(df_train, "cpu")).rejection_pct.numpy()
        p_ev_phys = {k: eng_pure(dataframe_to_batch(d, "cpu")).rejection_pct.numpy() for k, d in df_eval_dict.items()}

    X_tr, med = extract_feature_matrix(df_train)
    X_tr_aug = np.column_stack([X_tr, p_tr_phys[:, None] / 100.0])
    y_res_tr = 100.0 * df_train["rejection_frac"].to_numpy(dtype=np.float32) - p_tr_phys

    X_es_aug = {
        k: np.column_stack([extract_feature_matrix(d, medians=med)[0], p_ev_phys[k][:, None] / 100.0])
        for k, d in df_eval_dict.items()
    }
    res_preds = _train_torch_mlp(X_tr_aug, y_res_tr, X_es_aug, epochs=160, lr=4e-3, seed=seed, residual_scale=100.0)
    return {k: np.clip(p_ev_phys[k] + res_preds[k], 0.0, 100.0) for k in df_eval_dict}
