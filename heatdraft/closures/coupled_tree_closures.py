"""HeatDraft v2.4: Coupled Autograd-Sensitivity Tree Closures + OOD Coupling Gate + Empirical-Bayes Membrane Priors.

Combines the exact differentiable SI first-principles physics engine of HeatDraft v2
(`SequentialMembraneEngine`, Stages 0-8, `NO_ADDITIVE_RESIDUAL = True`) with the five
empirically validated strengths recovered from the Coupled Physics-ML Hybrid V3 archive:
  1. Low-variance multi-output tree closure learners (`ExtraTrees` + `XGBoost`) trained on
     exact PyTorch-autograd equation sensitivities S_{i,j} = dR_i / d(delta_{i,j}) via
     multi-round scale-invariant damped Gauss-Newton boosting IN PHYSICAL PARAMETER SPACE.
  2. Strict physical disentanglement of 19 zone-decoupled bounded closure parameters across 4 groups:
       - Group M (membrane-only: r_p, sigma*, p_defect) -> ZERO solute / ΔP / pH / I inputs.
       - Group S (zone-decoupled solute hydration / partial dehydration: NF/ZW, Ions, PFAS).
       - Group E (zone-decoupled electrostatics & confined dielectric: Z3_CO, Z4_CI, Z6_PFAS).
       - Group T (RO LSER K_m & D_m, zone-decoupled pore affinity, NF matrix B_NF/f_mat, Sherwood).
     All tree learners receive ZERO raw `ph` or `ionic_strength_mol_m3` inputs (with near-integer
     ionization snapping in lookup features and pH-invariant OOD coordinates), so Stage 2/3/6
     analytical laws preserve exact interior pH & ionic-strength monotonicity by construction!
  3. Per-channel safe 5-band sample weights (`gamma_pfas <= 0.15`) + independent PFAS step
     validation on multi-corpus datasets so Ion 5-band recovery NEVER degrades PFAS.
  4. Row-level OOD & completeness confidence coupling gate G_couple in [0.20, 1.0].
  5. Fold-safe Empirical-Bayes per-membrane pore/matrix shrinkage calibration
     (w = n / (n + tau_eb)) computed strictly from training rows (identically 0 on unseen LOMO membranes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from torch import Tensor, nn
from xgboost import XGBRegressor

from heatdraft.closures.empirical import ClosureOutputs, _lser_base_log10_km
from heatdraft.closures.zone_calibrator import REMOVAL_BANDS_20PCT
from heatdraft.data.schema import parse_strict_bool_series
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.metrics import cv_group_labels
from heatdraft.routing.router import MEM_RO, RegimeRouter
from heatdraft.training.zone_trainer import compute_5band_weights

# ---------------------------------------------------------------------------
# 19 Named Bounded Physical Closure Parameters (Strict NO_ADDITIVE_RESIDUAL)
# ---------------------------------------------------------------------------
COUPLED_PARAM_NAMES: tuple[str, ...] = (
    # Group M — Membrane-only (strictly zero solute / ΔP / pH / I inputs!)
    "d_log_rp",          # 0: uncompacted pore radius multiplier
    "d_log_sigma",       # 1: PSD log-normal spread multiplier
    "d_log_p_defect",    # 2: parallel membrane pinhole defect floor
    # Group S — Zone-decoupled solute hydration / partial dehydration
    "d_log_rsol_nf",     # 3: Z2_NF & Z5_ZW solute hydration scale
    "d_log_rsol_ion",    # 4: Z3_CO & Z4_CI ion partial dehydration / hydration scale
    "d_log_rsol_pfas",   # 5: Z6_PFAS fluorinated tail orientation / hydration scale
    # Group E — Zone-decoupled electrostatics, counter-ion exit & confined dielectric
    "d_log_chg_co",      # 6: Z3_CO co-ion Donnan charge scale
    "d_log_chg_ci",      # 7: Z4_CI counter-ion charge scale
    "d_log_beta_ci",     # 8: Z4_CI two-interface counter-ion exit coupling beta_ci
    "d_log_eps_ion",     # 9: Z3_CO / Z4_CI / Z5_ZW confined dielectric eps* in [6, 78]
    "d_log_chg_pfas",    # 10: Z6_PFAS dedicated electrostatic charge scale (decoupled from Z3_CO!)
    "d_log_eps_pfas",    # 11: Z6_PFAS dedicated confined dielectric eps* in [6, 78]
    # Group T — Zone-decoupled RO SD, pore affinity, NF matrix leakage & Sherwood
    "d_log10_km",        # 12: Z1_RO LSER partition coefficient shift
    "d_log_dm",          # 13: Z1_RO free-volume intra-membrane diffusivity shift
    "d_log_phi_nf",      # 14: Z2_NF & Z5_ZW pore-wall affinity Phi_aff
    "d_log_phi_ion",     # 15: Z3_CO & Z4_CI ion pore-wall affinity Phi_aff
    "d_log_phi_pfas",    # 16: Z6_PFAS fluorophilic/hydrophobic pore affinity Phi_aff
    "d_log_b_nf",        # 17: parallel NF polyamide matrix SD permeability B_NF & leak fraction f_mat
    "d_log_gamma_k",     # 18: Sherwood mass-transfer prefactor multiplier
)

N_PARAMS: int = len(COUPLED_PARAM_NAMES)

# Hard symmetric physical log-space limits for every parameter (matches literature bounds)
PARAM_LIMITS: np.ndarray = np.array(
    [
        0.42,  # 0  d_log_rp        -> exp(±0.42) = [0.66x, 1.52x] (prevents 2x r_p collapse!)
        0.35,  # 1  d_log_sigma
        1.10,  # 2  d_log_p_defect  -> clamped [5e-4, 0.045]
        0.65,  # 3  d_log_rsol_nf   -> [0.52x, 1.92x]
        1.05,  # 4  d_log_rsol_ion  -> [0.35x, 2.86x] (monovalent dehydration!)
        0.65,  # 5  d_log_rsol_pfas
        1.55,  # 6  d_log_chg_co
        1.55,  # 7  d_log_chg_ci
        1.40,  # 8  d_log_beta_ci   -> clamped [0.05, 1.40]
        0.92,  # 9  d_log_eps_ion   -> 31 * exp(+0.92) = 78.0 bulk water!
        1.55,  # 10 d_log_chg_pfas
        0.92,  # 11 d_log_eps_pfas
        2.00,  # 12 d_log10_km
        2.00,  # 13 d_log_dm
        1.80,  # 14 d_log_phi_nf
        1.80,  # 15 d_log_phi_ion
        1.80,  # 16 d_log_phi_pfas
        4.20,  # 17 d_log_b_nf      -> B_NF in [1e-10, 1e-2] m/s + f_mat in [0.02, 0.96]
        0.90,  # 18 d_log_gamma_k
    ],
    dtype=np.float64,
)

# Relative Gauss-Newton movement allowances W_j
PARAM_ALLOWANCE: np.ndarray = np.array(
    [
        0.35,  # 0  d_log_rp        (conservative so shared pore radius stays anchored to literature!)
        0.30,  # 1  d_log_sigma
        0.40,  # 2  d_log_p_defect
        0.78,  # 3  d_log_rsol_nf
        0.98,  # 4  d_log_rsol_ion
        0.75,  # 5  d_log_rsol_pfas
        0.85,  # 6  d_log_chg_co
        0.85,  # 7  d_log_chg_ci
        0.85,  # 8  d_log_beta_ci
        0.88,  # 9  d_log_eps_ion
        0.80,  # 10 d_log_chg_pfas
        0.80,  # 11 d_log_eps_pfas
        0.88,  # 12 d_log10_km
        0.82,  # 13 d_log_dm
        0.85,  # 14 d_log_phi_nf
        0.88,  # 15 d_log_phi_ion
        0.80,  # 16 d_log_phi_pfas
        1.00,  # 17 d_log_b_nf
        0.45,  # 18 d_log_gamma_k
    ],
    dtype=np.float64,
)

PARAM_GROUPS: dict[str, tuple[int, ...]] = {
    "M": (0, 1, 2),
    "S": (3, 4, 5),
    "E": (6, 7, 8, 9, 10, 11),
    "T": (12, 13, 14, 15, 16, 17, 18),
}

# Dedicated PFAS parameter subset (validated independently on PFAS slice when multi-corpus!)
_PFAS_PARAM_INDICES: tuple[int, ...] = (5, 10, 11, 16)
_NON_PFAS_SET_INDICES: tuple[int, ...] = tuple(i for i in range(3, N_PARAMS) if i not in _PFAS_PARAM_INDICES)

# Indices updated by fold-safe Empirical-Bayes per-membrane registry (membrane-level mechanisms)
_EB_PARAM_INDICES: tuple[int, ...] = (0, 2, 14, 17)

_MEM_CLASS_CATS = ("RO", "tight-NF", "loose-NF")
# Labels must match heatdraft.data.schema (up to M9 this list held "aromatic_pa"/"pes", so mpd_pa and spes were lost)
_MEM_MAT_CATS = ("mpd_pa", "pip_pa", "ca", "spes", "rc", "unknown")
_CELL_CATS = ("crossflow_flat", "spacer_spiral", "dead_end", "unknown")
_PFAS_HEAD_CATS = ("none", "carboxylate", "sulfonate", "sulfonamide", "ether", "other_pfas")
_AB_CATS = ("unknown", "neutral", "acid", "base", "amphoteric", "diacid", "dibasic", "inorganic_ion", "ampholyte_neutral")


class ParameterOverrideClosures(nn.Module):
    """Differentiable closure adapter injecting per-row bounded physical deltas into SequentialMembraneEngine.

    Strictly preserves `NO_ADDITIVE_RESIDUAL = True`: every delta maps strictly to a named,
    physically bounded constitutive parameter inside Stages 3-8.
    """

    def __init__(self, delta: Tensor, *, enable_nf_matrix: bool = True) -> None:
        super().__init__()
        self.delta = delta  # shape [B, N_PARAMS]
        self.enable_nf_matrix = enable_nf_matrix

    def forward(self, state: dict[str, Tensor]) -> ClosureOutputs:
        rp_base = state["rp_registry_m"]
        dtype, device = rp_base.dtype, rp_base.device
        d = self.delta.to(device=device, dtype=dtype)
        ones = torch.ones_like(rp_base)

        lim = torch.tensor(PARAM_LIMITS, device=device, dtype=dtype)
        db = lim * torch.tanh(d / torch.clamp(lim, min=1e-4))

        d_rp = db[:, 0]
        d_sig = db[:, 1]
        d_def = db[:, 2]
        d_rsol_nf = db[:, 3]
        d_rsol_ion = db[:, 4]
        d_rsol_pfas = db[:, 5]
        d_chg_co = db[:, 6]
        d_chg_ci = db[:, 7]
        d_beta_ci = db[:, 8]
        d_eps_ion = db[:, 9]
        d_chg_pfas = db[:, 10]
        d_eps_pfas = db[:, 11]
        d_km = db[:, 12]
        d_dm = db[:, 13]
        d_phi_nf = db[:, 14]
        d_phi_ion = db[:, 15]
        d_phi_pfas = db[:, 16]
        d_b_nf = db[:, 17]
        d_gk = db[:, 18]

        # Closure #1A: Uncompacted membrane pore geometry (strictly membrane-only!)
        r_p_eff = torch.clamp(rp_base * torch.exp(d_rp), min=1.2e-10, max=2.5e-9)
        sigma_star = torch.clamp(1.05 + (state["sigma_star_prior"] - 1.05) * torch.exp(d_sig), min=1.05, max=1.85)
        comp_mod = torch.full_like(rp_base, 2.0e7)

        # Closure #1B: Keep Stage-3/Router r_solute_scale = 1.0 (zero Router lambda drift, P-148!)
        r_solute_scale = ones
        zone_r_solute_scale = {
            "Z2_NF": torch.exp(d_rsol_nf),
            "Z3_CO": torch.exp(d_rsol_ion),
            "Z4_CI": torch.exp(d_rsol_ion),
            "Z5_ZW": torch.exp(d_rsol_nf),
            "Z6_PFAS": torch.exp(d_rsol_pfas),
        }

        # Closure #2: Independent per-zone electrostatic charge scaling
        charge_scale = ones
        zone_charge_scale = {
            "Z3_CO": torch.exp(d_chg_co),
            "Z4_CI": torch.exp(d_chg_ci),
            "Z6_PFAS": torch.exp(d_chg_pfas),
        }
        pk_cooh = torch.full_like(rp_base, 4.2)
        k_ca = torch.full_like(rp_base, 0.25)
        counter_ion_beta = torch.clamp(0.60 * torch.exp(d_beta_ci), min=0.05, max=1.40)

        # Closure #3: Zone-decoupled confined dielectric permittivity eps* in [6.0, 78.0]
        eps_ion = torch.clamp(31.0 * torch.exp(d_eps_ion), min=6.0, max=78.0)
        eps_pfas = torch.clamp(31.0 * torch.exp(d_eps_pfas), min=6.0, max=78.0)
        zone_eps_star = {
            "Z3_CO": eps_ion,
            "Z4_CI": eps_ion,
            "Z5_ZW": eps_ion,
            "Z6_PFAS": eps_pfas,
        }
        alpha_im = torch.full_like(rp_base, 0.5)

        # Closure #4: Sherwood mass transfer multiplier
        gamma_k = torch.exp(d_gk)

        # Closure #5A: RO LSER K_m & zone-decoupled porous affinity Phi_aff
        lser_prior = _lser_base_log10_km(
            state["abraham_E"],
            state["abraham_S"],
            state["abraham_A"],
            state["abraham_B"],
            state["abraham_V"],
            state["has_abraham"],
            state["log_d_ph"],
            state["contact_angle_deg"],
        )
        log10_km = torch.clamp(lser_prior + d_km, min=-4.0, max=4.5)
        phi_aff_base = torch.exp(torch.clamp(0.25 * lser_prior, min=-0.8, max=0.8))
        phi_nf = torch.clamp(phi_aff_base * torch.exp(d_phi_nf), min=0.05, max=12.0)
        phi_ion = torch.clamp(phi_aff_base * torch.exp(d_phi_ion), min=0.05, max=14.0)
        phi_pfas = torch.clamp(phi_aff_base * torch.exp(d_phi_pfas), min=0.05, max=12.0)
        zone_phi_aff = {
            "Z2_NF": phi_nf,
            "Z3_CO": phi_ion,
            "Z4_CI": phi_ion,
            "Z5_ZW": phi_nf,
            "Z6_PFAS": phi_pfas,
        }

        # Closure #5B: Free-volume intra-membrane diffusivity D_m / D_inf
        v_b = torch.clamp(state["molar_volume_cm3_mol"], min=18.0, max=1200.0)
        d_m_prior = 1.0e-3 * torch.exp(-0.045 * torch.pow(v_b, 2.0 / 3.0))
        d_m_ratio = torch.clamp(d_m_prior * torch.exp(d_dm), min=1e-7, max=0.25)

        # Dual-pathway NF polyamide matrix solution-diffusion leakage (Z2_NF)
        if self.enable_nf_matrix:
            nf_matrix_B = torch.clamp(2.5e-6 * torch.exp(d_b_nf), min=1e-10, max=1e-2)
            nf_matrix_f = 0.96 * torch.sigmoid(-2.0 + 0.90 * d_b_nf)
        else:
            nf_matrix_B = None
            nf_matrix_f = None

        # Closure #5C: Membrane-only parallel defect floor
        is_ro = (state["mem_class_id"] == MEM_RO).to(dtype)
        p_def_base = torch.where(is_ro > 0.5, torch.full_like(rp_base, 0.004), torch.full_like(rp_base, 0.015))
        p_defect = torch.clamp(p_def_base * torch.exp(d_def), min=5e-4, max=0.045)

        # Closure #6: Hydrophobic Langmuir sorption
        log10_kl = torch.clamp(0.65 * state["log_d_ph"] - 1.5, min=-3.5, max=4.5)
        k_l = torch.pow(10.0, log10_kl)
        q_max = torch.full_like(rp_base, 0.02)

        return ClosureOutputs(
            r_p_eff_m=r_p_eff,
            sigma_star=sigma_star,
            compaction_modulus_pa=comp_mod,
            r_solute_scale=r_solute_scale,
            charge_scale=charge_scale,
            pk_cooh=pk_cooh,
            k_ca_m3_mol=k_ca,
            eps_star=eps_ion,
            alpha_im=alpha_im,
            gamma_k=gamma_k,
            log10_K_m=log10_km,
            phi_pore_affinity=phi_nf,
            D_m_ratio=d_m_ratio,
            p_defect=p_defect,
            q_max_mol_kg=q_max,
            K_L_m3_mol=k_l,
            ml_deltas={name: db[:, i] for i, name in enumerate(COUPLED_PARAM_NAMES)},
            nf_matrix_leak_frac=nf_matrix_f,
            nf_matrix_B_m_s=nf_matrix_B,
            counter_ion_beta=counter_ion_beta,
            zone_eps_star=zone_eps_star,
            zone_r_solute_scale=zone_r_solute_scale,
            zone_phi_aff=zone_phi_aff,
            zone_charge_scale=zone_charge_scale,
            pfas_k_ca_m3_mol=k_ca,
        )


# ---------------------------------------------------------------------------
# Disentangled Feature Extraction (ZERO raw pH / I splits -> exact pH/I monotonicity!)
# ---------------------------------------------------------------------------
def _num_col(df: pd.DataFrame, col: str, default: float) -> tuple[np.ndarray, np.ndarray]:
    if col not in df.columns:
        n = len(df)
        return np.full(n, default, dtype=np.float64), np.zeros(n, dtype=np.float64)
    raw = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    present = np.isfinite(raw).astype(np.float64)
    filled = np.where(np.isfinite(raw), raw, default)
    return filled, present


def _log10_pos(vals: np.ndarray, floor: float) -> np.ndarray:
    return np.log10(np.maximum(vals, floor))


def _onehot(df: pd.DataFrame, col: str, cats: tuple[str, ...]) -> np.ndarray:
    n = len(df)
    if col not in df.columns:
        out = np.zeros((n, len(cats)), dtype=np.float64)
        out[:, -1] = 1.0
        return out
    s = df[col].fillna("unknown").astype(str).str.strip().to_numpy()
    out = np.zeros((n, len(cats)), dtype=np.float64)
    for j, c in enumerate(cats):
        out[:, j] = (s == c).astype(np.float64)
    return out


def _extract_disentangled_features(
    df: pd.DataFrame,
    base_ledger: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Build strictly physically disentangled feature matrices for Groups M, S, E, T + OOD monitor matrix.

    CRITICAL INVARIANTS:
      - Group M (`r_p`, `sigma*`, `p_defect`) receives ONLY membrane features (zero solute, zero ΔP, zero pH/I).
      - Groups S, E, T receive NO raw `ph` or `ionic_strength_mol_m3` columns; Stage 2/3/6 exact analytical
        equations handle pH speciation, IEP charge crossover, and Debye/Donnan ionic-strength screening!
    """
    n = len(df)
    rp_reg, _ = _num_col(df, "rp_registry_m", 0.38e-9)
    mwco, _ = _num_col(df, "mwco_da", 250.0)
    a_pwp, _ = _num_col(df, "a_pwp_25_m_pa_s", 1.5e-11)
    sig_p, _ = _num_col(df, "sigma_star_prior", 1.25)
    dm_p, _ = _num_col(df, "delta_m_prior_m", 1.0e-7)
    iep, has_iep = _num_col(df, "iep_prior", 4.0)
    ca, has_ca = _num_col(df, "contact_angle_deg", 55.0)
    rough, has_rough = _num_col(df, "roughness_nm", 20.0)
    zeta, has_zeta = _num_col(df, "zeta_mV", 0.0)
    dm_chg, has_dm_chg = _num_col(df, "delta_m_charge_mol_m3", 0.0)

    mem_cls_oh = _onehot(df, "membrane_class", _MEM_CLASS_CATS)
    mem_mat_oh = _onehot(df, "membrane_material", _MEM_MAT_CATS)
    cell_oh = _onehot(df, "cell_type", _CELL_CATS)

    x_M = np.column_stack([
        _log10_pos(rp_reg * 1e9, 0.1),
        _log10_pos(mwco, 40.0),
        _log10_pos(a_pwp, 1e-13),
        sig_p,
        _log10_pos(dm_p * 1e9, 1.0),
        iep,
        np.where(has_ca > 0.5, ca, 55.0),
        has_ca,
        np.where(has_rough > 0.5, np.log1p(np.maximum(rough, 0.0)), 3.0),
        has_rough,
        mem_cls_oh,
        mem_mat_oh,
    ])

    mw, _ = _num_col(df, "mw_g_mol", 200.0)
    vb, _ = _num_col(df, "molar_volume_cm3_mol", 180.0)
    r_s_nm = np.maximum(base_ledger["r_s"] * 1e9, 0.08)
    r_eff_nm = np.maximum(base_ledger["r_eff"] * 1e9, 0.08)
    r_bare_m, has_rbare = _num_col(df, "r_bare_m", np.nan)
    r_bare_nm = np.where(has_rbare > 0.5, np.maximum(r_bare_m * 1e9, 0.03), r_s_nm)
    rbare_ratio = np.clip(r_bare_nm / r_s_nm, 0.15, 1.05)

    asph, _ = _num_col(df, "asphericity", 1.2)
    tpsa, _ = _num_col(df, "tpsa_a2", 50.0)
    log_kow, _ = _num_col(df, "log_kow", 1.0)
    log_d_ph_raw = np.clip(base_ledger["log_d_ph"], -6.0, 8.0)
    z_bar_raw = np.clip(base_ledger["z_bar"], -4.0, 4.0)
    z_rms_raw = np.clip(base_ledger["z_rms"], 0.0, 4.0)
    # Snap near-integer ionization (>94% ionized) in tree lookup features so decision trees
    # never create spurious leaf splits between z=-0.996 (pH 7) and z=-0.9999 (pH 8.5)!
    z_bar = np.where(np.abs(z_bar_raw - np.round(z_bar_raw)) < 0.06, np.round(z_bar_raw), z_bar_raw)
    z_rms = np.where(np.abs(z_rms_raw - np.round(z_rms_raw)) < 0.06, np.round(z_rms_raw), z_rms_raw)
    # For fully ionized species (|z_bar| >= 0.94), cap logD feature at log_kow - 2.5 so logD(pH)
    # does not drift linearly at high pH (pH 7 -> 10) while retaining full logD signal near pKa/neutral!
    log_d_feat = np.where(np.abs(z_bar) >= 0.94, np.clip(log_kow - 2.5, -6.0, 8.0), log_d_ph_raw)
    f_zw = np.clip(base_ledger["f_zw"], 0.0, 1.0)
    born_hyd = (z_rms ** 2) / np.maximum(r_s_nm / 0.30, 0.40)

    ab_E, hE = _num_col(df, "abraham_E", 0.0)
    ab_S, hS = _num_col(df, "abraham_S", 0.0)
    ab_A, hA = _num_col(df, "abraham_A", 0.0)
    ab_B, hB = _num_col(df, "abraham_B", 0.0)
    ab_V, hV = _num_col(df, "abraham_V", 0.0)
    has_ab_f = ((hE * hS * hA * hB * hV) > 0.5).astype(np.float64)

    if "is_pfas" in df.columns:
        pfas_s, _ = parse_strict_bool_series(df["is_pfas"])
        is_pfas = pfas_s.to_numpy(dtype=np.float64)
    else:
        is_pfas = np.zeros(n, dtype=np.float64)
    n_cf2, _ = _num_col(df, "pfas_n_cf2", 0.0)
    pfas_head_oh = _onehot(df, "pfas_headgroup", _PFAS_HEAD_CATS)
    ab_type_oh = _onehot(df, "acid_base_type", _AB_CATS)

    if "is_inorganic" in df.columns:
        inorg_s, _ = parse_strict_bool_series(df["is_inorganic"])
        is_inorg = inorg_s.to_numpy(dtype=np.float64)
    else:
        is_inorg = ((has_rbare > 0.5) & (mw < 150.0) & (np.abs(z_bar) >= 0.5)).astype(np.float64)

    p_pa, _ = _num_col(df, "pressure_pa", 1.0e6)
    flux_m, has_flux = _num_col(df, "flux_measured_m_s", np.nan)
    jw_lmh = np.where(has_flux > 0.5, np.maximum(flux_m * 3.6e6, 0.1), np.maximum(base_ledger["J_w"] * 3.6e6, 0.1))
    u_m_s, has_u = _num_col(df, "crossflow_u_m_s", 0.25)
    temp_k, has_t = _num_col(df, "temperature_k", 298.15)
    ca_div, _ = _num_col(df, "divalent_cation_mol_m3", 0.0)
    doc, has_doc = _num_col(df, "doc_mg_l", 0.0)
    c_f, has_cf = _num_col(df, "feed_conc_mol_m3", 1e-3)

    lam_base = np.clip(r_eff_nm / np.maximum(rp_reg * 1e9, 0.12), 0.05, 5.0)

    x_S = np.column_stack([
        _log10_pos(mw, 5.0),
        _log10_pos(vb, 10.0),
        r_s_nm,
        r_eff_nm,
        r_bare_nm,
        rbare_ratio,
        has_rbare,
        lam_base,
        born_hyd,
        z_bar,
        np.abs(z_bar),
        z_rms,
        f_zw,
        asph,
        tpsa,
        log_kow,
        log_d_feat,
        ab_E * has_ab_f,
        ab_S * has_ab_f,
        ab_A * has_ab_f,
        ab_B * has_ab_f,
        ab_V * has_ab_f,
        has_ab_f,
        is_inorg,
        is_pfas,
        n_cf2,
        pfas_head_oh,
        ab_type_oh,
        _log10_pos(rp_reg * 1e9, 0.1),
        _log10_pos(mwco, 40.0),
        _log10_pos(a_pwp, 1e-13),
        mem_cls_oh,
        mem_mat_oh,
    ])

    x_E = np.column_stack([
        _log10_pos(rp_reg * 1e9, 0.1),
        _log10_pos(mwco, 40.0),
        _log10_pos(a_pwp, 1e-13),
        iep,
        np.where(has_zeta > 0.5, zeta, 0.0),
        has_zeta,
        np.where(has_dm_chg > 0.5, dm_chg, 0.0),
        has_dm_chg,
        np.where(has_ca > 0.5, ca, 55.0),
        has_ca,
        np.log1p(np.maximum(ca_div, 0.0)),
        np.where(has_doc > 0.5, np.log1p(np.maximum(doc, 0.0)), 0.0),
        has_doc,
        mem_cls_oh,
        mem_mat_oh,
        z_bar,
        np.abs(z_bar),
        z_rms,
        f_zw,
        r_s_nm,
        r_bare_nm,
        rbare_ratio,
        lam_base,
        born_hyd,
        _log10_pos(mw, 5.0),
        tpsa,
        log_kow,
        is_inorg,
        is_pfas,
        n_cf2,
        pfas_head_oh,
        ab_type_oh,
    ])

    x_T = np.column_stack([
        _log10_pos(mw, 5.0),
        _log10_pos(vb, 10.0),
        r_s_nm,
        r_eff_nm,
        r_bare_nm,
        rbare_ratio,
        lam_base,
        asph,
        tpsa,
        log_kow,
        log_d_feat,
        z_bar,
        np.abs(z_bar),
        z_rms,
        f_zw,
        born_hyd,
        ab_E * has_ab_f,
        ab_S * has_ab_f,
        ab_A * has_ab_f,
        ab_B * has_ab_f,
        ab_V * has_ab_f,
        has_ab_f,
        is_inorg,
        is_pfas,
        n_cf2,
        pfas_head_oh,
        ab_type_oh,
        _log10_pos(rp_reg * 1e9, 0.1),
        _log10_pos(mwco, 40.0),
        _log10_pos(a_pwp, 1e-13),
        sig_p,
        _log10_pos(dm_p * 1e9, 1.0),
        iep,
        np.where(has_ca > 0.5, ca, 55.0),
        has_ca,
        np.where(has_rough > 0.5, np.log1p(np.maximum(rough, 0.0)), 3.0),
        has_rough,
        np.where(has_zeta > 0.5, zeta, 0.0),
        has_zeta,
        mem_cls_oh,
        mem_mat_oh,
        cell_oh,
        _log10_pos(p_pa / 1e5, 0.1),
        _log10_pos(jw_lmh, 0.1),
        has_flux,
        np.where(has_u > 0.5, u_m_s, 0.25),
        has_u,
        temp_k - 298.15,
        has_t,
        np.log1p(np.maximum(ca_div, 0.0)),
        np.where(has_doc > 0.5, np.log1p(np.maximum(doc, 0.0)), 0.0),
        np.where(has_cf > 0.5, _log10_pos(c_f, 1e-9), -3.0),
    ])

    # Strictly pH-invariant OOD monitor vector (zero OOD wiggle on pH sweeps!)
    x_ood = np.column_stack([
        _log10_pos(mw, 5.0),
        r_s_nm,
        lam_base,
        np.abs(z_bar),
        z_rms,
        log_kow,
        _log10_pos(rp_reg * 1e9, 0.1),
        _log10_pos(a_pwp, 1e-13),
        _log10_pos(p_pa / 1e5, 0.1),
    ])
    miss_frac = 1.0 - (has_ca + has_zeta + has_flux + has_u + has_t + has_ab_f) / 6.0

    feats = {
        "M": np.nan_to_num(x_M, nan=0.0, posinf=0.0, neginf=0.0),
        "S": np.nan_to_num(x_S, nan=0.0, posinf=0.0, neginf=0.0),
        "E": np.nan_to_num(x_E, nan=0.0, posinf=0.0, neginf=0.0),
        "T": np.nan_to_num(x_T, nan=0.0, posinf=0.0, neginf=0.0),
        "ood_x": np.nan_to_num(x_ood, nan=0.0, posinf=0.0, neginf=0.0),
        "miss_frac": np.nan_to_num(miss_frac, nan=0.5, posinf=1.0, neginf=0.0),
        "is_pfas": is_pfas > 0.5,
        "is_inorg": is_inorg > 0.5,
    }
    return feats, has_iep


def _compute_mechanism_mask(batch: dict[str, Tensor], ledger: dict[str, np.ndarray]) -> np.ndarray:
    """Mechanism-eligibility mask W_i (shape [N, N_PARAMS]) disabling inapplicable mechanisms cleanly."""
    n = len(ledger["z_bar"])
    w = np.tile(PARAM_ALLOWANCE[None, :], (n, 1))
    mem_cls = batch["mem_class_id"].cpu().numpy()
    is_ro = mem_cls == MEM_RO
    is_pfas = batch["is_pfas"].cpu().numpy().astype(bool)
    z_bar = ledger["z_bar"]
    x_d = ledger["X_d"]
    is_charged = np.abs(z_bar) >= 0.10
    is_coion = is_charged & ((z_bar * x_d) >= 0.0) & (~is_pfas)
    is_counter = is_charged & ((z_bar * x_d) < 0.0) & (~is_pfas)
    is_nf_or_zw = (~is_ro) & (~is_pfas) & (~is_charged)
    is_ion_porous = (~is_ro) & (~is_pfas) & is_charged

    # Group S: zone-decoupled hydration
    w[~is_nf_or_zw, 3] = 0.0
    w[~is_ion_porous, 4] = 0.0
    w[~(is_pfas & (~is_ro)), 5] = 0.0

    # Group E: zone-decoupled electrostatics & dielectric
    w[~(is_coion & (~is_ro)), 6] = 0.0
    w[~(is_counter & (~is_ro)), 7] = 0.0
    w[~(is_counter & (~is_ro)), 8] = 0.0
    w[~((is_ion_porous | (ledger["f_zw"] > 0.3)) & (~is_ro)), 9] = 0.0
    w[~(is_pfas & (~is_ro)), 10] = 0.0
    w[~(is_pfas & (~is_ro)), 11] = 0.0

    # Group T: zone-decoupled RO SD, pore affinity, NF matrix leakage
    w[~is_ro, 12] = 0.0
    w[~is_ro, 13] = 0.0
    w[~is_nf_or_zw, 14] = 0.0
    w[~is_ion_porous, 15] = 0.0
    w[~(is_pfas & (~is_ro)), 16] = 0.0
    w[~is_nf_or_zw, 17] = 0.0
    return w


def _eval_engine_with_delta(
    batch: dict[str, Tensor],
    delta_np: np.ndarray,
    *,
    need_grad: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray | None]:
    """Run exact SequentialMembraneEngine at physical parameter deltas, optionally returning exact Jacobian S."""
    delta_t = torch.tensor(delta_np, dtype=torch.float32, device=batch["ph"].device, requires_grad=need_grad)
    closures = ParameterOverrideClosures(delta_t, enable_nf_matrix=True)
    router = RegimeRouter(learnable_sharpness=False).to(batch["ph"].device)
    engine = SequentialMembraneEngine(closures=closures, router=router)
    engine.eval()

    if need_grad:
        out = engine(batch)
        r_sum = out.rejection_pct.sum()
        (grad_delta,) = torch.autograd.grad(r_sum, delta_t, create_graph=False)
        sens = grad_delta.detach().cpu().numpy().astype(np.float64)
        sens = np.nan_to_num(sens, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        with torch.no_grad():
            out = engine(batch)
        sens = None

    pred_pct = out.rejection_pct.detach().cpu().numpy().astype(np.float64)
    abstain = out.abstain.detach().cpu().numpy().astype(bool)
    ledger = {
        k: out.ledger[k].detach().cpu().numpy().astype(np.float64)
        for k in ("r_s", "r_eff", "log_d_ph", "z_bar", "z_rms", "f_zw", "X_d", "J_w", "lambda", "zone_id")
    }
    return pred_pct, abstain, ledger, sens


def _composite_val_score(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    abstain: np.ndarray,
    macro_weight: float = 0.40,
    row_mask: np.ndarray | None = None,
) -> float:
    """Balanced Overall MAE + Macro-5-Band MAE validation objective."""
    valid = (~abstain) & np.isfinite(y_true_pct) & np.isfinite(y_pred_pct)
    if row_mask is not None:
        valid = valid & row_mask
    if int(np.sum(valid)) < 3:
        return float("inf")
    yt, yp = y_true_pct[valid], y_pred_pct[valid]
    overall_mae = float(np.mean(np.abs(yp - yt)))
    if macro_weight <= 0.0:
        return overall_mae
    band_maes = []
    for _lbl, lo, hi in REMOVAL_BANDS_20PCT:
        bm = (yt < hi) if lo <= 0.0 else ((yt >= lo) & (yt < hi))
        if int(np.sum(bm)) >= 3:
            band_maes.append(float(np.mean(np.abs(yp[bm] - yt[bm]))))
    macro5 = float(np.mean(band_maes)) if band_maes else overall_mae
    return (1.0 - macro_weight) * overall_mae + macro_weight * macro5


def _stratified_group_val_split(
    df_v: pd.DataFrame,
    groups: np.ndarray,
    *,
    test_size: float = 0.18,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly group-disjoint validation split balanced across TrOC / PFAS / Inorganic strata."""
    n = len(df_v)
    if "is_pfas" in df_v.columns:
        is_pfas = parse_strict_bool_series(df_v["is_pfas"])[0].to_numpy(dtype=bool)
    else:
        is_pfas = np.zeros(n, dtype=bool)
    if "is_inorganic" in df_v.columns:
        is_inorg = parse_strict_bool_series(df_v["is_inorganic"])[0].to_numpy(dtype=bool)
    else:
        is_inorg = np.zeros(n, dtype=bool)

    strata = np.where(is_pfas, 1, np.where(is_inorg, 2, 0))
    if len(np.unique(strata)) <= 1:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(gss.split(np.arange(n), groups=groups))

    uniq_g = np.unique(groups)
    g_to_stratum: dict[Any, int] = {}
    for g in uniq_g:
        m = groups == g
        vals, cnts = np.unique(strata[m], return_counts=True)
        g_to_stratum[g] = int(vals[int(np.argmax(cnts))])

    rng = np.random.default_rng(seed)
    val_groups: set[Any] = set()
    for st in np.unique(list(g_to_stratum.values())):
        st_groups = np.array([g for g, s in g_to_stratum.items() if s == st], dtype=object)
        if len(st_groups) < 3:
            continue
        n_val_g = max(1, int(round(len(st_groups) * test_size)))
        chosen = rng.choice(st_groups, size=n_val_g, replace=False)
        val_groups.update(chosen.tolist())

    if not val_groups:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(gss.split(np.arange(n), groups=groups))

    is_val = np.array([g in val_groups for g in groups], dtype=bool)
    tr_idx = np.flatnonzero(~is_val)
    va_idx = np.flatnonzero(is_val)
    if len(tr_idx) < 20 or len(va_idx) < 10:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(gss.split(np.arange(n), groups=groups))
    return tr_idx, va_idx


def _make_group_regressor(algorithm: str, seed: int) -> Any:
    if algorithm == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=200,
            max_features=0.75,
            min_samples_leaf=4,
            n_jobs=4,
            random_state=seed,
        )
    if algorithm == "xgboost":
        return XGBRegressor(
            n_estimators=160,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.80,
            colsample_bytree=0.80,
            min_child_weight=5,
            reg_alpha=0.5,
            reg_lambda=3.0,
            tree_method="hist",
            n_jobs=4,
            random_state=seed,
        )
    raise ValueError(f"Unknown tree closure algorithm: {algorithm!r}")


@dataclass
class _BoostRound:
    group_models: dict[str, Any]
    pfas_model: Any | None
    eta_main: float
    eta_m: float
    eta_pfas: float


class CoupledAutogradTreeEngine:
    """HeatDraft v2.4: Differentiable Autograd-Sensitivity Tree-Closure + OOD Gate + Empirical-Bayes Engine.

    Strict invariants:
      - `NO_ADDITIVE_RESIDUAL = True`: every prediction is the exact output of
        `SequentialMembraneEngine(ParameterOverrideClosures(delta))`.
      - Group M (`r_p`, `sigma*`, `p_defect`) is strictly invariant to solute identity, ΔP, pH, and I.
      - Groups S, E, T receive zero raw `ph` or `ionic_strength_mol_m3` inputs, so Stage 2/3/6
        exact physical laws govern pH IEP crossover and Donnan ionic-strength screening cleanly.
    """

    NO_ADDITIVE_RESIDUAL: bool = True

    def __init__(
        self,
        *,
        algorithm: str = "extra_trees",
        n_rounds: int = 4,
        band_balance_gamma: float = 0.45,
        macro_val_weight: float = 0.40,
        eb_shrinkage: float = 16.0,
        eb_min_support: int = 4,
        use_eb_membrane_prior: bool = True,
        use_ood_gate: bool = True,
        damping: float = 22.0,
        max_step: float = 0.55,
        val_group_col: str = "reference",
        seed: int = 42,
        fixed_schedule: list[tuple[float, float, float]] | None = None,
        fixed_strengths: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        self.algorithm = algorithm
        self.n_rounds = int(n_rounds)
        self.band_balance_gamma = float(band_balance_gamma)
        self.macro_val_weight = float(macro_val_weight)
        self.eb_shrinkage = float(eb_shrinkage)
        self.eb_min_support = int(eb_min_support)
        self.use_eb_membrane_prior = bool(use_eb_membrane_prior)
        self.use_ood_gate = bool(use_ood_gate)
        self.damping = float(damping)
        self.max_step = float(max_step)
        self.val_group_col = val_group_col
        self.seed = int(seed)
        # Step sizes (main, membrane, PFAS) per round taken from an earlier validated fit: all rows are then used for fitting
        self.fixed_schedule = fixed_schedule
        self.fixed_strengths = fixed_strengths
        if fixed_schedule is not None:
            self.n_rounds = len(fixed_schedule)

        self.eb_membrane_priors_: dict[str, np.ndarray] = {}
        self.ood_q_lo_: np.ndarray | None = None
        self.ood_q_hi_: np.ndarray | None = None
        self.rounds_: list[_BoostRound] = []
        self.global_strength_: float = 1.0
        self.pfas_strength_: float = 1.0
        self.fit_diagnostics_: dict[str, Any] = {}

    def _compute_ood_gate(self, feats: dict[str, np.ndarray]) -> np.ndarray:
        n = len(feats["miss_frac"])
        if not self.use_ood_gate or self.ood_q_lo_ is None or self.ood_q_hi_ is None:
            return np.ones(n, dtype=np.float64)
        x = feats["ood_x"]
        span = np.maximum(self.ood_q_hi_ - self.ood_q_lo_, 1e-3)
        below = np.maximum(self.ood_q_lo_ - x, 0.0) / span
        above = np.maximum(x - self.ood_q_hi_, 0.0) / span
        mean_dist = np.mean(below + above, axis=1)
        g_domain = np.exp(-0.55 * mean_dist)
        g_complete = 1.0 - 0.18 * np.clip(feats["miss_frac"], 0.0, 1.0)
        return np.clip(g_domain * g_complete, 0.20, 1.0)

    def _apply_eb_priors(self, df: pd.DataFrame) -> np.ndarray:
        delta0 = np.zeros((len(df), N_PARAMS), dtype=np.float64)
        if not self.use_eb_membrane_prior or not self.eb_membrane_priors_ or "membrane_name" not in df.columns:
            return delta0
        mnames = df["membrane_name"].astype(str).str.strip().to_numpy()
        for i, m in enumerate(mnames):
            prior = self.eb_membrane_priors_.get(m)
            if prior is not None:
                delta0[i] = prior
        return delta0

    def _gauss_newton_targets(
        self,
        y_true_pct: np.ndarray,
        pred_pct: np.ndarray,
        sens: np.ndarray,
        w_mech: np.ndarray,
    ) -> np.ndarray:
        """Scale-invariant damped Gauss-Newton step in normalized coordinates u_j = delta_j / L_j in [-1, 1]."""
        err = np.clip(y_true_pct - pred_pct, -95.0, 95.0)
        s_norm = sens * PARAM_LIMITS[None, :]
        ws = (w_mech ** 2) * s_norm
        denom = np.sum(s_norm * ws, axis=1, keepdims=True) + self.damping
        step_u = np.clip((err[:, None] * ws) / denom, -self.max_step, self.max_step)
        return step_u * PARAM_LIMITS[None, :]

    def fit(self, df_train: pd.DataFrame) -> "CoupledAutogradTreeEngine":
        """Fit EB membrane priors + OOD gate + low-variance multi-round autograd tree closures."""
        full_batch = dataframe_to_batch(df_train, device="cpu")
        valid_t = (
            (~full_batch["is_tier_t3"])
            & full_batch["identity_valid"]
            & torch.isfinite(full_batch["rejection_frac"])
        )
        idx_valid = np.flatnonzero(valid_t.cpu().numpy())
        if len(idx_valid) < 20:
            raise ValueError(f"CoupledAutogradTreeEngine requires >= 20 valid training rows, got {len(idx_valid)}")

        df_v = df_train.iloc[idx_valid].reset_index(drop=True)
        b_v = dataframe_to_batch(df_v, device="cpu")
        y_v_pct = 100.0 * df_v["rejection_frac"].to_numpy(dtype=np.float64)

        groups = cv_group_labels(df_v, self.val_group_col)
        use_val = len(np.unique(groups)) >= 3 and len(df_v) >= 60 and self.fixed_schedule is None
        if use_val:
            tr_idx, va_idx = _stratified_group_val_split(df_v, groups, test_size=0.18, seed=self.seed)
            df_fit = df_v.iloc[tr_idx].reset_index(drop=True)
            df_val = df_v.iloc[va_idx].reset_index(drop=True)
            b_fit = {k: v[tr_idx] for k, v in b_v.items()}
            b_val = {k: v[va_idx] for k, v in b_v.items()}
            y_fit_pct = y_v_pct[tr_idx]
            y_val_pct = y_v_pct[va_idx]
        else:
            df_fit, df_val = df_v, None
            b_fit, b_val = b_v, None
            y_fit_pct, y_val_pct = y_v_pct, None

        zeros_fit = np.zeros((len(df_fit), N_PARAMS), dtype=np.float64)
        pred0_fit, abst0_fit, led0_fit, sens0_fit = _eval_engine_with_delta(b_fit, zeros_fit, need_grad=True)
        feats_fit, _ = _extract_disentangled_features(df_fit, led0_fit)
        w_mech_fit = _compute_mechanism_mask(b_fit, led0_fit)

        self.ood_q_lo_ = np.quantile(feats_fit["ood_x"], 0.01, axis=0)
        self.ood_q_hi_ = np.quantile(feats_fit["ood_x"], 0.99, axis=0)
        g_fit = self._compute_ood_gate(feats_fit)

        if df_val is not None and b_val is not None:
            zeros_val = np.zeros((len(df_val), N_PARAMS), dtype=np.float64)
            _, _, led0_val, _ = _eval_engine_with_delta(b_val, zeros_val, need_grad=False)
            feats_val, _ = _extract_disentangled_features(df_val, led0_val)
            g_val = self._compute_ood_gate(feats_val)
            pfas_val_mask = feats_val["is_pfas"] & (b_val["mem_class_id"].cpu().numpy() != MEM_RO)
            non_pfas_val_mask = ~pfas_val_mask
        else:
            feats_val, g_val = None, None
            pfas_val_mask = np.zeros(0, dtype=bool)
            non_pfas_val_mask = np.zeros(0, dtype=bool)

        # Step 1: Fold-safe Empirical-Bayes per-membrane physical priors (strictly from df_fit!)
        self.eb_membrane_priors_ = {}
        if self.use_eb_membrane_prior and "membrane_name" in df_fit.columns:
            gn0 = self._gauss_newton_targets(y_fit_pct, pred0_fit, sens0_fit, w_mech_fit)
            mnames = df_fit["membrane_name"].astype(str).str.strip().to_numpy()
            for m in np.unique(mnames):
                mm = (mnames == m) & (~abst0_fit)
                sup = int(np.sum(mm))
                if sup < self.eb_min_support:
                    continue
                shrink = sup / (sup + self.eb_shrinkage)
                vec = np.zeros(N_PARAMS, dtype=np.float64)
                for p_i in _EB_PARAM_INDICES:
                    active_m = mm & (w_mech_fit[:, p_i] > 0.0)
                    if int(np.sum(active_m)) >= self.eb_min_support:
                        vec[p_i] = float(
                            np.clip(
                                shrink * np.median(gn0[active_m, p_i]),
                                -0.45 * PARAM_LIMITS[p_i],
                                0.45 * PARAM_LIMITS[p_i],
                            )
                        )
                self.eb_membrane_priors_[str(m)] = vec

        delta_fit = self._apply_eb_priors(df_fit)
        delta_val = self._apply_eb_priors(df_val) if df_val is not None else None

        # Per-channel safe 5-band sample weights (PFAS capped at gamma<=0.10 to prevent low-outlier blowup!)
        pfas_fit_mask = feats_fit["is_pfas"] & (b_fit["mem_class_id"].cpu().numpy() != MEM_RO)
        use_dedicated_pfas = int(np.sum(pfas_fit_mask & (~abst0_fit))) >= 40
        valid_fit_rows = (~abst0_fit) & np.isfinite(y_fit_pct)
        non_pfas_fit_rows = valid_fit_rows & (~pfas_fit_mask) if use_dedicated_pfas else valid_fit_rows

        w_sample = np.ones(len(y_fit_pct), dtype=np.float64)
        if np.any(non_pfas_fit_rows):
            w_sample[non_pfas_fit_rows] = compute_5band_weights(
                y_fit_pct[non_pfas_fit_rows] / 100.0, gamma=self.band_balance_gamma
            ).astype(np.float64)
        if use_dedicated_pfas:
            pf_valid = valid_fit_rows & pfas_fit_mask
            w_sample[pf_valid] = compute_5band_weights(
                y_fit_pct[pf_valid] / 100.0, gamma=min(self.band_balance_gamma, 0.10)
            ).astype(np.float64)
        w_sample = np.where(valid_fit_rows, w_sample, 0.0)

        best_val_score = float("inf")
        if df_val is not None and b_val is not None and delta_val is not None and y_val_pct is not None:
            pv0, av0, _, _ = _eval_engine_with_delta(b_val, delta_val, need_grad=False)
            rmask = non_pfas_val_mask if (use_dedicated_pfas and int(np.sum(non_pfas_val_mask)) >= 20) else None
            best_val_score = _composite_val_score(y_val_pct, pv0, av0, macro_weight=self.macro_val_weight, row_mask=rmask)

        # Step 2: Low-variance multi-round Gauss-Newton boosting in physical parameter space
        self.rounds_ = []
        round_scores: list[float] = [best_val_score]
        pfas_active = use_dedicated_pfas
        for r_idx in range(self.n_rounds):
            pred_cur, abst_cur, led_cur, sens_cur = _eval_engine_with_delta(b_fit, delta_fit, need_grad=True)
            w_mech_cur = _compute_mechanism_mask(b_fit, led_cur)
            targets = self._gauss_newton_targets(y_fit_pct, pred_cur, sens_cur, w_mech_cur)

            # Zero out PFAS targets from main S/E/T regressors when dedicated PFAS learner is active
            main_targets = targets.copy()
            if use_dedicated_pfas:
                main_targets[:, list(_PFAS_PARAM_INDICES)] = 0.0

            group_models: dict[str, Any] = {}
            step_fit = np.zeros_like(delta_fit)
            step_val = np.zeros_like(delta_val) if delta_val is not None else None

            for gkey, pidxs in PARAM_GROUPS.items():
                fit_rows_g = valid_fit_rows if gkey == "M" else non_pfas_fit_rows
                if int(np.sum(fit_rows_g)) < 15:
                    continue
                xg_tr = feats_fit[gkey][fit_rows_g]
                yg_tr = main_targets[fit_rows_g][:, pidxs]
                wg_tr = w_sample[fit_rows_g]
                reg = _make_group_regressor(self.algorithm, seed=self.seed + r_idx * 31 + len(pidxs))
                reg.fit(xg_tr, yg_tr, sample_weight=wg_tr)
                group_models[gkey] = reg

                p_tr = np.asarray(reg.predict(feats_fit[gkey]), dtype=np.float64)
                if p_tr.ndim == 1:
                    p_tr = p_tr[:, None]
                step_fit[:, pidxs] = p_tr
                if feats_val is not None and step_val is not None:
                    p_va = np.asarray(reg.predict(feats_val[gkey]), dtype=np.float64)
                    if p_va.ndim == 1:
                        p_va = p_va[:, None]
                    step_val[:, pidxs] = p_va

            # Dedicated PFAS multi-output tree closure (strictly on PFAS rows, zero Ion cross-talk!)
            pfas_model: Any | None = None
            if pfas_active:
                pf_rows = valid_fit_rows & pfas_fit_mask
                if int(np.sum(pf_rows)) >= 25:
                    # Uses Group T features (contains full solute/PFAS/membrane/operating state, ZERO raw pH/I!)
                    reg_pf = _make_group_regressor(self.algorithm, seed=self.seed + r_idx * 53 + 7)
                    reg_pf.fit(feats_fit["T"][pf_rows], targets[pf_rows][:, _PFAS_PARAM_INDICES], sample_weight=w_sample[pf_rows])
                    pfas_model = reg_pf
                    step_fit[:, _PFAS_PARAM_INDICES] = np.asarray(reg_pf.predict(feats_fit["T"]), dtype=np.float64)
                    if feats_val is not None and step_val is not None:
                        step_val[:, _PFAS_PARAM_INDICES] = np.asarray(reg_pf.predict(feats_val["T"]), dtype=np.float64)

            chosen_eta_main = 0.65
            chosen_eta_m = 0.65
            chosen_eta_pfas = 0.65 if pfas_model is not None else 0.0
            if self.fixed_schedule is not None:
                chosen_eta_main, chosen_eta_m, chosen_eta_pfas = self.fixed_schedule[r_idx]

            if (
                df_val is not None
                and b_val is not None
                and delta_val is not None
                and step_val is not None
                and y_val_pct is not None
                and g_val is not None
            ):
                rmask_main = non_pfas_val_mask if (use_dedicated_pfas and int(np.sum(non_pfas_val_mask)) >= 20) else None
                best_e_main, best_e_m = 0.0, 0.0
                best_r_score = best_val_score
                # Check both joint (M + S/E/T) and S/E/T-only so M never blocks Round 2-3 refinement!
                for include_m in (True, False):
                    for cand_eta in (0.15, 0.35, 0.65, 1.00, 1.30):
                        cand_d = delta_val.copy()
                        if include_m:
                            cand_d[:, :3] = np.clip(
                                delta_val[:, :3] + cand_eta * g_val[:, None] * step_val[:, :3],
                                -PARAM_LIMITS[:3],
                                PARAM_LIMITS[:3],
                            )
                        non_pf_idx = list(_NON_PFAS_SET_INDICES) if use_dedicated_pfas else list(range(3, N_PARAMS))
                        cand_d[:, non_pf_idx] = np.clip(
                            delta_val[:, non_pf_idx] + cand_eta * g_val[:, None] * step_val[:, non_pf_idx],
                            -PARAM_LIMITS[non_pf_idx],
                            PARAM_LIMITS[non_pf_idx],
                        )
                        pv, av, _, _ = _eval_engine_with_delta(b_val, cand_d, need_grad=False)
                        sc = _composite_val_score(y_val_pct, pv, av, macro_weight=self.macro_val_weight, row_mask=rmask_main)
                        if sc < best_r_score - 1e-3:
                            best_r_score = sc
                            best_e_main = cand_eta
                            best_e_m = cand_eta if include_m else 0.0

                # Validate dedicated PFAS step independently strictly on PFAS validation rows!
                best_e_pfas = 0.0
                if pfas_model is not None and int(np.sum(pfas_val_mask)) >= 12:
                    pv_pf0, av_pf0, _, _ = _eval_engine_with_delta(b_val, delta_val, need_grad=False)
                    best_pf_sc = _composite_val_score(y_val_pct, pv_pf0, av_pf0, macro_weight=0.08, row_mask=pfas_val_mask)
                    for cand_eta in (0.15, 0.35, 0.65, 1.00, 1.30):
                        cand_d = delta_val.copy()
                        cand_d[:, _PFAS_PARAM_INDICES] = np.clip(
                            delta_val[:, _PFAS_PARAM_INDICES] + cand_eta * g_val[:, None] * step_val[:, _PFAS_PARAM_INDICES],
                            -PARAM_LIMITS[list(_PFAS_PARAM_INDICES)],
                            PARAM_LIMITS[list(_PFAS_PARAM_INDICES)],
                        )
                        pv, av, _, _ = _eval_engine_with_delta(b_val, cand_d, need_grad=False)
                        sc = _composite_val_score(y_val_pct, pv, av, macro_weight=0.08, row_mask=pfas_val_mask)
                        if sc < best_pf_sc - 1e-3:
                            best_pf_sc = sc
                            best_e_pfas = cand_eta
                    if best_e_pfas <= 0.0:
                        pfas_active = False
                elif pfas_model is not None:
                    best_e_pfas = best_e_main

                if best_e_main <= 0.0 and best_e_pfas <= 0.0:
                    break

                chosen_eta_main = best_e_main
                chosen_eta_m = best_e_m
                chosen_eta_pfas = best_e_pfas
                best_val_score = best_r_score

                if chosen_eta_m > 0.0:
                    delta_val[:, :3] = np.clip(
                        delta_val[:, :3] + chosen_eta_m * g_val[:, None] * step_val[:, :3],
                        -PARAM_LIMITS[:3],
                        PARAM_LIMITS[:3],
                    )
                if chosen_eta_main > 0.0:
                    non_pf_idx = list(_NON_PFAS_SET_INDICES) if use_dedicated_pfas else list(range(3, N_PARAMS))
                    delta_val[:, non_pf_idx] = np.clip(
                        delta_val[:, non_pf_idx] + chosen_eta_main * g_val[:, None] * step_val[:, non_pf_idx],
                        -PARAM_LIMITS[non_pf_idx],
                        PARAM_LIMITS[non_pf_idx],
                    )
                if chosen_eta_pfas > 0.0:
                    delta_val[:, _PFAS_PARAM_INDICES] = np.clip(
                        delta_val[:, _PFAS_PARAM_INDICES] + chosen_eta_pfas * g_val[:, None] * step_val[:, _PFAS_PARAM_INDICES],
                        -PARAM_LIMITS[list(_PFAS_PARAM_INDICES)],
                        PARAM_LIMITS[list(_PFAS_PARAM_INDICES)],
                    )
                round_scores.append(best_val_score)

            if chosen_eta_m > 0.0:
                delta_fit[:, :3] = np.clip(
                    delta_fit[:, :3] + chosen_eta_m * g_fit[:, None] * step_fit[:, :3],
                    -PARAM_LIMITS[:3],
                    PARAM_LIMITS[:3],
                )
            if chosen_eta_main > 0.0:
                non_pf_idx = list(_NON_PFAS_SET_INDICES) if use_dedicated_pfas else list(range(3, N_PARAMS))
                delta_fit[:, non_pf_idx] = np.clip(
                    delta_fit[:, non_pf_idx] + chosen_eta_main * g_fit[:, None] * step_fit[:, non_pf_idx],
                    -PARAM_LIMITS[non_pf_idx],
                    PARAM_LIMITS[non_pf_idx],
                )
            if chosen_eta_pfas > 0.0:
                delta_fit[:, _PFAS_PARAM_INDICES] = np.clip(
                    delta_fit[:, _PFAS_PARAM_INDICES] + chosen_eta_pfas * g_fit[:, None] * step_fit[:, _PFAS_PARAM_INDICES],
                    -PARAM_LIMITS[list(_PFAS_PARAM_INDICES)],
                    PARAM_LIMITS[list(_PFAS_PARAM_INDICES)],
                )
            self.rounds_.append(
                _BoostRound(
                    group_models=group_models,
                    pfas_model=pfas_model if chosen_eta_pfas > 0.0 else None,
                    eta_main=chosen_eta_main,
                    eta_m=chosen_eta_m,
                    eta_pfas=chosen_eta_pfas,
                )
            )

        # Step 3: Global coupling strength check on validation fold (+ separate PFAS strength check)
        self.global_strength_ = 1.0
        self.pfas_strength_ = 1.0
        if df_val is not None and b_val is not None and feats_val is not None and y_val_pct is not None and g_val is not None:
            raw_tree_val = self._predict_raw_tree_delta(feats_val, apply_strength=False)
            eb_val = self._apply_eb_priors(df_val)
            rmask_main = non_pfas_val_mask if (use_dedicated_pfas and int(np.sum(non_pfas_val_mask)) >= 20) else None
            best_s = 1.0
            best_s_score = best_val_score
            for s_cand in (0.60, 0.80, 1.00, 1.15):
                cand_d = np.clip(eb_val + s_cand * g_val[:, None] * raw_tree_val, -PARAM_LIMITS, PARAM_LIMITS)
                pv, av, _, _ = _eval_engine_with_delta(b_val, cand_d, need_grad=False)
                sc = _composite_val_score(y_val_pct, pv, av, macro_weight=self.macro_val_weight, row_mask=rmask_main)
                if sc < best_s_score - 1e-3:
                    best_s_score = sc
                    best_s = s_cand
            self.global_strength_ = best_s
            self.pfas_strength_ = best_s  # the strength was validated on all coordinates, including the PFAS ones
            best_val_score = best_s_score

            if use_dedicated_pfas and int(np.sum(pfas_val_mask)) >= 12:
                base_d = np.clip(eb_val + best_s * g_val[:, None] * raw_tree_val, -PARAM_LIMITS, PARAM_LIMITS)
                pv0, av0, _, _ = _eval_engine_with_delta(b_val, base_d, need_grad=False)
                best_pf_sc = _composite_val_score(y_val_pct, pv0, av0, macro_weight=0.08, row_mask=pfas_val_mask)
                best_sp = best_s
                for s_cand in (0.50, 0.75, 1.00, 1.20):
                    cand_d = base_d.copy()
                    cand_d[:, _PFAS_PARAM_INDICES] = np.clip(
                        eb_val[:, _PFAS_PARAM_INDICES] + s_cand * g_val[:, None] * raw_tree_val[:, _PFAS_PARAM_INDICES],
                        -PARAM_LIMITS[list(_PFAS_PARAM_INDICES)],
                        PARAM_LIMITS[list(_PFAS_PARAM_INDICES)],
                    )
                    pv, av, _, _ = _eval_engine_with_delta(b_val, cand_d, need_grad=False)
                    sc = _composite_val_score(y_val_pct, pv, av, macro_weight=0.08, row_mask=pfas_val_mask)
                    if sc < best_pf_sc - 1e-3:
                        best_pf_sc = sc
                        best_sp = s_cand
                self.pfas_strength_ = best_sp

        if self.fixed_schedule is not None:
            self.global_strength_, self.pfas_strength_ = self.fixed_strengths

        hit_frac = {
            name: round(float(np.mean(np.abs(delta_fit[:, i]) >= 0.95 * PARAM_LIMITS[i])), 4)
            for i, name in enumerate(COUPLED_PARAM_NAMES)
        }
        self.fit_diagnostics_ = {
            "algorithm": self.algorithm,
            "n_rounds_accepted": len(self.rounds_),
            "round_etas": [{"main": r.eta_main, "M": r.eta_m, "pfas": r.eta_pfas} for r in self.rounds_],
            "global_strength": self.global_strength_,
            "pfas_strength": self.pfas_strength_,
            "n_eb_membranes": len(self.eb_membrane_priors_),
            "best_val_composite_score": round(float(best_val_score), 3) if np.isfinite(best_val_score) else None,
            "round_val_scores": [round(float(x), 3) for x in round_scores if np.isfinite(x)],
            "boundary_hit_fraction": hit_frac,
        }
        return self

    def _predict_raw_tree_delta(
        self,
        feats: dict[str, np.ndarray],
        *,
        apply_strength: bool = True,
    ) -> np.ndarray:
        n = len(feats["miss_frac"])
        total = np.zeros((n, N_PARAMS), dtype=np.float64)
        for br in self.rounds_:
            if br.eta_m > 0.0 and "M" in br.group_models:
                p = np.asarray(br.group_models["M"].predict(feats["M"]), dtype=np.float64)
                if p.ndim == 1:
                    p = p[:, None]
                total[:, :3] += br.eta_m * p
            if br.eta_main > 0.0:
                for gkey in ("S", "E", "T"):
                    if gkey not in br.group_models:
                        continue
                    pidxs = PARAM_GROUPS[gkey]
                    p = np.asarray(br.group_models[gkey].predict(feats[gkey]), dtype=np.float64)
                    if p.ndim == 1:
                        p = p[:, None]
                    if br.pfas_model is not None:
                        for loc_i, pidx in enumerate(pidxs):
                            if pidx not in _PFAS_PARAM_INDICES:
                                total[:, pidx] += br.eta_main * p[:, loc_i]
                    else:
                        total[:, pidxs] += br.eta_main * p
            if br.eta_pfas > 0.0 and br.pfas_model is not None:
                p_pf = np.asarray(br.pfas_model.predict(feats["T"]), dtype=np.float64)
                if p_pf.ndim == 1:
                    p_pf = p_pf[:, None]
                total[:, _PFAS_PARAM_INDICES] += br.eta_pfas * p_pf
        if apply_strength:
            non_pf = [i for i in range(N_PARAMS) if i not in _PFAS_PARAM_INDICES]
            total[:, non_pf] *= self.global_strength_
            total[:, _PFAS_PARAM_INDICES] *= self.pfas_strength_
        return total

    def predict_details(self, df: pd.DataFrame) -> dict[str, Any]:
        """Predict via full SequentialMembraneEngine rerun (strict NO_ADDITIVE_RESIDUAL = True)."""
        if len(df) == 0:
            return {
                "rejection_pct": np.empty(0, dtype=np.float64),
                "abstain": np.empty(0, dtype=bool),
                "zone_id": np.empty(0, dtype=int),
                "coupling_gate": np.empty(0, dtype=np.float64),
                "delta": np.empty((0, N_PARAMS), dtype=np.float64),
                "r_p_eff_nm": np.empty(0, dtype=np.float64),
                "p_defect_pct": np.empty(0, dtype=np.float64),
            }
        b = dataframe_to_batch(df, device="cpu")
        zeros = np.zeros((len(df), N_PARAMS), dtype=np.float64)
        _, _, led0, _ = _eval_engine_with_delta(b, zeros, need_grad=False)
        feats, _ = _extract_disentangled_features(df, led0)
        g_couple = self._compute_ood_gate(feats)
        eb_prior = self._apply_eb_priors(df)
        raw_tree = self._predict_raw_tree_delta(feats, apply_strength=True)
        delta = np.clip(eb_prior + g_couple[:, None] * raw_tree, -PARAM_LIMITS, PARAM_LIMITS)

        delta_t = torch.tensor(delta, dtype=torch.float32, device=b["ph"].device)
        closures = ParameterOverrideClosures(delta_t, enable_nf_matrix=True)
        engine = SequentialMembraneEngine(closures=closures, router=RegimeRouter(learnable_sharpness=False))
        engine.eval()
        with torch.no_grad():
            out = engine(b)

        return {
            "rejection_pct": out.rejection_pct.cpu().numpy().astype(np.float64),
            "abstain": out.abstain.cpu().numpy().astype(bool),
            "zone_id": out.ledger["zone_id"].cpu().numpy().astype(int),
            "coupling_gate": g_couple,
            "delta": delta,
            "r_p_eff_nm": (out.closures.r_p_eff_m.cpu().numpy().astype(np.float64)) * 1e9,
            "p_defect_pct": (out.closures.p_defect.cpu().numpy().astype(np.float64)) * 100.0,
            "ledger": {k: v.cpu().numpy().astype(np.float64) for k, v in out.ledger.items()},
        }

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_details(df)["rejection_pct"]


def fit_predict_coupled_tree_ensemble(
    df_train: pd.DataFrame,
    eval_dfs: dict[str, pd.DataFrame],
    *,
    band_balance_gamma: float = 0.45,
    macro_val_weight: float = 0.40,
    val_group_col: str = "reference",
    use_eb_membrane_prior: bool = True,
    use_ood_gate: bool = True,
    n_rounds: int = 4,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], list[CoupledAutogradTreeEngine]]:
    """Train a 2-family (ExtraTrees + XGBoost) Coupled Autograd-Sensitivity Tree-Closure Ensemble.

    Every member runs strictly inside `SequentialMembraneEngine` (`NO_ADDITIVE_RESIDUAL = True`).
    Ensemble averages bounded physical parameter deltas `delta` and reruns the EXACT physics engine once.
    """
    members = [
        CoupledAutogradTreeEngine(
            algorithm="extra_trees",
            n_rounds=n_rounds,
            band_balance_gamma=band_balance_gamma,
            macro_val_weight=macro_val_weight,
            use_eb_membrane_prior=use_eb_membrane_prior,
            use_ood_gate=use_ood_gate,
            val_group_col=val_group_col,
            seed=seed,
        ).fit(df_train),
        CoupledAutogradTreeEngine(
            algorithm="xgboost",
            n_rounds=n_rounds,
            band_balance_gamma=band_balance_gamma,
            macro_val_weight=macro_val_weight,
            use_eb_membrane_prior=use_eb_membrane_prior,
            use_ood_gate=use_ood_gate,
            val_group_col=val_group_col,
            seed=seed + 101,
        ).fit(df_train),
    ]

    outputs: dict[str, dict[str, Any]] = {}
    for key, df_e in eval_dfs.items():
        if len(df_e) == 0:
            outputs[key] = members[0].predict_details(df_e)
            continue
        dets = [m.predict_details(df_e) for m in members]
        delta_ens = np.clip(np.mean([d["delta"] for d in dets], axis=0), -PARAM_LIMITS, PARAM_LIMITS)
        g_ens = np.mean([d["coupling_gate"] for d in dets], axis=0)
        b = dataframe_to_batch(df_e, device="cpu")
        delta_t = torch.tensor(delta_ens, dtype=torch.float32, device=b["ph"].device)
        engine = SequentialMembraneEngine(
            closures=ParameterOverrideClosures(delta_t, enable_nf_matrix=True),
            router=RegimeRouter(learnable_sharpness=False),
        )
        engine.eval()
        with torch.no_grad():
            out = engine(b)
        outputs[key] = {
            "rejection_pct": out.rejection_pct.cpu().numpy().astype(np.float64),
            "abstain": out.abstain.cpu().numpy().astype(bool),
            "zone_id": out.ledger["zone_id"].cpu().numpy().astype(int),
            "coupling_gate": g_ens,
            "delta": delta_ens,
            "r_p_eff_nm": (out.closures.r_p_eff_m.cpu().numpy().astype(np.float64)) * 1e9,
            "p_defect_pct": (out.closures.p_defect.cpu().numpy().astype(np.float64)) * 100.0,
        }
    return outputs, members
