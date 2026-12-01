"""Milestone 7 (HeatDraft v2.3): Principled Zonal Physics + Multi-Corpus Mix Iteration.

Addresses the exact physical bottlenecks exposed by our M6c 20%-band forensic audit:
  1. Ion Partial Dehydration Physics in Z3_CO & Z4_CI (real bare ionic radius r_bare +
     Born hydration intensity z_rms^2 / r_s, distinguishing weakly hydrated NO3-/Na+/Li+
     from strongly hydrated SO4^2-/Mg^2+/Ca^2+).
  2. Tight Realistic Defect Floor Bounds (#5C: max 4.5%, protecting 80-100% PFAS from
     joint-training drift while letting ion dehydration & NF matrix leakage handle 0-40%).
  3. Validated Per-Zone Early Stopping (Phase 1, per-zone Phase 2, Phase 3) + composite
     Huber+MSE loss directly lifting both removal-rate MAE and R^2.
  4. Ref-Disjoint Single-Salt Corpus Enrichment (+644 real single-salt rows across 48 papers,
     strictly excluding every reference appearing in our untouched Ions holdout!).
  5. 3-Seed Physics-Closure Ensemble (100% bounded constitutive physics, NO_ADDITIVE_RESIDUAL=True)
     + Post-Physics Monotonic Removal Calibration (+ZPS, +ZPC, +20%-Band).

Evaluated on the EXACT SAME strict untouched holdouts (Ions 320, PFAS 734, Zenodo 2025 120)
and Nature CV protocols (5-Fold Molecule, 18-Fold Unseen-Membrane LOMO) for apples-to-apples proof.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.zone_calibrator import (
    REMOVAL_BANDS_20PCT,
    compute_20pct_band_diagnostics,
    fit_monotone_band_calibrator,
    fit_zone_calibrator,
)
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.membrane_registry import lookup_membrane
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
from heatdraft.eval.metrics import CV_GROUP_COLUMNS, compute_metrics, cv_group_labels, make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.run_m6_zone_experiments import (
    _norm_ref,
    _own_membrane_surface_props,
    _ref_disjoint_split,
)
from heatdraft.training.run_m6b_zone_removal_cal import _three_way_ref_split
from heatdraft.training.zone_trainer import (
    calibrate_zone_conformal,
    evaluate_by_zone,
    evaluate_zone_conformal,
    train_zone_specialized_engine,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "m7_zonal_mix_v23"
OUT_JSON = OUT_DIR / "metrics.json"


def _eval_pack(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    groups: np.ndarray,
    zone_ids: np.ndarray,
    abstain: np.ndarray | None = None,
) -> dict[str, Any]:
    m = np.isfinite(y_true_pct) & np.isfinite(y_pred_pct)
    if abstain is not None:
        m = m & (~abstain)
    yt, yp, gp, zn = y_true_pct[m], y_pred_pct[m], groups[m], zone_ids[m]
    res = compute_metrics(yt, yp, groups=gp, n_bootstrap=250)
    res["bands_20pct"] = compute_20pct_band_diagnostics(yt, yp)
    res["by_zone"] = evaluate_by_zone(yt, yp, zn)
    return res


def _predict_single(
    eng: SequentialMembraneEngine, cal: Any | None, df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eng.eval()
    b = dataframe_to_batch(df, "cpu")
    with torch.no_grad():
        out = eng(b)
        rp = (100.0 * cal(out, b)).cpu().numpy() if cal is not None else out.rejection_pct.cpu().numpy()
    return rp, out.abstain.cpu().numpy().astype(bool), out.ledger["zone_id"].cpu().numpy().astype(int)


def _predict_ensemble(
    engines: list[SequentialMembraneEngine],
    cals: list[Any] | None,
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not engines:
        raise ValueError("engines must be a non-empty list")
    if len(df) == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=int),
        )
    preds = []
    absts = []
    zones = []
    b = dataframe_to_batch(df, "cpu")
    for i, eng in enumerate(engines):
        eng.eval()
        cal = cals[i] if cals is not None else None
        with torch.no_grad():
            out = eng(b)
            rp = (100.0 * cal(out, b)).cpu().numpy() if cal is not None else out.rejection_pct.cpu().numpy()
        preds.append(rp)
        absts.append(out.abstain.cpu().numpy().astype(bool))
        zones.append(out.ledger["zone_id"].cpu().numpy().astype(int))
    # Ensemble consensus: abstain if ANY member abstains; majority-vote zone_id across members (P-191, P-205)
    abst_ens = np.any(np.stack(absts, axis=0), axis=0)
    z_stack = np.stack(zones, axis=0)
    zn_ens = np.array([int(np.bincount(z_stack[:, j]).argmax()) for j in range(z_stack.shape[1])], dtype=int)
    return np.mean(np.stack(preds, axis=0), axis=0), abst_ens, zn_ens


def _print_line(name: str, pack: dict[str, Any]) -> None:
    b = pack["bands_20pct"]
    parts = []
    for lbl, _, _ in REMOVAL_BANDS_20PCT:
        v = b[lbl]
        parts.append(f"{lbl}:—" if (v["n"] == 0 or v["mae"] is None) else f"{lbl}:{v['mae']:4.1f}")
    mae_s = f"{pack['mae']:5.2f}" if pack.get("mae") is not None else "  N/A"
    bias_s = f"{pack['bias']:+5.2f}" if pack.get("bias") is not None else "  N/A"
    r2_s = f"{pack['r2']:+6.3f}" if pack.get("r2") is not None else "   N/A"
    w20_s = f"{pack['within_20pp']:4.1f}%" if pack.get("within_20pp") is not None else "  N/A"
    print(
        f"  {name:30s} | MAE={mae_s} bias={bias_s} R2={r2_s} <=20pp={w20_s} | "
        + " ".join(parts),
        flush=True,
    )


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_nat = load_nature_dataset(validate=True)
    df_trocs = load_unified_troc_corpus()
    df_pfas = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    df_ions_raw = load_est_inorg_ions_dataset()
    df_ss_raw = load_est_single_salt_dataset()
    df_ions = _ions_to_canonical_frame(df_ions_raw)
    df_ss = _ions_to_canonical_frame(df_ss_raw)
    df_zen = load_zenodo_2025_dataset()

    # EXACT SAME strict NFKC paper-disjoint 70/30 holdouts as M6 (seed=42)!
    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=42)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions, holdout_frac=0.30, seed=42)

    # STRICT NFKC LEAKAGE + DEDUP GUARD: exclude ANY Single_salt paper appearing in ions_hold OR ions_tr (P-194)!
    all_ion_refs_nfkc = {
        _norm_ref(r).lower() for r in pd.concat([ions_hold["reference"], ions_tr["reference"]], ignore_index=True)
    }
    ss_refs_nfkc = df_ss["reference"].map(lambda r: _norm_ref(r).lower())
    ss_clean = df_ss[~ss_refs_nfkc.isin(all_ion_refs_nfkc)].reset_index(drop=True)
    print(
        f"Loaded corpora | TrOCs={len(df_trocs)} PFAS_tr={len(pfas_tr)} Ions_tr={len(ions_tr)} "
        f"SingleSalt_ref_disjoint={len(ss_clean)}/{len(df_ss)} | "
        f"Holdouts: Ions={len(ions_hold)} PFAS={len(pfas_hold)} Zenodo={len(df_zen)}",
        flush=True,
    )

    df_mix_m6 = pd.concat([df_trocs, pfas_tr, ions_tr], ignore_index=True)
    df_mix_m7 = pd.concat([df_trocs, pfas_tr, ions_tr, ss_clean], ignore_index=True)

    # Strict 3-way ref-disjoint split inside M7 training: fit (70%) -> cal_oof (15%) -> conf_oof (15%) (P-149, P-172)
    tr_fit, tr_cal, tr_conf = _three_way_ref_split(df_trocs, cal_frac=0.15, conf_frac=0.15, seed=99)
    pf_fit, pf_cal, pf_conf = _three_way_ref_split(pfas_tr, cal_frac=0.15, conf_frac=0.15, seed=99)
    io_fit, io_cal, io_conf = _three_way_ref_split(ions_tr, cal_frac=0.15, conf_frac=0.15, seed=99)
    ss_fit, ss_cal, ss_conf = _three_way_ref_split(ss_clean, cal_frac=0.15, conf_frac=0.15, seed=99)
    df_m7_fit = pd.concat([tr_fit, pf_fit, io_fit, ss_fit], ignore_index=True)
    df_m7_cal_oof = pd.concat([tr_cal, pf_cal, io_cal, ss_cal], ignore_index=True)
    df_m7_conf_oof = pd.concat([tr_conf, pf_conf, io_conf, ss_conf], ignore_index=True)

    holdouts = {
        "ions_unseen_refs_holdout": ions_hold,
        "pfas_unseen_refs_holdout": pfas_hold,
        "zenodo_2025_untouched": df_zen,
    }

    report: dict[str, Any] = {
        "data_counts": {
            "mix_m6_rows": int(len(df_mix_m6)),
            "mix_m7_rows": int(len(df_mix_m7)),
            "m7_fit_rows": int(len(df_m7_fit)),
            "m7_calibrator_oof_rows": int(len(df_m7_cal_oof)),
            "m7_conformal_oof_rows": int(len(df_m7_conf_oof)),
            "single_salt_added_ref_disjoint": int(len(ss_clean)),
            "holdout_ions_rows": int(len(ions_hold)),
            "holdout_pfas_rows": int(len(pfas_hold)),
            "holdout_zenodo_rows": int(len(df_zen)),
        },
        "conformal_protocol": "exact_split_conformal_same_3seed_ensemble",
        "multicorpus_holdouts": {},
    }

    # ==========================================================================
    # PART 1: Controlled Progression M7a -> M7b -> M7c (3-Seed Physics Ensemble + OOF ZPS/ZPC/20%-Band)
    # ==========================================================================
    print("\n================ M7 PART 1: Multi-Corpus Holdouts (M7a -> M7b -> M7c v2.3) ================", flush=True)
    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))

    # M7a: New Physics (Dehydration + Tight Defect + Validated Early Stop + Composite Loss) on EXACT M6 split
    eng_m7a = train_zone_specialized_engine(
        df_mix_m6,
        staged=True,
        enable_dual_pathway_nf=True,
        abraham_dropout_p=0.50,
        use_gate_weights=True,
        use_zone_balance=True,
        val_early_stop=True,
        val_group_col="reference",
        mse_blend=0.35,
        epochs_p1=100,
        epochs_p2=60,
        epochs_p3=30,
        seed=42,
    )

    # M7b / M7c: 3-Seed Physics-Closure Ensemble trained strictly on df_m7_fit,
    # calibrated strictly on HELD-OUT df_m7_cal_oof (P-149), and conformalized on df_m7_conf_oof (P-172)!
    ens_engines: list[SequentialMembraneEngine] = []
    ens_zps: list[Any] = []
    ens_zpc: list[Any] = []
    ens_b20: list[Any] = []
    b_cal_oof = dataframe_to_batch(df_m7_cal_oof, "cpu")
    for s_i, seed in enumerate((42, 107, 211)):
        eng_s = train_zone_specialized_engine(
            df_m7_fit,
            staged=True,
            enable_dual_pathway_nf=True,
            abraham_dropout_p=0.50,
            use_gate_weights=True,
            use_zone_balance=True,
            val_early_stop=True,
            val_group_col="reference",
            mse_blend=0.35,
            epochs_p1=100,
            epochs_p2=60,
            epochs_p3=30,
            seed=seed,
        )
        ens_engines.append(eng_s)
        ens_zps.append(fit_zone_calibrator(eng_s, b_cal_oof, mode="scalar_zps", reg_weight=1.5e-3))
        ens_zpc.append(fit_zone_calibrator(eng_s, b_cal_oof, mode="conditioned_zpc", reg_weight=2.0e-3))
        ens_b20.append(fit_monotone_band_calibrator(eng_s, b_cal_oof, per_zone=True, reg_weight=4.0e-3))
        print(f"  Trained M7b/c physics seed {s_i + 1}/3 (seed={seed})", flush=True)

    # Exact split conformal calibration on the EXACT SAME 3-seed ensemble (ens_engines, ens_zpc) over df_m7_conf_oof (P-172)!
    p_c, a_c, z_c = _predict_ensemble(ens_engines, ens_zpc, df_m7_conf_oof)
    y_c = 100.0 * df_m7_conf_oof["rejection_frac"].to_numpy(dtype=np.float64)
    v_c = (~a_c) & np.isfinite(y_c)
    conf_80 = calibrate_zone_conformal(y_c[v_c], p_c[v_c], z_c[v_c], alpha=0.20)
    report["conformal_80pct_v23"] = conf_80
    print("Calibrated v2.3 80% Zone Conformal Half-Widths (same 3-seed ensemble):", conf_80["per_zone_half_width_pp"], flush=True)

    for hkey, df_h in holdouts.items():
        yt = 100.0 * df_h["rejection_frac"].to_numpy(dtype=np.float64)
        gp = cv_group_labels(df_h, "inchikey")

        p_pure, abst, zn = _predict_single(eng_pure, None, df_h)
        p_m7a, _, _ = _predict_single(eng_m7a, None, df_h)
        p_m7b, _, _ = _predict_single(ens_engines[0], None, df_h)
        p_ens_raw, abst_e, zn_e = _predict_ensemble(ens_engines, None, df_h)
        p_ens_zps, _, _ = _predict_ensemble(ens_engines, ens_zps, df_h)
        p_ens_zpc, _, _ = _predict_ensemble(ens_engines, ens_zpc, df_h)
        p_ens_b20, _, _ = _predict_ensemble(ens_engines, ens_b20, df_h)

        valid = (~abst) & np.isfinite(yt)
        valid_e = (~abst_e) & np.isfinite(yt) & np.isfinite(p_ens_zpc)
        # Uniform canonical pure-physics zone_id `zn` for by_zone table comparison (P-184)
        hres = {
            "Pure_Physics": _eval_pack(yt, p_pure, gp, zn, abst),
            "M7a_Dehyd_TightDef_M6Split": _eval_pack(yt, p_m7a, gp, zn, abst),
            "M7b_PlusSingleSalt_1Seed": _eval_pack(yt, p_m7b, gp, zn, abst),
            "M7c_3Seed_PhysicsEns_Raw": _eval_pack(yt, p_ens_raw, gp, zn, abst_e),
            "M7c_3Seed_PhysicsEns_ZPS": _eval_pack(yt, p_ens_zps, gp, zn, abst_e),
            "M7c_3Seed_PhysicsEns_ZPC": _eval_pack(yt, p_ens_zpc, gp, zn, abst_e),
            "M7c_3Seed_PhysicsEns_20pct": _eval_pack(yt, p_ens_b20, gp, zn, abst_e),
            "conformal_eval_80pct": evaluate_zone_conformal(yt[valid_e], p_ens_zpc[valid_e], zn_e[valid_e], conf_80),
        }
        print(f"\n--- M7 Untouched Holdout [{hkey}] (n={int(np.sum(valid))}) ---", flush=True)
        for mk in (
            "Pure_Physics",
            "M7a_Dehyd_TightDef_M6Split",
            "M7b_PlusSingleSalt_1Seed",
            "M7c_3Seed_PhysicsEns_Raw",
            "M7c_3Seed_PhysicsEns_ZPS",
            "M7c_3Seed_PhysicsEns_ZPC",
            "M7c_3Seed_PhysicsEns_20pct",
        ):
            _print_line(mk, hres[mk])
        ce = hres["conformal_eval_80pct"]
        print(f"  Conformal 80% (M7c+ZPC): cov={ce['empirical_coverage_pct']}% | mean_hw=+/-{ce['mean_half_width_pp']} pp", flush=True)
        report["multicorpus_holdouts"][hkey] = hres

    # Save ABI-safe versioned v2.3 3-seed physics ensemble checkpoint (P-176)
    torch.save(
        {
            "format_version": 2,
            "architecture": "zone_specialized",
            "closures_kwargs": {
                "hidden_dim": 16,
                "dropout": 0.15,
                "abraham_dropout_p": 0.50,
                "enable_dual_pathway_nf": True,
            },
            "router_kwargs": {"temperature": 0.5, "learnable_sharpness": False},
            "model_state_dict": ens_engines[0].state_dict(),
            "engine_state_dicts": [e.state_dict() for e in ens_engines],
            "zps_state_dicts": [c.state_dict() for c in ens_zps],
            "zpc_state_dicts": [c.state_dict() for c in ens_zpc],
            "b20_state_dicts": [c.state_dict() for c in ens_b20],
            "conformal_80pct": conf_80,
        },
        OUT_DIR / "heatdraft_v23_ensemble.pt",
    )

    # ==========================================================================
    # PART 2: Nature Internal CV — Validated Early-Stopped Staged Zone + 3-Seed Physics Ensemble
    # ==========================================================================
    print("\n================ M7 PART 2: Nature Internal CV (Validated Staged v2.3 + Ensemble) ================", flush=True)
    y_all = 100.0 * df_nat["rejection_frac"].to_numpy(dtype=np.float64)
    grp_all = cv_group_labels(df_nat, "inchikey")
    cv_res: dict[str, Any] = {}

    for proto in ("molecule", "membrane_lomo", "reference"):
        splits = make_cv_splits(df_nat, proto)
        ep_scale = 0.65 if proto == "membrane_lomo" else 0.85
        gcol = CV_GROUP_COLUMNS[proto]
        # Uniform 3-seed ensemble & per_zone=True across all protocols (fixes P-191!)
        n_seeds = 3

        oof_idx, oof_z = [], []
        oof_1s, oof_ens, oof_zps, oof_b20 = [], [], [], []
        for fi, (tr_idx, te_idx, _) in enumerate(splits):
            df_tr = df_nat.iloc[tr_idx].reset_index(drop=True)
            df_te = df_nat.iloc[te_idx].reset_index(drop=True)

            # Group-disjoint inner split so ZPS & 20%-band fit on OOF predictions (P-149)
            g_inner = cv_group_labels(df_tr, gcol)
            gss = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=42 + fi)
            sub_fit, sub_cal = next(gss.split(np.arange(len(df_tr)), groups=g_inner))
            df_sub_fit = df_tr.iloc[sub_fit].reset_index(drop=True)
            df_sub_cal = df_tr.iloc[sub_cal].reset_index(drop=True)
            b_cal = dataframe_to_batch(df_sub_cal, "cpu")

            f_engs, f_zps, f_b20 = [], [], []
            for si in range(n_seeds):
                e = train_zone_specialized_engine(
                    df_sub_fit,
                    staged=True,
                    enable_dual_pathway_nf=True,
                    abraham_dropout_p=0.50,
                    val_early_stop=True,
                    val_group_col=gcol,
                    mse_blend=0.35,
                    epochs_p1=int(60 * ep_scale),
                    epochs_p2=int(32 * ep_scale),
                    epochs_p3=int(16 * ep_scale),
                    seed=42 + fi * 13 + si * 7,
                )
                f_engs.append(e)
                f_zps.append(fit_zone_calibrator(e, b_cal, mode="scalar_zps", reg_weight=2.0e-3))
                f_b20.append(fit_monotone_band_calibrator(e, b_cal, per_zone=True, reg_weight=4.0e-3))

            p1, _, _ = _predict_single(f_engs[0], None, df_te)
            pe, _, zn = _predict_ensemble(f_engs, None, df_te)
            pz, _, _ = _predict_ensemble(f_engs, f_zps, df_te)
            pb, _, _ = _predict_ensemble(f_engs, f_b20, df_te)

            oof_idx.append(te_idx)
            oof_z.append(zn)
            oof_1s.append(p1)
            oof_ens.append(pe)
            oof_zps.append(pz)
            oof_b20.append(pb)

        idx_c = np.concatenate(oof_idx)
        yt_c, gp_c, zn_c = y_all[idx_c], grp_all[idx_c], np.concatenate(oof_z)
        pres = {
            "M7_ValStaged_1Seed": _eval_pack(yt_c, np.concatenate(oof_1s), gp_c, zn_c),
            "M7_ValStaged_PhysicsEns": _eval_pack(yt_c, np.concatenate(oof_ens), gp_c, zn_c),
            "M7_PhysicsEns_plus_ZPS": _eval_pack(yt_c, np.concatenate(oof_zps), gp_c, zn_c),
            "M7_PhysicsEns_plus_20pct": _eval_pack(yt_c, np.concatenate(oof_b20), gp_c, zn_c),
        }
        print(f"\n--- Nature CV [{proto}] (M7 Validated Staged + {n_seeds}-Seed Physics Ensemble) ---", flush=True)
        for mk, mv in pres.items():
            _print_line(mk, mv)
        cv_res[proto] = pres
    report["nature_cv"] = cv_res

    # ==========================================================================
    # PART 3: Physical Microstructure & Monotonicity Verification (v2.3)
    # ==========================================================================
    nf_rows = df_nat[(df_nat["membrane_name"] == "NF270") & (df_nat["reported_charge"] < 0)]
    template = nf_rows.iloc[0].copy() if len(nf_rows) else df_nat.iloc[0].copy()
    ph_grid = [2.0, 3.0, 3.6, 4.5, 5.5, 7.0, 8.5, 10.0]
    df_ph = pd.DataFrame([template.to_dict() for _ in ph_grid])
    df_ph["ph"] = ph_grid
    df_ph["ionic_strength_mol_m3"] = 10.0
    df_ph["zeta_mV"] = float("nan")  # Allow amphoteric IEP physics across pH < IEP (P-192)

    i_grid = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
    df_is = pd.DataFrame([template.to_dict() for _ in i_grid])
    df_is["ph"] = 7.0
    df_is["ionic_strength_mol_m3"] = i_grid

    ph_v23, _, _ = _predict_ensemble(ens_engines, ens_zpc, df_ph)
    is_v23, _, _ = _predict_ensemble(ens_engines, ens_zpc, df_is)

    # Use each membrane's OWN surface properties (or NaN if unmeasured) — NEVER clone NF270 (P-180)!
    flagship = ["SW30HR", "BW30", "XLE", "ESPA2", "NF90", "NF270", "Desal-5 DK", "HL", "TS80", "NTR-7450", "UTC-60", "ESNA1-LF"]
    mem_rows = []
    for mname in flagship:
        spec, _ = lookup_membrane(mname)
        own_surf = _own_membrane_surface_props(df_nat, spec.canonical_name)
        r = template.to_dict()
        r.update({
            "membrane_name": spec.canonical_name,
            "membrane_class": spec.membrane_class,
            "membrane_material": spec.material,
            "mwco_da": spec.mwco_da,
            "a_pwp_25_m_pa_s": spec.a_pwp_si,
            "rp_registry_m": spec.rp_m,
            "sigma_star_prior": spec.sigma_star,
            "delta_m_prior_m": spec.delta_m_m,
            "iep_prior": spec.iep,
            "contact_angle_deg": own_surf["contact_angle_deg"],
            "roughness_nm": own_surf["roughness_nm"],
            "zeta_mV": own_surf["zeta_mV"],
            "surface_energy_j_m2": own_surf["surface_energy_j_m2"],
            "pressure_pa": 10.0e5,
            "flux_measured_m_s": float("nan"),
        })
        mem_rows.append(r)
    df_mem = pd.DataFrame(mem_rows)
    b_mem = dataframe_to_batch(df_mem, "cpu")
    rp_lrns, pd_lrns = [], []
    with torch.no_grad():
        for e in ens_engines:
            o = e(b_mem)
            rp_lrns.append(o.closures.r_p_eff_m.cpu().numpy() * 1e9)
            pd_lrns.append(o.closures.p_defect.cpu().numpy() * 100.0)
    rp_reg_nm = df_mem["rp_registry_m"].to_numpy() * 1e9
    rp_mean_nm = np.mean(rp_lrns, axis=0)
    pd_mean_pct = np.mean(pd_lrns, axis=0)
    rho_rp, _ = spearmanr(rp_reg_nm, rp_mean_nm)

    print(
        f"\nM7 v2.3 Physical Audit: Spearman rho(r_p)={rho_rp:.4f} | max p_defect={np.max(pd_mean_pct):.2f}% | "
        f"pH 2->10={ph_v23[0]:.1f}%->{ph_v23[-1]:.1f}% | I 1->200={is_v23[0]:.1f}%->{is_v23[-1]:.1f}%",
        flush=True,
    )
    report["physical_audit_v23"] = {
        "rp_spearman_rho": round(float(rho_rp), 4) if np.isfinite(rho_rp) else None,
        "max_p_defect_pct": round(float(np.max(pd_mean_pct)), 2),
        "ph_sweep_v23": [round(float(x), 2) for x in ph_v23],
        "is_sweep_v23": [round(float(x), 2) for x in is_v23],
        "ph_interior_monotone_above_iep": bool(np.all(np.diff(ph_v23[2:]) >= -0.5)),
        "is_interior_monotone_nonincreasing": bool(np.all(np.diff(is_v23) <= 0.5)),
        "membranes": [
            {
                "membrane": flagship[i],
                "class": df_mem.iloc[i]["membrane_class"],
                "rp_reg_nm": round(float(rp_reg_nm[i]), 3),
                "rp_learned_nm": round(float(rp_mean_nm[i]), 3),
                "p_defect_pct": round(float(pd_mean_pct[i]), 2),
            }
            for i in range(len(flagship))
        ],
    }

    report["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_sec']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
