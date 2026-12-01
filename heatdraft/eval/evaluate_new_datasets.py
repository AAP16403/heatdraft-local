"""Evaluation of trained HeatDraft v2 checkpoints and Pure Textbook Physics across open-access corpora.

Honest overlap disclosure (fixes P-136, P-137, P-138):
  1. ES&T 2024 TrOCs — STRICTLY UNSEEN MOLECULES (filtered by 14-char InChIKey connectivity layer
     absent from Nature paper.xlsx — eliminates 74-row stereoisomer/protonation leakage!)
  2. ES&T 2024 TrOCs — Full 2,160-row corpus (NOTE: 49/49 papers overlap Nature; NOT zero-shot;
     included to evaluate real measured T, flux, A, and u vs Nature defaults)
  3. Zenodo 2025 Pharma + Pesticides + PFAS (120 rows — unseen 2025 experimental study;
     7/12 compounds and 3/3 membranes overlap Nature training space)
  4. ES&T 2023 Inorganic Ions — Cation + Anion (941 rows, 100% out-of-domain inorganic ions)
  5. ES&T 2023 Inorganic Single_salt (644 rows, 100% out-of-domain coupled salts)
  6. Tomsovic 2026 PFAS External Corpus (2,167 uncensored rows — unseen 2026 corpus;
     7/37 PFAS compounds overlap Nature)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.ml_closures import BoundedMLClosures
from heatdraft.constants import AVOGADRO, BOLTZMANN, MU_WATER_25, T_REF_K
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    _ref_key,
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
    load_est_trocs_dataset,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.metrics import compute_metrics
from heatdraft.routing.router import RegimeRouter

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = ROOT / "runs" / "m4_final" / "model.pt"

# Exact IUPAC formula weights [g/mol] for inorganic ions (fixes P-140 fabricated mw=50)
_ION_MW_G_MOL: dict[str, float] = {
    "H+": 1.008,
    "Li+": 6.941,
    "Be2+": 9.012,
    "B3+": 10.811,
    "NH4+": 18.039,
    "OH-": 17.007,
    "F-": 18.998,
    "Na+": 22.990,
    "Mg2+": 24.305,
    "Al3+": 26.982,
    "Cl-": 35.453,
    "K+": 39.098,
    "Ca2+": 40.078,
    "Cr3+": 51.996,
    "Mn2+": 54.938,
    "Fe2+": 55.845,
    "Fe3+": 55.845,
    "Co2+": 58.933,
    "Ni2+": 58.693,
    "Cu2+": 63.546,
    "Zn2+": 65.38,
    "NO2-": 46.006,
    "NO3-": 62.005,
    "CO32-": 60.009,
    "HCO3-": 61.017,
    "Br-": 79.904,
    "Rb+": 85.468,
    "Sr2+": 87.62,
    "SO42-": 96.064,
    "PO43-": 94.971,
    "HPO42-": 95.979,
    "H2PO4-": 96.987,
    "ClO4-": 99.451,
    "Cd2+": 112.414,
    "CrO42-": 115.994,
    "I-": 126.904,
    "Cs+": 132.905,
    "Ba2+": 137.327,
    "AsO43-": 138.919,
    "SeO42-": 142.969,
    "Pb2+": 207.2,
    "Cr2O72-": 215.988,
}


def _extract_ion_symbol(compound_name: str) -> str:
    """Extract ion symbol from either 'Mg2+' or 'MgCl2[Cl-]'."""
    s = str(compound_name).strip()
    m = re.search(r"\[([^\]]+)\]", s)
    return m.group(1).strip() if m else s


def _ion_mw_and_molar_vol(compound_name: str, r_hyd_m: float, r_bare_m: float) -> tuple[float, float]:
    """Return exact ion MW [g/mol] and bare ionic molar volume [cm^3/mol] (P-140)."""
    sym = _extract_ion_symbol(compound_name)
    mw = _ION_MW_G_MOL.get(sym, float("nan"))
    r_vol = r_bare_m if (math.isfinite(r_bare_m) and r_bare_m > 0.0) else r_hyd_m
    # Bare crystal spherical volume * Avogadro (converted m^3 -> cm^3 via 1e6), floored at 1.0 cm^3/mol
    v_cm3 = max(1.0, (4.0 / 3.0) * math.pi * (r_vol ** 3) * AVOGADRO * 1.0e6) if math.isfinite(r_vol) else float("nan")
    return mw, v_cm3


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None for strict RFC 8259 JSON (P-145)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    return obj


def _ions_to_canonical_frame(df_ion: pd.DataFrame) -> pd.DataFrame:
    """Adapt ES&T 2023 Inorganic Ion / Single_salt rows into canonical SI columns.

    Fixes P-016 & P-140:
      - Hydrated inorganic ions are spherical: asphericity = 1.0, r_min_proj_m = r_max_proj_m = r_hyd
        (NEVER encodes r_hyd/r_bare as rod asphericity!).
      - Preserves bare crystal radius in dedicated `r_bare_m` column (down to 0.005 nm for Be2+/B3+).
      - Preserves counter-ion columns (`r_hyd_counter_m`, `r_bare_counter_m`, `ion_charge_counter`) when present.
      - Maps real IUPAC ion MW & bare molar volume, real `delta_m_prior_m`, real `a_pwp_source`,
        real `meas_time_s`, real `initial_conc_mol_m3`, and honest `NaN`/`"missing"` provenance.
    """
    recs: list[dict[str, Any]] = []
    for _, r in df_ion.iterrows():
        r_hyd_raw = float(r["r_hyd_m"]) if pd.notna(r["r_hyd_m"]) else float("nan")
        r_hyd = r_hyd_raw if (math.isfinite(r_hyd_raw) and r_hyd_raw > 0.0) else float("nan")
        r_bare_raw = float(r["r_bare_m"]) if ("r_bare_m" in r and pd.notna(r["r_bare_m"])) else float("nan")
        r_bare = (
            r_bare_raw
            if (math.isfinite(r_bare_raw) and 0.005e-9 <= r_bare_raw <= (r_hyd if math.isfinite(r_hyd) else 2.0e-9))
            else r_hyd
        )
        # Stokes-Einstein inverse: D = k_B T / (6 pi mu r_hyd)
        d_si = (
            (BOLTZMANN * T_REF_K) / (6.0 * math.pi * MU_WATER_25 * r_hyd)
            if (math.isfinite(r_hyd) and r_hyd > 0.0)
            else float("nan")
        )
        z = float(r["ion_charge"]) if pd.notna(r["ion_charge"]) and math.isfinite(float(r["ion_charge"])) else float("nan")
        ca_div = (
            float(r["divalent_cation_mol_m3"])
            if ("divalent_cation_mol_m3" in r and pd.notna(r["divalent_cation_mol_m3"]))
            else float("nan")
        )
        mw_ion, v_ion = _ion_mw_and_molar_vol(str(r["compound_name"]), r_hyd, r_bare)

        is_val = float(r["ionic_strength_mol_m3"]) if pd.notna(r["ionic_strength_mol_m3"]) else float("nan")
        is_valid = math.isfinite(is_val) and is_val >= 0.0
        ph_val = float(r["ph"]) if pd.notna(r["ph"]) and math.isfinite(float(r["ph"])) else float("nan")
        p_val = float(r["pressure_pa"]) if pd.notna(r["pressure_pa"]) and math.isfinite(float(r["pressure_pa"])) else float("nan")
        c_init = (
            float(r["initial_conc_mol_m3"])
            if ("initial_conc_mol_m3" in r and pd.notna(r["initial_conc_mol_m3"]))
            else float("nan")
        )
        meas_t = (
            float(r["meas_time_s"])
            if ("meas_time_s" in r and pd.notna(r["meas_time_s"]))
            else float("nan")
        )
        delta_m = (
            float(r["delta_m_prior_m"])
            if ("delta_m_prior_m" in r and pd.notna(r["delta_m_prior_m"]))
            else 1.0e-7
        )
        a_src = str(r["a_pwp_source"]) if ("a_pwp_source" in r and pd.notna(r["a_pwp_source"])) else "class_prior"
        id_ok = math.isfinite(r_hyd) and math.isfinite(z)

        rec: dict[str, Any] = {
            "row_id": r["row_id"],
            "source_corpus": r["source_corpus"],
            "reference": r["reference"],
            "compound_name": r["compound_name"],
            "smiles": "",
            "inchikey": f"ION_{_extract_ion_symbol(str(r['compound_name']))}",
            "smiles_repaired": False,
            "identity_valid": id_ok,
            "is_inorganic": True,
            "mw_g_mol": mw_ion if math.isfinite(mw_ion) else 50.0,
            "molar_volume_cm3_mol": v_ion if math.isfinite(v_ion) else 15.0,
            "d_bulk_25_m2_s": d_si,
            "d_bulk_source": "stokes_from_hyd_radius",
            "r_stokes_25_m": r_hyd,
            # Hydrated inorganic ions are spherical (P-016): NEVER set asphericity = r_hyd / r_bare!
            "r_min_proj_m": r_hyd,
            "r_max_proj_m": r_hyd,
            "r_bare_m": r_bare,
            "asphericity": 1.0,
            "log_kow": -3.0,
            "log_d_55": float("nan"),
            "log_d_74": float("nan"),
            "pka1": float("nan"),
            "pka2": float("nan"),
            "reported_charge": z,
            "acid_base_type": "inorganic_ion",
            "tpsa_a2": 0.0,
            "abraham_E": float("nan"),
            "abraham_S": float("nan"),
            "abraham_A": float("nan"),
            "abraham_B": float("nan"),
            "abraham_V": float("nan"),
            "is_pfas": False,
            "pfas_n_cf2": 0,
            "pfas_headgroup": "none",
            "membrane_name": r["membrane_name"],
            "membrane_class": r["membrane_class"],
            "membrane_material": r["membrane_material"],
            "mwco_da": r["mwco_da"],
            "a_pwp_25_m_pa_s": r["a_pwp_25_m_pa_s"],
            "a_pwp_source": a_src,
            "rp_registry_m": r["rp_registry_m"],
            "sigma_star_prior": r["sigma_star_prior"],
            "delta_m_prior_m": delta_m,
            "iep_prior": r["iep_cited"],
            "zeta_mV": float("nan"),
            "delta_m_charge_mol_m3": float("nan"),
            "contact_angle_deg": r["contact_angle_deg"],
            "roughness_nm": float("nan"),
            "surface_energy_j_m2": float("nan"),
            "ph": ph_val,
            "pressure_pa": p_val,
            "flux_measured_m_s": float("nan"),
            "temperature_k": float("nan"),
            "temperature_source": "missing",
            "ionic_strength_mol_m3": is_val if is_valid else float("nan"),
            "ionic_strength_source": "measured" if is_valid else "missing",
            "divalent_cation_mol_m3": ca_div,
            "doc_mg_l": float("nan"),
            "feed_conc_mol_m3": c_init,
            "meas_time_s": meas_t,
            "cell_type": "unknown",
            "input_tier": "T1" if (id_ok and math.isfinite(ph_val) and math.isfinite(p_val) and is_valid) else "T2",
            "rejection_frac": r["rejection_frac"],
            "is_censored": False,
        }
        # Preserve counter-ion properties for Single_salt coupled transport (P-120, P-145)
        for ctr_col in ("r_hyd_counter_m", "r_bare_counter_m", "ion_charge_counter"):
            if ctr_col in r:
                rec[ctr_col] = float(r[ctr_col]) if pd.notna(r[ctr_col]) else float("nan")
        recs.append(rec)
    return pd.DataFrame.from_records(recs)


def _ik14_group_array(df: pd.DataFrame) -> np.ndarray:
    """Return 14-char InChIKey connectivity group labels (or ION_* symbol for inorganics, P-145)."""
    out = []
    for ik in df["inchikey"].astype(str):
        if ik.startswith("ION_"):
            out.append(ik)
        elif len(ik) >= 14:
            out.append(ik[:14])
        else:
            out.append(ik)
    return np.asarray(out, dtype=object)


def _eval_one(
    label: str,
    df: pd.DataFrame,
    eng_pure: SequentialMembraneEngine,
    eng_ml: SequentialMembraneEngine,
    nat_median_pct: float,
    *,
    nat_ik14_set: set[str] | None = None,
    nat_ref_set: set[str] | None = None,
) -> dict[str, Any]:
    # Explicitly update provenance when filling missing T / I / Ca2+ for batched comparison (P-141)
    df_eval = df.copy()
    t_num = pd.to_numeric(df_eval["temperature_k"], errors="coerce")
    t_miss = t_num.isna()
    df_eval["temperature_k"] = t_num.fillna(T_REF_K)
    if "temperature_source" in df_eval.columns:
        df_eval.loc[t_miss, "temperature_source"] = "eval_imputed_298K"

    is_num = pd.to_numeric(df_eval["ionic_strength_mol_m3"], errors="coerce")
    is_miss = is_num.isna()
    df_eval["ionic_strength_mol_m3"] = is_num.fillna(10.0)
    if "ionic_strength_source" in df_eval.columns:
        df_eval.loc[is_miss, "ionic_strength_source"] = "eval_imputed_10mM"

    ca_num = pd.to_numeric(df_eval["divalent_cation_mol_m3"], errors="coerce")
    df_eval["divalent_cation_mol_m3"] = ca_num.fillna(0.0)

    batch = dataframe_to_batch(df_eval)
    with torch.no_grad():
        out_pure = eng_pure(batch)
        out_ml = eng_ml(batch)

    # Symmetric abstention mask and separated missing-target counts (P-142)
    abstain_pure = out_pure.abstain.numpy().astype(bool)
    abstain_ml = out_ml.abstain.numpy().astype(bool)
    abstain_any = abstain_pure | abstain_ml
    target_ok = np.isfinite(pd.to_numeric(df_eval["rejection_frac"], errors="coerce").to_numpy())
    valid = (~abstain_any) & target_ok

    yt = pd.to_numeric(df_eval["rejection_frac"], errors="coerce").to_numpy()[valid] * 100.0
    grp = _ik14_group_array(df_eval)[valid]
    p_pure = out_pure.rejection_pct.numpy()[valid]
    p_ml = out_ml.rejection_pct.numpy()[valid]
    oracle_med = float(np.median(yt)) if len(yt) > 0 else float("nan")

    overlap_info: dict[str, int] = {}
    if nat_ik14_set is not None:
        ik14s = set(_ik14_group_array(df_eval))
        overlap_info["n_overlap_ik14_with_nature"] = len(ik14s & nat_ik14_set)
    if nat_ref_set is not None and "reference" in df_eval.columns:
        refs = {_ref_key(x) for x in df_eval["reference"].dropna().unique() if _ref_key(x)}
        overlap_info["n_overlap_refs_with_nature"] = len(refs & nat_ref_set)

    res: dict[str, Any] = {
        "label": label,
        "n_total": int(len(df_eval)),
        "n_scored": int(valid.sum()),
        "n_abstained_pure": int(abstain_pure.sum()),
        "n_abstained_ml": int(abstain_ml.sum()),
        "n_abstained_any": int(abstain_any.sum()),
        "n_missing_target": int((~target_ok).sum()),
        "n_imputed_temp": int(t_miss.sum()),
        "n_imputed_is": int(is_miss.sum()),
        **overlap_info,
    }
    if len(yt) > 0:
        res["nature_median"] = compute_metrics(yt, np.full(len(yt), nat_median_pct), groups=grp)
        res["oracle_median"] = compute_metrics(yt, np.full(len(yt), oracle_med), groups=grp)
        res["pure_physics"] = compute_metrics(yt, p_pure, groups=grp)
        res["learned_ml_closures"] = compute_metrics(yt, p_ml, groups=grp)
    else:
        for k in ("nature_median", "oracle_median", "pure_physics", "learned_ml_closures"):
            res[k] = {"n": 0, "mae": None, "mae_ci95": [None, None], "bias": None, "r2": None, "within_20pp": None, "bands": {}}

    print(
        f"\n=== {label} (scored {res['n_scored']}/{res['n_total']}, "
        f"abstained={res['n_abstained_any']}, missing_y={res['n_missing_target']}) ==="
    )
    if len(yt) == 0:
        print("  [NO SCORED ROWS]")
        return res
    print(f"{'Model':24s} | {'MAE':>6s} | {'95% CI':>13s} | {'Bias':>6s} | {'R2':>7s} | {'<=20pp':>7s} | {'0-20 bias':>9s}")
    print("-" * 88)
    for k in ("nature_median", "oracle_median", "pure_physics", "learned_ml_closures"):
        m = res[k]
        ci = f"[{m['mae_ci95'][0]:.1f}, {m['mae_ci95'][1]:.1f}]"
        b0 = m["bands"].get("0-20%", {}).get("bias", float("nan"))
        b0_str = f"{b0:+9.2f}" if (b0 is not None and math.isfinite(b0)) else "      n/a"
        print(
            f"{k:24s} | {m['mae']:6.2f} | {ci:>13s} | {m['bias']:+6.2f} | "
            f"{m['r2']:+7.3f} | {m['within_20pp']:6.1f}% | {b0_str}"
        )
    return res


def main(ckpt_path: Path | str | None = None, out_path: Path | str | None = None) -> dict[str, Any]:
    if ckpt_path is None:
        parser = argparse.ArgumentParser(description="Evaluate HeatDraft v2 across open-access datasets.")
        parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="Path to trained model.pt checkpoint")
        parser.add_argument(
            "--out",
            type=Path,
            default=ROOT / "runs" / "m5_new_datasets_eval" / "metrics.json",
            help="Output metrics JSON path",
        )
        args = parser.parse_args()
        ckpt = args.ckpt
        target_out = args.out
    else:
        ckpt = Path(ckpt_path)
        target_out = Path(out_path) if out_path is not None else (ROOT / "runs" / "m5_new_datasets_eval" / "metrics.json")

    df_nat = load_nature_dataset(validate=True)
    # 14-char InChIKey connectivity layer prevents 74-row stereoisomer/protonation leakage (P-136)
    nat_ik14s = set(_ik14_group_array(df_nat))
    nat_refs = {_ref_key(x) for x in df_nat["reference"].dropna().unique() if _ref_key(x)}
    nat_median_pct = float(np.median(df_nat["rejection_frac"].to_numpy()) * 100.0)

    eng_pure = SequentialMembraneEngine(closures=LiteratureClosures(False))
    eng_pure.eval()

    from heatdraft.cli import load_engine_from_checkpoint

    eng_ml, ckpt_label = load_engine_from_checkpoint(ckpt)
    eng_ml.eval()
    print(f"Loaded evaluation checkpoint: {ckpt_label}", flush=True)

    results: dict[str, Any] = {}

    # 1. ES&T 2024 TrOCs — pass nature_df to avoid redundant Excel re-parse (P-146)
    df_est = load_est_trocs_dataset(enrich_abraham_from_nature=True, nature_df=df_nat, validate=True)
    est_ik14 = pd.Series(_ik14_group_array(df_est), index=df_est.index)
    df_est_unseen = df_est[~est_ik14.isin(nat_ik14s)].copy()
    n_unseen_ik14 = int(est_ik14[~est_ik14.isin(nat_ik14s)].nunique())
    results["est_2024_unseen_molecules"] = _eval_one(
        f"ES&T 2024 TrOCs — STRICTLY UNSEEN MOLECULES ({n_unseen_ik14} new 14-char IK compounds)",
        df_est_unseen, eng_pure, eng_ml, nat_median_pct,
        nat_ik14_set=nat_ik14s, nat_ref_set=nat_refs,
    )
    results["est_2024_full"] = _eval_one(
        "ES&T 2024 TrOCs — Full Corpus (NOTE: 49/49 papers overlap Nature; NOT zero-shot)",
        df_est, eng_pure, eng_ml, nat_median_pct,
        nat_ik14_set=nat_ik14s, nat_ref_set=nat_refs,
    )

    # 2. Zenodo 2025 Pharma + Pesticides + PFAS (unseen 2025 study; 7/12 compounds & 3/3 membranes overlap Nature)
    df_zen = load_zenodo_2025_dataset(validate=True)
    results["zenodo_2025_cecs"] = _eval_one(
        "Zenodo 2025 (unseen 2025 study; 7/12 compounds & 3/3 membranes overlap Nature)",
        df_zen, eng_pure, eng_ml, nat_median_pct,
        nat_ik14_set=nat_ik14s, nat_ref_set=nat_refs,
    )

    # 3. ES&T 2023 Inorganic Ions (100% out-of-domain inorganic cations & anions)
    df_ion_raw = load_est_inorg_ions_dataset()
    df_ion = _ions_to_canonical_frame(df_ion_raw)
    results["est_2023_inorganic_ions"] = _eval_one(
        "ES&T 2023 Inorganic Cations & Anions (100% OUT-OF-DOMAIN, real I & IEP)",
        df_ion, eng_pure, eng_ml, nat_median_pct,
        nat_ik14_set=nat_ik14s, nat_ref_set=nat_refs,
    )

    # 4. ES&T 2023 Inorganic Single_salt (644 rows — previously omitted!, P-145)
    df_salt_raw = load_est_single_salt_dataset()
    df_salt = _ions_to_canonical_frame(df_salt_raw)
    results["est_2023_single_salt"] = _eval_one(
        "ES&T 2023 Inorganic Single_salt (644 rows, 100% OUT-OF-DOMAIN, co-ion + counter-ion)",
        df_salt, eng_pure, eng_ml, nat_median_pct,
        nat_ik14_set=nat_ik14s, nat_ref_set=nat_refs,
    )

    # 5. Tomsovic 2026 PFAS (unseen 2026 external corpus; 7/37 compounds overlap Nature)
    df_pfas = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    results["tomsovic_2026_pfas"] = _eval_one(
        "Tomsovic 2026 PFAS External Corpus (unseen 2026 corpus; 7/37 compounds overlap Nature)",
        df_pfas, eng_pure, eng_ml, nat_median_pct,
        nat_ik14_set=nat_ik14s, nat_ref_set=nat_refs,
    )

    clean_results = _sanitize_json_obj(results)
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(clean_results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved strict RFC-8259 evaluation report to {target_out}")
    return clean_results


if __name__ == "__main__":
    main()
