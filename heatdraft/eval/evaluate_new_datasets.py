"""Zero-shot evaluation of the trained HeatDraft v2 model (runs/m4_final/model.pt)
and Pure Textbook Sequential Physics on ALL newly downloaded open-access datasets.

Zero retraining on any new dataset — strictly tests out-of-sample transfer:
  1. ES&T 2024 TrOCs (es3c08523) — Strictly Unseen Molecules (absent from Nature paper.xlsx)
  2. ES&T 2024 TrOCs (es3c08523) — Full 2,160-row corpus (with real T, flux, A, u)
  3. Zenodo 2025 Pharma + Pesticides + PFAS (120 rows, 100% unseen 2025 experiment)
  4. ES&T 2023 Inorganic Ions (941 Cation + Anion rows, 100% out-of-domain inorganic ions!)
  5. Tomsovic 2026 PFAS (2,167 scored rows, frozen external corpus)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.ml_closures import BoundedMLClosures
from heatdraft.constants import BOLTZMANN, MU_WATER_25, T_REF_K
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_est_trocs_dataset,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.metrics import compute_metrics
from heatdraft.routing.router import RegimeRouter

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = ROOT / "runs" / "m4_final" / "model.pt"


def _ions_to_canonical_frame(df_ion: pd.DataFrame) -> pd.DataFrame:
    """Adapt ES&T 2023 Inorganic Ion rows (hydrated radius + ion charge + real I + cited IEP)
    into the canonical SI columns expected by dataframe_to_batch (zero SMILES/organics).
    """
    recs = []
    for _, r in df_ion.iterrows():
        r_hyd = float(r["r_hyd_m"]) if math.isfinite(float(r["r_hyd_m"])) else 0.33e-9
        r_bare_raw = float(r.get("r_bare_m", float("nan"))) if "r_bare_m" in r else float("nan")
        r_bare = r_bare_raw if (math.isfinite(r_bare_raw) and 0.04e-9 <= r_bare_raw <= r_hyd) else r_hyd
        # Stokes-Einstein inverse: D = k_B T / (6 pi mu r_hyd)
        d_si = (BOLTZMANN * T_REF_K) / (6.0 * math.pi * MU_WATER_25 * r_hyd)
        z = float(r["ion_charge"]) if math.isfinite(float(r["ion_charge"])) else 0.0
        ca_div = float(r.get("divalent_cation_mol_m3", 0.0)) if "divalent_cation_mol_m3" in r else 0.0
        recs.append({
            "row_id": r["row_id"],
            "source_corpus": r["source_corpus"],
            "reference": r["reference"],
            "compound_name": r["compound_name"],
            "smiles": "",
            "inchikey": f"ION_{r['compound_name']}",
            "smiles_repaired": False,
            "identity_valid": True,
            "mw_g_mol": 50.0,
            "molar_volume_cm3_mol": 30.0,
            "d_bulk_25_m2_s": d_si,
            "d_bulk_source": "stokes_from_hyd_radius",
            "r_stokes_25_m": r_hyd,
            "r_min_proj_m": r_bare,
            "r_max_proj_m": r_hyd,
            "asphericity": float(np.clip(r_hyd / max(r_bare, 0.05e-9), 1.0, 5.0)),
            "log_kow": -3.0,
            "log_d_55": float("nan"),
            "log_d_74": float("nan"),
            "pka1": float("nan"),
            "pka2": float("nan"),
            "reported_charge": z,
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
            "a_pwp_source": "registry",
            "rp_registry_m": r["rp_registry_m"],
            "sigma_star_prior": r["sigma_star_prior"],
            "delta_m_prior_m": 1.0e-7,
            "iep_prior": r["iep_cited"],
            "zeta_mV": float("nan"),
            "delta_m_charge_mol_m3": float("nan"),
            "contact_angle_deg": r["contact_angle_deg"],
            "roughness_nm": float("nan"),
            "surface_energy_j_m2": float("nan"),
            "ph": r["ph"] if math.isfinite(float(r["ph"])) else 6.5,
            "pressure_pa": r["pressure_pa"] if math.isfinite(float(r["pressure_pa"])) else 5.0e5,
            "flux_measured_m_s": float("nan"),
            "temperature_k": T_REF_K,
            "temperature_source": "prior_298K",
            "ionic_strength_mol_m3": r["ionic_strength_mol_m3"] if math.isfinite(float(r["ionic_strength_mol_m3"])) else 10.0,
            "ionic_strength_source": "measured",
            "divalent_cation_mol_m3": ca_div if math.isfinite(ca_div) else 0.0,
            "doc_mg_l": float("nan"),
            "feed_conc_mol_m3": 1.0,
            "meas_time_s": float("nan"),
            "cell_type": "unknown",
            "input_tier": "T1",
            "rejection_frac": r["rejection_frac"],
            "is_censored": False,
        })
    return pd.DataFrame.from_records(recs)


def _eval_one(
    label: str,
    df: pd.DataFrame,
    eng_pure: SequentialMembraneEngine,
    eng_ml: SequentialMembraneEngine,
    nat_median_pct: float,
) -> dict:
    # Fill NaN temperature/I safely ONLY for batched tensor comparison (while still flagging abstain on invalid ID)
    df_eval = df.copy()
    df_eval["temperature_k"] = pd.to_numeric(df_eval["temperature_k"], errors="coerce").fillna(T_REF_K)
    df_eval["ionic_strength_mol_m3"] = pd.to_numeric(df_eval["ionic_strength_mol_m3"], errors="coerce").fillna(10.0)
    df_eval["divalent_cation_mol_m3"] = pd.to_numeric(df_eval["divalent_cation_mol_m3"], errors="coerce").fillna(0.0)

    batch = dataframe_to_batch(df_eval)
    with torch.no_grad():
        out_pure = eng_pure(batch)
        out_ml = eng_ml(batch)

    valid = (~out_ml.abstain.numpy()) & np.isfinite(df_eval["rejection_frac"].to_numpy())
    yt = df_eval["rejection_frac"].to_numpy()[valid] * 100.0
    grp = df_eval["inchikey"].to_numpy()[valid]
    p_pure = out_pure.rejection_pct.numpy()[valid]
    p_ml = out_ml.rejection_pct.numpy()[valid]
    oracle_med = float(np.median(yt))

    res = {
        "n_total": int(len(df_eval)),
        "n_scored": int(valid.sum()),
        "n_abstained": int((~valid).sum()),
        "nature_median": compute_metrics(yt, np.full(len(yt), nat_median_pct), groups=grp),
        "oracle_median": compute_metrics(yt, np.full(len(yt), oracle_med), groups=grp),
        "pure_physics": compute_metrics(yt, p_pure, groups=grp),
        "learned_ml_closures": compute_metrics(yt, p_ml, groups=grp),
    }

    print(f"\n=== {label} (scored {res['n_scored']}/{res['n_total']}, abstained={res['n_abstained']}) ===")
    print(f"{'Model':24s} | {'MAE':>6s} | {'95% CI':>13s} | {'Bias':>6s} | {'R2':>7s} | {'<=20pp':>7s} | {'0-20 bias':>9s}")
    print("-" * 88)
    for k in ("nature_median", "oracle_median", "pure_physics", "learned_ml_closures"):
        m = res[k]
        ci = f"[{m['mae_ci95'][0]:.1f}, {m['mae_ci95'][1]:.1f}]"
        b0 = m["bands"]["0-20%"]["bias"]
        b0_str = f"{b0:+9.2f}" if math.isfinite(b0) else "      n/a"
        print(
            f"{k:24s} | {m['mae']:6.2f} | {ci:>13s} | {m['bias']:+6.2f} | "
            f"{m['r2']:+7.3f} | {m['within_20pp']:6.1f}% | {b0_str}"
        )
    return res


def main() -> None:
    df_nat = load_nature_dataset(validate=True)
    nat_iks = set(df_nat["inchikey"].dropna().unique())
    nat_median_pct = float(np.median(df_nat["rejection_frac"].to_numpy()) * 100.0)

    eng_pure = SequentialMembraneEngine(closures=LiteratureClosures(False))
    eng_pure.eval()

    eng_ml = SequentialMembraneEngine(
        closures=BoundedMLClosures(hidden_dim=16, dropout=0.15),
        router=RegimeRouter(temperature=0.5, learnable_sharpness=True),
    )
    eng_ml.load_state_dict(torch.load(DEFAULT_CKPT, map_location="cpu", weights_only=True))
    eng_ml.eval()

    results = {}

    # 1. ES&T 2024 TrOCs (strictly unseen molecules + full corpus)
    df_est = load_est_trocs_dataset()
    df_est_unseen = df_est[~df_est["inchikey"].isin(nat_iks)].copy()
    results["est_2024_unseen_molecules"] = _eval_one(
        f"ES&T 2024 TrOCs — STRICTLY UNSEEN MOLECULES ({df_est_unseen['inchikey'].nunique()} new compounds)",
        df_est_unseen, eng_pure, eng_ml, nat_median_pct,
    )
    results["est_2024_full"] = _eval_one(
        "ES&T 2024 TrOCs — Full Corpus (real T, flux, A, u)",
        df_est, eng_pure, eng_ml, nat_median_pct,
    )

    # 2. Zenodo 2025 Pharma + Pesticides + PFAS (100% unseen 2025 experimental study!)
    df_zen = load_zenodo_2025_dataset()
    results["zenodo_2025_cecs"] = _eval_one(
        "Zenodo 2025 (12 CECs x pH 4/7/10 x SW30HR/DK/NF270, 100% UNSEEN)",
        df_zen, eng_pure, eng_ml, nat_median_pct,
    )

    # 3. ES&T 2023 Inorganic Ions (100% out-of-domain inorganic cations & anions!)
    df_ion_raw = load_est_inorg_ions_dataset()
    df_ion = _ions_to_canonical_frame(df_ion_raw)
    results["est_2023_inorganic_ions"] = _eval_one(
        "ES&T 2023 Inorganic Cations & Anions (100% OUT-OF-DOMAIN, real I & IEP)",
        df_ion, eng_pure, eng_ml, nat_median_pct,
    )

    # 4. Tomsovic 2026 PFAS (frozen external corpus)
    df_pfas = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    results["tomsovic_2026_pfas"] = _eval_one(
        "Tomsovic 2026 PFAS External Corpus (100% UNSEEN)",
        df_pfas, eng_pure, eng_ml, nat_median_pct,
    )

    out_path = ROOT / "runs" / "m5_new_datasets_eval" / "metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation report to {out_path}")


if __name__ == "__main__":
    main()
