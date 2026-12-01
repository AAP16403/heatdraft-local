"""Command-line interface for HeatDraft v2: equation trace, gated simulation, and single-point prediction.

Fixes P-250, P-251, P-252, P-254, P-258, P-260:
  - CWD-independent default checkpoint path anchored to repo ROOT
  - Auto-detects v2.0 (BoundedMLClosures), v2.1/v2.2/v2.3 (ZoneSpecializedClosures), and versioned metadata checkpoints
  - Supports --dataset (nature, pfas, est_trocs, zenodo), bounds-checked --row, and standalone `predict` subcommand
  - Emits strict RFC-8259 JSON (`allow_nan=False`, non-finite values serialized as `null`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.ml_closures import BoundedMLClosures
from heatdraft.closures.zone_closures import ZoneSpecializedClosures
from heatdraft.constants import BAR_TO_PA, T_REF_K
from heatdraft.data.chemistry import harmonize_diffusivity_si, resolve_chemistry, stokes_einstein_radius_m
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.membrane_registry import lookup_membrane
from heatdraft.data.open_loaders import load_est_trocs_dataset, load_zenodo_2025_dataset
from heatdraft.engine import SequentialMembraneEngine
from heatdraft.gating import GatedSequentialSimulator, physical_state_from_canonical_row
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.run_m4_final import explain_single_row

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "runs" / "m4_final" / "model.pt"


def _sanitize_json(obj: Any) -> Any:
    """Convert non-finite floats and numpy scalars for strict RFC-8259 JSON (fixes P-252)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    return obj


def _load_dataset(name: str) -> pd.DataFrame:
    key = name.strip().lower()
    if key == "nature":
        return load_nature_dataset(validate=True)
    if key == "pfas":
        return load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    if key == "est_trocs":
        return load_est_trocs_dataset(enrich_abraham_from_nature=False, validate=True)
    if key == "zenodo":
        return load_zenodo_2025_dataset(validate=True)
    raise ValueError(f"Unsupported dataset {name!r}; expected one of: nature, pfas, est_trocs, zenodo")


def load_engine_from_checkpoint(ckpt_path: Path | None) -> tuple[SequentialMembraneEngine, str]:
    """Load v2.0, v2.1/v2.2/v2.3, or versioned metadata checkpoint, else Pure Textbook Physics (P-251)."""
    if ckpt_path is None or not ckpt_path.exists():
        engine = SequentialMembraneEngine(closures=LiteratureClosures(False))
        engine.eval()
        return engine, "Pure Textbook Sequential Physics (no checkpoint found)"

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
        arch = str(raw.get("architecture", "auto"))
        closures_kwargs = dict(raw.get("closures_kwargs", {}))
        router_kwargs = dict(raw.get("router_kwargs", {"temperature": 0.5, "learnable_sharpness": True}))
    elif isinstance(raw, dict):
        state_dict = raw
        arch = "auto"
        closures_kwargs = {}
        router_kwargs = {"temperature": 0.5, "learnable_sharpness": True}
    else:
        raise ValueError(f"Unrecognized checkpoint payload type: {type(raw).__name__}")

    if arch == "auto":
        keys = set(state_dict.keys())
        if any(k.startswith("closures.z1_net_sd") or k.startswith("closures.z2_net_nf") for k in keys):
            arch = "zone_specialized"
        elif any(k.startswith("closures.net_pore") for k in keys):
            arch = "bounded_ml"
        else:
            arch = "literature"

    if arch == "zone_specialized":
        closures = ZoneSpecializedClosures(**closures_kwargs)
        label = f"Zone-Specialized Physics Closures ({ckpt_path})"
    elif arch == "bounded_ml":
        closures = BoundedMLClosures(**closures_kwargs)
        label = f"ML-Tuned Empirical Closures ({ckpt_path})"
    else:
        closures = LiteratureClosures(trainable_global_scalars=any(k.startswith("closures.log_") for k in state_dict))
        label = f"Literature Physics Closures ({ckpt_path})"

    engine = SequentialMembraneEngine(closures=closures, router=RegimeRouter(**router_kwargs))
    engine.load_state_dict(state_dict)
    engine.eval()
    return engine, label


def _build_single_prediction_row(
    *,
    smiles: str,
    compound: str,
    membrane: str,
    ph: float,
    pressure_bar: float,
    temperature_c: float,
    ionic_strength_mm: float,
    pka1: float | None,
    pka2: float | None,
    zeta_mv: float | None,
    cell_type: str,
    crossflow_u_m_s: float | None,
) -> pd.DataFrame:
    """Build a 1-row canonical SI DataFrame from CLI physical arguments (fixes P-258)."""
    chem = resolve_chemistry(compound, smiles, allow_repair=False)
    v_b = chem.molar_volume_cm3_mol if math.isfinite(chem.molar_volume_cm3_mol) else 180.0
    d_si, d_src = harmonize_diffusivity_si(None, v_b)
    r_stokes = stokes_einstein_radius_m(d_si)
    spec, mem_prov = lookup_membrane(membrane)
    t_k = temperature_c + 273.15 if math.isfinite(temperature_c) else T_REF_K

    rec: dict[str, Any] = {
        "row_id": "cli_predict_0",
        "source_corpus": "cli_predict",
        "reference": "cli",
        "compound_name": compound,
        "smiles": chem.canonical_smiles,
        "inchikey": chem.inchikey,
        "smiles_repaired": chem.smiles_repaired,
        "identity_valid": chem.identity_valid,
        "mw_g_mol": chem.mw_g_mol,
        "molar_volume_cm3_mol": v_b,
        "d_bulk_25_m2_s": d_si,
        "d_bulk_source": d_src,
        "r_stokes_25_m": r_stokes,
        "r_min_proj_m": float("nan"),
        "r_max_proj_m": float("nan"),
        "asphericity": 1.0,
        "log_kow": chem.crippen_logp,
        "log_d_55": float("nan"),
        "log_d_74": float("nan"),
        "pka1": float(pka1) if pka1 is not None else float("nan"),
        "pka2": float(pka2) if pka2 is not None else float("nan"),
        "reported_charge": 0.0,
        "acid_base_type": chem.acid_base_type,
        "tpsa_a2": chem.tpsa_a2,
        "abraham_E": float("nan"),
        "abraham_S": float("nan"),
        "abraham_A": float("nan"),
        "abraham_B": float("nan"),
        "abraham_V": float("nan"),
        "is_pfas": chem.is_pfas,
        "pfas_n_cf2": chem.pfas_n_cf2,
        "pfas_headgroup": chem.pfas_headgroup,
        "membrane_name": spec.canonical_name,
        "membrane_class": spec.membrane_class,
        "membrane_material": spec.material,
        "mwco_da": spec.mwco_da,
        "a_pwp_25_m_pa_s": spec.a_pwp_si,
        "a_pwp_source": mem_prov,
        "rp_registry_m": spec.rp_m,
        "sigma_star_prior": spec.sigma_star,
        "delta_m_prior_m": spec.delta_m_m,
        "iep_prior": spec.iep,
        "zeta_mV": float(zeta_mv) if zeta_mv is not None else float("nan"),
        "delta_m_charge_mol_m3": float("nan"),
        "contact_angle_deg": float("nan"),
        "roughness_nm": float("nan"),
        "surface_energy_j_m2": float("nan"),
        "ph": float(ph),
        "pressure_pa": float(pressure_bar) * BAR_TO_PA,
        "flux_measured_m_s": float("nan"),
        "temperature_k": t_k,
        "temperature_source": "measured",
        "crossflow_u_m_s": float(crossflow_u_m_s) if crossflow_u_m_s is not None else float("nan"),
        "crossflow_u_source": "measured" if crossflow_u_m_s is not None else "missing",
        "ionic_strength_mol_m3": float(ionic_strength_mm),
        "ionic_strength_source": "measured",
        "divalent_cation_mol_m3": 0.0,
        "doc_mg_l": float("nan"),
        "feed_conc_mol_m3": 1.0e-3,
        "meas_time_s": float("nan"),
        "cell_type": cell_type,
        "input_tier": "T1" if chem.identity_valid else "T3",
        "rejection_frac": float("nan"),
        "is_censored": False,
    }
    return pd.DataFrame([rec])


def _select_row_bounds_checked(df: pd.DataFrame, row_idx: int) -> pd.DataFrame:
    if row_idx < 0 or row_idx >= len(df):
        raise SystemExit(f"Row index {row_idx} out of bounds for dataset of length {len(df)} (valid: 0..{len(df) - 1}).")
    return df.iloc[[row_idx]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HeatDraft v2 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_trace = sub.add_parser("trace", help="Print the full Stage 0->8 equation trace for a dataset row")
    p_trace.add_argument("--dataset", type=str, default="nature", choices=("nature", "pfas", "est_trocs", "zenodo"))
    p_trace.add_argument("--row", type=int, default=0, help="0-based row index in the selected dataset")
    p_trace.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT), help="Optional trained ML checkpoint")

    p_gated = sub.add_parser("gated", help="Run the strict gate-first theoretical engine (zero silent guessing)")
    p_gated.add_argument("--dataset", type=str, default="nature", choices=("nature", "pfas", "est_trocs", "zenodo"))
    p_gated.add_argument("--row", type=int, default=0, help="0-based row index in the selected dataset")

    p_pred = sub.add_parser("predict", help="Predict rejection for a single solute + membrane specification")
    p_pred.add_argument("--smiles", type=str, required=True, help="Solute SMILES string")
    p_pred.add_argument("--compound", type=str, default="CustomSolute", help="Solute label")
    p_pred.add_argument("--membrane", type=str, required=True, help="Membrane name (e.g. NF270, NF90, BW30, SW30HR)")
    p_pred.add_argument("--ph", type=float, default=7.0, help="Feed pH")
    p_pred.add_argument("--pressure-bar", type=float, default=10.0, help="Transmembrane pressure [bar]")
    p_pred.add_argument("--temperature-c", type=float, default=25.0, help="Feed temperature [C]")
    p_pred.add_argument("--ionic-strength-mm", type=float, default=10.0, help="Background ionic strength [mM]")
    p_pred.add_argument("--pka1", type=float, default=None, help="Optional pKa1")
    p_pred.add_argument("--pka2", type=float, default=None, help="Optional pKa2")
    p_pred.add_argument("--zeta-mv", type=float, default=None, help="Optional measured zeta potential [mV]")
    p_pred.add_argument("--cell-type", type=str, default="crossflow_flat", choices=("crossflow_flat", "spacer_spiral", "dead_end", "unknown"))
    p_pred.add_argument("--crossflow-u", type=float, default=None, help="Optional measured crossflow velocity [m/s]")
    p_pred.add_argument("--checkpoint", type=str, default="", help="Optional trained checkpoint (omit for Pure Physics)")

    args = parser.parse_args(argv)

    if args.cmd == "gated":
        df = _load_dataset(args.dataset)
        row = _select_row_bounds_checked(df, args.row).iloc[0]
        sim = GatedSequentialSimulator()
        res = sim.simulate(physical_state_from_canonical_row(row))
        obs = row["rejection_frac"] * 100.0 if pd.notna(row["rejection_frac"]) else None
        payload = {
            "dataset": args.dataset,
            "compound": res.compound_name,
            "membrane": res.membrane_name,
            "epistemic_mode": res.epistemic_mode,
            "active_regime": res.active_regime,
            "observed_rejection_pct": round(float(obs), 2) if (obs is not None and math.isfinite(float(obs))) else None,
            "rejection_exact_pct": res.rejection_exact_pct,
            "rejection_interval_pct": res.rejection_interval_pct,
            "missing_uncertainty_pp": res.missing_uncertainty_pp,
            "gate_counts": res.summary_counts(),
            "gates": [
                {
                    "eq_id": g.eq_id,
                    "stage": g.stage,
                    "name": g.name,
                    "status": g.status.value,
                    "selected_equation": g.selected_equation,
                    "reason": g.reason,
                }
                for g in res.gates
            ],
        }
        print(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False))
        return

    if args.cmd == "trace":
        df = _load_dataset(args.dataset)
        row_df = _select_row_bounds_checked(df, args.row)
        ckpt = Path(args.checkpoint) if args.checkpoint else None
        engine, mode = load_engine_from_checkpoint(ckpt)
        trace = explain_single_row(engine, row_df)
        trace["dataset"] = args.dataset
        trace["engine_mode"] = mode
        obs = row_df["rejection_frac"].iloc[0]
        trace["observed_rejection_pct"] = round(float(obs) * 100.0, 2) if (pd.notna(obs) and math.isfinite(float(obs))) else None
        print(json.dumps(_sanitize_json(trace), indent=2, allow_nan=False))
        return

    if args.cmd == "predict":
        row_df = _build_single_prediction_row(
            smiles=args.smiles,
            compound=args.compound,
            membrane=args.membrane,
            ph=args.ph,
            pressure_bar=args.pressure_bar,
            temperature_c=args.temperature_c,
            ionic_strength_mm=args.ionic_strength_mm,
            pka1=args.pka1,
            pka2=args.pka2,
            zeta_mv=args.zeta_mv,
            cell_type=args.cell_type,
            crossflow_u_m_s=args.crossflow_u,
        )
        ckpt = Path(args.checkpoint) if args.checkpoint else None
        engine, mode = load_engine_from_checkpoint(ckpt)
        trace = explain_single_row(engine, row_df)
        trace["engine_mode"] = mode
        print(json.dumps(_sanitize_json(trace), indent=2, allow_nan=False))
        return


if __name__ == "__main__":
    main()
