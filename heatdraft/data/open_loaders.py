"""Academic-grade loaders for peer-reviewed open datasets (zero silent guessing).

Datasets supported:
  1. ES&T 2024 Trace Organic Contaminants on Polyamide Membranes (es3c08523_si_001.xlsx, 2,160 rows):
     - Real measured Temperature, Pure-Water Flux, Filtration duration, Pressure, pH, and
       Cross-flow velocity (0 < u <= 200 cm/s -> m/s; > 200 cm/s quarantined as dead-end RPM).
     - Strictly leaves missing ionic strength as NaN / "missing" (NEVER guesses 10 mM!).
  2. Unified Deduplicated TrOC Corpus:
     - Combines es3c08523 (49 refs, 2,160 rows) + non-overlapping Nature refs (71 rows) with
       strict NFKC reference deduplication, single-pass Nature loading, and strict NaN/"missing"
       parity on Nature's unmeasured T & I.
  3. ES&T 2023 Inorganic Ion Rejection (es2c08384_si_002.xlsx):
     - load_est_inorg_ions_dataset: Cation (463) + Anion (478) = 941 rows.
     - load_est_single_salt_dataset: Single_salt (644 rows) with both co-ion AND counter-ion
       radii/charges preserved for coupled salt transport.
  4. Zenodo 17732831 (Membranes 2025, 120 rows: 12 CECs x pH 4/7/10 x SW30HR/Desal-5 DK/NF270).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from heatdraft.constants import (
    BAR_TO_PA,
    KPA_TO_PA,
    LMH_PER_BAR_TO_SI,
    LMH_TO_M_S,
    NM_TO_M,
)
from heatdraft.data.chemistry import (
    harmonize_diffusivity_si,
    normalize_compound_name,
    resolve_chemistry,
    stokes_einstein_radius_m,
)
from heatdraft.data.loaders import _assign_input_tier, _norm_ref, load_nature_dataset
from heatdraft.data.membrane_registry import lookup_membrane
from heatdraft.data.schema import validate_canonical_frame

ROOT = Path(__file__).resolve().parents[2]
OPEN_CORPUS = ROOT / "datasets" / "open_corpus"
EST_TROCS_PATH = OPEN_CORPUS / "figshare_25431100_est_trocs_polyamide" / "es3c08523_si_001.xlsx"
EST_IONS_PATH = OPEN_CORPUS / "figshare_22272254_est_inorg_ions" / "es2c08384_si_002.xlsx"
ZENODO_2025_PATH = OPEN_CORPUS / "zenodo_17732831_pharma_pest_pfas_membranes" / "Data Membranes - Excel file.xlsx"

# Verified canonical SMILES, pKa, and exact acid/base type for the 12 compounds in Zenodo 17732831
# Tuple: (SMILES, pKa1, pKa2, ion_type) where ion_type in {"acid", "base", "amphoteric", "neutral"} (P-112, P-121)
_ZENODO_2025_CHEM: dict[str, tuple[str, float | None, float | None, str]] = {
    "Acetaminophen":  ("CC(=O)Nc1ccc(O)cc1", 9.38, None, "acid"),
    "Acetamiprid":    ("CC(=NC#N)N(C)Cc1ccc(Cl)nc1", 0.70, None, "base"),
    "Bezafibrate":    ("CC(C)(Oc1ccc(CCNC(=O)c2ccc(Cl)cc2)cc1)C(=O)O", 3.61, None, "acid"),
    "Carbamazepine":  ("NC(=O)N1c2ccccc2C=Cc2ccccc21", None, None, "neutral"),
    "Carbofuran":     ("CNC(=O)Oc1cccc2c1OC(C)(C)C2", None, None, "neutral"),
    "Clarithromycin": ("CC[C@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@@H]([C@H]2O)N(C)C)[C@](C)(OC)C[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@]1(C)O", 8.99, None, "base"),
    "Malathion":      ("CCOC(=O)CC(SP(=S)(OC)OC)C(=O)OCC", None, None, "neutral"),
    "Ofloxacin":      ("CC1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23", 5.97, 8.28, "amphoteric"),
    "PFBS":           ("O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", -3.3, None, "acid"),
    "PFOS":           ("O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", -3.3, None, "acid"),
    "Propiconazole":  ("CCCC1COC(Cn2cncn2)(c2ccc(Cl)cc2Cl)O1", 1.09, None, "base"),
    "Salbutamol":     ("CC(C)(C)NCC(O)c1ccc(O)c(CO)c1", 9.40, 10.12, "amphoteric"),
}


def _f(val: Any) -> float:
    try:
        x = float(val)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _ref_key(val: Any) -> str:
    """Alphanumeric-only normalized reference key resilient to spacing/ligature typos (e.g. 'Waterwith' vs 'Water with')."""
    return re.sub(r"[^a-z0-9]+", "", _norm_ref(val).lower())


def _find_col(columns: Any, predicate: Any, fallback: str | None = None) -> str:
    for c in columns:
        if predicate(str(c)):
            return str(c)
    if fallback is not None and fallback in columns:
        return fallback
    raise KeyError(f"Required column not found in sheet columns: {list(columns)}")


def _exact_formal_charge_at_ph(
    ph: float,
    pka1: float | None,
    pka2: float | None,
    ion_type: str,
) -> float:
    """Compute exact Henderson-Hasselbalch formal charge at operating pH (P-112, P-121)."""
    if not math.isfinite(ph) or ion_type == "neutral":
        return 0.0
    if ion_type == "acid" and pka1 is not None:
        return -1.0 / (1.0 + 10.0 ** max(-30.0, min(30.0, pka1 - ph)))
    if ion_type == "base" and pka1 is not None:
        return 1.0 / (1.0 + 10.0 ** max(-30.0, min(30.0, ph - pka1)))
    if ion_type == "amphoteric" and pka1 is not None and pka2 is not None:
        plo, phi = min(pka1, pka2), max(pka1, pka2)
        l0 = 0.0
        l1 = max(-40.0, min(40.0, (ph - plo) * math.log(10.0)))
        l2 = max(-40.0, min(40.0, (2.0 * ph - plo - phi) * math.log(10.0)))
        lm = max(l0, l1, l2)
        e0, e1, e2 = math.exp(l0 - lm), math.exp(l1 - lm), math.exp(l2 - lm)
        tot = e0 + e1 + e2
        return (e0 - e2) / tot
    return 0.0


def load_est_trocs_dataset(
    path: Path | str = EST_TROCS_PATH,
    *,
    enrich_abraham_from_nature: bool = True,
    nature_df: pd.DataFrame | None = None,
    validate: bool = True,
) -> pd.DataFrame:
    """Load ES&T 2024 TrOCs dataset (2,160 rows) with strict academic provenance (no silent guessing)."""
    xl = pd.ExcelFile(path)
    mem_sheet = next(s for s in xl.sheet_names if "membrane" in s.lower())
    props_sheet = next(s for s in xl.sheet_names if "propert" in s.lower())
    data_sheet = next(s for s in xl.sheet_names if "dataset" in s.lower())
    df_data = xl.parse(data_sheet)
    df_props = xl.parse(props_sheet)
    df_mem = xl.parse(mem_sheet)

    # Lookup maps from companion sheets (NFKC-normalized name + (name, ref) disambiguation for LFC1, P-115, P-126)
    props_by_name: dict[str, pd.Series] = {}
    for _, r in df_props.iterrows():
        k_raw = str(r["NAME of TrOCs"]).strip().lower()
        k_norm = normalize_compound_name(r["NAME of TrOCs"]).lower()
        props_by_name.setdefault(k_raw, r)
        if k_norm:
            props_by_name.setdefault(k_norm, r)

    pwp_col = _find_col(df_mem.columns, lambda c: "permeability" in c.lower())
    rough_col = _find_col(df_mem.columns, lambda c: "roughness" in c.lower())
    mem_ref_col = next((str(c) for c in df_mem.columns if "refer" in str(c).lower()), None)

    mem_by_name_ref: dict[tuple[str, str], pd.Series] = {}
    mem_by_name: dict[str, pd.Series] = {}
    for _, r in df_mem.iterrows():
        mkey = str(r["Name of Membranes"]).strip().lower()
        mem_by_name.setdefault(mkey, r)
        if mem_ref_col is not None:
            rkey = _ref_key(r[mem_ref_col])
            if rkey:
                mem_by_name_ref[(mkey, rkey)] = r

    # Optional molecular-property-only Abraham E/S/A/B/V lookup matched by 14-char InChIKey (P-118)
    ab_by_ik14: dict[str, tuple[float, float, float, float, float]] = {}
    if enrich_abraham_from_nature:
        df_nat = nature_df if nature_df is not None else load_nature_dataset(validate=False)
        ik14_series = df_nat["inchikey"].astype(str).str.slice(0, 14)
        for ik14, g in df_nat.groupby(ik14_series):
            if ik14 and len(ik14) == 14:
                ab_by_ik14[str(ik14)] = (
                    float(g["abraham_E"].median()),
                    float(g["abraham_S"].median()),
                    float(g["abraham_A"].median()),
                    float(g["abraham_B"].median()),
                    float(g["abraham_V"].median()),
                )

    flux_col = _find_col(df_data.columns, lambda c: "flux" in c.lower())
    u_col = _find_col(df_data.columns, lambda c: "cross-flow" in c.lower())
    pka1_col = _find_col(df_data.columns, lambda c: c.strip().lower() == "pka1")

    records: list[dict[str, Any]] = []
    for idx, row in df_data.iterrows():
        raw_name = "" if pd.isna(row["NAME of TrOCs"]) else str(row["NAME of TrOCs"]).strip()
        norm_name = normalize_compound_name(raw_name)
        prow = props_by_name.get(norm_name.lower())
        if prow is None:
            prow = props_by_name.get(raw_name.lower())

        raw_smi = prow.get("SMILEs") if isinstance(prow, pd.Series) else None
        mw_rep = _f(row["MW (Da)"])
        chem = resolve_chemistry(norm_name, raw_smi, reported_mw=mw_rep, allow_repair=True)

        # Harmonize bulk diffusivity (SI m^2/s) with NaN-safe fallback (P-126)
        d_raw = _f(prow.get("Diffusion coefficient (cm2·s-1)")) if isinstance(prow, pd.Series) else float("nan")
        if math.isfinite(chem.molar_volume_cm3_mol):
            v_b = chem.molar_volume_cm3_mol
        elif math.isfinite(mw_rep) and mw_rep > 0:
            v_b = max(mw_rep / 1.15, 30.0)
        else:
            v_b = 180.0
        d_si, d_src = harmonize_diffusivity_si(d_raw, v_b)
        r_stokes = stokes_einstein_radius_m(d_si)

        # Projections in es3c08523 are ALREADY ChemAxon radii in nm (NOT diameters!, P-109)
        min_p_nm = _f(row["Min projection (nm)"])
        max_p_nm = _f(row["Max projection (nm)"])
        r_min_m = min_p_nm * NM_TO_M if math.isfinite(min_p_nm) and min_p_nm > 0 else float("nan")
        r_max_m = max_p_nm * NM_TO_M if math.isfinite(max_p_nm) and max_p_nm > 0 else float("nan")
        if math.isfinite(r_min_m) and math.isfinite(r_max_m) and r_min_m > r_max_m:
            r_min_m, r_max_m = r_max_m, r_min_m
        asph = (r_max_m / r_min_m) if (math.isfinite(r_min_m) and math.isfinite(r_max_m) and r_min_m > 0) else 1.0

        # Membrane resolution with (membrane, reference) disambiguation for duplicate LFC1 coupons (P-115)
        ref_norm = _norm_ref(row["Reference"])
        mem_name = "" if pd.isna(row["Name of Membranes"]) else str(row["Name of Membranes"]).strip()
        mrow = mem_by_name_ref.get((mem_name.lower(), _ref_key(ref_norm)))
        if mrow is None:
            mrow = mem_by_name.get(mem_name.lower())
        pwp_cited = _f(mrow[pwp_col]) if mrow is not None else float("nan")
        rough_cited = _f(mrow[rough_col]) if mrow is not None else float("nan")
        mwco_raw = _f(row["MWCO (Da)"])
        spec, mem_prov = lookup_membrane(
            mem_name,
            fallback_type=None if pd.isna(row["Type of Membranes"]) else str(row["Type of Membranes"]),
            fallback_mwco_da=mwco_raw if math.isfinite(mwco_raw) and mwco_raw > 0 else None,
            fallback_pwp_lmh_bar=pwp_cited if math.isfinite(pwp_cited) and pwp_cited > 0 else None,
        )
        if math.isfinite(pwp_cited) and pwp_cited > 0:
            a_si = pwp_cited * LMH_PER_BAR_TO_SI
            # Literature-compiled sheet value (NOT direct per-coupon experimental measurement, P-122)
            a_src = "literature_sheet"
        else:
            a_si = spec.a_pwp_si
            a_src = mem_prov

        # Operating conditions (STRICT ACADEMIC PROVENANCE — NO SILENT GUESSING!)
        ph = _f(row["pH"])
        p_bar = _f(row["Pressure (bar)"])
        p_pa = p_bar * BAR_TO_PA if math.isfinite(p_bar) and p_bar > 0 else float("nan")

        flux_lmh = _f(row[flux_col])
        flux_m_s = flux_lmh * LMH_TO_M_S if math.isfinite(flux_lmh) and flux_lmh > 0 else float("nan")

        temp_c = _f(row["Temperature (oC)"])
        if math.isfinite(temp_c) and 0.0 <= temp_c <= 80.0:
            temp_k, temp_src = temp_c + 273.15, "measured"
        else:
            temp_k, temp_src = float("nan"), "missing"

        # Cross-flow velocity guard: 0 < u <= 200 cm/s -> valid m/s; > 200 cm/s -> stirred-cell RPM (dead_end) (P-116)
        u_cm_s = _f(row[u_col])
        if math.isfinite(u_cm_s) and 0.0 < u_cm_s <= 200.0:
            u_m_s, u_src, cell_type = u_cm_s * 1.0e-2, "measured", "crossflow_flat"
        elif math.isfinite(u_cm_s) and u_cm_s > 200.0:
            u_m_s, u_src, cell_type = float("nan"), "quarantined_gt_200_cm_s_rpm", "dead_end"
        else:
            u_m_s, u_src, cell_type = float("nan"), "missing", "unknown"

        dur_h = _f(row["Filtration duration (h)"])
        time_s = dur_h * 3600.0 if math.isfinite(dur_h) and dur_h > 0 else float("nan")

        conc_mg_l = _f(row["TrOC concentration (mg/L)"])
        mw_use = chem.mw_g_mol if math.isfinite(chem.mw_g_mol) and chem.mw_g_mol > 0 else mw_rep
        conc_mol_m3 = (
            (conc_mg_l / mw_use)
            if (math.isfinite(conc_mg_l) and conc_mg_l >= 0 and math.isfinite(mw_use) and mw_use > 0)
            else float("nan")
        )

        rem_pct = _f(row["TrOC Rejection (%)"])
        rej_frac = float(np.clip(rem_pct / 100.0, -1.0, 1.0)) if math.isfinite(rem_pct) else float("nan")

        ab_E, ab_S, ab_A, ab_B, ab_V = ab_by_ik14.get(chem.inchikey_14, (float("nan"),) * 5)
        log_kow_raw = _f(row["log Kow"])

        # Proper tier assignment via _assign_input_tier (P-123)
        tier = _assign_input_tier(
            identity_valid=chem.identity_valid,
            has_ph=math.isfinite(ph),
            has_pressure_or_flux=(math.isfinite(p_pa) and p_pa > 0) or (math.isfinite(flux_m_s) and flux_m_s > 0),
            has_measured_a=(a_src == "measured"),
            has_measured_is=False,
            has_measured_temp=(temp_src == "measured"),
        )

        records.append({
            "row_id": f"est_troc_{idx + 1}",
            "source_corpus": "est_2024_es3c08523",
            "reference": ref_norm,
            "compound_name": norm_name,
            "smiles": chem.canonical_smiles,
            "inchikey": chem.inchikey,
            "smiles_repaired": chem.smiles_repaired,
            "identity_valid": chem.identity_valid,
            "mw_g_mol": mw_use,
            "molar_volume_cm3_mol": v_b,
            "d_bulk_25_m2_s": d_si,
            "d_bulk_source": d_src,
            "r_stokes_25_m": r_stokes,
            "r_min_proj_m": r_min_m,
            "r_max_proj_m": r_max_m,
            "asphericity": asph,
            "log_kow": log_kow_raw if math.isfinite(log_kow_raw) else chem.crippen_logp,
            "log_d_55": _f(prow.get("log D (pH=5.5)")) if isinstance(prow, pd.Series) else float("nan"),
            "log_d_74": _f(prow.get("log D (pH=7.4)")) if isinstance(prow, pd.Series) else float("nan"),
            "pka1": _f(row[pka1_col]),
            "pka2": _f(row["pKa2"]),
            "reported_charge": _f(row["Molecular charge"]),
            "acid_base_type": chem.acid_base_type,
            "tpsa_a2": chem.tpsa_a2,
            "abraham_E": ab_E,
            "abraham_S": ab_S,
            "abraham_A": ab_A,
            "abraham_B": ab_B,
            "abraham_V": ab_V,
            "is_pfas": chem.is_pfas,
            "pfas_n_cf2": chem.pfas_n_cf2,
            "pfas_headgroup": chem.pfas_headgroup,
            "membrane_name": spec.canonical_name,
            "membrane_class": spec.membrane_class,
            "membrane_material": spec.material,
            "mwco_da": mwco_raw if math.isfinite(mwco_raw) and mwco_raw > 0 else spec.mwco_da,
            "a_pwp_25_m_pa_s": a_si,
            "a_pwp_source": a_src,
            "rp_registry_m": spec.rp_m,
            "sigma_star_prior": spec.sigma_star,
            "delta_m_prior_m": spec.delta_m_m,
            "iep_prior": spec.iep,
            "zeta_mV": _f(row["Zeta potential (mV)"]),
            "delta_m_charge_mol_m3": float("nan"),
            "contact_angle_deg": _f(row["Contact angle (°)"]),
            "roughness_nm": rough_cited,
            "surface_energy_j_m2": float("nan"),
            "ph": ph,
            "pressure_pa": p_pa,
            "flux_measured_m_s": flux_m_s,
            "temperature_k": temp_k,
            "temperature_source": temp_src,
            "crossflow_u_m_s": u_m_s,
            "crossflow_u_source": u_src,
            # STRICT ACADEMIC RULE: ionic strength is unrecorded in es3c08523 -> NaN / "missing"!
            "ionic_strength_mol_m3": float("nan"),
            "ionic_strength_source": "missing",
            "divalent_cation_mol_m3": float("nan"),
            "doc_mg_l": float("nan"),
            "feed_conc_mol_m3": conc_mol_m3,
            "meas_time_s": time_s,
            "cell_type": cell_type,
            "input_tier": tier,
            "rejection_frac": rej_frac,
            "is_censored": False,
        })

    df_out = pd.DataFrame.from_records(records)
    if validate:
        errs = validate_canonical_frame(df_out, strict_chemistry=False)
        if errs:
            raise ValueError("ES&T 2024 TrOCs canonical validation failed:\n" + "\n".join(errs))
    return df_out


def load_unified_troc_corpus(*, validate: bool = True) -> pd.DataFrame:
    """Combine ES&T 2024 (2,160 rows, 49 refs) + non-overlapping Nature refs (71 rows).

    Guarantees ZERO duplicate references (NFKC-normalized), single-pass Nature loading (P-118),
    and strict NaN/"missing" provenance parity on Nature's unmeasured T, I, and Ca2+ (P-114).
    """
    df_nat = load_nature_dataset(validate=True)
    df_est = load_est_trocs_dataset(enrich_abraham_from_nature=True, nature_df=df_nat, validate=validate)

    # Actually mark Nature's unmeasured T, I, Ca2+, and u explicitly as NaN/"missing" (P-114)
    df_nat = df_nat.copy()
    df_nat["temperature_k"] = float("nan")
    df_nat["temperature_source"] = "missing"
    df_nat["ionic_strength_mol_m3"] = float("nan")
    df_nat["ionic_strength_source"] = "missing"
    df_nat["divalent_cation_mol_m3"] = float("nan")
    df_nat["crossflow_u_m_s"] = float("nan")
    df_nat["crossflow_u_source"] = "missing"

    est_refs = set(df_est["reference"].map(_ref_key))
    extra_nat = df_nat[~df_nat["reference"].map(_ref_key).isin(est_refs)].copy()
    unified = pd.concat([df_est, extra_nat], ignore_index=True)
    if validate:
        errs = validate_canonical_frame(unified, strict_chemistry=False)
        if errs:
            raise ValueError("Unified TrOC corpus canonical validation failed:\n" + "\n".join(errs))
    return unified


def load_est_inorg_ions_dataset(path: Path | str = EST_IONS_PATH) -> pd.DataFrame:
    """Load ES&T 2023 Inorganic Ion Rejection dataset: Cation (463) + Anion (478) = 941 rows (P-119).

    For the 644 Single_salt rows, call load_est_single_salt_dataset().
    Carries REAL measured ionic strength I, initial_conc, cited IEP, pH, pressure, hydrated & bare
    radii, ion charge, delta_m_prior_m, a_pwp_source, and exact %-converted rejection.
    """
    xl = pd.ExcelFile(path)
    frames: list[dict[str, Any]] = []

    for sheet, kind in (("Cation", "cation"), ("Anion", "anion")):
        df = xl.parse(sheet)
        for idx, r in df.iterrows():
            mem_name = "" if pd.isna(r["MB"]) else str(r["MB"]).strip()
            mwco_raw = _f(r["MWCO"])
            spec, mem_prov = lookup_membrane(
                mem_name,
                fallback_mwco_da=mwco_raw if math.isfinite(mwco_raw) and mwco_raw > 0 else None,
            )
            pres_kpa = _f(r["pres"])
            p_pa = pres_kpa * KPA_TO_PA if math.isfinite(pres_kpa) and pres_kpa > 0 else float("nan")
            r_hyd_nm = _f(r["hyd_radius"])
            r_hyd_m = (r_hyd_nm * NM_TO_M) if math.isfinite(r_hyd_nm) and r_hyd_nm > 0 else float("nan")
            r_bare_nm = _f(r.get("ionic_radius", float("nan")))
            r_bare_m = (r_bare_nm * NM_TO_M) if math.isfinite(r_bare_nm) and r_bare_nm > 0 else float("nan")
            is_mm = _f(r["ionic_strength"])
            is_mol_m3 = is_mm if math.isfinite(is_mm) and is_mm > 0 else float("nan")
            c_init = _f(r.get("initial_conc", float("nan")))
            z_ion = _f(r["ion_charge"])
            # Verified from input_variables sheet: rejection is ALWAYS in % (NEVER use rej > 1.5 heuristic!, P-110)
            rej = _f(r["rejection"])
            rej_frac = float(np.clip(rej / 100.0, -1.0, 1.0)) if math.isfinite(rej) else float("nan")
            # True divalent cation concentration from initial_conc (NOT total ionic_strength!, P-111)
            if kind == "cation" and math.isfinite(z_ion) and 1.9 <= z_ion <= 2.5 and math.isfinite(c_init) and c_init >= 0:
                div_cat = c_init
            elif kind == "cation":
                div_cat = 0.0
            else:
                div_cat = float("nan")

            iep_raw = _f(r["isoelectric_point"])
            ca_raw = _f(r["contact_angle"])
            meas_t_raw = _f(r["meas_T"])

            frames.append({
                "row_id": f"est_ion_{kind}_{idx + 1}",
                "source_corpus": f"est_2023_es2c08384_{kind}",
                "reference": _norm_ref(r["ref"]),
                "compound_name": str(r["inorg"]).strip(),
                "membrane_name": spec.canonical_name,
                "membrane_class": spec.membrane_class,
                "membrane_material": spec.material,
                "mwco_da": mwco_raw if math.isfinite(mwco_raw) and mwco_raw > 0 else spec.mwco_da,
                "a_pwp_25_m_pa_s": spec.a_pwp_si,
                "a_pwp_source": mem_prov,
                "rp_registry_m": spec.rp_m,
                "sigma_star_prior": spec.sigma_star,
                "delta_m_prior_m": spec.delta_m_m,
                "iep_cited": iep_raw if math.isfinite(iep_raw) and iep_raw > 0 else spec.iep,
                "contact_angle_deg": ca_raw if math.isfinite(ca_raw) and ca_raw > 0 else float("nan"),
                "r_hyd_m": r_hyd_m,
                "r_bare_m": r_bare_m,
                "ion_charge": z_ion,
                "initial_conc_mol_m3": c_init if math.isfinite(c_init) and c_init >= 0 else float("nan"),
                "divalent_cation_mol_m3": div_cat,
                "ph": _f(r["pH"]),
                "pressure_pa": p_pa,
                "ionic_strength_mol_m3": is_mol_m3,
                "meas_time_s": meas_t_raw * 60.0 if math.isfinite(meas_t_raw) and meas_t_raw > 0 else float("nan"),
                "rejection_frac": rej_frac,
            })

    return pd.DataFrame.from_records(frames)


def load_est_single_salt_dataset(path: Path | str = EST_IONS_PATH) -> pd.DataFrame:
    """Load ES&T 2023 Single_salt sheet (644 rows, 48 refs) preserving BOTH co-ion and counter-ion (P-120).

    Selects the governing co-ion when pH != IEP (and sterically limiting larger ion when pH == IEP),
    while also preserving counter-ion hydrated/bare radii and charge for coupled salt transport.
    """
    xl = pd.ExcelFile(path)
    df = xl.parse("Single_salt")
    anion_col = "antion" if "antion" in df.columns else "anion"
    frames: list[dict[str, Any]] = []
    for idx, r in df.iterrows():
        mem_name = "" if pd.isna(r["MB"]) else str(r["MB"]).strip()
        mwco_raw = _f(r["MWCO"])
        spec, mem_prov = lookup_membrane(
            mem_name,
            fallback_mwco_da=mwco_raw if math.isfinite(mwco_raw) and mwco_raw > 0 else None,
        )
        pres_kpa = _f(r["pres"])
        p_pa = pres_kpa * KPA_TO_PA if math.isfinite(pres_kpa) and pres_kpa > 0 else float("nan")
        ph = _f(r["pH"])
        iep = _f(r["isoelectric_point"])
        iep_use = iep if math.isfinite(iep) and iep > 0 else spec.iep

        r_hyd_an = _f(r["hyd_radius-"])
        r_bare_an = _f(r["ionic_radius-"])
        z_an = _f(r["ion_charge-"])
        r_hyd_cat = _f(r["hyd_radius+"])
        r_bare_cat = _f(r["ionic_radius+"])
        z_cat = _f(r["ion_charge+"])

        # At pH == IEP (X_d = 0), pick sterically limiting larger ion; else pick co-ion (P-120)
        if math.isfinite(ph) and abs(ph - iep_use) < 1e-6:
            use_anion = (r_hyd_an >= r_hyd_cat) if (math.isfinite(r_hyd_an) and math.isfinite(r_hyd_cat)) else True
        else:
            use_anion = (not math.isfinite(ph)) or (ph > iep_use)

        if use_anion:
            r_hyd_nm, r_bare_nm, z_gov = r_hyd_an, r_bare_an, z_an
            r_hyd_ctr_nm, r_bare_ctr_nm, z_ctr = r_hyd_cat, r_bare_cat, z_cat
            ion_label = f"{str(r['cmpd']).strip()}[{str(r[anion_col]).strip()}]"
        else:
            r_hyd_nm, r_bare_nm, z_gov = r_hyd_cat, r_bare_cat, z_cat
            r_hyd_ctr_nm, r_bare_ctr_nm, z_ctr = r_hyd_an, r_bare_an, z_an
            ion_label = f"{str(r['cmpd']).strip()}[{str(r['cation']).strip()}]"

        r_hyd_m = (r_hyd_nm * NM_TO_M) if math.isfinite(r_hyd_nm) and r_hyd_nm > 0 else float("nan")
        r_bare_m = (r_bare_nm * NM_TO_M) if math.isfinite(r_bare_nm) and r_bare_nm > 0 else float("nan")
        r_hyd_ctr_m = (r_hyd_ctr_nm * NM_TO_M) if math.isfinite(r_hyd_ctr_nm) and r_hyd_ctr_nm > 0 else float("nan")
        r_bare_ctr_m = (r_bare_ctr_nm * NM_TO_M) if math.isfinite(r_bare_ctr_nm) and r_bare_ctr_nm > 0 else float("nan")

        is_mm = _f(r["ionic_strength"])
        is_mol_m3 = is_mm if math.isfinite(is_mm) and is_mm > 0 else float("nan")
        c_init = _f(r.get("initial_conc", float("nan")))
        # Only true divalent cations (1.9 <= z+ <= 2.5), excluding trivalents (P-120)
        ca_div = c_init if (math.isfinite(z_cat) and 1.9 <= z_cat <= 2.5 and math.isfinite(c_init) and c_init > 0) else 0.0
        # Always in % (P-110)
        rej = _f(r["rejection"])
        rej_frac = float(np.clip(rej / 100.0, -1.0, 1.0)) if math.isfinite(rej) else float("nan")

        ca_raw = _f(r["contact_angle"])
        meas_t_raw = _f(r["meas_T"])

        frames.append({
            "row_id": f"est_salt_{idx + 1}",
            "source_corpus": "est_2023_es2c08384_single_salt",
            "reference": _norm_ref(r["ref"]),
            "compound_name": ion_label,
            "membrane_name": spec.canonical_name,
            "membrane_class": spec.membrane_class,
            "membrane_material": spec.material,
            "mwco_da": mwco_raw if math.isfinite(mwco_raw) and mwco_raw > 0 else spec.mwco_da,
            "a_pwp_25_m_pa_s": spec.a_pwp_si,
            "a_pwp_source": mem_prov,
            "rp_registry_m": spec.rp_m,
            "sigma_star_prior": spec.sigma_star,
            "delta_m_prior_m": spec.delta_m_m,
            "iep_cited": iep_use,
            "contact_angle_deg": ca_raw if math.isfinite(ca_raw) and ca_raw > 0 else float("nan"),
            "r_hyd_m": r_hyd_m,
            "r_bare_m": r_bare_m,
            "ion_charge": z_gov,
            "r_hyd_counter_m": r_hyd_ctr_m,
            "r_bare_counter_m": r_bare_ctr_m,
            "ion_charge_counter": z_ctr,
            "initial_conc_mol_m3": c_init if math.isfinite(c_init) and c_init >= 0 else float("nan"),
            "divalent_cation_mol_m3": ca_div,
            "ph": ph,
            "pressure_pa": p_pa,
            "ionic_strength_mol_m3": is_mol_m3,
            "meas_time_s": meas_t_raw * 60.0 if math.isfinite(meas_t_raw) and meas_t_raw > 0 else float("nan"),
            "rejection_frac": rej_frac,
        })
    return pd.DataFrame.from_records(frames)


def load_zenodo_2025_dataset(
    path: Path | str = ZENODO_2025_PATH,
    *,
    validate: bool = True,
) -> pd.DataFrame:
    """Load Zenodo 17732831 (Membranes 2025, 120 rows: 12 CECs x pH 4/7/10 x SW30HR/DK/NF270)."""
    xl = pd.ExcelFile(path)
    records: list[dict[str, Any]] = []
    row_num = 0
    for sheet in xl.sheet_names:
        df = xl.parse(sheet)
        cec_col = _find_col(df.columns, lambda c: c.strip().lower() == "cecs")
        ph_col = _find_col(df.columns, lambda c: "operating ph" in c.lower())
        conc_col = _find_col(df.columns, lambda c: "cecs concentration" in c.lower())
        for _, r in df.iterrows():
            row_num += 1
            cname = str(r[cec_col]).strip()
            chem_spec = _ZENODO_2025_CHEM.get(cname)
            if chem_spec is None:
                raise KeyError(f"Unknown Zenodo 2025 compound {cname!r}; add to _ZENODO_2025_CHEM")
            smi, pka1, pka2, ion_type = chem_spec
            chem = resolve_chemistry(cname, smi, allow_repair=False)
            v_b = chem.molar_volume_cm3_mol
            d_si, d_src = harmonize_diffusivity_si(None, v_b)
            r_stokes = stokes_einstein_radius_m(d_si)

            mem_raw = "" if pd.isna(r["Membrane"]) else str(r["Membrane"]).strip()
            spec, mem_prov = lookup_membrane(mem_raw)

            p_bar = _f(r["Pressure (bar)"])
            p_pa = p_bar * BAR_TO_PA if math.isfinite(p_bar) and p_bar > 0 else float("nan")
            ph = _f(r[ph_col])

            # Honest ionic strength provenance (no fake 0.5/1.0 mM guesses!, P-117)
            nacl_g_l = _f(r.get("NaCl concentration (g/L)", float("nan")))
            if math.isfinite(nacl_g_l) and nacl_g_l >= 0.0:
                # NaCl MW = 58.44 g/mol -> g/L * 1000 / 58.44 = mol/m^3 (mM); 0.0 g/L -> 0.0 mM measured
                is_mol_m3, is_src = nacl_g_l * 1000.0 / 58.44, "measured"
            else:
                is_mol_m3, is_src = float("nan"), "missing"

            # The column holds 0.3 under an "(ng/L)" heading; the article states 300 ng/L per compound, so the unit is ug/L.
            # (P-113 had read it as mg/L.) The ng/mL columns are concentrations in the extracts, not in the feed.
            conc_mg_l = _f(r[conc_col]) * 1.0e-3
            conc_mol_m3 = (
                (conc_mg_l / chem.mw_g_mol)
                if (math.isfinite(conc_mg_l) and conc_mg_l >= 0 and math.isfinite(chem.mw_g_mol) and chem.mw_g_mol > 0)
                else float("nan")
            )
            rej_pct = _f(r["Rejection (%)"])
            rej_frac = float(np.clip(rej_pct / 100.0, -1.0, 1.0)) if math.isfinite(rej_pct) else float("nan")

            # Exact formal charge at operating pH + weak bases Acetamiprid/Propiconazole preserved (P-112, P-121);
            # emit exact pka1/pka2 alongside explicit acid_base_type for deterministic speciation.
            chg_at_ph = _exact_formal_charge_at_ph(ph, pka1, pka2, ion_type)
            pka1_out = float(pka1) if pka1 is not None else float("nan")
            pka2_out = float(pka2) if pka2 is not None else float("nan")

            tier = _assign_input_tier(
                identity_valid=chem.identity_valid,
                has_ph=math.isfinite(ph),
                has_pressure_or_flux=math.isfinite(p_pa) and p_pa > 0,
                has_measured_a=False,
                has_measured_is=(is_src == "measured"),
                has_measured_temp=False,
            )

            records.append({
                "row_id": f"zenodo2025_{row_num}",
                "source_corpus": "zenodo_17732831_2025",
                "reference": "Zenodo_17732831_Membranes_2025",
                "compound_name": cname,
                "smiles": chem.canonical_smiles,
                "inchikey": chem.inchikey,
                "smiles_repaired": False,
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
                "pka1": pka1_out,
                "pka2": pka2_out,
                "reported_charge": chg_at_ph,
                "acid_base_type": ion_type,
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
                "zeta_mV": float("nan"),
                "delta_m_charge_mol_m3": float("nan"),
                "contact_angle_deg": float("nan"),
                "roughness_nm": float("nan"),
                "surface_energy_j_m2": float("nan"),
                "ph": ph,
                "pressure_pa": p_pa,
                "flux_measured_m_s": float("nan"),
                "temperature_k": float("nan"),
                "temperature_source": "missing",
                "crossflow_u_m_s": float("nan"),
                "crossflow_u_source": "missing",
                "ionic_strength_mol_m3": is_mol_m3,
                "ionic_strength_source": is_src,
                "divalent_cation_mol_m3": float("nan"),
                "doc_mg_l": float("nan"),
                "feed_conc_mol_m3": conc_mol_m3,
                "meas_time_s": float("nan"),
                "cell_type": "crossflow_flat",
                "input_tier": tier,
                "rejection_frac": rej_frac,
                "is_censored": False,
            })

    df_out = pd.DataFrame.from_records(records)
    if validate:
        errs = validate_canonical_frame(df_out, strict_chemistry=True)
        if errs:
            raise ValueError("Zenodo 2025 canonical validation failed:\n" + "\n".join(errs))
    return df_out
