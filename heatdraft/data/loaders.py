"""Canonical SI dataset loaders for Nature paper.xlsx and Tomsovic PFAS corpus."""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from heatdraft.constants import (
    ANGSTROM_TO_M,
    AVOGADRO,
    BAR_TO_PA,
    KPA_TO_PA,
    LMH_PER_BAR_TO_SI,
    LMH_TO_M_S,
    MJ_M2_TO_J_M2,
    T_REF_K,
)
from heatdraft.data.chemistry import (
    harmonize_diffusivity_si,
    hayduk_laudie_d25_m2_s,
    normalize_compound_name,
    resolve_chemistry,
    stokes_einstein_radius_m,
)
from heatdraft.data.membrane_registry import lookup_membrane
from heatdraft.data.schema import CANONICAL_COLUMNS, parse_strict_bool_series, validate_canonical_frame

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NATURE_PATH = ROOT / "data" / "Nature paper.xlsx"
DEFAULT_PFAS_MANIFEST = ROOT / "heatdraft" / "data" / "frozen_external_pfas_manifest.json"
DEFAULT_PFAS_SMILES_CACHE = ROOT / "datasets" / "external" / "pfas_pubchem_smiles.json"


def _to_float(val: Any) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _norm_ref(val: Any) -> str:
    """NFKC-normalize and collapse whitespace on reference strings (P-105)."""
    if val is None or (isinstance(val, float) and not math.isfinite(val)) or pd.isna(val):
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(val)).split())


def _infer_cell_type(mode: Any, system: Any) -> str:
    """Infer filtration module geometry without NaN/precedence bugs (P-100)."""
    m_str = "" if (mode is None or pd.isna(mode)) else str(mode)
    s_str = "" if (system is None or pd.isna(system)) else str(system)
    s = f"{m_str} {s_str}".lower()
    if "dead" in s or "stir" in s:
        return "dead_end"
    # Check flat-sheet cross-flow BEFORE generic "module" (fixes "cross-flow flat-sheet module"!)
    if "flat" in s or ("cross" in s and "spiral" not in s and "pilot" not in s):
        return "crossflow_flat"
    if "spiral" in s or "pilot" in s or "element" in s or "spacer" in s or "module" in s:
        return "spacer_spiral"
    if "recirc" in s:
        return "crossflow_flat"
    return "unknown"


def _assign_input_tier(
    *,
    identity_valid: bool,
    has_ph: bool,
    has_pressure_or_flux: bool,
    has_measured_a: bool,
    has_measured_is: bool,
    has_measured_temp: bool,
) -> str:
    if not identity_valid or not has_pressure_or_flux:
        return "T3"
    if has_ph and has_measured_a and has_measured_is and has_measured_temp:
        return "T0"
    if has_ph and (has_measured_a or has_measured_is):
        return "T1"
    return "T2"


def select_pfas_free_training_rows(df: pd.DataFrame, pfas_reference: pd.DataFrame) -> pd.DataFrame:
    """Select identified organics outside known PFAS connectivity groups."""
    is_pfas, n_bad_pfas = parse_strict_bool_series(df["is_pfas"])
    valid_id, n_bad_id = parse_strict_bool_series(df["identity_valid"])
    if n_bad_pfas or n_bad_id:
        raise ValueError("PFAS-free training requires valid PFAS and identity flags")

    keys = df["inchikey"].astype("string").str.strip().str.upper().str[:14]
    target_keys = pfas_reference["inchikey"].astype("string").str.strip().str.upper().str[:14]
    pfas_keys = pd.concat([keys[is_pfas], target_keys]).dropna().unique()
    keep = valid_id & keys.str.fullmatch(r"[A-Z]{14}", na=False) & ~keys.isin(pfas_keys)
    filtered = df.loc[keep & ~is_pfas].reset_index(drop=True)
    if filtered.empty:
        raise ValueError("No identified non-PFAS organics remain in the training cohort")
    return filtered


_NATURE_CACHE: dict[tuple[str, int, bool, bool], pd.DataFrame] = {}
_PFAS_CACHE: dict[tuple[str, int, str, int, bool, bool, bool], pd.DataFrame] = {}


def load_nature_dataset(
    path: Path | str = DEFAULT_NATURE_PATH,
    *,
    allow_smiles_repair: bool = True,
    validate: bool = True,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Load Nature paper.xlsx (1,501 rows) into the canonical SI schema.

    Fixes:
      - DG-4: repairs the 11 verified bad-SMILES compounds (flags smiles_repaired=True)
      - DG-5: harmonizes the 10^-9 vs 10^-5 diffusivity unit populations via Hayduk-Laudie
      - DG-2: computes Stokes-Einstein r_s from harmonized D (consistent with registry r_p)
      - DG-6: wires ALL usable workbook columns (Abraham E/S/A/B/V, pKa1/2, logD 5.5/7.4,
              min/max projection, delta_m, zeta, contact angle, roughness, gamma_m)
      - Converts gamma_m from mJ/m^2 -> J/m^2, pressure kPa -> Pa, time min -> s, conc mg/L -> mol/m^3.
    """
    p = Path(path).resolve()
    cache_key = (str(p), p.stat().st_mtime_ns, bool(allow_smiles_repair), bool(validate))
    if use_cache and cache_key in _NATURE_CACHE:
        return _NATURE_CACHE[cache_key].copy(deep=True)
    raw = pd.read_excel(p, header=1)

    # Locate roughness column robustly (contains unicode thin spaces in source workbook)
    rough_col = next((c for c in raw.columns if "roughness" in str(c).lower()), None)
    pka1_col = next((c for c in raw.columns if str(c).strip().lower() == "pka1"), "pKa1 ")
    surf_e_col = next((c for c in raw.columns if "surface energy" in str(c).lower()), None)

    records: list[dict[str, Any]] = []
    for idx, row in raw.iterrows():
        raw_name = row["Types of contaminants"]
        norm_name = normalize_compound_name(raw_name)
        mw_rep = _to_float(row["Compound Mw (g/mol)"])
        chem = resolve_chemistry(
            norm_name,
            row["SMILES"],
            reported_mw=mw_rep,
            allow_repair=allow_smiles_repair,
        )

        # Harmonize diffusivity into SI m^2/s and derive consistent Stokes radius (P-103 NaN guard)
        d_raw = _to_float(row["Diffusion coefficient (cm2·s-1)"])
        if math.isfinite(chem.molar_volume_cm3_mol):
            v_b = chem.molar_volume_cm3_mol
        elif math.isfinite(mw_rep) and mw_rep > 0:
            v_b = max(mw_rep / 1.15, 30.0)
        else:
            v_b = 180.0
        d_si, d_src = harmonize_diffusivity_si(d_raw, v_b)
        r_stokes = stokes_einstein_radius_m(d_si)

        # Projections: ChemAxon/MarvinSketch Min/Max projection values are ALREADY radii in Angstrom (P-093)
        min_proj_a = _to_float(row["Min projection (Å)"])
        max_proj_a = _to_float(row["Max projection (Å)"])
        r_min_m = min_proj_a * ANGSTROM_TO_M if math.isfinite(min_proj_a) and min_proj_a > 0 else float("nan")
        r_max_m = max_proj_a * ANGSTROM_TO_M if math.isfinite(max_proj_a) and max_proj_a > 0 else float("nan")
        if math.isfinite(r_min_m) and math.isfinite(r_max_m) and r_min_m > r_max_m:
            r_min_m, r_max_m = r_max_m, r_min_m
        asph = (r_max_m / r_min_m) if (math.isfinite(r_min_m) and math.isfinite(r_max_m) and r_min_m > 0) else 1.0

        # Membrane registry resolution (P-107: NaN-safe Type of MB)
        mem_name = "" if pd.isna(row["Name of MB"]) else str(row["Name of MB"]).strip()
        mem_type_raw = None if pd.isna(row["Type of MB"]) else str(row["Type of MB"]).strip()
        mwco_raw = _to_float(row["MB MWCO (Da)"])
        spec, mem_prov = lookup_membrane(
            mem_name,
            fallback_type=mem_type_raw,
            fallback_mwco_da=mwco_raw,
        )

        # Operating conditions -> SI
        ph = _to_float(row["pH"])
        p_kpa = _to_float(row["Pressure (kPa)"])
        p_pa = p_kpa * KPA_TO_PA if math.isfinite(p_kpa) else float("nan")
        time_min = _to_float(row["Measurement time (min)"])
        time_s = time_min * 60.0 if math.isfinite(time_min) and time_min > 0 else float("nan")
        conc_mg_l = _to_float(row["Initial concentration of compound (mg/L)"])
        mw_use = chem.mw_g_mol if math.isfinite(chem.mw_g_mol) and chem.mw_g_mol > 0 else mw_rep
        # 1 mg/L = 1 g/m^3 -> (g/m^3) / (g/mol) = mol/m^3 (P-107: isfinite mw_use guard)
        conc_mol_m3 = (
            (conc_mg_l / mw_use)
            if (math.isfinite(conc_mg_l) and conc_mg_l >= 0 and math.isfinite(mw_use) and mw_use > 0)
            else float("nan")
        )

        gamma_raw = _to_float(row[surf_e_col]) if surf_e_col else float("nan")
        # Workbook labels J/m^2 but stores mJ/m^2 (values 31-64); convert values > 1 to J/m^2
        gamma_j_m2 = (gamma_raw * MJ_M2_TO_J_M2) if (math.isfinite(gamma_raw) and gamma_raw > 1.0) else gamma_raw

        rem_pct = _to_float(row["Removal rate (%)"])
        # Preserve physical negative rejection in [-1, 1] rather than clipping at 0 (P-102)
        rej_frac = float(np.clip(rem_pct / 100.0, -1.0, 1.0)) if math.isfinite(rem_pct) else float("nan")

        # Ionic strength & temperature are absent in Nature paper.xlsx -> explicit flagged priors
        # Registry PWP is a datasheet prior, NOT measured (P-098)
        tier = _assign_input_tier(
            identity_valid=chem.identity_valid,
            has_ph=math.isfinite(ph),
            has_pressure_or_flux=math.isfinite(p_pa) and p_pa > 0,
            has_measured_a=False,
            has_measured_is=False,
            has_measured_temp=False,
        )

        num_val = _to_float(row["Number"])
        kow_val = _to_float(row["Compound log K ow"])

        records.append({
            "row_id": f"nature_{int(num_val) if math.isfinite(num_val) else idx + 1}",
            "source_corpus": "nature_2023",
            "reference": _norm_ref(row["Reference"]),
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
            "log_kow": kow_val if math.isfinite(kow_val) else chem.crippen_logp,
            "log_d_55": _to_float(row["log D (pH=5.5)"]),
            "log_d_74": _to_float(row["log D (pH=7.4)"]),
            "pka1": _to_float(row[pka1_col]),
            "pka2": _to_float(row["pKa2"]),
            "reported_charge": _to_float(row["Compound charge"]),
            "tpsa_a2": chem.tpsa_a2,
            "abraham_E": _to_float(row["E"]),
            "abraham_S": _to_float(row["S"]),
            "abraham_A": _to_float(row["A"]),
            "abraham_B": _to_float(row["B"]),
            "abraham_V": _to_float(row["V"]),
            "is_pfas": chem.is_pfas,
            "pfas_n_cf2": chem.pfas_n_cf2,
            "pfas_headgroup": chem.pfas_headgroup,
            "membrane_name": spec.canonical_name,
            "membrane_class": spec.membrane_class,
            "membrane_material": spec.material,
            "mwco_da": mwco_raw if math.isfinite(mwco_raw) and mwco_raw > 0 else spec.mwco_da,
            "a_pwp_25_m_pa_s": spec.a_pwp_si,
            "a_pwp_source": mem_prov,
            "rp_registry_m": spec.rp_m,
            "sigma_star_prior": spec.sigma_star,
            "delta_m_prior_m": spec.delta_m_m,
            "iep_prior": spec.iep,
            "zeta_mV": _to_float(row["MB zeta potential (mV)"]),
            "delta_m_charge_mol_m3": _to_float(row["MB volume charge density, δm (mol·m-3)"]),
            "contact_angle_deg": _to_float(row["MB contact angle (°)"]),
            "roughness_nm": _to_float(row[rough_col]) if rough_col else float("nan"),
            "surface_energy_j_m2": gamma_j_m2,
            "ph": ph,
            "pressure_pa": p_pa,
            "flux_measured_m_s": float("nan"),
            "temperature_k": T_REF_K,
            "temperature_source": "prior_298K",
            "ionic_strength_mol_m3": 10.0,
            "ionic_strength_source": "prior_10mM",
            "divalent_cation_mol_m3": 0.0,
            "doc_mg_l": float("nan"),
            "feed_conc_mol_m3": conc_mol_m3,
            "meas_time_s": time_s,
            "cell_type": "unknown",
            "input_tier": tier,
            "rejection_frac": float(rej_frac),
            "is_censored": False,
            "acid_base_type": chem.acid_base_type,
        })

    df = pd.DataFrame.from_records(records, columns=CANONICAL_COLUMNS)
    if validate:
        errs = validate_canonical_frame(df, strict_chemistry=allow_smiles_repair)
        if errs:
            raise ValueError("Nature dataset canonical validation failed:\n" + "\n".join(errs))
    if use_cache:
        _NATURE_CACHE[cache_key] = df.copy(deep=True)
    return df


def load_pfas_external_dataset(
    manifest_path: Path | str = DEFAULT_PFAS_MANIFEST,
    smiles_cache_path: Path | str = DEFAULT_PFAS_SMILES_CACHE,
    *,
    uncensored_only: bool = True,
    verify_sha256: bool = True,
    validate: bool = True,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Load Tomsovic et al. (2026) external PFAS NF/RO corpus into the canonical SI schema.

    Preserves measured PWP A, temperature, flux, ionic strength, divalent cations, DOC,
    and cell mode/system so all physics hubs run on true measured inputs!
    """
    mp = Path(manifest_path).resolve()
    sp = Path(smiles_cache_path).resolve()
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    xlsx_path = (ROOT / manifest["source_path"]).resolve()
    pfas_key = (
        str(xlsx_path),
        xlsx_path.stat().st_mtime_ns,
        str(sp),
        sp.stat().st_mtime_ns,
        bool(uncensored_only),
        bool(verify_sha256),
        bool(validate),
    )
    if use_cache and pfas_key in _PFAS_CACHE:
        return _PFAS_CACHE[pfas_key].copy(deep=True)
    if verify_sha256:
        actual = hashlib.sha256(xlsx_path.read_bytes()).hexdigest()
        if actual != manifest["source_sha256"]:
            raise RuntimeError(
                f"Frozen PFAS corpus SHA-256 mismatch! Expected {manifest['source_sha256']}, got {actual}"
            )

    smiles_cache = json.loads(Path(smiles_cache_path).read_text(encoding="utf-8"))
    raw = pd.read_excel(xlsx_path, sheet_name=manifest["sheet_name"])
    if uncensored_only:
        raw = raw[raw["LOQ"] == 1].copy()

    records: list[dict[str, Any]] = []
    for idx, row in raw.iterrows():
        pfas_name = str(row["PFAS"]).strip()
        cache_entry = smiles_cache.get(pfas_name, {})
        raw_smi = cache_entry.get("canonical_smiles") or cache_entry.get("smiles")
        mw_rep = _to_float(row["mw_g/mol"])
        chem = resolve_chemistry(pfas_name, raw_smi, reported_mw=mw_rep, allow_repair=False)

        # Molar volume: prefer RDKit LeBas when valid, else convert vdW volume_Å3 -> LeBas (~1.60x packing, P-103)
        vol_a3 = _to_float(row["volume_Å3"])
        if math.isfinite(chem.molar_volume_cm3_mol):
            v_b = chem.molar_volume_cm3_mol
        elif math.isfinite(vol_a3) and vol_a3 > 0:
            v_b = vol_a3 * (AVOGADRO * 1.0e-24) * 1.60
        else:
            v_b = max(mw_rep / 1.5, 50.0) if (math.isfinite(mw_rep) and mw_rep > 0) else 200.0

        d_si = hayduk_laudie_d25_m2_s(v_b)
        r_stokes = stokes_einstein_radius_m(d_si)

        # Min/Max projection radii (Tomsovic columns min_PR, max_PR are already radii in Angstrom)
        min_pr = _to_float(row["min_PR"])
        max_pr = _to_float(row["max_PR"])
        r_min_m = min_pr * ANGSTROM_TO_M if math.isfinite(min_pr) and min_pr > 0 else float("nan")
        r_max_m = max_pr * ANGSTROM_TO_M if math.isfinite(max_pr) and max_pr > 0 else float("nan")
        if math.isfinite(r_min_m) and math.isfinite(r_max_m) and r_min_m > r_max_m:
            r_min_m, r_max_m = r_max_m, r_min_m
        asph = (r_max_m / r_min_m) if (math.isfinite(r_min_m) and math.isfinite(r_max_m) and r_min_m > 0) else 1.0

        # Membrane resolution: prefer measured pwp_LMH/bar when present!
        mem_name = "" if pd.isna(row["mem"]) else str(row["mem"]).strip()
        pwp_meas = _to_float(row["pwp_LMH/bar"])
        spec, mem_prov = lookup_membrane(
            mem_name,
            fallback_type=str(row["mem_class"]) if pd.notna(row["mem_class"]) else None,
            fallback_pwp_lmh_bar=pwp_meas if math.isfinite(pwp_meas) and pwp_meas > 0 else None,
            fallback_material=str(row["mem_matl"]) if pd.notna(row["mem_matl"]) else None,
        )
        if math.isfinite(pwp_meas) and pwp_meas > 0:
            a_si = pwp_meas * LMH_PER_BAR_TO_SI
            a_src = "measured"
        else:
            a_si = spec.a_pwp_si
            a_src = mem_prov

        # Operating conditions -> SI (temperature first so synthesized TMP uses A(T), P-097)
        ph = _to_float(row["pH"])
        temp_c = _to_float(row["temp_ºC"])
        if math.isfinite(temp_c) and 0.0 <= temp_c <= 80.0:
            temp_k, temp_src = temp_c + 273.15, "measured"
        else:
            temp_k, temp_src = T_REF_K, "prior_298K"

        tmp_bar = _to_float(row["tmp_bar"])
        p_pa = tmp_bar * BAR_TO_PA if math.isfinite(tmp_bar) and tmp_bar > 0 else float("nan")
        flux_lmh = _to_float(row["flux_LMH"])
        flux_m_s = flux_lmh * LMH_TO_M_S if math.isfinite(flux_lmh) and flux_lmh > 0 else float("nan")

        # If TMP absent but flux & A measured, invert J_w / A(T) with ASTM TCF (P-097)
        if not math.isfinite(p_pa) and math.isfinite(flux_m_s) and a_si > 0:
            k_tcf = 2640.0 if temp_k >= T_REF_K else 3020.0
            a_si_t = a_si * math.exp(k_tcf * (1.0 / T_REF_K - 1.0 / temp_k))
            p_pa = flux_m_s / a_si_t

        ios_mm = _to_float(row["ios_mM"])
        if math.isfinite(ios_mm) and ios_mm >= 0:
            # Preserve exact measured ionic strength (incl. 0.0 mM DI water; physics clamps Debye floor) (P-099)
            is_mol_m3, is_src = ios_mm, "measured"
        else:
            is_mol_m3, is_src = 10.0, "prior_10mM"

        di_cat = _to_float(row["di_cat_mM"])
        di_cat_si = di_cat if math.isfinite(di_cat) and di_cat >= 0 else float("nan")

        conc_ug_l = _to_float(row["pfas_feed_conc_µg/L"])
        mw_use = chem.mw_g_mol if math.isfinite(chem.mw_g_mol) and chem.mw_g_mol > 0 else mw_rep
        # 1 ug/L = 1e-3 g/m^3
        conc_mol_m3 = (conc_ug_l * 1e-3 / mw_use) if (math.isfinite(conc_ug_l) and conc_ug_l >= 0 and math.isfinite(mw_use) and mw_use > 0) else float("nan")

        # PFAS carbon chain length & headgroup fallbacks when SMILES absent (P-096)
        pfas_cls = str(row["pfas_class"]).lower()
        n_cf2 = chem.pfas_n_cf2
        if n_cf2 == 0:
            c_val = _to_float(row["carbons"])
            if math.isfinite(c_val):
                if "pfsa" in pfas_cls:
                    n_cf2 = max(int(round(c_val)), 1)
                elif "ftsa" in pfas_cls:
                    n_cf2 = max(int(round(c_val)) - 2, 1)
                else:
                    n_cf2 = max(int(round(c_val)) - 1, 1)
            else:
                n_cf2 = 4
        head = chem.pfas_headgroup
        if head == "none":
            if "pfeca" in pfas_cls or "ether" in pfas_cls:
                head = "ether"
            elif "pfsa" in pfas_cls or "ftsa" in pfas_cls or pfas_name.lower() == "obs":
                head = "sulfonate"
            elif "pfca" in pfas_cls:
                head = "carboxylate"
            elif "fasa" in pfas_cls:
                head = "sulfonamide"
            else:
                head = "other_pfas"

        # Formal ionic charge & pKa2 (NEVER use headgroup partial atomic charge as formal charge!, P-094)
        pka1_val = _to_float(row["pKa"])
        pka2_val = float("nan")
        if pfas_name.lower() == "pfbsam":
            # Amphoteric tertiary-amine sulfonamide: cationic (+1) at low pH, zwitterionic at neutral pH
            pka2_val = 9.10
            formal_chg = 0.0
        elif head in ("sulfonate", "carboxylate", "ether", "phosphonate", "sulfonamide") or (
            math.isfinite(pka1_val) and pka1_val < 5.0
        ):
            formal_chg = -1.0
        else:
            formal_chg = 0.0

        rej_raw = _to_float(row["Rejection"])
        # Tomsovic Rejection is fractional; preserve physical negative rejections in [-1, 1] (P-102)
        rej_frac = float(np.clip(rej_raw, -1.0, 1.0)) if math.isfinite(rej_raw) else float("nan")

        tier = _assign_input_tier(
            identity_valid=chem.identity_valid,
            has_ph=math.isfinite(ph),
            has_pressure_or_flux=(math.isfinite(p_pa) and p_pa > 0) or (math.isfinite(flux_m_s) and flux_m_s > 0),
            has_measured_a=(a_src == "measured"),
            has_measured_is=(is_src == "measured"),
            has_measured_temp=(temp_src == "measured"),
        )

        logp_val = _to_float(row["logP"])
        tpsa_val = _to_float(row["tpsa_Å2"])
        loq_val = _to_float(row["LOQ"])

        records.append({
            "row_id": f"pfas_{idx}",
            "source_corpus": "tomsovic_pfas_2026",
            "reference": _norm_ref(row["ref_id"]),
            "compound_name": pfas_name,
            "smiles": chem.canonical_smiles,
            "inchikey": chem.inchikey if chem.inchikey else f"NO_SMILES_{pfas_name}",
            "smiles_repaired": False,
            "identity_valid": chem.identity_valid,
            "mw_g_mol": mw_use,
            "molar_volume_cm3_mol": v_b,
            "d_bulk_25_m2_s": d_si,
            "d_bulk_source": "hayduk_laudie",
            "r_stokes_25_m": r_stokes,
            "r_min_proj_m": r_min_m,
            "r_max_proj_m": r_max_m,
            "asphericity": asph,
            "log_kow": logp_val if math.isfinite(logp_val) else chem.crippen_logp,
            "log_d_55": float("nan"),
            "log_d_74": float("nan"),
            "pka1": pka1_val,
            "pka2": pka2_val,
            "reported_charge": formal_chg,
            "tpsa_a2": tpsa_val if math.isfinite(tpsa_val) else chem.tpsa_a2,
            "abraham_E": float("nan"),
            "abraham_S": float("nan"),
            "abraham_A": float("nan"),
            "abraham_B": float("nan"),
            "abraham_V": float("nan"),
            "is_pfas": True,
            "pfas_n_cf2": int(n_cf2),
            "pfas_headgroup": head,
            "membrane_name": spec.canonical_name,
            "membrane_class": spec.membrane_class,
            "membrane_material": spec.material,
            "mwco_da": spec.mwco_da,
            "a_pwp_25_m_pa_s": a_si,
            "a_pwp_source": a_src,
            "rp_registry_m": spec.rp_m,
            "sigma_star_prior": spec.sigma_star,
            "delta_m_prior_m": spec.delta_m_m,
            "iep_prior": spec.iep,
            "zeta_mV": _to_float(row["zp_mV"]),
            "delta_m_charge_mol_m3": float("nan"),
            "contact_angle_deg": _to_float(row["wca_º"]),
            "roughness_nm": float("nan"),
            "surface_energy_j_m2": float("nan"),
            "ph": ph,  # Preserve NaN when unmeasured instead of silent 7.0 guess (P-095)
            "pressure_pa": p_pa,
            "flux_measured_m_s": flux_m_s,
            "temperature_k": temp_k,
            "temperature_source": temp_src,
            "ionic_strength_mol_m3": is_mol_m3,
            "ionic_strength_source": is_src,
            "divalent_cation_mol_m3": di_cat_si,
            "doc_mg_l": _to_float(row["doc_mg/L"]),
            "feed_conc_mol_m3": conc_mol_m3,
            "meas_time_s": float("nan"),
            "cell_type": _infer_cell_type(row["mode"], row["system"]),
            "input_tier": tier,
            "rejection_frac": rej_frac,
            "is_censored": (not math.isfinite(loq_val)) or (loq_val != 1.0),
            "acid_base_type": chem.acid_base_type,
        })

    df = pd.DataFrame.from_records(records, columns=CANONICAL_COLUMNS)
    if validate:
        # strict_chemistry=False because ~1-2 rare PFAS in PubChem cache have null SMILES -> flagged T3 abstain!
        errs = validate_canonical_frame(df, strict_chemistry=False)
        if errs:
            raise ValueError("PFAS external dataset canonical validation failed:\n" + "\n".join(errs))
    if use_cache:
        _PFAS_CACHE[pfas_key] = df.copy(deep=True)
    return df
