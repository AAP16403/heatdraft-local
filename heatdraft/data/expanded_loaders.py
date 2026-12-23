"""Expanded open-access aqueous NF/RO dataset loaders (strict SI, zero target leakage, NFKC ref-disjoint).

Ingests four additional peer-reviewed aqueous NF/RO corpora already archived under
`datasets/open_corpus/` to directly alleviate low-removal (0-40%) and membrane/paper
data scarcity:
  1. `load_open_membrane_db_nacl()`   — Open Membrane Database (`membranes.json`):
       ~1,079 aqueous NaCl NF/RO rows across 187 DOIs (A, R_obs, ΔP, NaCl conc, pH, CA, roughness).
  2. `load_loose_nf_corpus()`         — Yuanji Zhang Loose-NF compilation (`data.xlsx`):
       ~950 aqueous loose-NF rows across 57 DOIs (NaCl, Na2SO4, MgSO4, MgCl2 — 439 in 0-20% & 84 in
       20-40%! — plus Congo Red & Direct Red 23 anionic organic dyes, with zeta, r_p, CA, roughness, flux).
  3. `load_est_tfn_mgcl2()`           — ES&T TFN NF membrane compilation (`es5c17147_si_002.csv`):
       ~122 aqueous MgCl2 PIP-TMC TFN NF rows balanced across 6%-98% rejection with measured MWCO.
  4. `load_omd_srnf_aqueous()`        — OMD_SRNF 2026 water-solvent subset (`OMD_SRNF_2026-10-23.csv`):
       ~220 aqueous NF rows (solute MW <= 2000 Da; excludes UF Dextran/Lysozyme) spanning PEG oligomers,
       sugars, dyes, phenols, and salts across all five 20% removal bands.

Strict invariants:
  - Membrane class and `rp_registry_m` are inferred STRICTLY from input membrane metadata
    (`lookup_membrane(name)`, measured `rp_nm`, measured `MWCO`, or water permeability `A_pwp`)
    and NEVER from target rejection (`R_obs`).
  - `load_expanded_aqueous_training_addon(exclude_refs=...)` strips any row matching a held-out
    reference/DOI (NFKC-normalized, case-insensitive) to guarantee zero paper leakage.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from heatdraft.constants import AVOGADRO, BOLTZMANN, MU_WATER_25, T_REF_K
from heatdraft.data.chemistry import estimate_lebas_molar_volume_cm3_mol, hayduk_laudie_d25_m2_s
from heatdraft.data.membrane_registry import lookup_membrane

ROOT = Path(__file__).resolve().parents[2]
OPEN_CORPUS = ROOT / "datasets" / "open_corpus"


def _norm_ref_key(s: Any) -> str:
    if s is None or (isinstance(s, float) and not math.isfinite(s)):
        return ""
    txt = unicodedata.normalize("NFKC", str(s)).strip().lower()
    txt = re.sub(r"\s+", " ", txt)
    return txt


def _safe_float(v: Any) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


# Exact IUPAC / Nightingale hydrated & bare crystal radii [m] for aqueous single salts
_SALT_SPECS: dict[str, dict[str, Any]] = {
    "NaCl": {
        "ion_sym": "Cl-",
        "mw": 35.453,
        "r_hyd_m": 0.332e-9,
        "r_bare_m": 0.181e-9,
        "charge": -1.0,
        "r_hyd_ctr_m": 0.358e-9,
        "r_bare_ctr_m": 0.095e-9,
        "charge_ctr": +1.0,
        "salt_mw": 58.443,
        "i_mult": 1.0,
        "div_mult": 0.0,
    },
    "Na2SO4": {
        "ion_sym": "SO42-",
        "mw": 96.064,
        "r_hyd_m": 0.379e-9,
        "r_bare_m": 0.230e-9,
        "charge": -2.0,
        "r_hyd_ctr_m": 0.358e-9,
        "r_bare_ctr_m": 0.095e-9,
        "charge_ctr": +1.0,
        "salt_mw": 142.042,
        "i_mult": 3.0,
        "div_mult": 0.0,
    },
    "MgSO4": {
        "ion_sym": "SO42-",
        "mw": 96.064,
        "r_hyd_m": 0.379e-9,
        "r_bare_m": 0.230e-9,
        "charge": -2.0,
        "r_hyd_ctr_m": 0.428e-9,
        "r_bare_ctr_m": 0.072e-9,
        "charge_ctr": +2.0,
        "salt_mw": 120.366,
        "i_mult": 4.0,
        "div_mult": 1.0,
    },
    "MgCl2": {
        "ion_sym": "Mg2+",
        "mw": 24.305,
        "r_hyd_m": 0.428e-9,
        "r_bare_m": 0.072e-9,
        "charge": +2.0,
        "r_hyd_ctr_m": 0.332e-9,
        "r_bare_ctr_m": 0.181e-9,
        "charge_ctr": -1.0,
        "salt_mw": 95.211,
        "i_mult": 3.0,
        "div_mult": 1.0,
    },
}


# Validated RDKit SMILES & formal charges for common aqueous organic solutes / dyes / sugars
_ORGANIC_SOLUTE_LIB: dict[str, tuple[str, float, str]] = {
    "congo red": (
        "Nc1ccc2cc(S(=O)(=O)[O-])cc(N=Nc3ccc(-c4ccc(N=Nc5cc(S(=O)(=O)[O-])cc6ccc(N)cc56)cc4)cc3)c2c1",
        -2.0,
        "diacid",
    ),
    "direct red 23": (
        "COc1ccc(N=Nc2cc(S(=O)(=O)[O-])c3cc(NC(=O)Nc4cc5c(O)c(N=Nc6ccccc6)cc(S(=O)(=O)[O-])c5cc4)ccc3c2O)cc1",
        -2.0,
        "diacid",
    ),
    "rose bengal": (
        "O=C([O-])c1c(Cl)c(Cl)c(Cl)c(Cl)c1-c1c2cc(I)c(=O)c(I)c-2oc2c(I)c([O-])c(I)cc12",
        -2.0,
        "diacid",
    ),
    "orange g": (
        "O=S(=O)([O-])c1cc(S(=O)(=O)[O-])c2ccccc2c1N=Nc1ccccc1",
        -2.0,
        "diacid",
    ),
    "methyl orange": (
        "CN(C)c1ccc(N=Nc2ccc(S(=O)(=O)[O-])cc2)cc1",
        -1.0,
        "acid",
    ),
    "rhodamine b": (
        "CCN(CC)c1ccc2c(c1)oc1cc(=[N+](CC)CC)ccc1c2-c1ccccc1C(=O)O",
        +1.0,
        "base",
    ),
    "methylene blue": (
        "CN(C)c1ccc2nc3ccc(=[N+](C)C)cc3sc2c1",
        +1.0,
        "base",
    ),
    "crystal violet": (
        "CN(C)c1ccc(C(=C2C=CC(=[N+](C)C)C=C2)c2ccc(N(C)C)cc2)cc1",
        +1.0,
        "base",
    ),
    "sucrose": (
        "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
        0.0,
        "neutral",
    ),
    "maltose": (
        "OC[C@H]1O[C@H](O[C@@H]2[C@@H](CO)O[C@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
        0.0,
        "neutral",
    ),
    "raffinose": (
        "OC[C@H]1O[C@H](OC[C@H]2O[C@H](O[C@]3(CO)O[C@H](CO)[C@@H](O)[C@@H]3O)[C@H](O)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@H]1O",
        0.0,
        "neutral",
    ),
    "glucose": (
        "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        0.0,
        "neutral",
    ),
    "2,2'-methylenebis-(6-tert-butyl-4-methyl phenol)": (
        "Cc1cc(Cc2cc(C)cc(C(C)(C)C)c2O)c(O)c(C(C)(C)C)c1",
        0.0,
        "neutral",
    ),
    "soybean daidzin": (
        "O=c1c(-c2ccc(O)cc2)coc2cc(O[C@@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@H]3O)ccc12",
        0.0,
        "neutral",
    ),
    "safranine t": (
        "Cc1cc2nc3c(N)c(C)ccc3[n+](-c3ccccc3)c2cc1N",
        +1.0,
        "base",
    ),
    "chrysoidine g": (
        "Nc1ccc(N=Nc2ccccc2)c(N)c1",
        0.0,
        "base",
    ),
    "acid blue 25": (
        "O=C1c2ccccc2C(=O)c2c(N)c(S(=O)(=O)[O-])cc(Nc3ccccc3)c21",
        -1.0,
        "acid",
    ),
}


def _peg_smiles_for_mw(mw_target: float) -> str:
    """Build exact HO-(CH2CH2O)_n-H oligomer SMILES closest to nominal PEG molecular weight (MW <= 2000)."""
    n_rep = max(1, min(44, int(round((mw_target - 18.015) / 44.053))))
    return "O" + ("CCO" * n_rep)


def _rdkit_organic_props(smiles: str) -> dict[str, Any] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mw = float(Descriptors.MolWt(mol))
    vb = float(estimate_lebas_molar_volume_cm3_mol(mol))
    d25 = float(hayduk_laudie_d25_m2_s(vb))
    r_s = max(0.12e-9, float((BOLTZMANN * T_REF_K) / (6.0 * math.pi * MU_WATER_25 * d25)))
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    ik = Chem.MolToInchiKey(mol) or ""
    return {
        "smiles": Chem.MolToSmiles(mol),
        "inchikey": ik,
        "mw": mw,
        "vb": vb,
        "d25": d25,
        "r_s": r_s,
        "log_kow": logp,
        "tpsa": tpsa,
    }


def _infer_membrane_from_inputs(
    mem_name: str,
    a_lmh_bar: float,
    mwco_da: float = float("nan"),
    rp_nm_meas: float = float("nan"),
    material_hint: str = "aromatic_pa",
) -> dict[str, Any]:
    """Infer membrane class & structural priors STRICTLY from input metadata (ZERO target-label leakage!)."""
    # 1. Exact commercial membrane match when present (strictly check match_src == "registry"!)
    if mem_name:
        spec, match_src = lookup_membrane(mem_name)
        if match_src == "registry":
            a_si = (a_lmh_bar / 3.6e11) if (math.isfinite(a_lmh_bar) and a_lmh_bar > 0.0) else spec.a_pwp_si
            rp_m = (rp_nm_meas * 1e-9) if (math.isfinite(rp_nm_meas) and 0.15 <= rp_nm_meas <= 2.5) else spec.rp_m
            mwco = mwco_da if (math.isfinite(mwco_da) and 50.0 <= mwco_da <= 5000.0) else spec.mwco_da
            return {
                "membrane_name": spec.canonical_name,
                "membrane_class": spec.membrane_class,
                "membrane_material": spec.material,
                "mwco_da": mwco,
                "a_pwp_25_m_pa_s": float(np.clip(a_si, 1e-13, 2e-9)),
                "a_pwp_source": "measured" if (math.isfinite(a_lmh_bar) and a_lmh_bar > 0.0) else "registry_prior",
                "rp_registry_m": float(np.clip(rp_m, 1.5e-10, 2.0e-9)),
                "sigma_star_prior": spec.sigma_star,
                "delta_m_prior_m": spec.delta_m_m,
                "iep_prior": spec.iep,
            }

    # 2. Pure input-only physics inference (MWCO, measured r_p, or water permeance A)
    if math.isfinite(rp_nm_meas) and 0.15 <= rp_nm_meas <= 2.5:
        rp_m = rp_nm_meas * 1e-9
    elif math.isfinite(mwco_da) and 60.0 <= mwco_da <= 5000.0:
        # Standard NF empirical pore radius correlation: r_p [nm] ≈ 0.033 * MWCO^0.46
        rp_m = float(np.clip(0.033 * (mwco_da ** 0.46), 0.22, 1.40)) * 1e-9
    elif math.isfinite(a_lmh_bar) and a_lmh_bar > 0.0:
        if a_lmh_bar <= 4.5:
            rp_m = 0.27e-9
        elif a_lmh_bar <= 12.0:
            rp_m = 0.37e-9
        else:
            rp_m = 0.48e-9
    else:
        rp_m = 0.40e-9

    if rp_m <= 0.31e-9:
        mclass = "RO"
        mwco_def = 100.0
        a_def = 1.0e-11
        sig = 1.15
    elif rp_m <= 0.41e-9:
        mclass = "tight-NF"
        mwco_def = 250.0
        a_def = 2.0e-11
        sig = 1.25
    else:
        mclass = "loose-NF"
        mwco_def = 550.0
        a_def = 4.5e-11
        sig = 1.35

    a_si = (a_lmh_bar / 3.6e11) if (math.isfinite(a_lmh_bar) and a_lmh_bar > 0.0) else a_def
    mwco_out = mwco_da if (math.isfinite(mwco_da) and 50.0 <= mwco_da <= 5000.0) else mwco_def
    return {
        "membrane_name": mem_name or f"synth_{mclass}",
        "membrane_class": mclass,
        "membrane_material": material_hint,
        "mwco_da": float(mwco_out),
        "a_pwp_25_m_pa_s": float(np.clip(a_si, 1e-13, 2e-9)),
        "a_pwp_source": "measured" if (math.isfinite(a_lmh_bar) and a_lmh_bar > 0.0) else "class_prior",
        "rp_registry_m": float(np.clip(rp_m, 1.5e-10, 2.0e-9)),
        "sigma_star_prior": sig,
        "delta_m_prior_m": 1.0e-7,
        "iep_prior": 4.0,
    }


def _make_salt_record(
    *,
    row_id: str,
    source_corpus: str,
    reference: str,
    salt_name: str,
    mem_info: dict[str, Any],
    rejection_frac: float,
    pressure_pa: float,
    ionic_strength_mol_m3: float,
    feed_conc_mol_m3: float,
    divalent_cation_mol_m3: float,
    ph: float = 7.0,
    zeta_mV: float = float("nan"),
    contact_angle_deg: float = float("nan"),
    roughness_nm: float = float("nan"),
    flux_measured_m_s: float = float("nan"),
    temperature_k: float = float("nan"),
    cell_type: str = "crossflow_flat",
) -> dict[str, Any]:
    sp = _SALT_SPECS[salt_name]
    r_hyd = sp["r_hyd_m"]
    r_bare = sp["r_bare_m"]
    d_si = (BOLTZMANN * T_REF_K) / (6.0 * math.pi * MU_WATER_25 * r_hyd)
    v_cm3 = max(1.0, (4.0 / 3.0) * math.pi * (r_bare ** 3) * AVOGADRO * 1.0e6)
    is_valid = math.isfinite(ionic_strength_mol_m3) and ionic_strength_mol_m3 >= 0.0
    ph_valid = math.isfinite(ph) and 0.0 <= ph <= 14.0
    p_valid = math.isfinite(pressure_pa) and pressure_pa > 0.0
    return {
        "row_id": row_id,
        "source_corpus": source_corpus,
        "reference": reference,
        "compound_name": f"{salt_name}[{sp['ion_sym']}]",
        "smiles": "",
        "inchikey": f"ION_{sp['ion_sym']}",
        "smiles_repaired": False,
        "identity_valid": True,
        "is_inorganic": True,
        "mw_g_mol": sp["mw"],
        "molar_volume_cm3_mol": v_cm3,
        "d_bulk_25_m2_s": d_si,
        "d_bulk_source": "stokes_from_hyd_radius",
        "r_stokes_25_m": r_hyd,
        "r_min_proj_m": r_hyd,
        "r_max_proj_m": r_hyd,
        "r_bare_m": r_bare,
        "asphericity": 1.0,
        "log_kow": -3.0,
        "log_d_55": float("nan"),
        "log_d_74": float("nan"),
        "pka1": float("nan"),
        "pka2": float("nan"),
        "reported_charge": sp["charge"],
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
        **mem_info,
        "zeta_mV": zeta_mV,
        "delta_m_charge_mol_m3": float("nan"),
        "contact_angle_deg": contact_angle_deg,
        "roughness_nm": roughness_nm,
        "surface_energy_j_m2": float("nan"),
        "ph": ph if ph_valid else 7.0,
        "pressure_pa": pressure_pa,
        "flux_measured_m_s": flux_measured_m_s,
        "temperature_k": temperature_k,
        "temperature_source": "measured" if math.isfinite(temperature_k) else "missing",
        "ionic_strength_mol_m3": ionic_strength_mol_m3 if is_valid else float("nan"),
        "ionic_strength_source": "measured" if is_valid else "missing",
        "divalent_cation_mol_m3": divalent_cation_mol_m3,
        "doc_mg_l": float("nan"),
        "feed_conc_mol_m3": feed_conc_mol_m3,
        "meas_time_s": float("nan"),
        "cell_type": cell_type,
        "input_tier": "T1" if (ph_valid and p_valid and is_valid) else "T2",
        "rejection_frac": rejection_frac,
        "is_censored": False,
        "r_hyd_counter_m": sp["r_hyd_ctr_m"],
        "r_bare_counter_m": sp["r_bare_ctr_m"],
        "ion_charge_counter": sp["charge_ctr"],
    }


def _make_organic_record(
    *,
    row_id: str,
    source_corpus: str,
    reference: str,
    compound_name: str,
    rd: dict[str, Any],
    charge: float,
    ab_type: str,
    mem_info: dict[str, Any],
    rejection_frac: float,
    pressure_pa: float,
    ph: float = 7.0,
    ionic_strength_mol_m3: float = 10.0,
    feed_conc_mol_m3: float = float("nan"),
    zeta_mV: float = float("nan"),
    contact_angle_deg: float = float("nan"),
    roughness_nm: float = float("nan"),
    flux_measured_m_s: float = float("nan"),
    temperature_k: float = float("nan"),
    cell_type: str = "crossflow_flat",
) -> dict[str, Any]:
    return {
        "row_id": row_id,
        "source_corpus": source_corpus,
        "reference": reference,
        "compound_name": compound_name,
        "smiles": rd["smiles"],
        "inchikey": rd["inchikey"],
        "smiles_repaired": False,
        "identity_valid": True,
        "is_inorganic": False,
        "mw_g_mol": rd["mw"],
        "molar_volume_cm3_mol": rd["vb"],
        "d_bulk_25_m2_s": rd["d25"],
        "d_bulk_source": "hayduk_laudie",
        "r_stokes_25_m": rd["r_s"],
        "r_min_proj_m": rd["r_s"],
        "r_max_proj_m": rd["r_s"],
        "r_bare_m": float("nan"),
        "asphericity": 1.2,
        "log_kow": rd["log_kow"],
        "log_d_55": float("nan"),
        "log_d_74": float("nan"),
        "pka1": float("nan"),
        "pka2": float("nan"),
        "reported_charge": charge,
        "acid_base_type": ab_type,
        "tpsa_a2": rd["tpsa"],
        "abraham_E": float("nan"),
        "abraham_S": float("nan"),
        "abraham_A": float("nan"),
        "abraham_B": float("nan"),
        "abraham_V": float("nan"),
        "is_pfas": False,
        "pfas_n_cf2": 0,
        "pfas_headgroup": "none",
        **mem_info,
        "zeta_mV": zeta_mV,
        "delta_m_charge_mol_m3": float("nan"),
        "contact_angle_deg": contact_angle_deg,
        "roughness_nm": roughness_nm,
        "surface_energy_j_m2": float("nan"),
        "ph": ph if (math.isfinite(ph) and 0.0 <= ph <= 14.0) else 7.0,
        "pressure_pa": pressure_pa,
        "flux_measured_m_s": flux_measured_m_s,
        "temperature_k": temperature_k,
        "temperature_source": "measured" if math.isfinite(temperature_k) else "missing",
        "ionic_strength_mol_m3": ionic_strength_mol_m3 if math.isfinite(ionic_strength_mol_m3) else 10.0,
        "ionic_strength_source": "measured" if math.isfinite(ionic_strength_mol_m3) else "missing",
        "divalent_cation_mol_m3": 0.0,
        "doc_mg_l": float("nan"),
        "feed_conc_mol_m3": feed_conc_mol_m3,
        "meas_time_s": float("nan"),
        "cell_type": cell_type,
        "input_tier": "T2",
        "rejection_frac": rejection_frac,
        "is_censored": False,
    }


def load_open_membrane_db_nacl() -> pd.DataFrame:
    """Load clean pure-NaCl aqueous NF/RO entries from Open Membrane Database (`membranes.json`)."""
    p = OPEN_CORPUS / "github_open_membrane_database" / "membranes.json"
    if not p.exists():
        return pd.DataFrame()
    raw = json.loads(p.read_text(encoding="utf-8")).get("result", [])
    recs: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw):
        if entry.get("suspicious") is True:
            continue
        d = entry.get("data") or {}
        if d.get("otherSolutes") is True:
            continue
        robs = _safe_float(d.get("robs"))
        p_bar = _safe_float(d.get("hydraulicP"))
        a_lmh = _safe_float(d.get("a"))
        c_m = _safe_float(d.get("naClConcM"))
        if not (math.isfinite(robs) and 0.0 <= robs <= 100.0):
            continue
        if not (math.isfinite(p_bar) and 0.5 <= p_bar <= 120.0):
            continue
        if not (math.isfinite(a_lmh) and 0.01 <= a_lmh <= 200.0):
            continue
        rep = entry.get("report") or {}
        ref = str(rep.get("reference") or rep.get("title") or f"omd_{idx}").strip()
        chem_str = " ".join(entry.get("chemistry") or []).lower()
        mat = "ca" if "cellulose" in chem_str else ("aromatic_pa" if "polyamide" in chem_str else "unknown")
        mode_raw = str(d.get("filtrationMode") or "").lower()
        cell = "dead_end" if "dead" in mode_raw else ("crossflow_flat" if "cross" in mode_raw else "unknown")
        mem_info = _infer_membrane_from_inputs(str(entry.get("name") or ""), a_lmh, material_hint=mat)
        thick_nm = _safe_float(d.get("thickness"))
        if math.isfinite(thick_nm) and 5.0 <= thick_nm <= 2000.0:
            mem_info["delta_m_prior_m"] = thick_nm * 1e-9
        i_mM = (c_m * 1000.0) if (math.isfinite(c_m) and 1e-5 <= c_m <= 2.0) else 34.2
        ph_v = _safe_float(d.get("ph"))
        if not (math.isfinite(ph_v) and 1.0 <= ph_v <= 13.0):
            ph_v = 7.0
        recs.append(
            _make_salt_record(
                row_id=f"omd_nacl_{entry.get('omdId', idx)}",
                source_corpus="open_membrane_db_nacl",
                reference=ref,
                salt_name="NaCl",
                mem_info=mem_info,
                rejection_frac=robs / 100.0,
                pressure_pa=p_bar * 1.0e5,
                ionic_strength_mol_m3=i_mM,
                feed_conc_mol_m3=i_mM,
                divalent_cation_mol_m3=0.0,
                ph=ph_v,
                contact_angle_deg=_safe_float(d.get("ca")),
                roughness_nm=_safe_float(d.get("roughness")),
                cell_type=cell,
            )
        )
    return pd.DataFrame.from_records(recs)


def load_loose_nf_corpus() -> pd.DataFrame:
    """Load Yuanji Zhang loose-NF compilation (`data.xlsx`: 4 salts + 2 anionic dyes across 57 DOIs)."""
    p = OPEN_CORPUS / "github_yuanjiZhang717_loose_nf" / "data.xlsx"
    if not p.exists():
        return pd.DataFrame()
    raw = pd.read_excel(p, header=None).iloc[3:].reset_index(drop=True)
    cols = [
        "num", "substrate", "filler", "blending", "zeta_mV", "rp_nm", "ca_deg", "rough_nm",
        "porosity_pct", "pressure_bar", "salt_ppm", "dye_ppm", "area_cm2",
        "Congo Red", "Direct Red 23", "NaCl", "Na2SO4", "MgSO4", "MgCl2", "water_flux", "doi",
    ]
    raw.columns = cols[: raw.shape[1]]

    rd_cache = {
        k: _rdkit_organic_props(_ORGANIC_SOLUTE_LIB[k][0])
        for k in ("congo red", "direct red 23")
    }
    recs: list[dict[str, Any]] = []
    for idx, r in raw.iterrows():
        p_bar = _safe_float(r["pressure_bar"])
        if not (math.isfinite(p_bar) and 0.2 <= p_bar <= 50.0):
            continue
        ref = str(r["doi"]).strip() if pd.notna(r["doi"]) else f"loose_nf_{idx}"
        zeta = _safe_float(r["zeta_mV"])
        rp_nm = _safe_float(r["rp_nm"])
        ca = _safe_float(r["ca_deg"])
        rough = _safe_float(r["rough_nm"])
        flux_lmh = _safe_float(r["water_flux"])
        flux_si = (flux_lmh / 3.6e6) if (math.isfinite(flux_lmh) and 0.1 <= flux_lmh <= 1000.0) else float("nan")
        a_lmh_bar = (flux_lmh / p_bar) if (math.isfinite(flux_lmh) and flux_lmh > 0.1) else 15.0
        sub_str = str(r["substrate"] or "").lower()
        mat = "pes" if "pes" in sub_str else ("pip_pa" if "pip" in sub_str else "unknown")
        mname = f"looseNF_{str(r['substrate'] or 'sub').strip()}_{str(r['filler'] or idx).strip()[:24]}"
        rp_use = rp_nm if (math.isfinite(rp_nm) and 0.25 <= rp_nm <= 2.5) else 0.58
        mem_info = _infer_membrane_from_inputs(mname, a_lmh_bar, mwco_da=700.0, rp_nm_meas=rp_use, material_hint=mat)
        mem_info["membrane_class"] = "loose-NF"

        salt_ppm = _safe_float(r["salt_ppm"])
        if not (math.isfinite(salt_ppm) and 10.0 <= salt_ppm <= 100000.0):
            salt_ppm = 1000.0
        dye_ppm = _safe_float(r["dye_ppm"])
        if not (math.isfinite(dye_ppm) and 1.0 <= dye_ppm <= 10000.0):
            dye_ppm = 100.0

        # 4 aqueous inorganic salts
        for salt_nm in ("NaCl", "Na2SO4", "MgSO4", "MgCl2"):
            rej = _safe_float(r[salt_nm])
            if not (math.isfinite(rej) and -20.0 <= rej <= 100.0):
                continue
            sp = _SALT_SPECS[salt_nm]
            c_mM = salt_ppm / sp["salt_mw"]
            recs.append(
                _make_salt_record(
                    row_id=f"lnf_{idx}_{salt_nm}",
                    source_corpus="loose_nf_salts",
                    reference=ref,
                    salt_name=salt_nm,
                    mem_info=mem_info,
                    rejection_frac=rej / 100.0,
                    pressure_pa=p_bar * 1.0e5,
                    ionic_strength_mol_m3=sp["i_mult"] * c_mM,
                    feed_conc_mol_m3=c_mM,
                    divalent_cation_mol_m3=sp["div_mult"] * c_mM,
                    ph=7.0,
                    zeta_mV=zeta,
                    contact_angle_deg=ca,
                    roughness_nm=rough,
                    flux_measured_m_s=flux_si,
                    cell_type="crossflow_flat",
                )
            )

        # 2 anionic organic dyes
        for dye_col, dye_key in (("Congo Red", "congo red"), ("Direct Red 23", "direct red 23")):
            rej = _safe_float(r[dye_col])
            if not (math.isfinite(rej) and 0.0 <= rej <= 100.0):
                continue
            rd = rd_cache[dye_key]
            if rd is None:
                continue
            _, chg, ab = _ORGANIC_SOLUTE_LIB[dye_key]
            recs.append(
                _make_organic_record(
                    row_id=f"lnf_{idx}_{dye_key.replace(' ', '_')}",
                    source_corpus="loose_nf_dyes",
                    reference=ref,
                    compound_name=dye_col,
                    rd=rd,
                    charge=chg,
                    ab_type=ab,
                    mem_info=mem_info,
                    rejection_frac=rej / 100.0,
                    pressure_pa=p_bar * 1.0e5,
                    ph=7.0,
                    ionic_strength_mol_m3=10.0,
                    feed_conc_mol_m3=dye_ppm / max(rd["mw"], 100.0),
                    zeta_mV=zeta,
                    contact_angle_deg=ca,
                    roughness_nm=rough,
                    flux_measured_m_s=flux_si,
                    cell_type="crossflow_flat",
                )
            )
    return pd.DataFrame.from_records(recs)


def load_est_tfn_mgcl2() -> pd.DataFrame:
    """Load ES&T TFN NF MgCl2 rejection dataset (`es5c17147_si_002.csv`)."""
    p = OPEN_CORPUS / "figshare_32091626_est_tfn_membranes" / "es5c17147_si_002.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    recs: list[dict[str, Any]] = []
    for idx, r in df.iterrows():
        rej = _safe_float(r.get("MgCl2"))
        if not (math.isfinite(rej) and 0.0 <= rej <= 100.0):
            continue
        mwco = _safe_float(r.get("MWCO"))
        if not (math.isfinite(mwco) and 80.0 <= mwco <= 3000.0):
            mwco = 350.0
        ref = str(r.get("ref doi") or f"tfn_{idx}").strip()
        mname = f"TFN_{str(r.get('membrane') or idx).strip()}"
        mem_info = _infer_membrane_from_inputs(mname, a_lmh_bar=float("nan"), mwco_da=mwco, material_hint="pip_pa")
        c_mM = 1000.0 / _SALT_SPECS["MgCl2"]["salt_mw"]  # standard 1000 ppm MgCl2 feed
        recs.append(
            _make_salt_record(
                row_id=f"est_tfn_{idx}",
                source_corpus="est_tfn_mgcl2",
                reference=ref,
                salt_name="MgCl2",
                mem_info=mem_info,
                rejection_frac=rej / 100.0,
                pressure_pa=6.0e5,
                ionic_strength_mol_m3=3.0 * c_mM,
                feed_conc_mol_m3=c_mM,
                divalent_cation_mol_m3=c_mM,
                ph=7.0,
                cell_type="crossflow_flat",
            )
        )
    return pd.DataFrame.from_records(recs)


def load_omd_srnf_aqueous() -> pd.DataFrame:
    """Load aqueous NF rows (`solvent1 == 'water'`, solute MW <= 2000 Da) from OMD_SRNF 2026."""
    p = OPEN_CORPUS / "github_liubo520_osn_hift" / "data" / "raw" / "external" / "OMD_SRNF_2026-10-23.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, low_memory=False)
    w = df[df["testConditions.solvent1"].astype(str).str.lower().str.strip() == "water"].copy()
    if len(w) == 0:
        return pd.DataFrame()

    rd_cache: dict[str, dict[str, Any] | None] = {}
    recs: list[dict[str, Any]] = []
    for idx, r in w.iterrows():
        if r.get("suspicious") is True:
            continue
        p_bar = _safe_float(r.get("testConditions.hydraulicP"))
        if not (math.isfinite(p_bar) and 0.5 <= p_bar <= 80.0):
            p_bar = 5.0
        a_lmh = _safe_float(r.get("filtrationResults.permeance"))
        if not math.isfinite(a_lmh):
            a_lmh = _safe_float(r.get("filtrationResults.solventPermeance"))
        mwco = _safe_float(r.get("filtrationResults.mwco"))
        temp_c = _safe_float(r.get("testConditions.temperature"))
        temp_k = (temp_c + 273.15) if (math.isfinite(temp_c) and 5.0 <= temp_c <= 65.0) else float("nan")
        ca = _safe_float(r.get("characterizationResults.contactAngle"))
        rough = _safe_float(r.get("characterizationResults.roughness"))
        ref = str(r.get("report.reference") or r.get("report.title") or f"omd_srnf_{idx}").strip()
        mname = str(r.get("commercialName") or r.get("name") or f"omd_aq_{idx}").strip()
        chem = str(r.get("chemistry") or "").lower()
        mat = "aromatic_pa" if "polyamide" in chem else ("pes" if "pes" in chem else "unknown")
        mode_raw = str(r.get("testConditions.filtrationMode") or "").lower()
        cell = "dead_end" if "dead" in mode_raw else ("crossflow_flat" if "cross" in mode_raw else "unknown")
        mem_info = _infer_membrane_from_inputs(mname, a_lmh, mwco_da=mwco, material_hint=mat)

        for k in range(1, 7):
            rej = _safe_float(r.get(f"filtrationResults.rejection{k}"))
            if not (math.isfinite(rej) and 0.0 <= rej <= 100.0):
                continue
            sol_raw = str(r.get(f"soluteChoice.solute{k}.name") or "").strip()
            sol_low = sol_raw.lower()
            mw_sol = _safe_float(r.get(f"soluteChoice.solute{k}.molecularWeight"))
            # Strictly exclude UF macromolecules (> 2000 Da: Dextran, Lysozyme, high-MW PEG!)
            if math.isfinite(mw_sol) and mw_sol > 2000.0:
                continue
            if any(bad in sol_low for bad in ("dextran", "lysozyme", "bsa", "albumin", "protein")):
                continue

            # Inorganic salts inside OMD_SRNF water rows
            salt_match = None
            if sol_low in ("nacl", "sodium chloride"):
                salt_match = "NaCl"
            elif sol_low in ("na2so4", "sodium sulfate"):
                salt_match = "Na2SO4"
            elif sol_low in ("mgso4", "magnesium sulfate"):
                salt_match = "MgSO4"
            elif sol_low in ("mgcl2", "magnesium chloride"):
                salt_match = "MgCl2"

            if salt_match is not None:
                sp = _SALT_SPECS[salt_match]
                c_mM = 1000.0 / sp["salt_mw"]
                recs.append(
                    _make_salt_record(
                        row_id=f"omd_srnf_{idx}_s{k}",
                        source_corpus="omd_srnf_aqueous",
                        reference=ref,
                        salt_name=salt_match,
                        mem_info=mem_info,
                        rejection_frac=rej / 100.0,
                        pressure_pa=p_bar * 1.0e5,
                        ionic_strength_mol_m3=sp["i_mult"] * c_mM,
                        feed_conc_mol_m3=c_mM,
                        divalent_cation_mol_m3=sp["div_mult"] * c_mM,
                        ph=7.0,
                        contact_angle_deg=ca,
                        roughness_nm=rough,
                        temperature_k=temp_k,
                        cell_type=cell,
                    )
                )
                continue

            # PEG oligomers (MW <= 2000 Da)
            if "polyethyleneglycol" in sol_low or sol_low.startswith("peg"):
                if not (math.isfinite(mw_sol) and 100.0 <= mw_sol <= 2000.0):
                    continue
                key = f"peg_{int(round(mw_sol))}"
                if key not in rd_cache:
                    rd_cache[key] = _rdkit_organic_props(_peg_smiles_for_mw(mw_sol))
                rd = rd_cache[key]
                if rd is None:
                    continue
                recs.append(
                    _make_organic_record(
                        row_id=f"omd_srnf_{idx}_s{k}",
                        source_corpus="omd_srnf_aqueous",
                        reference=ref,
                        compound_name=f"PEG_{int(round(mw_sol))}",
                        rd=rd,
                        charge=0.0,
                        ab_type="neutral",
                        mem_info=mem_info,
                        rejection_frac=rej / 100.0,
                        pressure_pa=p_bar * 1.0e5,
                        ph=7.0,
                        ionic_strength_mol_m3=5.0,
                        contact_angle_deg=ca,
                        roughness_nm=rough,
                        temperature_k=temp_k,
                        cell_type=cell,
                    )
                )
                continue

            # Named organic solutes/dyes/sugars in validated RDKit library
            lib_hit = None
            for lk in _ORGANIC_SOLUTE_LIB:
                if lk in sol_low:
                    lib_hit = lk
                    break
            if lib_hit is None:
                continue
            if lib_hit not in rd_cache:
                rd_cache[lib_hit] = _rdkit_organic_props(_ORGANIC_SOLUTE_LIB[lib_hit][0])
            rd = rd_cache[lib_hit]
            if rd is None:
                continue
            _, chg, ab = _ORGANIC_SOLUTE_LIB[lib_hit]
            recs.append(
                _make_organic_record(
                    row_id=f"omd_srnf_{idx}_s{k}",
                    source_corpus="omd_srnf_aqueous",
                    reference=ref,
                    compound_name=sol_raw,
                    rd=rd,
                    charge=chg,
                    ab_type=ab,
                    mem_info=mem_info,
                    rejection_frac=rej / 100.0,
                    pressure_pa=p_bar * 1.0e5,
                    ph=7.0,
                    ionic_strength_mol_m3=10.0,
                    contact_angle_deg=ca,
                    roughness_nm=rough,
                    temperature_k=temp_k,
                    cell_type=cell,
                )
            )
    return pd.DataFrame.from_records(recs)


def load_expanded_aqueous_training_addon(
    *,
    exclude_refs: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aggregate all 4 new aqueous NF/RO corpora with strict NFKC reference exclusion (zero leakage!)."""
    excl = {_norm_ref_key(r) for r in (exclude_refs or set()) if _norm_ref_key(r)}
    parts: list[pd.DataFrame] = []
    counts: dict[str, int] = {}
    for label, fn in (
        ("open_membrane_db_nacl", load_open_membrane_db_nacl),
        ("loose_nf_corpus", load_loose_nf_corpus),
        ("est_tfn_mgcl2", load_est_tfn_mgcl2),
        ("omd_srnf_aqueous", load_omd_srnf_aqueous),
    ):
        df_part = fn()
        if len(df_part) == 0:
            counts[label] = 0
            continue
        if excl:
            keep = ~df_part["reference"].map(_norm_ref_key).isin(excl)
            df_part = df_part[keep].reset_index(drop=True)
        # Strict physical sanity guard
        rej = pd.to_numeric(df_part["rejection_frac"], errors="coerce")
        p_pa = pd.to_numeric(df_part["pressure_pa"], errors="coerce")
        ok = rej.between(-0.5, 1.0) & (p_pa > 0.0) & df_part["identity_valid"].astype(bool)
        df_part = df_part[ok].reset_index(drop=True)
        counts[label] = int(len(df_part))
        if len(df_part) > 0:
            parts.append(df_part)

    if not parts:
        return pd.DataFrame(), counts
    return pd.concat(parts, ignore_index=True), counts
