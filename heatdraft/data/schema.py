"""Canonical SI dataset schema and strict validation for HeatDraft v2."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

# Required canonical SI columns shared by Nature paper.xlsx and Tomsovic PFAS corpus
REQUIRED_COLUMNS: tuple[str, ...] = (
    # Identity & grouping
    "row_id",
    "source_corpus",
    "reference",
    "compound_name",
    "smiles",
    "inchikey",
    "smiles_repaired",
    "identity_valid",
    # Solute chemistry (SI)
    "mw_g_mol",
    "molar_volume_cm3_mol",
    "d_bulk_25_m2_s",
    "d_bulk_source",
    "r_stokes_25_m",
    "r_min_proj_m",
    "r_max_proj_m",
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
    "is_pfas",
    "pfas_n_cf2",
    "pfas_headgroup",
    # Membrane properties (SI)
    "membrane_name",
    "membrane_class",       # "RO", "tight-NF", "loose-NF"
    "membrane_material",    # "pip_pa", "mpd_pa", "spes", "ca", "rc", "unknown"
    "mwco_da",
    "a_pwp_25_m_pa_s",
    "a_pwp_source",
    "rp_registry_m",
    "sigma_star_prior",
    "delta_m_prior_m",
    "iep_prior",
    "zeta_mV",
    "delta_m_charge_mol_m3",
    "contact_angle_deg",
    "roughness_nm",
    "surface_energy_j_m2",
    # Operating & feed conditions (SI)
    "ph",
    "pressure_pa",
    "flux_measured_m_s",
    "temperature_k",
    "temperature_source",
    "ionic_strength_mol_m3",
    "ionic_strength_source",
    "divalent_cation_mol_m3",
    "doc_mg_l",
    "feed_conc_mol_m3",
    "meas_time_s",
    "cell_type",            # "crossflow_flat", "spacer_spiral", "dead_end", "unknown"
    # Completeness tier & target
    "input_tier",           # "T0", "T1", "T2", "T3"
    "rejection_frac",       # Observed rejection in [0, 1] (or NaN if censored/unlabelled)
    "is_censored",
)

# Primary loaders provide the speciation class. Older canonical frames may omit it.
CANONICAL_COLUMNS: tuple[str, ...] = (*REQUIRED_COLUMNS, "acid_base_type")

VALID_MEMBRANE_CLASSES = frozenset({"RO", "tight-NF", "loose-NF"})
VALID_MEMBRANE_MATERIALS = frozenset({"pip_pa", "mpd_pa", "spes", "ca", "rc", "unknown"})
VALID_PFAS_HEADGROUPS = frozenset(
    {"none", "carboxylate", "sulfonate", "sulfonamide", "ether", "phosphonate", "other_pfas"}
)
VALID_INPUT_TIERS = frozenset({"T0", "T1", "T2", "T3"})
VALID_CELL_TYPES = frozenset({"crossflow_flat", "spacer_spiral", "dead_end", "unknown"})
PROVENANCE_COLUMNS: tuple[str, ...] = (
    "d_bulk_source",
    "a_pwp_source",
    "temperature_source",
    "ionic_strength_source",
)


def parse_strict_bool_series(series: pd.Series) -> tuple[pd.Series, int]:
    """Strictly parse a boolean column without pandas' NaN/'False' -> True hazard.

    Accepts Python bool / numpy bool_ (and exact 'true'/'false' strings or 0/1 ints
    only if explicitly finite). Any NaN/None/NA or unparseable value is mapped to
    False and counted in `n_malformed`.
    """
    out = np.zeros(len(series), dtype=bool)
    n_malformed = 0
    for i, val in enumerate(series.tolist()):
        if isinstance(val, (bool, np.bool_)):
            out[i] = bool(val)
        elif val is None or (isinstance(val, (float, np.floating)) and math.isnan(float(val))):
            out[i] = False
            n_malformed += 1
        elif isinstance(val, (int, np.integer)) and int(val) in (0, 1):
            out[i] = bool(int(val))
        elif isinstance(val, str):
            low = val.strip().lower()
            if low == "true":
                out[i] = True
            elif low == "false":
                out[i] = False
            else:
                out[i] = False
                n_malformed += 1
        else:
            # Catches pd.NA, NaT, arbitrary floats/ints/containers cleanly
            out[i] = False
            n_malformed += 1
    return pd.Series(out, index=series.index, dtype=bool), n_malformed


def validate_canonical_frame(df: pd.DataFrame, *, strict_chemistry: bool = True) -> list[str]:
    """Validate schema, SI physical bounds, and unit sanity. Returns list of errors (empty = pass)."""
    errors: list[str] = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing required canonical columns: {missing}")

    if len(df) == 0:
        errors.append("Dataset is empty")
        return errors

    present = set(df.columns)

    # Identity & grouping column non-null + row_id uniqueness checks (P-065)
    for id_col in ("row_id", "source_corpus", "reference", "compound_name", "membrane_name"):
        if id_col not in present:
            continue
        s_id = df[id_col]
        n_bad_id = int((s_id.isna() | (s_id.astype(str).str.strip().str.lower().isin({"", "nan", "none"}))).sum())
        if n_bad_id > 0:
            errors.append(f"Found {n_bad_id} empty/null entries in required identifier column {id_col}")
    if "row_id" in present:
        n_dup = int(df["row_id"].duplicated().sum())
        if n_dup > 0:
            errors.append(f"Found {n_dup} duplicate row_id values")

    # Categorical domain checks (rejects both invalid labels AND NaN/None!)
    for cat_col, allowed in (
        ("membrane_class", VALID_MEMBRANE_CLASSES),
        ("membrane_material", VALID_MEMBRANE_MATERIALS),
        ("pfas_headgroup", VALID_PFAS_HEADGROUPS),
        ("input_tier", VALID_INPUT_TIERS),
        ("cell_type", VALID_CELL_TYPES),
    ):
        if cat_col not in present:
            continue
        n_null = int(df[cat_col].isna().sum())
        if n_null > 0:
            errors.append(f"Found {n_null} NaN/null values in categorical column {cat_col}")
        bad_vals = set(df[cat_col].dropna().unique()) - allowed
        if bad_vals:
            errors.append(f"Invalid {cat_col} values: {bad_vals}")

    # Provenance columns must be non-null, non-empty strings
    for prov_col in PROVENANCE_COLUMNS:
        if prov_col not in present:
            continue
        s_prov = df[prov_col]
        n_bad_prov = int((s_prov.isna() | (s_prov.astype(str).str.strip() == "")).sum())
        if n_bad_prov > 0:
            errors.append(f"Found {n_bad_prov} empty/null provenance entries in {prov_col}")

    # Physical SI range checks (catches unit mix-ups immediately!)
    checks: Sequence[tuple[str, float, float]] = (
        ("mw_g_mol", 5.0, 2500.0),                # Covers Li+ (6.94) up to large organics
        ("molar_volume_cm3_mol", 10.0, 3000.0),   # cm^3/mol
        ("d_bulk_25_m2_s", 5e-11, 1e-8),          # SI m^2/s for solutes in water
        ("r_stokes_25_m", 5e-11, 5e-9),           # 0.05 nm to 5 nm
        ("r_min_proj_m", 3.0e-11, 5.0e-9),        # 0.03 nm to 5 nm
        ("r_max_proj_m", 3.0e-11, 1.0e-8),        # 0.03 nm to 10 nm
        ("asphericity", 1.0, 20.0),               # d_max / d_min >= 1.0
        ("reported_charge", -6.0, 6.0),           # formal ionic charge
        ("tpsa_a2", 0.0, 1500.0),                 # A^2
        ("pfas_n_cf2", 0.0, 30.0),                # fluorinated chain count
        ("mwco_da", 50.0, 50000.0),               # Da
        ("a_pwp_25_m_pa_s", 5e-13, 5e-10),        # ~0.18 to 180 LMH/bar
        ("rp_registry_m", 1.0e-10, 5.0e-9),       # 0.1 nm to 5 nm
        ("sigma_star_prior", 1.0001, 5.0),        # log-normal geometric std > 1
        ("delta_m_prior_m", 5.0e-9, 5.0e-6),      # 5 nm to 5 um
        ("iep_prior", 0.0, 14.0),                 # pH units
        ("zeta_mV", -200.0, 200.0),               # mV
        ("contact_angle_deg", 0.0, 180.0),        # degrees
        ("roughness_nm", 0.0, 2000.0),            # nm
        ("temperature_k", 273.15, 353.15),        # 0 to 80 C
        ("ph", 0.0, 14.0),
        ("pressure_pa", 1.0e4, 2.0e7),            # 0.1 to 200 bar (incl. 150 bar HPRO)
        ("flux_measured_m_s", 1.0e-9, 5.0e-3),    # ~0.0036 to 18,000 LMH (catches LMH!)
        ("ionic_strength_mol_m3", 0.0, 6000.0),   # 0 to 6 M (covers hypersaline RO)
        ("divalent_cation_mol_m3", 0.0, 2000.0),  # mol/m^3
        ("doc_mg_l", 0.0, 5000.0),                # mg/L
        ("feed_conc_mol_m3", 0.0, 5000.0),        # mol/m^3
        ("meas_time_s", 0.0, 1.0e8),              # s
        ("surface_energy_j_m2", 1e-3, 0.2),       # J/m^2 (not mJ/m^2!)
        ("rejection_frac", -1.0, 1.0001),         # fractional rejection (catches %!)
        ("crossflow_u_m_s", 1.0e-4, 5.0),         # optional SI cross-flow velocity [m/s]
    )
    core_nonempty_numeric = frozenset(
        {"mw_g_mol", "d_bulk_25_m2_s", "r_stokes_25_m", "a_pwp_25_m_pa_s", "rp_registry_m", "ph"}
    )
    for col, lo, hi in checks:
        if col not in present:
            continue
        raw = df[col]
        raw_non_null = raw.notna()
        num = pd.to_numeric(raw, errors="coerce")
        n_garbage = int((raw_non_null & num.isna()).sum())
        if n_garbage > 0:
            errors.append(f"Non-numeric garbage in {col}: {n_garbage} unparseable value(s)")
        vals = num.dropna()
        if len(vals) == 0:
            if col in core_nonempty_numeric:
                errors.append(f"Core physical column {col} is 100% NaN/empty")
            continue
        n_inf = int(np.isinf(vals.to_numpy(dtype=float)).sum())
        if n_inf > 0:
            errors.append(f"Non-finite (+/-inf) values in {col}: {n_inf}")
            vals = vals[np.isfinite(vals.to_numpy(dtype=float))]
            if len(vals) == 0:
                continue
        out_lo = int((vals < lo).sum())
        out_hi = int((vals > hi).sum())
        if out_lo or out_hi:
            errors.append(
                f"SI bound violation in {col}: {out_lo} < {lo}, {out_hi} > {hi} "
                f"(min={vals.min():.3e}, max={vals.max():.3e})"
            )

    # Geometric consistency: r_min_proj_m <= r_max_proj_m when both finite
    if "r_min_proj_m" in present and "r_max_proj_m" in present:
        rmin = pd.to_numeric(df["r_min_proj_m"], errors="coerce")
        rmax = pd.to_numeric(df["r_max_proj_m"], errors="coerce")
        both_r = rmin.notna() & rmax.notna()
        if both_r.any():
            bad_r = int((rmin[both_r] > rmax[both_r] + 1e-12).sum())
            if bad_r > 0:
                errors.append(f"Geometry violation: {bad_r} rows have r_min_proj_m > r_max_proj_m")

    if "identity_valid" in present:
        id_bool, id_malformed = parse_strict_bool_series(df["identity_valid"])
        if id_malformed > 0:
            errors.append(f"Found {id_malformed} malformed/NaN entries in identity_valid")

        if strict_chemistry:
            invalid_id = int((~id_bool).sum())
            if invalid_id > 0:
                errors.append(f"Found {invalid_id} rows with identity_valid=False")

            # Rows claiming identity_valid=True must carry non-empty SMILES and InChIKey
            valid_rows = df.loc[id_bool]
            if len(valid_rows) > 0:
                for chem_col in ("smiles", "inchikey"):
                    if chem_col not in present:
                        continue
                    s_col = valid_rows[chem_col]
                    empty_mask = s_col.isna() | (s_col.astype(str).str.strip().str.lower().isin({"", "nan", "none"}))
                    n_empty = int(empty_mask.sum())
                    if n_empty > 0:
                        errors.append(
                            f"Found {n_empty} identity_valid=True rows with empty/null {chem_col}"
                        )

    return errors
