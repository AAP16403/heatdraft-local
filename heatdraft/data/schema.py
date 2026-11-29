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

VALID_MEMBRANE_CLASSES = frozenset({"RO", "tight-NF", "loose-NF"})
VALID_INPUT_TIERS = frozenset({"T0", "T1", "T2", "T3"})
VALID_CELL_TYPES = frozenset({"crossflow_flat", "spacer_spiral", "dead_end", "unknown"})


def validate_canonical_frame(df: pd.DataFrame, *, strict_chemistry: bool = True) -> list[str]:
    """Validate schema, SI physical bounds, and unit sanity. Returns list of errors (empty = pass)."""
    errors: list[str] = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing required canonical columns: {missing}")
        return errors

    if len(df) == 0:
        errors.append("Dataset is empty")
        return errors

    # Categorical domain checks
    bad_cls = set(df["membrane_class"].dropna().unique()) - VALID_MEMBRANE_CLASSES
    if bad_cls:
        errors.append(f"Invalid membrane_class values: {bad_cls}")

    bad_tier = set(df["input_tier"].dropna().unique()) - VALID_INPUT_TIERS
    if bad_tier:
        errors.append(f"Invalid input_tier values: {bad_tier}")

    bad_cell = set(df["cell_type"].dropna().unique()) - VALID_CELL_TYPES
    if bad_cell:
        errors.append(f"Invalid cell_type values: {bad_cell}")

    # Physical SI range checks (catches unit mix-ups immediately!)
    checks: Sequence[tuple[str, float, float]] = (
        ("mw_g_mol", 10.0, 2500.0),
        ("d_bulk_25_m2_s", 5e-11, 1e-8),          # SI m^2/s for organics in water!
        ("r_stokes_25_m", 5e-11, 5e-9),           # 0.05 nm to 5 nm
        ("a_pwp_25_m_pa_s", 5e-13, 5e-10),        # ~0.18 to 180 LMH/bar
        ("rp_registry_m", 1.0e-10, 5.0e-9),       # 0.1 nm to 5 nm
        ("temperature_k", 273.15, 353.15),        # 0 to 80 C
        ("ph", 0.0, 14.0),
        ("pressure_pa", 1.0e4, 2.0e7),            # 0.1 to 200 bar
        ("ionic_strength_mol_m3", 0.0, 2000.0),   # 0 to 2 M
        ("surface_energy_j_m2", 1e-3, 0.2),       # J/m^2 (not mJ/m^2!)
    )
    for col, lo, hi in checks:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(vals) == 0:
            continue
        out_lo = int((vals < lo).sum())
        out_hi = int((vals > hi).sum())
        if out_lo or out_hi:
            errors.append(
                f"SI bound violation in {col}: {out_lo} < {lo}, {out_hi} > {hi} "
                f"(min={vals.min():.3e}, max={vals.max():.3e})"
            )

    if strict_chemistry:
        invalid_id = int((~df["identity_valid"].astype(bool)).sum())
        if invalid_id > 0:
            errors.append(f"Found {invalid_id} rows with identity_valid=False")

    return errors
