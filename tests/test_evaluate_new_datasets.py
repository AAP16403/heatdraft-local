"""Unit & integration tests for heatdraft/eval/evaluate_new_datasets.py (fixes P-016 adapter, P-136..P-146)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.open_loaders import (
    EST_IONS_PATH,
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
)
from heatdraft.engine import SequentialMembraneEngine
from heatdraft.eval.evaluate_new_datasets import (
    _eval_one,
    _ik14_group_array,
    _ions_to_canonical_frame,
    _sanitize_json_obj,
)


def test_ions_to_canonical_frame_spherical_real_mw_and_honest_provenance():
    """Verify P-016 (asphericity=1.0, r_bare_m preserved down to Be2+), P-140 (real MW/delta_m/a_src/time/conc), P-141."""
    raw = pd.DataFrame([
        {
            "row_id": "ion_1",
            "source_corpus": "est_2023_es2c08384_cation",
            "reference": "RefA",
            "compound_name": "Mg2+",
            "membrane_name": "NF270",
            "membrane_class": "loose-NF",
            "membrane_material": "pa",
            "mwco_da": 270.0,
            "a_pwp_25_m_pa_s": 3.0e-11,
            "a_pwp_source": "registry",
            "rp_registry_m": 0.42e-9,
            "sigma_star_prior": 0.18,
            "delta_m_prior_m": 2.5e-8,
            "iep_cited": 3.3,
            "contact_angle_deg": 30.0,
            "r_hyd_m": 0.428e-9,
            "r_bare_m": 0.072e-9,
            "ion_charge": 2.0,
            "initial_conc_mol_m3": 1.5,
            "divalent_cation_mol_m3": 1.5,
            "ph": 7.0,
            "pressure_pa": 5.0e5,
            "ionic_strength_mol_m3": 4.5,
            "meas_time_s": 1800.0,
            "rejection_frac": 0.65,
        },
        {
            "row_id": "ion_2",
            "source_corpus": "est_2023_es2c08384_cation",
            "reference": "RefB",
            "compound_name": "Be2+",
            "membrane_name": "UnknownMem",
            "membrane_class": "tight-NF",
            "membrane_material": "pa",
            "mwco_da": 200.0,
            "a_pwp_25_m_pa_s": 1.5e-11,
            "a_pwp_source": "class_prior",
            "rp_registry_m": 0.35e-9,
            "sigma_star_prior": 0.15,
            "delta_m_prior_m": 6.0e-8,
            "iep_cited": 4.0,
            "contact_angle_deg": float("nan"),
            "r_hyd_m": 0.459e-9,
            "r_bare_m": 0.027e-9,  # < 0.04 nm crystal radius (must NOT be discarded!)
            "ion_charge": 2.0,
            "initial_conc_mol_m3": 0.5,
            "divalent_cation_mol_m3": 0.5,
            "ph": 6.0,
            "pressure_pa": 6.0e5,
            "ionic_strength_mol_m3": float("nan"),  # missing -> must NOT become 10.0 "measured"!
            "meas_time_s": float("nan"),
            "rejection_frac": 0.80,
        },
    ])
    df = _ions_to_canonical_frame(raw)

    # P-016: Hydrated inorganic ions are spherical (asphericity == 1.0, r_min == r_max == r_hyd)
    assert (df["asphericity"] == 1.0).all()
    assert np.allclose(df["r_min_proj_m"], df["r_stokes_25_m"])
    assert np.allclose(df["r_max_proj_m"], df["r_stokes_25_m"])
    assert math.isclose(float(df.loc[0, "r_bare_m"]), 0.072e-9, rel_tol=1e-6)
    assert math.isclose(float(df.loc[1, "r_bare_m"]), 0.027e-9, rel_tol=1e-6)

    # P-140: Exact IUPAC MWs, real delta_m_prior_m, honest a_pwp_source, real meas_time_s & initial_conc
    assert math.isclose(float(df.loc[0, "mw_g_mol"]), 24.305, abs_tol=1e-3)
    assert math.isclose(float(df.loc[1, "mw_g_mol"]), 9.012, abs_tol=1e-3)
    assert math.isclose(float(df.loc[0, "delta_m_prior_m"]), 2.5e-8, rel_tol=1e-6)
    assert df.loc[0, "a_pwp_source"] == "registry"
    assert df.loc[1, "a_pwp_source"] == "class_prior"
    assert math.isclose(float(df.loc[0, "meas_time_s"]), 1800.0)
    assert math.isclose(float(df.loc[0, "feed_conc_mol_m3"]), 1.5)
    assert df["is_inorganic"].all()

    # P-141: Missing ionic strength stays NaN / "missing" (NOT 10.0 "measured"!)
    assert df.loc[0, "ionic_strength_source"] == "measured"
    assert df.loc[1, "ionic_strength_source"] == "missing"
    assert pd.isna(df.loc[1, "ionic_strength_mol_m3"])


def test_ik14_grouping_and_strict_json_sanitization():
    """Verify P-136 / P-145: 14-char IK connectivity grouping and strict RFC-8259 JSON (no NaN/Inf)."""
    df = pd.DataFrame({
        "inchikey": [
            "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
            "BSYNRYMUTXBXSQ-UHFFFAOYSA-M",  # protonation variant -> SAME 14-char IK!
            "ION_Mg2+",
        ]
    })
    grp = _ik14_group_array(df)
    assert grp[0] == grp[1] == "BSYNRYMUTXBXSQ"
    assert grp[2] == "ION_Mg2+"

    dirty = {"a": float("nan"), "b": [1.0, float("inf"), -float("inf")], "c": np.float64(2.5)}
    clean = _sanitize_json_obj(dirty)
    dumped = json.dumps(clean, allow_nan=False)
    assert json.loads(dumped) == {"a": None, "b": [1.0, None, None], "c": 2.5}


def test_eval_one_symmetric_abstention_and_empty_target_safety():
    """Verify P-142 (separated abstain vs missing_target) and P-146 (empty scored rows don't crash)."""
    eng = SequentialMembraneEngine(closures=LiteratureClosures(False))
    eng.eval()

    raw = pd.DataFrame([
        {
            "row_id": "ion_ok",
            "source_corpus": "est_2023_es2c08384_cation",
            "reference": "RefA",
            "compound_name": "Na+",
            "membrane_name": "NF270",
            "membrane_class": "loose-NF",
            "membrane_material": "pa",
            "mwco_da": 270.0,
            "a_pwp_25_m_pa_s": 3.0e-11,
            "a_pwp_source": "registry",
            "rp_registry_m": 0.42e-9,
            "sigma_star_prior": 0.18,
            "delta_m_prior_m": 2.5e-8,
            "iep_cited": 3.3,
            "contact_angle_deg": 30.0,
            "r_hyd_m": 0.358e-9,
            "r_bare_m": 0.102e-9,
            "ion_charge": 1.0,
            "initial_conc_mol_m3": 10.0,
            "divalent_cation_mol_m3": 0.0,
            "ph": 7.0,
            "pressure_pa": 5.0e5,
            "ionic_strength_mol_m3": 10.0,
            "meas_time_s": 600.0,
            "rejection_frac": float("nan"),  # missing target -> 0 scored rows!
        }
    ])
    df_can = _ions_to_canonical_frame(raw)
    res = _eval_one("Empty target check", df_can, eng, eng, 85.0)
    assert res["n_scored"] == 0
    assert res["n_missing_target"] == 1
    assert res["n_abstained_any"] == 0


@pytest.mark.skipif(not EST_IONS_PATH.exists(), reason="ES&T 2023 workbook absent")
def test_ions_and_single_salt_full_canonical_adaptation():
    """Verify 100% of real ES&T 2023 Cation/Anion (941) & Single_salt (644) adapt with real MWs & zero NaN MW."""
    df_ion = _ions_to_canonical_frame(load_est_inorg_ions_dataset())
    df_salt = _ions_to_canonical_frame(load_est_single_salt_dataset())
    assert len(df_ion) == 941 and len(df_salt) == 644
    assert (df_ion["asphericity"] == 1.0).all()
    assert (df_salt["asphericity"] == 1.0).all()
    # Real distinct MWs (Li+=6.941 up to Pb2+=207.2, NOT all fabricated 50.0!)
    assert df_ion["mw_g_mol"].nunique() >= 20
    assert float(df_ion["mw_g_mol"].min()) < 10.0
    assert float(df_ion["mw_g_mol"].max()) > 200.0
    assert "r_hyd_counter_m" in df_salt.columns and df_salt["r_hyd_counter_m"].notna().all()
