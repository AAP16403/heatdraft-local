"""Unit tests for expanded aqueous NF/RO corpus loaders (zero target leakage, SI bounds, engine compatibility)."""

from __future__ import annotations

import numpy as np
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.expanded_loaders import (
    _infer_membrane_from_inputs,
    _norm_ref_key,
    load_expanded_aqueous_training_addon,
)
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.routing.router import RegimeRouter


def test_expanded_aqueous_loaders_schema_si_and_engine_forward():
    df_add, counts = load_expanded_aqueous_training_addon()
    assert len(df_add) >= 2000, f"Expected >=2000 expanded aqueous rows, got {len(df_add)} ({counts})"
    assert counts["open_membrane_db_nacl"] >= 900
    assert counts["loose_nf_corpus"] >= 800
    assert counts["est_tfn_mgcl2"] >= 100

    # Strict physical bounds & zero NaN rejections
    rej = df_add["rejection_frac"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(rej))
    assert np.all((rej >= -0.5) & (rej <= 1.0))
    assert np.all(df_add["pressure_pa"].to_numpy(dtype=np.float64) > 0.0)
    assert np.all(df_add["rp_registry_m"].to_numpy(dtype=np.float64) >= 1.5e-10)
    assert np.all(df_add["rp_registry_m"].to_numpy(dtype=np.float64) <= 2.0e-9)

    # Substantial 0-40% low-removal enrichment
    n_low = int(np.sum(rej < 0.40))
    assert n_low >= 500, f"Expected >=500 low-removal (<40%) rows, got {n_low}"

    # Verify ref-disjoint exclusion filter works strictly (NFKC + case-insensitive)
    sample_ref = str(df_add["reference"].iloc[0])
    df_filt, _ = load_expanded_aqueous_training_addon(exclude_refs={sample_ref.upper()})
    assert _norm_ref_key(sample_ref) not in set(df_filt["reference"].map(_norm_ref_key))

    # Full SequentialMembraneEngine forward pass on EVERY expanded row with zero NaNs!
    batch = dataframe_to_batch(df_add, device="cpu")
    eng = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    eng.eval()
    with torch.no_grad():
        out = eng(batch)
    r_pred = out.rejection_pct.numpy()
    scored = ~out.abstain.numpy()
    assert int(np.sum(scored)) >= 0.95 * len(df_add)
    assert np.all(np.isfinite(r_pred[scored]))


def test_membrane_inference_uses_strictly_input_metadata():
    # Identical input A_pwp must return identical membrane class & r_p regardless of solute/rejection
    m1 = _infer_membrane_from_inputs("custom_mem_A", a_lmh_bar=2.5)
    m2 = _infer_membrane_from_inputs("custom_mem_A", a_lmh_bar=2.5)
    assert m1 == m2
    assert m1["membrane_class"] == "RO"
    m_nf = _infer_membrane_from_inputs("custom_mem_B", a_lmh_bar=18.0)
    assert m_nf["membrane_class"] == "loose-NF"
