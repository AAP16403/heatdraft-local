"""Milestone 0 scaffold, invariant, and frozen-manifest integrity tests."""

import hashlib
import json
from pathlib import Path

import heatdraft
from heatdraft import constants

ROOT = Path(__file__).resolve().parents[1]


def test_no_additive_residual_invariant():
    assert heatdraft.NO_ADDITIVE_RESIDUAL is True


def test_si_unit_constants_exact():
    assert abs(constants.LMH_PER_BAR_TO_SI - (1e-3 / 3600.0 / 1e5)) < 1e-20
    assert constants.R_GAS == 8.314462618
    assert constants.T_REF_K == 298.15


def test_frozen_pfas_manifest_matches_disk():
    manifest_path = ROOT / "heatdraft" / "data" / "frozen_external_pfas_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_path = ROOT / manifest["source_path"]
    assert source_path.exists(), f"Missing frozen external corpus: {source_path}"
    actual_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    assert actual_sha == manifest["source_sha256"]


def test_core_docs_exist():
    assert (ROOT / "EQUATION_SEQUENCE.md").exists()
    assert (ROOT / "ROADMAP.md").exists()
