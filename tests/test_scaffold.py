"""Milestone 0 scaffold, invariant, and frozen-manifest integrity tests."""

import hashlib
import json
from pathlib import Path

import pytest

import heatdraft
from heatdraft import constants
from heatdraft.closures import (
    BoundedMLClosures,
    LiteratureClosures,
    MonotoneBandRemovalCalibrator,
    ZonePermeanceCalibrator,
    ZoneSpecializedClosures,
)
from heatdraft.data import (
    CANONICAL_COLUMNS,
    load_nature_dataset,
    load_pfas_external_dataset,
    lookup_membrane,
    select_pfas_free_training_rows,
)
from heatdraft.engine import SequentialMembraneEngine
from heatdraft.eval import RouteConformalCalibrator, compute_metrics, cv_group_labels, make_cv_splits
from heatdraft.gating import GatedSequentialSimulator, physical_state_from_canonical_row
from heatdraft.physics import (
    amphoteric_site_charge,
    born_dielectric_partition,
    coupled_water_flux,
    multiprotic_speciation,
    water_dielectric,
)
from heatdraft.routing import ACTIVE_ROUTES, RegimeRouter
from heatdraft.training import calibrate_zone_conformal, evaluate_zone_conformal, train_zone_specialized_engine

ROOT = Path(__file__).resolve().parents[1]


def test_no_additive_residual_invariant_and_guard_p293(monkeypatch):
    assert heatdraft.NO_ADDITIVE_RESIDUAL is True
    assert heatdraft.__version__ == "2.3.0"
    monkeypatch.setattr(heatdraft, "NO_ADDITIVE_RESIDUAL", False)
    with pytest.raises(RuntimeError, match="NO_ADDITIVE_RESIDUAL"):
        SequentialMembraneEngine()


def test_si_unit_constants_exact():
    assert abs(constants.FARADAY - constants.AVOGADRO * constants.E_CHARGE) < 1e-4
    assert abs(constants.R_GAS - constants.AVOGADRO * constants.BOLTZMANN) < 1e-6
    assert abs(constants.LMH_TO_M_S - (1e-3 / 3600.0)) < 1e-18
    assert abs(constants.LMH_PER_BAR_TO_SI - (1e-3 / 3600.0 / 1e5)) < 1e-20
    assert constants.R_GAS == 8.314462618
    assert constants.T_REF_K == 298.15
    assert constants.BAR_TO_PA == 1.0e5
    assert constants.KPA_TO_PA == 1.0e3
    assert constants.NM_TO_M == 1.0e-9
    assert constants.ANGSTROM_TO_M == 1.0e-10
    assert constants.CM2_S_TO_M2_S == 1.0e-4
    assert constants.MV_TO_V == 1.0e-3
    assert constants.MJ_M2_TO_J_M2 == 1.0e-3


def test_subpackage_public_exports_p262():
    for obj in (
        LiteratureClosures, BoundedMLClosures, ZoneSpecializedClosures,
        ZonePermeanceCalibrator, MonotoneBandRemovalCalibrator,
        CANONICAL_COLUMNS, load_nature_dataset, load_pfas_external_dataset,
        select_pfas_free_training_rows, lookup_membrane,
        RouteConformalCalibrator, compute_metrics, cv_group_labels, make_cv_splits,
        GatedSequentialSimulator, physical_state_from_canonical_row,
        amphoteric_site_charge, born_dielectric_partition, coupled_water_flux,
        multiprotic_speciation, water_dielectric,
        ACTIVE_ROUTES, RegimeRouter,
        calibrate_zone_conformal, evaluate_zone_conformal, train_zone_specialized_engine,
    ):
        assert obj is not None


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
