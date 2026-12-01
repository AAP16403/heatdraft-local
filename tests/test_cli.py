"""CLI tests for heatdraft/cli.py (fixes P-250, P-251, P-252, P-254, P-258, P-260, P-287)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from heatdraft import cli
from heatdraft.closures.zone_closures import ZoneSpecializedClosures
from heatdraft.engine import SequentialMembraneEngine
from heatdraft.routing.router import RegimeRouter


def test_trace_runs_pure_physics_without_checkpoint(tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "missing.pt"
    monkeypatch.setattr(sys, "argv", ["heatdraft", "trace", "--row", "0", "--checkpoint", str(checkpoint)])

    cli.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["engine_mode"].startswith("Pure Textbook Sequential Physics")
    assert payload["predicted_rejection_pct"] is not None
    assert payload["stage4_hydrodynamics"]["J_w_LMH"] > 0.0


def test_cli_predict_subcommand_and_versioned_zone_checkpoint(tmp_path: Path, capsys):
    """Verify P-251 (auto-detect ZoneSpecializedClosures & versioned checkpoint) and P-258 (predict subcommand)."""
    eng = SequentialMembraneEngine(
        closures=ZoneSpecializedClosures(hidden_dim=8),
        router=RegimeRouter(temperature=0.5, learnable_sharpness=True),
    )
    ckpt = tmp_path / "zone_v22.pt"
    torch.save(
        {
            "architecture": "zone_specialized",
            "closures_kwargs": {"hidden_dim": 8},
            "router_kwargs": {"temperature": 0.5, "learnable_sharpness": True},
            "model_state_dict": eng.state_dict(),
        },
        ckpt,
    )

    cli.main([
        "predict",
        "--smiles", "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "--compound", "PFOS",
        "--membrane", "NF270",
        "--ph", "7.0",
        "--pressure-bar", "5.0",
        "--pka1", "-3.3",
        "--checkpoint", str(ckpt),
    ])
    payload = json.loads(capsys.readouterr().out)
    assert payload["engine_mode"].startswith("Zone-Specialized Physics Closures")
    assert payload["dominant_route"] == "R6"
    assert 0.0 <= payload["predicted_rejection_pct"] <= 100.0


def test_cli_gated_and_row_bounds_validation(capsys):
    """Verify P-252 (strict JSON), P-254 (CWD-independent default), and P-258 (bounds-checked --row)."""
    assert cli.DEFAULT_CHECKPOINT.is_absolute()

    cli.main(["gated", "--dataset", "nature", "--row", "0"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["dataset"] == "nature"
    assert len(payload["gates"]) >= 5

    with pytest.raises(SystemExit, match="out of bounds"):
        cli.main(["gated", "--dataset", "nature", "--row", "999999"])
    with pytest.raises(SystemExit, match="out of bounds"):
        cli.main(["trace", "--dataset", "nature", "--row", "-1", "--checkpoint", ""])
