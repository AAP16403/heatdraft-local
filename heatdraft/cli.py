"""Simple CLI for HeatDraft v2: run benchmarks or inspect the full Stage 1->8 equation trace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.ml_closures import BoundedMLClosures
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import SequentialMembraneEngine
from heatdraft.gating.executor import GatedSequentialSimulator, physical_state_from_canonical_row
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.run_m4_final import explain_single_row


def main() -> None:
    parser = argparse.ArgumentParser(description="HeatDraft v2 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_trace = sub.add_parser("trace", help="Print the full Stage 1->8 equation trace for a Nature row")
    p_trace.add_argument("--row", type=int, default=0, help="0-based row index in Nature paper.xlsx")
    p_trace.add_argument("--checkpoint", type=str, default="runs/m4_final/model.pt", help="Optional trained ML checkpoint")

    p_gated = sub.add_parser("gated", help="Run the strict gate-first theoretical engine (zero silent guessing)")
    p_gated.add_argument("--row", type=int, default=0, help="0-based row index in Nature paper.xlsx")

    args = parser.parse_args()
    if args.cmd == "gated":
        df = load_nature_dataset(validate=True)
        row = df.iloc[args.row]
        sim = GatedSequentialSimulator()
        res = sim.simulate(physical_state_from_canonical_row(row))
        payload = {
            "compound": res.compound_name,
            "membrane": res.membrane_name,
            "epistemic_mode": res.epistemic_mode,
            "active_regime": res.active_regime,
            "observed_rejection_pct": round(float(row["rejection_frac"] * 100.0), 2),
            "rejection_exact_pct": res.rejection_exact_pct,
            "rejection_interval_pct": res.rejection_interval_pct,
            "missing_uncertainty_pp": res.missing_uncertainty_pp,
            "gate_counts": res.summary_counts(),
            "gates": [
                {
                    "eq_id": g.eq_id,
                    "stage": g.stage,
                    "name": g.name,
                    "status": g.status.value,
                    "selected_equation": g.selected_equation,
                    "reason": g.reason,
                }
                for g in res.gates
            ],
        }
        print(json.dumps(payload, indent=2))
        return
    if args.cmd == "trace":
        df = load_nature_dataset(validate=True)
        row_df = df.iloc[[args.row]]
        ckpt = Path(args.checkpoint)
        if ckpt.exists():
            engine = SequentialMembraneEngine(
                closures=BoundedMLClosures(),
                router=RegimeRouter(temperature=0.5, learnable_sharpness=True),
            )
            engine.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            mode = f"ML-Tuned Empirical Closures ({ckpt})"
        else:
            engine = SequentialMembraneEngine(closures=LiteratureClosures(False))
            mode = "Pure Textbook Sequential Physics (no checkpoint found)"

        trace = explain_single_row(engine, row_df)
        trace["engine_mode"] = mode
        trace["observed_rejection_pct"] = round(float(row_df["rejection_frac"].iloc[0] * 100.0), 2)
        print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
