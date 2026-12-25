"""Which learned coordinate raises the error on withheld PFAS studies (Section 7.3)? Writes paper/pfas_failure.json.

HeatDraft is refitted on the base pool of test 4 with the five seeds of the benchmark. Each coordinate is then set to zero
in turn, and applied alone, for the withheld PFAS rows. Run from the repository root: python -X utf8 paper/pfas_failure.py [seed ...]
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from heatdraft.closures import coupled_tree_closures as ctc
from heatdraft.engine import dataframe_to_batch
from heatdraft.training import run_m9c_paired_oof as c
from heatdraft.training import run_m9d_clean_transfer as clean
from heatdraft.training.run_m10_final import SEEDS

OUT = ROOT / "runs" / "m10_final"


def run(seed: int) -> None:
    D = clean.load()
    a = pd.concat([D["parts"][k] for k in ("trocs", "pfas", "ions", "salts")], ignore_index=True)
    te = D["tests"]["pfas"].reset_index(drop=True)
    o, mem = c.fit_heatdraft(a, {"pfas": te}, gamma=0.45, macro=0.45, val_col="reference", seed=seed)
    delta = np.mean([m.predict_details(te)["delta"] for m in mem], axis=0)
    b, y = dataframe_to_batch(te, "cpu"), 100.0 * te["rejection_frac"].to_numpy(float)
    f = lambda d: np.asarray(ctc._eval_engine_with_delta(b, d)[0], float)
    ok = ~np.asarray(o["pfas"]["abstain"])
    P = {"full": f(delta), "zero": f(np.zeros_like(delta))}
    for j in range(delta.shape[1]):
        d = delta.copy(); d[:, j] = 0
        P[f"without_{j}"] = f(d)
        d = np.zeros_like(delta); d[:, j] = delta[:, j]
        P[f"alone_{j}"] = f(d)
    np.savez_compressed(OUT / f"pfas_failure_s{seed}.npz", y=y[ok], delta=delta[ok], stored=np.asarray(o["pfas"]["rejection_pct"], float)[ok],
                        cls=te["membrane_class"].astype(str).to_numpy(dtype=str)[ok], reference=te["reference"].astype(str).to_numpy(dtype=str)[ok], **{k: v[ok] for k, v in P.items()})
    print(seed, "full", round(float(np.abs(P["full"] - y)[ok].mean()), 2), "zero", round(float(np.abs(P["zero"] - y)[ok].mean()), 2), flush=True)


def collect() -> None:
    Z = [np.load(OUT / f"pfas_failure_s{s}.npz") for s in SEEDS]
    mae = lambda z, k: float(np.abs(z[k] - z["y"]).mean())
    R = dict(full=[mae(z, "full") for z in Z], zero=[mae(z, "zero") for z in Z], coordinates={})
    for j, n in enumerate(ctc.COUPLED_PARAM_NAMES):
        R["coordinates"][str(n)] = dict(index=j, without=[mae(z, f"without_{j}") for z in Z], alone=[mae(z, f"alone_{j}") for z in Z], median=[float(np.median(z["delta"][:, j])) for z in Z])
    (ROOT / "paper" / "pfas_failure.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print("full", np.round(R["full"], 1), "zero", np.round(R["zero"], 1))
    for n, v in sorted(R["coordinates"].items(), key=lambda q: np.mean(q[1]["without"])):
        print(f"{n:18s} without {np.round(v['without'], 1)} mean {np.mean(v['without']):.1f} | alone {np.round(v['alone'], 1)} mean {np.mean(v['alone']):.1f} | median delta {np.round(v['median'], 2)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    todo = [int(s) for s in sys.argv[1:]] or SEEDS
    for s in todo:
        if not (OUT / f"pfas_failure_s{s}.npz").exists():
            run(s)
    if all((OUT / f"pfas_failure_s{s}.npz").exists() for s in SEEDS):
        collect()
