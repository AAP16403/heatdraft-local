"""Write the result tables quoted in Section 6 as HTML with grouped headers (reads paper/analysis.json and runs/)."""
import json, sys
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parent; RUN = P.parent / "runs" / "m9c_paired_oof"
A = json.loads((P / "analysis.json").read_text(encoding="utf-8"))
REF, HD, HD0, XGB, XGBW, RF, ADD, MLP, T45, T0, Z = ("Pure_Physics", "V24_Coupled_Ens_g0.45", "V24_Coupled_Ens_g0.0", "FAIR_XGBoost", "FAIR_XGBoost_5BandW",
    "FAIR_RandomForest", "FAIR_UnconstrainedHybrid", "FAIR_BlackBoxMLP", "TreeResidual_g0.45", "TreeResidual_g0.0", "ZeroCorrection")
f = lambda x: f"{x:.1f}"


def head(groups, sub):
    a = "".join(f'<th colspan="{len(sub)}" class="g">{g}</th>' for g in groups)
    return f'<table class="num"><thead><tr><th rowspan="2">Model</th>{a}</tr><tr>{"".join(f"<th>{s}</th>" for _ in groups for s in sub)}</tr></thead><tbody>'


def table6():
    L = (("Constant_Median", "Constant (training median)"), (REF, "Reference transport"), (HD, "HeatDraft, γ = 0.45"), (HD0, "HeatDraft, γ = 0"), (T45, "Additive trees, γ = 0.45"),
         (T0, "Additive trees, γ = 0"), (ADD, "Additive network"), (XGB, "XGBoost"), (XGBW, "Band-weighted XGBoost"), (RF, "Random forest"))
    cols = [(p, q) for p in ("membrane_lomo", "reference", "molecule") for q in ("mae", "macro")]
    best = {c: min(A["cv"][c[0]][k][c[1]] for k, _ in L) for c in cols}
    h = head(("New membranes (1,348)", "New studies (1,501)", "New molecules (1,501)"), ("MAE", "Equal-band"))
    for k, n in L:
        h += f"<tr><td>{n}</td>" + "".join((lambda v: f"<td><b>{f(v)}</b></td>" if v == best[c] else f"<td>{f(v)}</td>")(A["cv"][c[0]][k][c[1]]) for c in cols) + "</tr>"
    return h + "</tbody></table>"


def table8():
    Zp = {p: np.load(P.parent / "runs" / "m9d_clean_transfer" / f"{p}.npz") for p in ("base", "expanded")}
    cols = [(h, p) for h in ("ions", "pfas", "cec") for p in ("base", "expanded")]

    def err(k, h, p, seed=42):
        z = Zp[p]
        m = ~z[f"{h}__abstain"]
        v = z[f"{h}__pred__{k}" if seed == 42 else f"{h}__seed{seed}__{k}"]
        return float(np.abs(v[m] - z[f"{h}__y"][m]).mean())
    S = (42, 1042, 2042, 3042, 4042)
    one = lambda k: [f(err(k, *c)) for c in cols]

    def five(k):
        q = {c: [err(k, *c, s) for s in S] for c in cols}
        return [f"{f(np.mean(q[c]))} ({f(min(q[c]))}–{f(max(q[c]))})" for c in cols]
    rows = [("Constant (training median of the class)", one("Constant_Median")), ("Reference transport", one(REF)), ("HeatDraft, all coordinates zero", one(Z)),
            ("<b>HeatDraft, γ = 0.45</b>", five(HD)), ("Additive trees, γ = 0.45", five(T45)), ("Additive trees, γ = 0", five(T0)), ("Additive network", five(ADD)),
            ("XGBoost", five(XGB)), ("Band-weighted XGBoost", five(XGBW)), ("Random forest", five(RF)), ("Neural network", five(MLP))]
    h = head(("Ions (353)", "PFAS (645)", "CECs (120)"), ("Base", "Expanded")).replace('class="num"', 'class="num small"')
    return h + "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{v}</td>" for v in vs) + "</tr>" for n, vs in rows) + "</tbody></table>"


if __name__ == "__main__":
    s = (P / "06_results.md").read_text(encoding="utf-8")
    import re
    for tag, fn in (("T6", table6), ("T8", table8)):
        s = re.sub(rf"<!--{tag}-->.*?<!--/{tag}-->", lambda m: f"<!--{tag}-->\n{fn()}\n<!--/{tag}-->", s, flags=re.S)
    (P / "06_results.md").write_text(s, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8"); print(table6().replace("</tr>", "\n")); print(table8().replace("</tr>", "\n"))
