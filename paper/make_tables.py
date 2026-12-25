"""Write the result tables of Section 6 and Table S6 as HTML with grouped headers (reads paper/analysis.json)."""
import json, re, sys
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent))
from paper.analysis import ADD, CONST, HD, HD0, MATCH, MLP, PROTOCOLS, REF, RF, TREE, TREE0, TRF, TXGB, XGB, XGBW
A = json.loads((P / "analysis.json").read_text(encoding="utf-8"))
f = lambda x: f"{x:.1f}"
sg = lambda x: "0.0" if abs(x) < 0.05 else f"{x:+.1f}".replace("-", "−")
rng = lambda v: f"{f(v['mae'])} ({f(v['lo'])}–{f(v['hi'])})"


def head(groups, sub, first="Model"):
    a = "".join(f'<th colspan="{len(sub)}" class="g">{g}</th>' for g in groups)
    return f'<table class="num"><thead><tr><th rowspan="2">{first}</th>{a}</tr><tr>{"".join(f"<th>{s}</th>" for _ in groups for s in sub)}</tr></thead><tbody>'


def table6():
    L = ((CONST, "Constant (training median)"), (REF, "Unfitted model"), (HD, "HeatDraft, γ = 0.45"), (HD0, "HeatDraft, γ = 0"), (MATCH, "Matched additive, γ = 0.45"),
         (TREE, "Additive trees, γ = 0.45"), (TREE0, "Additive trees, γ = 0"), (ADD, "Additive network"), (XGB, "XGBoost"), (XGBW, "Band-weighted XGBoost"), (TXGB, "Tuned XGBoost"), (RF, "Random forest"), (TRF, "Tuned random forest"))
    C = A["cv"]
    best = {(p, q): min(C[p][k][q] for k, _ in L) for p in PROTOCOLS for q in ("mae", "macro")}
    h = head(("New membranes (1,348)", "New studies (1,501)", "New molecules (1,501)"), ("MAE (range)", "Equal-band")).replace('class="num"', 'class="num small"')
    bold = lambda t, on: f"<td><b>{t}</b></td>" if on else f"<td>{t}</td>"
    for k, n in L:
        h += f"<tr><td>{n}</td>"
        for p in PROTOCOLS:
            v = C[p][k]
            h += bold(rng(v) if v["hi"] - v["lo"] > 1e-6 else f(v["mae"]), v["mae"] == best[p, "mae"]) + bold(f(v["macro"]), v["macro"] == best[p, "macro"])
        h += "</tr>"
    return h + "</tbody></table>"


def table7():
    L = ((REF, "No learning (unfitted model)"), ("OffsetsOnly", "Membrane offsets only, no trees"), ("NoMembraneOffset", "Trees only, no membrane offsets"), ("NoSupportGate", "No support factor"),
         ("ExtraTreesOnly", "Extra Trees alone"), ("XGBoostOnly", "XGBoost alone"), ("RefitAllRows", "Refitted on all training rows"), ("Damping5", "Damping κ = 5.5"), ("Damping88", "Damping κ = 88"), ("HalfLimits", "Coordinate limits halved"))
    c = lambda q: f"{sg(q['diff'])} ({sg(q['lo'])} to {sg(q['hi'])})"
    s = "| Variant | New membranes | New studies | New molecules |\n|---|---:|---:|---:|\n"
    s += "| Full model, MAE | " + " | ".join(f(A["ablations"][p]["full"]["mae"]) for p in PROTOCOLS) + " |\n"
    return s + "\n".join(f"| {n} | " + " | ".join(c(A["ablations"][p][k]["minus_full"]) if k in A["ablations"][p] else "–" for p in PROTOCOLS) + " |" for k, n in L)


def table8():
    H = A["holdout"]
    cols = [(h, p) for h in ("ions", "pfas", "cec") for p in ("base", "expanded")]
    L = ((CONST, "Constant (training median of the class)"), (REF, "Unfitted model"), (HD, "<b>HeatDraft, γ = 0.45</b>"), (HD0, "HeatDraft, γ = 0"),
         (MATCH, "Matched additive, γ = 0.45"), (TREE, "Additive trees, γ = 0.45"), (TREE0, "Additive trees, γ = 0"), (ADD, "Additive network"), (XGB, "XGBoost"), (XGBW, "Band-weighted XGBoost"), (TXGB, "Tuned XGBoost"),
         (RF, "Random forest"), (TRF, "Tuned random forest"), (MLP, "Neural network"))
    n = [H[h]["base"][HD]["n"] for h in ("ions", "pfas", "cec")]
    h = head((f"Ions ({n[0]})", f"PFAS ({n[1]})", f"CECs ({n[2]})"), ("Base", "Expanded")).replace('class="num"', 'class="num small"')
    return h + "".join(f"<tr><td>{t}</td>" + "".join(f"<td>{rng(H[a][b][k]) if len(H[a][b][k]['seeds']) > 1 else f(H[a][b][k]['mae'])}</td>" for a, b in cols) + "</tr>" for k, t in L) + "</tbody></table>"


def table_s6():
    H, T = A["holdout"], A["transfer_info"]
    s = "| Source | <20% | 20–40% | 40–60% | 60–80% | 80–100% | Coverage, base (half-width) | Coverage, expanded (half-width) |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    from paper.analysis import band, transfer
    D = transfer("base")
    for h, n in (("ions", "Ions"), ("pfas", "PFAS"), ("cec", "CECs")):
        b = np.bincount(band(D[h][0]), minlength=5)
        c = []
        for p in ("base", "expanded"):
            cov, hw = ([i["conformal_eval"][h][k] for i in T[p]] for k in ("empirical_coverage_pct", "mean_half_width_pp"))
            c.append(f"{np.mean(cov) + 1e-6:.0f}% ({min(cov):.0f}–{max(cov):.0f}); {np.mean(hw):.0f}")
        s += f"| {n} | " + " | ".join(map(str, b)) + " | " + " | ".join(c) + " |\n"
    return s.rstrip()


def table_s7():
    import re as _re
    from heatdraft.data.membrane_registry import _SPECS
    from heatdraft.data.loaders import load_nature_dataset
    n = load_nature_dataset(validate=True).membrane_name.value_counts()
    ref = {"es3c08523": "W", "es2c08384": "J"}
    t = ("**Table S7.** Registry of commercial membranes: number of primary observations $n$, permeance $A_{25}$ (L m$^{-2}$ h$^{-1}$ bar$^{-1}$), cut-off $M_c$ (Da), pore radius (nm), spread $\\sigma^*$, "
         "isoelectric point and layer thickness (nm). Sources: W, compilation of Wang et al. (2024); J, compilation of Jeong et al. (2023). Superscripts mark the values taken from them. "
         "All other values are nominal ones from data sheets or typical of the class, and no individual source is recorded for them.\n\n"
         "| Membrane | Class | $n$ | $A_{25}$ | $M_c$ | $r_{p,0}$ | $\\sigma^*$ | IEP | $\\delta_m$ |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for m in _SPECS:
        src = m.source
        w = src.split(";")[0] if "es3c08523" in src else ""
        a = "$^{W}$" if "PWP=" in w else ""
        rp = "$^{W}$" if "rp=" in w else ""
        mc = "$^{W}$" if "MWCO=" in w else ("$^{J}$" if "es2c08384 MWCO" in src else "")
        ie = "$^{J}$" if "es2c08384" in src and "IEP" in src else ""
        t += f"| {m.canonical_name.replace('_', ' ')} | {m.membrane_class.replace('-', ' ')} | {int(n.get(m.canonical_name, 0))} | {m.a_pwp_lmh_bar:g}{a} | {m.mwco_da:.0f}{mc} | {m.rp_nm:.2f}{rp} | {m.sigma_star:.2f} | {m.iep:.1f}{ie} | {m.delta_m_nm:.0f} |\n"
    for c, v in (("RO", (3.5, 100, 0.28, 1.18, 4.0, 175)), ("tight NF", (6.5, 200, 0.36, 1.26, 3.8, 90)), ("loose NF", (11.0, 350, 0.43, 1.32, 3.2, 50))):
        t += f"| *not listed* | {c} | – | {v[0]:g} | {v[1]} | {v[2]:.2f} | {v[3]:.2f} | {v[4]:.1f} | {v[5]} |\n"
    return t.rstrip()


def table_s9():
    L = ((REF, "Unfitted model"), (MATCH, "Matched additive"), (TREE, "Additive trees, γ = 0.45"), (TREE0, "Additive trees, γ = 0"), (ADD, "Additive network"), (XGB, "XGBoost"), (XGBW, "Band-weighted XGBoost"),
         (TXGB, "Tuned XGBoost"), (RF, "Random forest"), (TRF, "Tuned random forest"))
    f2 = lambda a, b: f"{sg(a)} to {sg(b)}"
    h = ("**Table S9.** MAE of HeatDraft (γ = 0.45) minus that of each comparator (pp), with 95% intervals. First interval: the withheld units are resampled (membranes, publications or molecules). "
         "Second interval: publications, membranes and molecules are resampled together. Negative values favour HeatDraft.\n\n| Comparator | New membranes | New studies | New molecules |\n|---|---:|---:|---:|\n")
    for k, n in L:
        c = []
        for p in PROTOCOLS:
            q, w = A["cv"][p][k]["hd_minus_this"], A["cv"][p][k]["hd_minus_this_all"]
            c.append(f"{sg(q['diff'])} ({f2(q['lo'], q['hi'])}; {f2(w['lo'], w['hi'])})")
        h += f"| {n} | " + " | ".join(c) + " |\n"
    return h.rstrip()


def table_s10():
    B = A["breakdown"]
    h = "**Table S10.** MAE on new studies by membrane class and solute type (pp). Charged means a mean charge of at least 0.1.\n\n| Membrane | Solute | $n$ | Unfitted model | HeatDraft | Bias of HeatDraft | Matched additive | XGBoost |\n|---|---|---:|---:|---:|---:|---:|---:|\n"
    for c in ("RO", "tight-NF", "loose-NF"):
        for s_, v in B[c].items():
            h += f"| {c.replace('-', ' ')} | {s_} | {v['n']} | {f(v[REF])} | {f(v[HD])} | {sg(v['bias'])} | {f(v[MATCH])} | {f(v[XGB])} |\n"
    return h.rstrip()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for name, tabs in (("06_results.md", (("T6", table6), ("T7", table7), ("T8", table8))), ("10_supporting_information.md", (("TS6", table_s6), ("TS7", table_s7), ("TS9", table_s9), ("TS10", table_s10)))):
        s = (P / name).read_text(encoding="utf-8")
        for tag, fn in tabs:
            t = fn()
            assert f"<!--{tag}-->" in s, tag
            gap = "\n" if t.startswith("<") else "\n\n"
            s = re.sub(rf"<!--{tag}-->.*?<!--/{tag}-->", lambda _: f"<!--{tag}-->{gap}{t}{gap}<!--/{tag}-->", s, flags=re.S)
            print(tag, re.sub(r"<[^>]+>", " ", t.replace("</tr>", "\n")) if t.startswith("<") else t)
        (P / name).write_text(s, encoding="utf-8")
