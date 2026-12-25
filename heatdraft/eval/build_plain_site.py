"""Plain-language HTML pages about HeatDraft (reports/*.html).

Written for readers without a background in membranes or machine learning: every technical word is explained where it
first appears, numbers come from the same files as the thesis paper, and no claim goes beyond the paper.
The detailed development reports live in reports/technical/ (heatdraft.eval.build_html_report).

Run from the repository root:
  python -X utf8 -m heatdraft.eval.plain_figures      (figures with everyday labels, needs a GPU for the 3D ones)
  python -X utf8 -m heatdraft.eval.build_plain_site
"""
from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports"
A = json.loads((ROOT / "paper" / "analysis.json").read_text(encoding="utf-8"))
REF, HD, XGB, RF, ADD = "ZeroCorrection", "V24_Coupled_Ens_g0.45", "FAIR_XGBoost", "FAIR_RandomForest", "MatchedAdditive"
# share of membrane pairs ordered correctly; "cutoff" ranks by the size limit on the data sheet
RANK = {"studies": A["ranking"]["reference"]["share"], "membranes": A["ranking"]["membrane_lomo"]["share"]}
NAME = {REF: "Physics only", HD: "HeatDraft", ADD: "Same learning, applied to the final answer", XGB: "XGBoost", RF: "Random forest", "cutoff": "Smaller cut-off on the data sheet",
        "Constant_Median": "Always guessing the middle value"}
COL = {REF: "var(--grey)", HD: "var(--blue)", ADD: "var(--violet)", XGB: "var(--orange)", RF: "var(--green)", "Constant_Median": "var(--pale)"}
PAGES = (("index.html", "Start here"), ("how-it-works.html", "How it works"), ("how-it-learns.html", "How it learns"), ("results.html", "Results"),
         ("limits.html", "Limits"), ("data.html", "The data"), ("history.html", "How it was built"), ("glossary.html", "Word list"))

GLOSSARY = (
    ("Additive correction", "A learned number added to the answer of a physical calculation. HeatDraft does not use one; it is one of the methods it is compared with."),
    ("Average miss", "How far predictions are from measurements on average, ignoring whether they are too high or too low. If the model says 80% and the measurement is 70%, the miss is 10 points. The paper calls it the mean absolute error, or MAE."),
    ("Cut-off", "The size limit a manufacturer states for a membrane: the molecular weight above which about 90% of a test substance is held back."),
    ("Concentration polarization", "The build-up of rejected substance in the thin layer of water next to the membrane. It lets more of the substance through than the bulk water alone would suggest."),
    ("Contaminant", "An unwanted dissolved substance, for example a medicine, a pesticide or a salt."),
    ("Extra Trees", "A machine-learning method that averages many decision trees built partly at random. See also random forest."),
    ("Fold", "One round of a test. The data are divided into parts, and each part is held back once while the model learns from the others."),
    ("Ion", "An atom or molecule with an electrical charge, such as the sodium and chloride in dissolved table salt."),
    ("Ionic strength", "A measure of how much dissolved salt the water contains. More salt weakens electrical forces inside the pores."),
    ("Machine learning", "Methods that find patterns in examples and use them to predict new cases."),
    ("Membrane", "Here, a sheet with a very thin plastic layer that lets water through more easily than dissolved substances."),
    ("Nanofiltration (NF)", "Filtration with membranes whose pores have a radius of roughly 0.3 to 0.5 nanometres. It holds back many organic molecules and part of the salts."),
    ("Nanometre (nm)", "One billionth of a metre. A caffeine molecule is about 0.75 nm wide."),
    ("Percentage point", "The unit for differences between percentages. Going from 70% to 80% is a change of 10 percentage points."),
    ("PFAS", "Per- and polyfluoroalkyl substances, a large family of very stable industrial chemicals that contain fluorine."),
    ("pH", "A scale for how acidic (below 7) or alkaline (above 7) water is. It changes the electrical charge of many molecules and of the membrane."),
    ("Random forest, XGBoost", "Two widely used machine-learning methods. Both combine many decision trees, which split the examples by yes/no questions about their properties."),
    ("Rejection", "The share of a substance that the membrane holds back. At 90% rejection, one tenth of the concentration remains in the filtered water."),
    ("Reverse osmosis (RO)", "Filtration under pressure with the tightest membranes. It holds back most salts and organic molecules."),
    ("Study", "One scientific publication that reports rejection measurements."),
    ("Within the uncertainty", "Said of a difference that could disappear or change direction if the test had contained a different set of studies."),
)


def bars(rows, unit="", lim=None, note=""):
    """Horizontal bars with the value written at the end. rows = (label, value, colour[, extra])."""
    top = lim or max(r[1] for r in rows) * 1.0
    h = "".join(
        f'<div class="bar"><span class="bl">{r[0]}</span><span class="bt"><span class="bf" style="width:calc({r[1] / top:.4f} * (100% - 88px));background:{r[2]}"></span>'
        f'<span class="bv">{r[1]:.1f}{unit}{" " + r[3] if len(r) > 3 else ""}</span></span></div>' for r in rows)
    return f'<div class="bars">{h}</div>' + (f'<p class="cap">{note}</p>' if note else "")


def fig(name, alt, cap, cls=""):
    return f'<figure class="{cls}"><img src="assets/{name}.jpg" alt="{html.escape(alt)}" loading="lazy"><figcaption>{cap}</figcaption></figure>'


def table(head, rows, first=True):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def mae(test, key):
    return A["cv"][test][key]["mae"]


def transfer():
    """Average miss on withheld salts and PFAS: the five training runs per method, and the methods without random parts."""
    out = {}
    for h in ("ions", "pfas", "cec"):
        base, more = A["holdout"][h]["base"], A["holdout"][h]["expanded"]
        out[h] = {k: base[k]["seeds"] for k in (HD, XGB, RF, ADD)}
        out[h] |= dict(zero=base[REF]["mae"], const=base["Constant_Median"]["mae"], expanded=more[HD]["mae"])
    return out


def explorer_data():
    """Physics-only predictions on three grids, for the sliders."""
    import pandas as pd
    import torch
    from heatdraft.closures.empirical import LiteratureClosures
    from heatdraft.data.loaders import load_nature_dataset
    from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
    from heatdraft.routing.router import RegimeRouter
    d = load_nature_dataset(validate=True)
    eng = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False)).eval()

    def grid(name, xs, ys, fill):
        t = d[(d.compound_name.str.lower() == name) & (d.membrane_name == "NF270")].iloc[0].to_dict()
        X, Y = np.meshgrid(xs, ys)
        f = pd.DataFrame([t] * X.size)
        fill(f, X.ravel(), Y.ravel())
        with torch.no_grad():
            r = eng(dataframe_to_batch(f)).rejection_pct.numpy().reshape(X.shape)
        return dict(x=[round(float(v), 3) for v in xs], y=[round(float(v), 3) for v in ys], r=[[round(float(v), 1) for v in q] for q in r])
    k = 1.380649e-23 * 298.15 / (6 * np.pi * 8.90e-4)

    def size(f, x, y):
        f["d_bulk_25_m2_s"], f["rp_registry_m"], f["asphericity"], f["pressure_pa"] = k / (x * 1e-9), y * 1e-9, 1.0, 5e5

    def charge(f, x, y):
        f["ph"], f["ionic_strength_mol_m3"], f["zeta_mV"] = x, y, np.nan

    def flow(f, x, y):
        f["pressure_pa"], f["crossflow_u_m_s"], f["cell_type"] = x * 1e5, y, "crossflow_flat"
    return {"size": grid("caffeine", np.round(np.arange(0.20, 0.61, 0.02), 2), np.round(np.arange(0.26, 0.61, 0.02), 2), size),
            "charge": grid("bromoacetic acid", np.arange(2, 10.1, 0.5), np.array([1, 2, 5, 10, 20, 50, 100, 200]), charge),
            "flow": grid("caffeine", np.arange(1, 26, 1.0), np.round(np.arange(0.1, 1.01, 0.1), 1), flow)}


CSS = """
:root{--bg:#fbfbfa;--panel:#fff;--ink:#1c2530;--soft:#55606d;--line:#dde1e6;--blue:#257de0;--grey:#7b8591;--violet:#6a4ce2;--orange:#e0662a;--green:#0b8a2a;--pale:#c3cad2;--tint:#eef4fc;--link:#1a5fa8}
@media(prefers-color-scheme:dark){:root{--bg:#15181c;--panel:#1d2126;--ink:#e6e9ed;--soft:#a5aeb8;--line:#333a42;--blue:#4b9bf0;--grey:#929ca7;--violet:#9887ef;--orange:#ee8350;--green:#35b352;--pale:#5a636d;--tint:#1c2836;--link:#7db8f5}}
*{box-sizing:border-box}html{scroll-behavior:smooth}@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.65 "Segoe UI",system-ui,-apple-system,Arial,sans-serif}
a{color:var(--link)}a:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid var(--blue);outline-offset:2px}
.skip{position:absolute;left:-999px}.skip:focus{left:12px;top:8px;background:var(--panel);padding:6px 10px;z-index:5}
header.top{border-bottom:1px solid var(--line);background:var(--panel)}
nav{max-width:1040px;margin:auto;padding:12px 24px;display:flex;flex-wrap:wrap;gap:4px 18px;align-items:baseline}
nav b{margin-right:8px}nav a{color:var(--soft);text-decoration:none;font-size:15px;padding:3px 0;border-bottom:2px solid transparent}
nav a:hover{color:var(--ink)}nav a[aria-current]{color:var(--ink);font-weight:600;border-color:var(--blue)}
main{max-width:760px;margin:auto;padding:36px 24px 60px}
h1{font-size:32px;line-height:1.2;margin:0 0 14px;text-wrap:balance}h2{font-size:23px;line-height:1.3;margin:44px 0 10px;text-wrap:balance}h3{font-size:18px;margin:26px 0 6px}
p{margin:0 0 14px}.lead{font-size:19.5px;line-height:1.55;color:var(--ink)}li{margin-bottom:8px}
figure{margin:26px -60px;background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px 16px 12px}figure.in{margin:24px 0}
figure img{display:block;width:100%;height:auto}figcaption{font-size:15px;line-height:1.5;color:#46515d;margin-top:10px}
.cap{font-size:15px;color:var(--soft);line-height:1.5}
.bars{margin:14px 0 8px}.bar{display:grid;grid-template-columns:230px 1fr;gap:12px;align-items:center;margin:7px 0;font-size:15.5px;line-height:1.3}
.bt{display:flex;align-items:center;gap:8px;min-width:0}.bf{display:block;height:17px;border-radius:0 4px 4px 0;flex:none}.bv{font-variant-numeric:tabular-nums;white-space:nowrap}
.scroll{overflow-x:auto;margin:16px 0}table{border-collapse:collapse;width:100%;font-size:15.5px;line-height:1.45}th,td{text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}th{font-weight:600}
.box{background:var(--tint);border-radius:8px;padding:16px 20px;margin:22px 0}.box p:last-child,.box ul:last-child{margin-bottom:0}
dl{margin:0}dt{font-weight:600;margin-top:16px}dd{margin:2px 0 0}
.steps{list-style:none;padding:0;counter-reset:s -1}.steps li{counter-increment:s;position:relative;padding:0 0 4px 46px;margin-bottom:18px}.steps li::before{content:counter(s);position:absolute;left:0;top:2px;width:30px;height:30px;border:1.5px solid var(--blue);border-radius:50%;display:grid;place-items:center;font-size:15px;font-weight:600}
.steps b{display:block}
.tool{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px 20px;margin:22px 0}.tool label{display:block;margin:12px 0 2px;font-size:15.5px}.tool input[type=range]{width:100%;accent-color:var(--blue)}
.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:6px}.tabs button{font:inherit;font-size:15px;padding:5px 12px;border:1px solid var(--line);border-radius:6px;background:transparent;color:var(--ink);cursor:pointer}.tabs button[aria-pressed=true]{border-color:var(--blue);background:var(--tint);font-weight:600}
.read{font-size:19px;margin:16px 0 6px}.read b{font-size:28px;font-variant-numeric:tabular-nums}.meter{height:14px;background:var(--line);border-radius:4px;overflow:hidden}.meter i{display:block;height:100%;background:var(--blue)}
.pn{display:flex;justify-content:space-between;gap:16px;margin-top:52px;padding-top:18px;border-top:1px solid var(--line);font-size:16px}
footer{max-width:760px;margin:auto;padding:0 24px 48px;font-size:14.5px;color:var(--soft)}
@media(max-width:900px){figure{margin:24px 0}}@media(max-width:560px){body{font-size:16px}.bar{grid-template-columns:1fr;gap:2px}h1{font-size:27px}}
"""


def page(fname, title, body, script=""):
    i = [p[0] for p in PAGES].index(fname)
    nav = "".join(f'<a href="{f}"{" aria-current=page" if f == fname else ""}>{t}</a>' for f, t in PAGES)
    prev = f'<a href="{PAGES[i - 1][0]}">← {PAGES[i - 1][1]}</a>' if i else "<span></span>"
    nxt = f'<a href="{PAGES[i + 1][0]}">{PAGES[i + 1][1]} →</a>' if i + 1 < len(PAGES) else "<span></span>"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} – HeatDraft</title><style>{CSS}</style></head><body>
<a class="skip" href="#main">Skip to content</a>
<header class="top"><nav aria-label="Pages"><b>HeatDraft</b>{nav}</nav></header>
<main id="main"><h1>{title}</h1>
{body}
<div class="pn">{prev}{nxt}</div></main>
<footer>Numbers come from the same files as the <a href="../paper/HeatDraft_v24_Manuscript.pdf">thesis paper (PDF)</a>, which has the full detail.
Development reports with all equations and tables are in <a href="technical/index.html">technical reports</a>.</footer>{script}</body></html>
"""


SINGLE_CSS = """
.part{font-size:30px;line-height:1.2;margin:76px 0 14px;padding-top:28px;border-top:3px solid var(--blue)}h3{font-size:21px;margin:36px 0 8px}h4{font-size:18px;margin:26px 0 6px}
.toc{columns:2;column-gap:32px;margin:0 0 8px;padding-left:22px}.sub{font-size:19px;color:var(--soft)}.print{display:none}nav{position:static}
@media(max-width:560px){.toc{columns:1}}
@page{size:A4;margin:15mm 17mm 16mm}
@media print{th,td{padding:3.5pt 10pt 3.5pt 0}li{margin-bottom:4pt}p{margin-bottom:7pt}.steps li{margin-bottom:8pt}.bar{margin:3.5pt 0}.box{margin:12pt 0;padding:10pt 14pt}dt{margin-top:8pt}body{font-size:10.2pt;line-height:1.45;background:#fff}header.top,.skip,.tool{display:none}.print{display:block}main{max-width:none;padding:0}
h1{font-size:25pt}.lead{font-size:12pt}.part{font-size:19pt;margin:26pt 0 8pt;padding-top:12pt;border-top-width:2px}.lead{break-after:avoid}.scroll{break-inside:avoid;overflow:visible}h3{font-size:13pt;margin:13pt 0 4pt}
h1,h2,h3,h4{break-after:avoid}figure{margin:12pt 0;break-inside:avoid}figure img{max-height:112mm;object-fit:contain}figcaption,.cap,table,.bar{font-size:9.4pt}
.box,.bars,tr,li,dd{break-inside:avoid}dt{break-after:avoid}p{orphans:3;widows:3}a{color:inherit;text-decoration:none}.bf,.box{print-color-adjust:exact;-webkit-print-color-adjust:exact}
footer{max-width:none;padding:14pt 0 0}}
"""


def write_single(P, ex) -> Path:
    """All pages in one HTML file with embedded pictures; the PDF is printed from it (needs Chrome)."""
    g = json.loads(ex)
    near = lambda v, t: int(np.argmin(np.abs(np.array(v) - t)))
    pct = lambda k, x, y: f"{g[k]['r'][near(g[k]['y'], y)][near(g[k]['x'], x)]:.0f}%"
    printed = '<div class="print"><p>The table shows what the physical calculation predicts before any learning. The values describe the model’s behaviour, not measurements. The HTML version of this document has sliders for other values.</p>' + table(
        ("Case", "Predicted rejection"),
        [(f"Uncharged molecule of radius {x} nm, pore radius 0.42 nm, 5 bar", pct("size", x, 0.42)) for x in (0.20, 0.30, 0.40, 0.50)]
        + [(f"Bromoacetic acid on NF270 at pH {x}, 10 millimoles of salt per litre", pct("charge", x, 10)) for x in (2, 4, 7)]
        + [(f"Bromoacetic acid on NF270 at pH 7, {y} millimoles of salt per litre", pct("charge", 7, y)) for y in (1, 100)]
        + [(f"Caffeine on NF270 at {x} bar, water moving at 0.5 metres per second", pct("flow", x, 0.5)) for x in (2, 10, 25)]) + "</div>"
    ids = {f: f[:-5] for f, _ in PAGES}
    parts = []
    for f, _ in PAGES:
        t, body, _s = P[f]
        body = re.sub(r"<(/?)h3", r"<\1h4", body)
        body = re.sub(r"<(/?)h2", r"<\1h3", body)
        if f == "index.html":
            body = body[:body.index("<h3>Where to go next</h3>")]
            toc = '<ol class="toc">' + "".join(f'<li><a href="#{ids[q]}">{P[q][0]}</a></li>' for q, _n in PAGES[1:]) + "</ol>"
            parts.append(f'<h1 id="index">HeatDraft</h1><p class="sub">{t}</p><h3>Contents</h3>{toc}<h3>Summary</h3>{body}')
        else:
            parts.append(f'<h2 class="part" id="{ids[f]}">{t}</h2>{body}')
    b = "\n".join(parts)
    b = re.sub(r'<p>These sliders show.*?</p>', r'<p class="screen">These sliders show what the physical calculation predicts before any learning. They describe the model’s behaviour, not a measurement.</p>' + printed, b, count=1, flags=re.S)
    b = b.replace('href="technical/index.html"', "").replace("on these pages", "in this document").replace("described under <a href=\"data.html\">The data</a>", "described in <a href=\"data.html\">The measurements behind the model</a>")
    b = re.sub(r"<a >(.*?)</a>", r"\1", b)
    b = re.sub(r'href="([\w-]+)\.html"', r'href="#\1"', b)
    b = re.sub(r'src="assets/([\w-]+\.jpg)" ', lambda m: f'src="data:image/jpeg;base64,{base64.b64encode((OUT / "assets" / m[1]).read_bytes()).decode()}" ', b).replace(' loading="lazy"', "")
    nav = "".join(f'<a href="#{ids[f]}">{n}</a>' for f, n in PAGES)
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HeatDraft: {P["index.html"][0].lower()}</title><style>{CSS}{SINGLE_CSS}@media print{{.screen{{display:none}}}}</style></head><body>
<a class="skip" href="#main">Skip to content</a><header class="top"><nav aria-label="Sections"><b>HeatDraft</b>{nav}</nav></header>
<main id="main">{b}</main><footer>The numbers come from the same files as the HeatDraft thesis paper, which has the equations and full tables.</footer>{P["how-it-works.html"][2]}</body></html>
"""
    out = OUT / "share" / "HeatDraft_Overview.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(doc, encoding="utf-8", newline="\n")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome")
        pg = br.new_page(color_scheme="light")
        pg.goto(out.as_uri())
        pg.wait_for_timeout(800)
        pg.pdf(path=str(out.with_suffix(".pdf")), prefer_css_page_size=True, print_background=True, outline=True, tagged=True, display_header_footer=True,
               header_template="<span></span>", footer_template='<div style="width:100%;font:8pt Segoe UI,Arial;color:#667;text-align:center"><span class="pageNumber"></span></div>')
        br.close()
    return out


def build() -> list[Path]:
    T = transfer()
    m, s, q = "membrane_lomo", "reference", "molecule"
    f1 = lambda x: f"{x:.1f}"
    low = lambda k: A["cv"][s][k]["bands"][0]
    P = {}

    P["index.html"] = ("Predicting how much of a contaminant a water membrane removes", f"""
<p class="lead">HeatDraft is a computer model. You give it a dissolved substance, a filter membrane and the operating conditions, and it estimates what share of the substance the membrane holds back.</p>
<p>That share is called the <strong>rejection</strong>. At 90% rejection, the filtered water contains one tenth of the original concentration. At 20%, most of the substance passes through.</p>
<p>Water-treatment plants use two kinds of tight membrane. <strong>Reverse osmosis</strong> membranes are the tightest and hold back most dissolved substances. <strong>Nanofiltration</strong> membranes are slightly more open and need less pressure. Both remove many medicines, pesticides and industrial chemicals, but how well they do so depends on the substance, the membrane and the water. Caffeine, for example, was typically rejected at 56% by one common nanofiltration membrane and at 93% by another. Measuring every combination is slow, so a reliable estimate is useful for deciding what to test.</p>

<h2>What makes it different</h2>
<p>There are two usual ways to make such an estimate. One is to calculate it from physical laws, which needs membrane properties that are rarely measured. The other is to let a machine-learning program find patterns in past measurements, which gives little insight into why it predicts what it does.</p>
<p>HeatDraft combines them in a particular way. The answer always comes from the physical calculation. The learning part may only adjust 19 quantities inside that calculation, such as the effective size of a molecule, and each only within fixed limits. We wanted to know whether this gives better predictions than learning the answer directly.</p>

<h2>What we found</h2>
<ul>
<li><strong>The physics alone is a good start.</strong> Without learning anything from the measurements, the calculation missed by {f1(mae(s, REF))} percentage points on average. Always guessing the middle value missed by about 19.</li>
<li><strong>Adjusting the physics helped a little.</strong> On studies the model had never seen, the average miss fell to {f1(mae(s, HD))} points. The gain is too small to be certain. For new substances it was larger and reliable: {f1(mae(q, HD))} points.</li>
<li><strong>Correcting the final answer worked at least as well.</strong> We gave the same learning method the simpler task of correcting the predicted percentage. It missed by {f1(mae(s, ADD))} points on new studies and {f1(mae(q, ADD))} on new substances. So the answer to our question is mostly no.</li>
<li><strong>It does not rank membranes better than the data sheet.</strong> Given two membranes that clearly differ for the same substance, HeatDraft named the better one in {RANK["studies"][HD]:.0f}% of cases. Simply choosing the membrane with the smaller cut-off (the size limit stated by the manufacturer) was right in {RANK["studies"]["cutoff"]:.0f}%.</li>
<li><strong>Part of the error is in the measurements.</strong> When two laboratories test the same substance and membrane under nearly the same conditions, their results sometimes differ widely. No model that sees only those conditions can match both.</li>
</ul>
<div class="box"><p><strong>In short:</strong> HeatDraft gives a first estimate and shows which effect is behind it, which helps to decide what to measure. Its individual predictions miss by about 14 points on average for new studies and do not replace a test.</p></div>

<h2>Where to go next</h2>
<ul>
<li><a href="how-it-works.html">How it works</a> follows a molecule through the calculation, with sliders to try.</li>
<li><a href="how-it-learns.html">How it learns</a> explains what the learning part may change and what it may not.</li>
<li><a href="results.html">Results</a> shows how it was tested and how it compares.</li>
<li><a href="limits.html">Limits</a> lists where it fails and why.</li>
<li><a href="data.html">The data</a> describes the measurements and the mistakes we found in them.</li>
<li><a href="history.html">How it was built</a> covers the earlier versions and what went wrong with them.</li>
<li>The <a href="glossary.html">word list</a> explains the technical terms.</li>
</ul>""", "")

    ex = json.dumps(explorer_data(), separators=(",", ":"))
    P["how-it-works.html"] = ("How the calculation works", f"""
<p class="lead">The model follows a dissolved molecule from the water, through the membrane, to the filtered side. At each step it calculates a physical quantity that the next step needs.</p>
{fig("f1_membrane3d", "Cut-away drawing of a membrane with dissolved molecules above it, pores through a thin layer, and a few molecules below", "The membrane in cross-section. Water (blue arrows) is pushed through a very thin layer with pores of slightly different sizes. Dissolved molecules (orange) arrive with the water. Those held back collect near the surface, and a few pass through. The curve on the right shows how much of the substance is in the water at each depth.")}
<h2>Molecules and pores are almost the same size</h2>
<p>The pores in these membranes have a radius of about 0.3 to 0.4 nanometres (a nanometre is a billionth of a metre). Many contaminants have nearly the same radius. A difference of 0.05 nanometres can decide whether a molecule fits, so small errors in size lead to large errors in the prediction.</p>
{fig("f2_truescale3d", "Four molecules drawn above the pore openings of three membranes at the same scale", "Four substances above the pores of three real membranes, all drawn to the same scale. NF270 and NF90 are nanofiltration membranes and BW30 is a reverse osmosis membrane. The size ratio is the molecule’s radius divided by the pore’s radius. Above 1, the molecule is wider than a typical pore. “Measured” is the middle value of the published rejections.")}
<p>Size alone does not settle the matter. Carbamazepine, a medicine, is slightly wider than the typical NF270 pore, yet about half of it passes. In the model, the main reason is that pores vary in size, and the wider ones carry far more water: a pore twice as wide carries about sixteen times the flow. We cannot prove this from the data. A model with equal but somewhat wider pores predicts the measurements almost as well.</p>

<h2>Four things hold a molecule back in a pore</h2>
{fig("f3_mechanisms3d", "Four cut-away pores illustrating size, spread of pore sizes, charge and ordered water", "The four effects. (a) A molecule’s centre cannot come closer to the wall than its own radius. (b) Wider pores carry more water. (c) Charges on the pore wall repel molecules with the same charge. (d) Water close to the wall is ordered and holds electrical charge less easily, so charged molecules avoid it.")}
<ul>
<li><strong>Size.</strong> The closer a molecule is to the pore’s width, the less room it has to enter.</li>
<li><strong>Drag.</strong> Inside a narrow pore, the walls slow the molecule down.</li>
<li><strong>Charge.</strong> Most of these membranes carry a negative charge in ordinary water and repel negatively charged molecules. Dissolved salt weakens this effect.</li>
<li><strong>Ordered water.</strong> A charged molecule is less stable in the thin layer of water along the wall than in open water, and this keeps some of it out even when the wall does not repel it.</li>
</ul>

<h2>Try the physics</h2>
<p>These sliders show what the physical calculation predicts before any learning. They describe the model’s behaviour, not a measurement.</p>
<div class="tool" id="tool"><div class="tabs" role="group" aria-label="Choose what to vary">
<button data-k="size" aria-pressed="true">Molecule and pore size</button><button data-k="charge" aria-pressed="false">Acidity and salt</button><button data-k="flow" aria-pressed="false">Pressure and flow</button></div>
<p class="cap" id="t-note"></p>
<label for="sx" id="lx"></label><input type="range" id="sx" min="0"><label for="sy" id="ly"></label><input type="range" id="sy" min="0">
<p class="read" aria-live="polite">Predicted rejection: <b id="rv"></b></p><div class="meter"><i id="mt"></i></div></div>

<h2>The nine steps</h2>
<ol class="steps">
<li><b>Check the input.</b> Is it clear which molecule was tested, on which membrane, and at what acidity and pressure? If not, the model gives no answer.</li>
<li><b>Describe the water and the molecule’s size.</b> Temperature changes how thick the water is and how fast molecules move in it. The molecule’s size is calculated from how fast it spreads in water.</li>
<li><b>Work out the molecule’s charge.</b> Many molecules gain or lose a charge as acidity changes. The model calculates how much of the substance is in each form.</li>
<li><b>Describe the membrane.</b> Typical pore size, how much the pores vary, and the electrical charge of the material at this acidity.</li>
<li><b>Calculate the water flow.</b> Pressure pushes water through. Substances held back build up at the surface and reduce the effective pressure, so flow and build-up are calculated together.</li>
<li><b>Decide which mechanism applies.</b> A small neutral molecule, a charged one and one much wider than the pores are held back in different ways. The model weighs six possible mechanisms.</li>
<li><b>Calculate how much gets through the membrane.</b></li>
<li><b>Correct for the build-up at the surface.</b> The membrane faces more concentrated water than the plant feeds in, so the measured rejection is lower than what the membrane itself achieves.</li>
<li><b>Correct for sticking.</b> Some substances first stick to the membrane, which makes a short test look better than it is.</li>
</ol>
{fig("f4_routes3d", "Six cut-away drawings of ways a molecule can be held back or pass", "The six mechanisms, with one example molecule each. Red dots on the pore walls are negative charges. A real case often involves more than one mechanism, and the model combines them.")}

<h2>A worked example: caffeine on NF270</h2>
{table(("Step", "Result"), (("Molecule and pore radius", "0.374 and 0.406 nanometres, so caffeine just fits a typical pore (the model assumes that pressure narrows the pores slightly, from 0.42)"), ("Charge", "None at this acidity (pH 6), so only size and drag matter"),
 ("Water flow", "72 litres per hour through each square metre"), ("Held back by the membrane itself", "73%"), ("After correcting for build-up at the surface", "54%"), ("Measured in the experiment", "57%")))}
<p>The correction for build-up changes the answer by 19 points here. Leaving it out was one of the mistakes in an earlier version.</p>""",
                              f"<script>const G={ex};" + r"""
const C={size:{n:'A molecule without electrical charge at a pressure of 5 bar.',x:v=>`Molecule radius: ${v.toFixed(2)} nm`,y:v=>`Typical pore radius: ${v.toFixed(2)} nm`,s:[8,8]},
charge:{n:'Bromoacetic acid, a small acid, on the membrane NF270. It becomes negatively charged as the water gets less acidic.',x:v=>`pH: ${v.toFixed(1)} (lower is more acidic)`,y:v=>`Dissolved salt: ${v} millimoles per litre`,s:[10,3]},
flow:{n:'Caffeine on the membrane NF270.',x:v=>`Pressure: ${v.toFixed(0)} bar`,y:v=>`Speed of the water along the membrane: ${v.toFixed(1)} metres per second`,s:[4,4]}};
let k='size';const $=i=>document.getElementById(i),X=$('sx'),Y=$('sy');
function show(){const g=G[k],c=C[k],x=+X.value,y=+Y.value,r=g.r[y][x];$('lx').textContent=c.x(g.x[x]);$('ly').textContent=c.y(g.y[y]);X.setAttribute('aria-valuetext',c.x(g.x[x]));Y.setAttribute('aria-valuetext',c.y(g.y[y]));$('rv').textContent=Math.round(r)+'%';$('mt').style.width=r+'%'}
function pick(n){k=n;const g=G[k];X.max=g.x.length-1;Y.max=g.y.length-1;X.value=C[k].s[0];Y.value=C[k].s[1];$('t-note').textContent=C[k].n;document.querySelectorAll('.tabs button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.k===k));show()}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>pick(b.dataset.k));X.oninput=Y.oninput=show;pick('size');</script>""")

    P["how-it-learns.html"] = ("What the model learns, and what it may not", f"""
<p class="lead">The physical calculation needs numbers that nobody measured for the exact piece of membrane in an experiment. The learning part estimates corrections to those numbers from past measurements.</p>
{fig("f0_chain", "Diagram of the nine calculation steps with the learned adjustments entering three of them", "The nine steps in order. Learned adjustments enter only at the steps shaded blue. The box at the lower right is used while training and not when predicting.")}
<h2>Nineteen adjustable quantities</h2>
<p>Each adjustable quantity has a physical meaning and a fixed range. The main ones are:</p>
{table(("Quantity", "Largest change allowed"), (("Typical pore radius", "27% smaller to 38% larger"), ("Effective size of a neutral molecule", "39% smaller to 64% larger"), ("Strength of the electrical charge", "about one third to three times"),
 ("How readily a substance dissolves in a reverse osmosis membrane", "about 30 times less to 30 times more"), ("Mixing of the water next to the membrane", "half to double")))}
<p>After an adjustment, the whole calculation is run again. Nothing is added to the final answer. A change in pore radius, for instance, also changes the charge density in the pore and the water flow through it, because those depend on the radius.</p>

<h2>How the adjustments are found</h2>
<ol>
<li>The model predicts a measurement and compares it with the real value.</li>
<li>It calculates how strongly the prediction would react to a small change in each quantity. Quantities that do not matter for this case, such as charge for an uncharged molecule, are left alone.</li>
<li>The error is shared among the remaining quantities. Those with more influence get a larger share.</li>
<li>Two standard methods based on decision trees (Extra Trees and XGBoost) then learn which kinds of molecule and membrane need which adjustment.</li>
<li>Some studies are set aside to check each round. If a round does not improve the predictions for those studies, training stops.</li>
</ol>
<p>Some rules keep the adjustments sensible. The adjustment to pore size may depend only on the membrane, because the pores do not change with the molecule being filtered. Acidity and salt content are kept from the learning part, since the physical calculation already handles them.</p>

<h2>What it changed in practice</h2>
<p>On studies it had not seen, learning moved the prediction by 6 to 8 points on average, depending on the training run. Half of the predictions moved by less than 3 points, so most of the change falls on a minority of cases. The largest adjustments were to the effective size of molecules. For uncharged molecules they made the predictions slightly better. For charged ones they made them slightly worse, although every training run found nearly the same adjustment.</p>
<div class="box"><p><strong>An adjusted number is not a measurement.</strong> Different combinations of adjustments can give the same rejection. If the model uses a slightly larger molecule, this may stand in for something else that is missing from the calculation.</p></div>

<h2>Is it better than correcting the answer directly?</h2>
<p>No. We tested this with the same learning procedure. In one version it adjusts the 19 physical quantities, as in HeatDraft. In the other it corrects the final percentage. For new membranes the two were about equally accurate. For new studies, correcting the answer was better by {f1(mae(s, HD) - mae(s, ADD))} points, which is within the uncertainty. For new substances on familiar membranes it was better by {f1(mae(q, HD) - mae(q, ADD))} points, and this difference is reliable.</p>
<p>So the reason to adjust physical quantities is not accuracy. It is that you can see which quantity was changed and by how much, and compare it with known values. The result also still follows the physical laws in the model.</p>""", "")

    order = ("Constant_Median", REF, HD, ADD, XGB, RF)
    chart = lambda t: bars([(NAME[k], mae(t, k), COL[k]) for k in order], " points", 20)
    P["results.html"] = ("How well does it predict?", f"""
<p class="lead">We tested the model only on cases it had not been trained on, and compared it with simpler and with more common methods.</p>
<h2>How the tests work</h2>
<p>The main test uses 1,501 published measurements of organic contaminants from 58 studies. A random split would be too easy, because measurements from one study would appear on both sides. We therefore hold back whole groups:</p>
<ul><li><strong>New studies:</strong> everything from a publication is hidden during training.</li><li><strong>New membranes:</strong> everything measured on a membrane is hidden.</li><li><strong>New substances:</strong> everything about a molecule is hidden, but its membranes are usually familiar.</li></ul>
<p>The score is the <strong>average miss</strong> in percentage points. If the model says 80% and the measurement is 70%, it missed by 10 points. Lower is better.</p>

<h2>New studies</h2>{chart(s)}
<p>Correcting the final answer gives the smallest miss, followed by HeatDraft. Would the order stay the same with a different set of studies? We estimated this by repeatedly drawing random sets from the studies we have. The advantage of correcting the final answer over the physics alone holds up. The differences between HeatDraft and the other methods could be due to chance, except the one to guessing.</p>
<h2>New membranes</h2>{chart(m)}
<p>HeatDraft has the smallest miss here, but it is close to the physics alone, and the difference is within the uncertainty.</p>
<h2>New substances on familiar membranes</h2>{chart(q)}
<p>Here the correction of the final answer and XGBoost are more accurate than HeatDraft. The first difference is reliable, the second only just. These methods can draw on similar molecules measured on the same membranes, without being bound by the physical equations.</p>

<h2>Substances that mostly pass through</h2>
<p>About two thirds of the measurements lie above 80% rejection, so an average can hide poor results for the few substances that pass easily. All methods do badly on them. For new studies and rejections below 20%, the average miss is:</p>
{bars([(NAME[k], low(k), COL[k]) for k in (REF, HD, ADD, XGB, RF)], " points", 42)}
<p>HeatDraft has the smallest miss here, but {low(HD):.0f} points is still large. It also gives more false warnings. It predicted a rejection below 20% for about 61 measurements, and 33 of those were wrong. The version that corrects the final answer did so for 33, of which 11 were wrong.</p>

<h2>Choosing the better of two membranes</h2>
<p>For choosing a membrane, the order matters more than the exact number. We took pairs of membranes tested with the same substance in the same study, where the results differed by at least 10 points, and counted how often each method picked the better one. Guessing would be right half the time.</p>
{table(("Method", "New studies", "New membranes"), [(NAME[k], f"{RANK['studies'][k]:.0f}%", f"{RANK['membranes'][k]:.0f}%") for k in ("cutoff", REF, HD, ADD, XGB, RF)])}
<p>The simplest rule did as well as any model: choose the membrane with the smaller cut-off, the size limit that manufacturers state. For membranes that were not in the training data, learning made the ranking worse than the physics alone. Most of these pairs compare a reverse osmosis with a nanofiltration membrane, which is easy. For two membranes of the same type, all methods were right less often.</p>
{fig("f7_landscape3d", "Three-dimensional plot of measured rejection against molecule size and pore size, and bars showing the share of high-rejection measurements in each source", "Left: measurements for uncharged molecules on nanofiltration membranes. The surface is what the physics predicts from size alone for one typical set of conditions. The wide scatter shows how much is not explained by size. Right: most published measurements lie above 80% rejection (dark blue).")}""", "")

    pf, io = T["pfas"], T["ions"]
    P["limits.html"] = ("What it cannot do, and why", f"""
<p class="lead">A model is only useful if its weak points are known. These are the ones we found.</p>
<h2>Salts are treated too simply</h2>
<p>We also tested the model on dissolved salts from seven studies. The physics alone did no better than always guessing the middle value ({f1(io["zero"])} against {f1(io["const"])} points). Learning reduced the average miss to {f1(np.mean(io[HD]))} points. A random forest, a learning method that does not use the physical equations, reached {f1(np.mean(io[RF]))}. With only seven studies, that difference is not certain.</p>
<p>A likely reason is that the calculation treats each ion (an electrically charged atom or molecule) on its own. In real salt water, positive and negative ions must pass in balance. If one kind is held back strongly, another can be pulled through. The equations do not include this, and adding it is the most important improvement to the physics.</p>

<h2>Learning did not help for PFAS</h2>
<p>PFAS are very stable industrial chemicals. Before learning, the calculation missed by {f1(pf["zero"])} points. After learning, the result depended on chance: we trained the model five times with different random starting points, and the average miss ranged from {f1(min(pf[HD]))} to {f1(max(pf[HD]))} points. When the same method corrected the final answer instead, the miss stayed close to {f1(np.mean(pf[ADD]))} points.</p>
<p>Almost all PFAS measurements lie above 80% rejection. There are too few low values to learn from, so the training picked up patterns that did not hold in other studies. The main one made the molecules 3 to 9% smaller. That sounds minor, but these molecules are about as wide as the pores, so a small change lets many more of them through. For PFAS we recommend using the model without its learned PFAS adjustments. An earlier version of our reports quoted only the best of these runs.</p>

<h2>Laboratories disagree</h2>
<p>Published results for the same substance on the same type of membrane can differ greatly:</p>
{table(("Substance on NF270", "Lowest study average", "Highest study average"), (("Carbamazepine (epilepsy medicine)", "6%", "87%"), ("Sulfamethoxazole (antibiotic)", "10%", "95%"), ("Caffeine", "12%", "82%")))}
<p>Some of this comes from different acidity and pressure. But even among 48 pairs of studies with nearly equal acidity and pressure, results differed by 9.6 points on average. Half of the pairs agreed within 1.5 points, and a few disagreed strongly. A model that knows only the substance, the membrane, the acidity and the pressure must give both studies about the same answer, so it cannot match both. For these cases, 4.8 of HeatDraft’s average miss of 15.8 points cannot be avoided this way.</p>
<p>Better reporting would help. Studies seldom state the water flow, the salt content, the temperature or how the individual piece of membrane performed in a standard salt test.</p>

<h2>Other limits</h2>
<ul>
<li><strong>Clean membranes only.</strong> The model does not cover membranes that have become dirty or old.</li>
<li><strong>Laboratory scale.</strong> It does not describe how the water becomes more concentrated along a full-size filter.</li>
<li><strong>Typical membrane values.</strong> Pore sizes come from data sheets and earlier studies, not from the pieces that were tested.</li>
<li><strong>Uncertainty ranges are too narrow.</strong> Ranges meant to contain the true value 80% of the time did so in only 59% to 79% of cases, depending on the substances and the training data.</li>
<li><strong>Not yet tested on new measurements.</strong> All tests use published data that were available while the model was being built.</li>
</ul>
<div class="box"><p><strong>Sensible uses:</strong> a first estimate for a new study or membrane, planning which conditions to test, and seeing which mechanism matters most.</p><p><strong>Not suitable:</strong> guaranteeing drinking-water quality, setting limits, or replacing a pilot test.</p></div>""", "")

    P["data.html"] = ("The measurements behind the model", f"""
<p class="lead">All data come from published studies. Collecting them was only part of the work. Checking them took longer and changed the results.</p>
<h2>Where the data come from</h2>
{table(("Source", "Measurements", "Above 80% rejection"), (("Organic contaminants (main set, 58 studies)", "1,501", "65%"), ("Organic contaminants, second collection", "2,160", "67%"), ("Mixed dissolved salts", "941", "52%"), ("Single dissolved salts", "644", "60%"),
 ("PFAS chemicals", "2,210", "83%"), ("Medicines, pesticides and PFAS from one 2025 study", "114", "71%"), ("Additional records, mainly table salt and dyes", "2,315", "65%")))}
<p class="cap">Some measurements appear in more than one collection, so the numbers should not be added together.</p>

<h2>What the studies leave out</h2>
<p>The main collection gives no water flow, temperature, salt content or water speed. The model has to assume standard values for these: 25 °C and a small amount of salt. Some recorded values also look like standard entries and not measurements. The acidity is exactly pH 7.0 in 56% of cases, and the test lasted exactly 10 minutes in 51%.</p>

<h2>Mistakes we found</h2>
<ul>
<li><strong>Mixed units.</strong> One column listed how fast molecules spread in water. Part of it was in square metres per second and part in square centimetres per second, a factor of 10,000 apart, under one heading.</li>
<li><strong>Estimated sizes presented as data.</strong> Pore and molecule radii had been calculated from other columns on two scales that did not match. As a result, the molecule appeared wider than the pore in 78% of the measurements.</li>
<li><strong>Wrong molecules.</strong> In one collection, 102 entries for PFAS chemicals described molecules without any fluorine. The listed molecular weights had the same mistake, so our automatic check did not notice.</li>
<li><strong>The same study under two names.</strong> Two PFAS studies set aside for testing were also in the training data, cited by title in one collection and by author in another. We removed them, along with a few repeated measurements, and ran that test again.</li>
<li><strong>Zeros that are not zeros.</strong> Six results were listed as 0% rejection although the substance could not be detected on either side of the membrane. We left them out.</li>
<li><strong>Mistakes of our own.</strong> The last review found some in the program too. It had treated a group of antibiotics (sulfonamides) as electrically charged at acidities where they are neutral, drawn nine molecules wrongly, and read one concentration as a thousand times too high. We corrected these and repeated every test.</li>
</ul>
<h2>More data did not always help</h2>
<p>We added 2,315 measurements from other sources to the training data. The average miss for salts fell from {f1(np.mean(io[HD]))} to {f1(io["expanded"])} points, but with seven test studies this is not certain. For PFAS and for the 2025 study, the results became worse. Extra data help when they resemble the cases to be predicted.</p>""", "")

    P["history.html"] = ("How it was built, and what went wrong", """
<p class="lead">The present model is the last of several. Most of its rules exist because an earlier version failed without them.</p>
<h2>1. Learning from the table directly</h2>
<p>The first version looked for patterns in the data table with standard machine learning. It did well on substances that are almost fully held back and badly on the rest. Among the test cases below 90% rejection, it missed by 28 points on average and placed 57% of them above 90%.</p>
<p><strong>Lesson:</strong> report results separately for high and low rejection, and hold back whole studies when testing.</p>
<h2>2. A physical calculation that always said 100%</h2>
<p>The next version calculated rejection from physical laws. One size effect was multiplied into every path through the membrane, so if the pores were too small, nothing could pass in any other way. For most substances the result was close to 100%.</p>
<p>A learned correction was then added to the result. The combination looked accurate, but the physics contributed almost nothing, and the correction hid the problem. On PFAS it did worse than always guessing the middle value.</p>
<p><strong>Lesson:</strong> always test the physics on its own before adding a correction, and always compare with a simple guess.</p>
<h2>3. Mistakes in the equations</h2>
<p>A review of the program found a wrong term in one equation. In one example it gave 92% rejection where the correct result is 48%. The correction for build-up at the membrane surface was missing. The salt content of the water had been taken from the amount of contaminant, which is thousands of times smaller.</p>
<p><strong>Lesson:</strong> rebuild the calculation step by step and test each equation separately.</p>
<h2>4. Learning that moved the wrong quantity</h2>
<p>With the corrected physics, neural networks (another kind of machine learning) were allowed to adjust the physical quantities. One version halved the pore size of a well-known membrane, from 0.42 to 0.22 nanometres, to make up for errors that came from the salts.</p>
<p><strong>Lesson:</strong> limit each quantity, and let the pore size depend only on the membrane.</p>
<h2>5. The present version</h2>
<p>The networks were replaced by decision trees that learn from how strongly the prediction reacts to each quantity.</p>
""" + fig("f13_development", "Chart of the average miss in three tests for seven successive versions", "Average miss of successive versions, all using the corrected physics and the same tests. Lower is better. Progress was uneven: some versions were better in one test and worse in another.", "in") + """
<h2>6. Checking our own claims</h2>
<p>Before finishing the thesis we repeated all comparisons and stored every single prediction. This changed several statements:</p>
<ul>
<li>We had written that HeatDraft clearly beats the other methods on new studies and membranes. Its lead is too small to be certain.</li>
<li>We had not compared it with the same learning method applied to the final answer. That version turned out to be at least as good.</li>
<li>We had called the physics the best guide for ranking membranes. The size limit on the data sheet does it just as well.</li>
<li>The PFAS result we had reported was the best of five possible runs.</li>
<li>A final check of all older files found the wrong molecules and the duplicated studies described under <a href="data.html">The data</a>.</li>
</ul>
<p>The older <a href="technical/index.html">technical reports</a> are kept as a record and carry a note about these corrections.</p>""", "")

    P["glossary.html"] = ("Word list", '<p class="lead">Technical terms used on these pages.</p><dl>' + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in GLOSSARY) + "</dl>", "")

    from PIL import Image
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    for n in sorted(set(re.findall(r'assets/([\w-]+)\.jpg', "".join(v[1] for v in P.values())))):
        im = Image.open(OUT / "assets" / "source" / f"{n}.png").convert("RGB")
        im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS).save(OUT / "assets" / f"{n}.jpg", quality=86, optimize=True, progressive=True)
    done = []
    for f, _ in PAGES:
        t, body, script = P[f]
        (OUT / f).write_text(page(f, t, body, script), encoding="utf-8", newline="\n")
        done.append(OUT / f)
    one = write_single(P, ex)
    return done + [one, one.with_suffix(".pdf")]


if __name__ == "__main__":
    for p in build():
        print(p.relative_to(ROOT), p.stat().st_size // 1024, "kB")
