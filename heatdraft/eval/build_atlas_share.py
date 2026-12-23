"""Standalone copy of the Project Atlas: one HTML file with its fonts inside and no links to other files, and a PDF of it.

Source: reports/technical/HeatDraft_Project_Atlas.html (edit that file, then rerun this).
Needs Chrome, and a network connection once per run to read the two web fonts that the page uses.
Run from the repository root: python -X utf8 -m heatdraft.eval.build_atlas_share
"""
from __future__ import annotations

import base64
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "reports" / "technical" / "HeatDraft_Project_Atlas.html"
OUT = ROOT / "reports" / "share" / "HeatDraft_Project_Atlas.html"


PRINT_CSS = """
@media screen and (max-width: 650px) { .data-flow { grid-template-columns: 1fr !important; } .data-step { min-width: 0 !important; grid-column: auto !important; } }
@page { size: A4; margin: 12mm 12mm 14mm; }
@media print {
  .section-head, .section-subhead, .principles, .principle, .explainer-panel, .loop-card, .learning-loop, .data-flow, .data-step, .data-stat, .scoreboard, .score,
  .milestone, .milestones, .equation, .chain-wrap, .route-card, .note-line, .term-guide, .stage-flow, .route-print > div { break-inside: avoid; }
  .section-head, .section-subhead, h2, h3 { break-after: avoid; }
  .route-lab { break-inside: auto; }
  .stage-card, .route-lab { box-decoration-break: clone; -webkit-box-decoration-break: clone; }
  .stage-card { break-inside: auto; }
  .stage-card > *:not(.equation-grid) { break-inside: avoid; }
  .stage-card > *:first-child, .stage-card > p, .stage-card > .say-this, .stage-subhead { break-after: avoid; }
  .stage-flow { break-before: avoid; }
  .hero { padding: 20px 36px !important; }
  .hero, footer { border-radius: 14px; }
  .route-chain { min-height: 0; padding: 8px 10px; gap: 5px; }
  .route-chain span { padding: 4px 7px; font-size: .7rem; }
}
"""
# on paper nobody can press the route buttons, so every route is written out
ALL_ROUTES = """() => {
  const chain = document.getElementById('route-chain'), text = document.getElementById('route-description'), all = document.createElement('div');
  all.className = 'route-print';
  document.querySelectorAll('[data-route]').forEach(b => {
    b.click();
    const one = document.createElement('div'), h = document.createElement('h4'), c = chain.cloneNode(true), t = text.cloneNode(true);
    h.textContent = b.textContent; h.style.cssText = 'margin:14px 0 6px;font-size:15px'; c.removeAttribute('id'); t.removeAttribute('id');
    one.append(h, c, t); all.append(one);
  });
  chain.replaceWith(all); text.remove();
  document.querySelectorAll('[data-card]').forEach(c => c.classList.remove('active'));
  document.querySelectorAll('#routes p').forEach(p => {
    p.textContent = p.textContent.replace('The selected path below shows', 'The paths below show').replace('Choose a case to see where it goes.', 'Six cases show where different molecules go.');
  });
  document.querySelectorAll('details').forEach(d => d.open = true);
}"""


def main() -> None:
    s = SRC.read_text(encoding="utf-8")
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome")
        pg = br.new_page()
        got: dict[str, bytes] = {}
        css: list[str] = []

        def keep(r):
            if "fonts.googleapis.com/css" in r.url:
                css.append(r.text())
            elif "fonts.gstatic.com" in r.url:
                got[r.url] = r.body()
        pg.on("response", keep)
        pg.goto(SRC.as_uri(), wait_until="networkidle")
        pg.evaluate("document.fonts.ready.then(() => 1)")
        faces = [b for b in re.findall(r"@font-face\s*{[^}]*}", "".join(css)) if any(u in b for u in got)]
        assert faces, "web fonts were not loaded"
        # Google repeats one variable-font file for every weight: embed each file once and declare the weight range
        by_url: dict[str, list[str]] = {}
        for b in faces:
            by_url.setdefault(re.search(r"url\(([^)]+)\)", b)[1], []).append(b)
        embedded = []
        for u, bs in by_url.items():
            w = sorted(int(re.search(r"font-weight:\s*(\d+)", b)[1]) for b in bs)
            b = re.sub(r"font-weight:\s*\d+", f"font-weight: {w[0]} {w[-1]}", bs[0])
            embedded.append(b.replace(u, "data:font/woff2;base64," + base64.b64encode(got[u]).decode()))
        s = re.sub(r"\s*<link[^>]*fonts\.(?:googleapis|gstatic)\.com[^>]*>", "", s)
        s = s.replace("<style>", "<style>\n" + "\n".join(embedded) + "\n", 1).replace("</style>", PRINT_CSS + "</style>", 1)
        # links to other project files cannot work in a copy that is sent to someone
        s = re.sub(r'\s*<div class="source-rail".*?</div>', "", s, flags=re.S)
        s = re.sub(r'\s*<a [^>]*href="index\.html"[^>]*>.*?</a>', "", s, flags=re.S)
        s = re.sub(r' A <a href="\.\./index\.html">plain-language version</a> is also available\.', "", s)
        s = s.replace(' (<a href="../../paper/HeatDraft_v24_Manuscript.pdf">PDF</a>)', "")
        s = s.replace("the linked roadmap and metrics artifacts", "the project roadmap and metrics files")
        s = re.sub(r'<a [^>]*href="(?!#)[^"]*"[^>]*>(.*?)</a>', r"\1", s, flags=re.S)
        assert not re.findall(r'(?:href|src)="(?!#|data:)[^"]*"|https?://(?!www\.w3\.org)', s)
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(s, encoding="utf-8", newline="\n")

        ctx = br.new_context(reduced_motion="reduce", offline=True, color_scheme="light")
        pg = ctx.new_page()
        pg.goto(OUT.as_uri())
        pg.evaluate("document.fonts.ready.then(() => 1)")
        pg.evaluate(ALL_ROUTES)
        pg.pdf(path=str(OUT.with_suffix(".pdf")), prefer_css_page_size=True, print_background=True, outline=True, tagged=True, scale=0.71, display_header_footer=True,
               header_template="<span></span>", footer_template='<div style="width:100%;font:8px Segoe UI,Arial;color:#667;text-align:center"><span class="pageNumber"></span></div>')
        br.close()
    for f in (OUT, OUT.with_suffix(".pdf")):
        print(f.relative_to(ROOT), f.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
