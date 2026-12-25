"""Assemble the numbered section files into one manuscript (Markdown, HTML, PDF).

Run from anywhere: python -X utf8 paper/build_paper.py
Math is typeset by KaTeX; the script is taken from a local VS Code installation if paper/assets/katex is empty.
"""
from __future__ import annotations
import base64, glob, html, io, json, os, re, shutil, sys
from pathlib import Path
import markdown
from PIL import Image

P = Path(__file__).resolve().parent
TITLE = "Bounded parameter learning in a transport model for predicting solute rejection by nanofiltration and reverse osmosis membranes"
SECTIONS = ["00_abstract", "01_introduction", "02_transport_model", "03_learning", "04_data_and_evaluation", "05_development",
            "06_results", "07_discussion", "08_conclusions", "nomenclature", "09_references", "10_supporting_information"]
OUT = P / "HeatDraft_v24_Manuscript"
K = P / "assets" / "katex"


WIDTH = {"f1_membrane3d": "w80", "f2_truescale3d": "w88", "fig_feed_state": "w70", "fig_membrane_hydraulics": "w70"}


def katex_files():
    if not (K / "katex.js").exists():
        pat = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\*\resources\app\extensions\markdown-math\notebook-out")
        src = Path(sorted(glob.glob(pat))[-1])
        shutil.copytree(src, K, dirs_exist_ok=True)
    return K


CSS = """
@page { size: A4; margin: 20mm 19mm 20mm 19mm; }
* { box-sizing: border-box; }
body { font: 10pt/1.47 Cambria, Georgia, serif; color: #1a222c; margin: 0; }
h1.title { font: 600 18.5pt/1.22 "Segoe UI", sans-serif; margin: 0 0 9pt; color: #14212f; text-wrap: balance; }
.meta { font: 8.6pt "Segoe UI", sans-serif; color: #5b6672; border-bottom: .8pt solid #b9c2cc; padding-bottom: 8pt; margin-bottom: 11pt; }
h2, h3, h4 { font-family: "Segoe UI", sans-serif; color: #14212f; break-after: avoid; }
h2 { font-size: 13.6pt; font-weight: 600; margin: 19pt 0 6pt; }
h3 { font-size: 10.8pt; font-weight: 600; margin: 12pt 0 4pt; }
p { margin: 0 0 6.5pt; text-align: justify; hyphens: auto; orphans: 3; widows: 3; }
ul, ol { margin: 2pt 0 7pt; padding-left: 16pt; } li { margin-bottom: 3pt; }
.abstract { border-top: .8pt solid #b9c2cc; border-bottom: .8pt solid #b9c2cc; padding: 7pt 0 3pt; margin: 0 0 12pt; }
.abstract h2 { margin: 0 0 4pt; font-size: 11pt; }
.kw { font: 8.8pt "Segoe UI", sans-serif; color: #3f4a56; text-align: left; }
figure { margin: 10pt 0 11pt; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 150mm; }
figure.w80 img { max-width: 80%; } figure.w88 img { max-width: 88%; } figure.w70 img { max-width: 70%; }
figcaption, .tcap { font: 8.5pt/1.42 "Segoe UI", sans-serif; color: #2c3743; text-align: left; margin-top: 4pt; }
.tcap { margin: 0 0 4pt; break-after: avoid; }
.tab { margin: 10pt 0 12pt; } .tab.keep { break-inside: avoid; }
table { width: 100%; border-collapse: collapse; font: 8.2pt/1.36 "Segoe UI", sans-serif; border-top: 1pt solid #2c3743; border-bottom: 1pt solid #2c3743; }
thead { display: table-header-group; } tr { break-inside: avoid; }
th { font-weight: 600; text-align: left; border-bottom: .7pt solid #2c3743; padding: 3.4pt 5pt; vertical-align: bottom; }
td { padding: 3pt 5pt; vertical-align: top; border-bottom: .3pt solid #dfe3e8; }
.eq { display: grid; grid-template-columns: 1fr auto; align-items: center; margin: 6pt 0 8pt; break-inside: avoid; }
.eq .n { font-size: 9.6pt; color: #3f4a56; padding-left: 6pt; }
.katex { font-size: 1.04em; } .eq .katex-display { margin: 0; } td .katex, th .katex { font-size: 1em; }
code { font: 8.4pt Consolas, monospace; overflow-wrap: anywhere; } td code { white-space: nowrap; }
pre { background: #f4f6f8; padding: 7pt 9pt; font-size: 8pt; white-space: pre-wrap; break-inside: avoid; } pre code { font-size: 7.9pt; }
a { color: #1a5fa8; text-decoration: none; }
.refs li { font-size: 8.9pt; line-height: 1.38; margin-bottom: 3.4pt; } .refs ul { list-style: none; padding-left: 14pt; text-indent: -14pt; }
.si { break-before: page; }
.tp { height: 245mm; break-after: page; display: flex; flex-direction: column; justify-content: space-between; text-align: center; padding: 38mm 8mm 20mm; font-family: "Segoe UI", sans-serif; }
.tp h1 { font-size: 22pt; font-weight: 600; line-height: 1.25; text-wrap: balance; } .tp p { text-align: center; font-size: 11.5pt; margin: 0 0 5pt; }
table.num th, table.num td { text-align: right; } table.num th:first-child, table.num td:first-child { text-align: left; } table.num tr:nth-child(2) th { text-align: right; } table.small { font-size: 7.3pt; } table.small td, table.small th { padding: 2.8pt 3pt; } table.num th.g { text-align: center; border-bottom: .5pt solid #9aa6b2; }
.nomen { break-inside: avoid; } .nomen table { border: 0; } .nomen td { border: 0; padding: 1.1pt 5pt; }
"""


def img(path):
    im = Image.open(P / path).convert("RGB")
    if im.width > 2000:
        im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    parts = [(s, (P / f"{s}.md").read_text(encoding="utf-8").strip()) for s in SECTIONS]
    left = [m for _, t in parts for m in re.findall(r"@[A-Z_]{3,}", t)]
    if left:
        sys.exit(f"unfilled placeholders: {left}")
    OUT.with_suffix(".md").write_text(f"# {TITLE}\n\n" + "\n\n".join(re.sub(r"^# ", "## ", re.sub(r"^## ", "### ", t, flags=re.M), flags=re.M) for _, t in parts) + "\n", encoding="utf-8")
    body, neq, neq_si = [], 0, 0
    for name, t in parts:
        store = []

        def keep(tex, disp):
            store.append((tex, disp))
            return f"KTX{len(store) - 1}KTX"
        fences = []
        t = re.sub(r"```.*?```", lambda m: (fences.append(m[0]), f"FENCE{len(fences) - 1}FENCE")[1], t, flags=re.S)
        t = re.sub(r"\$\$(.+?)\$\$", lambda m: "\n\n" + keep(m[1].strip(), True) + "\n\n", t, flags=re.S)
        t = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", lambda m: keep(m[1], False), t)
        t = re.sub(r"FENCE(\d+)FENCE", lambda m: fences[int(m[1])], t)
        t = re.sub(r"<!--/?TS?\d+-->", "", t)
        h = markdown.markdown(t, extensions=["tables", "fenced_code", "sane_lists"])
        h = re.sub(r"<(/?)h3", r"<\1h4", h); h = re.sub(r"<(/?)h2", r"<\1h3", h); h = re.sub(r"<(/?)h1", r"<\1h2", h)

        def put(m):
            nonlocal neq, neq_si
            tex, disp = store[int(m[1])]
            e = html.escape(tex, quote=True)
            if not disp:
                return f'<span class="k" data-t="{e}"></span>'
            if name.startswith("10_"):
                neq_si += 1; n = f"S{neq_si}"
            else:
                neq += 1; n = str(neq)
            return f'<div class="eq"><div class="k d" data-t="{e}"></div><div class="n">({n})</div></div>'
        h = re.sub(r"<p>KTX(\d+)KTX</p>", put, h)
        h = re.sub(r"KTX(\d+)KTX", put, h)
        h = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>\s*<p>(<strong>Figure .*?)</p>',
                   lambda m: f'<figure class="{WIDTH.get(Path(m[2]).stem, "")}"><img alt="{m[1]}" src="{img(m[2])}"><figcaption>{m[3]}</figcaption></figure>', h, flags=re.S)

        def tab(m):
            keep_ = " keep" if m[2].count("<tr") < 24 else ""
            return f'<div class="tab{keep_}"><div class="tcap">{m[1]}</div>{m[2]}</div>'
        h = re.sub(r"<p>(<strong>Table .*?)</p>\s*(<table[^>]*>.*?</table>)", tab, h, flags=re.S)
        cls = {"00_abstract": "abstract", "09_references": "refs", "10_supporting_information": "si", "nomenclature": "nomen"}.get(name, "sec")
        body.append(f'<section class="{cls}">{h}</section>')
    k = katex_files()
    css = (k / "katex.min.css").read_text(encoding="utf-8")
    css = re.sub(r"url\(([^)]+\.woff2)\)", lambda m: "url(data:font/woff2;base64," + base64.b64encode((k / m[1].strip("'\"")).read_bytes()).decode() + ")", css)
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{TITLE}</title><style>{css}{CSS}</style></head><body>
<h1 class="title">{TITLE}</h1>{''.join(body)}</body></html>"""
    tp = json.loads((P / "title_page.json").read_text(encoding="utf-8")) if (P / "title_page.json").exists() else {}
    if tp.get("author"):  # a title page appears once the fields in title_page.json are filled in
        line = lambda k, pre="": f"<p>{pre}{html.escape(tp[k])}</p>" if tp.get(k) else ""
        page = (f'<section class="tp"><h1>{TITLE}</h1><div>{line("author")}{line("degree")}</div>'
                f'<div>{line("supervisor", "Supervisor: ")}{line("department")}{line("institution")}{line("date")}</div></section>')
        doc = doc.replace('<h1 class="title">', page + '<h1 class="title">', 1)
    from playwright.sync_api import sync_playwright
    tmp = P / "assets" / "_render.html"
    tmp.write_text(doc, encoding="utf-8")
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", args=["--allow-file-access-from-files"])
        pg = b.new_page()
        pg.goto(tmp.as_uri())
        # the VS Code bundle exports only its plugin entry point; expose the KaTeX namespace it already holds
        src = (k / "katex.js").read_text(encoding="utf-8").replace("export{Js as activate}", "export{Js as activate,rt as katex}")
        err = pg.evaluate(KATEX_JS, src)
        if err:
            print("MATH ERRORS", err)
        pg.evaluate("document.fonts.ready")
        final = pg.content()
        OUT.with_suffix(".html").write_text(final, encoding="utf-8")
        pg.pdf(path=str(OUT.with_suffix(".pdf")), prefer_css_page_size=True, print_background=True, display_header_footer=True,
               header_template="<span></span>", outline=True, tagged=True,
               footer_template='<div style="width:100%;text-align:center;font:8px Segoe UI;color:#5b6672"><span class="pageNumber"></span></div>',
               margin=dict(top="20mm", bottom="20mm", left="19mm", right="19mm"))
        b.close()
    tmp.unlink()
    import fitz
    print("pages", len(fitz.open(OUT.with_suffix(".pdf"))), "size", OUT.with_suffix(".pdf").stat().st_size // 1024, "kB", "equations", neq, neq_si)


KATEX_JS = r"""async (src) => {
  const url = URL.createObjectURL(new Blob([src], {type: 'text/javascript'}));
  let katex = null;
  try { const m = await import(url); katex = m.default?.renderToString ? m.default : (m.renderToString ? m : null);
        if (!katex) for (const v of Object.values(m)) { if (v && v.renderToString) katex = v; else if (v && v.default && v.default.renderToString) katex = v.default; } } catch (e) {}
  katex = katex || window.katex || (window.module && window.module.exports);
  const errs = [];
  if (!katex || !katex.renderToString) return ['katex not found: ' + Object.keys(katex || {})];
  for (const el of document.querySelectorAll('.k')) {
    try { el.innerHTML = katex.renderToString(el.dataset.t, {displayMode: el.classList.contains('d'), throwOnError: true, output: 'html'}); }
    catch (e) { errs.push(el.dataset.t + ' :: ' + e.message); el.textContent = el.dataset.t; }
    el.removeAttribute('data-t');
  }
  return errs;
}"""

if __name__ == "__main__":
    main()
