"""Build the HeatDraft thesis-level master presentation.

Reproducible deck generator. Reads nothing at runtime except the constants below
(all values are traceable to docs/HeatDraft_Master_Technical_Report.md and results/).

Usage:
    C:\\Python314\\python.exe scripts\\build_thesis_deck.py

Output:
    output/HeatDraft_Thesis_Master_Deck.pptx
    output/assets/*.png   (generated charts)
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output"
ASSET_DIR = OUT_DIR / "assets"
OUT_PATH = OUT_DIR / "HeatDraft_Thesis_Master_Deck.pptx"

FONT = "Aptos"
W, H = 13.3333, 7.5

# ----------------------------------------------------------------------------- palette
NAVY = RGBColor(0x10, 0x2A, 0x43)
INK = RGBColor(0x24, 0x3B, 0x53)
MUTED = RGBColor(0x62, 0x7D, 0x98)
BLUE = RGBColor(0x25, 0x63, 0xA8)
TEAL = RGBColor(0x15, 0x9A, 0x9C)
CYAN = RGBColor(0xDD, 0xF4, 0xF3)
PALE = RGBColor(0xEE, 0xF5, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GOLD = RGBColor(0xF2, 0xB8, 0x4B)
AMBER = RGBColor(0xFD, 0xF3, 0xDC)
RED = RGBColor(0xC6, 0x5A, 0x46)
ROSE = RGBColor(0xFB, 0xEA, 0xE6)
GREEN = RGBColor(0x2E, 0x8B, 0x70)
MINT = RGBColor(0xE4, 0xF3, 0xEE)
LINE = RGBColor(0xB8, 0xC9, 0xD8)
GREY = RGBColor(0xF4, 0xF7, 0xFA)

HEX = {
    "navy": "#102A43", "ink": "#243B53", "muted": "#627D98", "blue": "#2563A8",
    "teal": "#159A9C", "gold": "#F2B84B", "red": "#C65A46", "green": "#2E8B70",
    "line": "#B8C9D8", "pale": "#EEF5FA",
}

_state = {"n": 0}


# ----------------------------------------------------------------------------- primitives
def _tf(shape, text, size, color, bold=False, align=PP_ALIGN.LEFT, italic=False,
        anchor=MSO_ANCHOR.TOP, spacing=1.0):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    lines = text.split("\n") if isinstance(text, str) else list(text)
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = ln
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tf


MIN_DIM = 0.14  # inches; guards against zero/negative extents that PowerPoint rejects


def txt(slide, text, x, y, w, h, size=13, color=INK, bold=False,
        align=PP_ALIGN.LEFT, italic=False, anchor=MSO_ANCHOR.TOP, spacing=1.0):
    w, h = max(w, MIN_DIM), max(h, MIN_DIM)
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.background()
    box.line.fill.background()
    _tf(box, text, size, color, bold, align, italic, anchor, spacing)
    return box


def rect(slide, x, y, w, h, fill=None, line_color=None, rounded=False, line_w=1.0):
    w, h = max(w, 0.02), max(h, 0.02)
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_w)
    shp.shadow.inherit = False
    return shp


def hline(slide, x, y, w, color=LINE, width=0.75):
    from pptx.util import Inches as I
    c = slide.shapes.add_connector(1, I(x), I(y), I(x + w), I(y))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    return c


def new_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def page(prs, heading, sub, footer, tag="HEATDRAFT"):
    """Standard numbered content slide chrome. Returns (slide, body_top)."""
    _state["n"] += 1
    s = new_slide(prs)
    bg = rect(s, 0, 0, W, H, fill=WHITE)
    bg.shadow.inherit = False
    txt(s, f"{_state['n']:02d}", 0.58, 0.34, 0.6, 0.32, 14, TEAL, True)
    txt(s, heading, 1.14, 0.26, 11.6, 0.52, 25, NAVY, True)
    txt(s, sub, 1.14, 0.80, 11.6, 0.40, 12, MUTED, spacing=1.05)
    hline(s, 0.58, 1.26, 12.17)
    hline(s, 0.58, 7.00, 12.17)
    txt(s, footer, 0.58, 7.06, 10.6, 0.26, 8.5, MUTED)
    txt(s, tag, 11.5, 7.06, 1.25, 0.26, 8.5, TEAL, True, PP_ALIGN.RIGHT)
    return s


def section(prs, num, title, blurb):
    s = new_slide(prs)
    rect(s, 0, 0, W, H, fill=NAVY)
    rect(s, 0, 0, 0.22, H, fill=TEAL)
    txt(s, f"MOVEMENT {num}", 1.1, 2.55, 8.0, 0.36, 15, TEAL, True)
    txt(s, title, 1.1, 3.00, 11.0, 1.0, 40, WHITE, True)
    hline(s, 1.1, 4.22, 4.0, TEAL, 2.0)
    txt(s, blurb, 1.1, 4.45, 9.6, 1.2, 14, RGBColor(0xB8, 0xCD, 0xDC), spacing=1.15)
    return s


def fit_size(text, w_in, h_in, size, min_size=7.5, spacing=1.16):
    """Shrink a font size until the wrapped text plausibly fits the box."""
    candidates = [size - 0.5 * i for i in range(0, 12)]
    for s in candidates:
        if s < min_size:
            break
        cpl = max(8, int(w_in * 144.0 / s))
        lines = sum(max(1, -(-len(p) // cpl)) for p in text.split("\n"))
        if lines * (s * spacing / 72.0) <= h_in:
            return s
    return min_size


def card(slide, x, y, w, h, accent, kicker, title, body, kicker_size=10,
         title_size=14, body_size=10.5, fill=WHITE, border=LINE):
    rect(slide, x, y, w, h, fill=fill, line_color=border)
    rect(slide, x, y, w, 0.055, fill=accent)
    cy = y + 0.20
    if kicker:
        txt(slide, kicker, x + 0.20, cy, w - 0.4, 0.22, kicker_size, accent, True)
        cy += 0.26
    if title:
        txt(slide, title, x + 0.20, cy, w - 0.4, 0.34, title_size, NAVY, True, spacing=1.0)
        cy += 0.30 + (0.18 if len(title) > 34 else 0)
    if body:
        raw_bh = h - (cy - y) - 0.22
        bh = max(0.18, raw_bh)
        bs = fit_size(body, w - 0.4, bh, body_size)
        if os.environ.get("HEATDRAFT_DEBUG_OVERFLOW"):
            cpl = max(8, int((w - 0.4) * 144.0 / bs))
            need_lines = sum(max(1, -(-len(p) // cpl)) for p in body.split("\n"))
            need_h = need_lines * (bs * 1.16 / 72.0)
            if need_h > bh + 0.01:
                print(f"OVERFLOW slide={_state['n']} raw_bh={raw_bh:.3f} bh={bh:.3f} "
                      f"need_h={need_h:.3f} bs={bs} title={title!r}")
        txt(slide, body, x + 0.20, cy + 0.04, w - 0.4, bh, bs, INK, spacing=1.16)


def metric(slide, x, y, w, h, value, label, note="", accent=BLUE, fill=PALE,
           vsize=30, lsize=10):
    rect(slide, x, y, w, h, fill=fill, line_color=None, rounded=False)
    rect(slide, x, y, 0.05, h, fill=accent)
    vh = vsize / 54.0
    txt(slide, value, x + 0.22, y + 0.12, w - 0.4, vh, vsize, accent, True)
    label_y = y + 0.12 + vh + 0.02
    txt(slide, label, x + 0.22, label_y, w - 0.4, 0.24, lsize, NAVY, True)
    if note:
        txt(slide, note, x + 0.22, label_y + 0.24, w - 0.4,
            max(0.16, y + h - label_y - 0.28), 9, MUTED, spacing=1.1)


def table(slide, x, y, w, rows, col_w=None, header_fill=NAVY, row_h=0.30,
          head_h=0.34, fsize=10.5, head_size=10, align=None, zebra=True,
          bold_rows=(), highlight=None):
    """rows[0] is the header. align: list of 'l'/'c'/'r'."""
    nrows, ncols = len(rows), len(rows[0])
    total_h = head_h + row_h * (nrows - 1)
    gfx = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y),
                                 Inches(w), Inches(total_h))
    tbl = gfx.table
    tbl.first_row = True
    tbl.horz_banding = False
    if col_w:
        scale = w / sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(cw * scale)
    tbl.rows[0].height = Inches(head_h)
    for r in range(1, nrows):
        tbl.rows[r].height = Inches(row_h)
    if align is None:
        align = ["l"] + ["r"] * (ncols - 1)
    amap = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
    for r in range(nrows):
        for c in range(ncols):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = header_fill
            elif highlight is not None and r == highlight:
                cell.fill.fore_color.rgb = CYAN
            elif zebra and r % 2 == 0:
                cell.fill.fore_color.rgb = GREY
            else:
                cell.fill.fore_color.rgb = WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = amap[align[c]]
            run = p.add_run()
            run.text = str(rows[r][c])
            run.font.name = FONT
            run.font.size = Pt(head_size if r == 0 else fsize)
            run.font.bold = (r == 0) or (r in bold_rows)
            run.font.color.rgb = WHITE if r == 0 else (NAVY if r in bold_rows else INK)
    return gfx


def bullets(slide, items, x, y, w, h, size=11.5, color=INK, marker="—",
            mcolor=TEAL, gap=0.06, lh=0.30):
    cy = y
    for it in items:
        txt(slide, marker, x, cy, 0.24, lh, size, mcolor, True)
        est = max(lh, 0.20 + 0.175 * (len(it) // max(1, int((w - 0.34) * 10.5))))
        txt(slide, it, x + 0.30, cy, w - 0.30, est, size, color, spacing=1.16)
        cy += est + gap
    return cy


def _rgb_to_hex(rgb):
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


_EQ_COUNTER = {"n": 0}


def _render_math_line(path, text, fontsize, color, is_caption):
    """Render exactly one line of mathtext/plain text to a tightly cropped
    transparent PNG. Using bbox_inches='tight' means the saved image's
    dimensions are the real measured glyph extents (including tall
    fraction/subscript stacks) rather than a hand-estimated box, which is
    what previously caused overlapping/overflowing equation lines."""
    fs = fontsize * 0.62 if is_caption else fontsize
    col = HEX["muted"] if is_caption else color
    style = "italic" if is_caption else "normal"
    fig = plt.figure(figsize=(0.1, 0.1), dpi=200)
    fig.patch.set_alpha(0.0)
    fig.text(0.0, 0.0, text, fontsize=fs, color=col, ha="left", va="bottom",
              fontstyle=style, family="DejaVu Sans")
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def render_equation(lines, fontsize=19, color=HEX["navy"], caption_indices=()):
    """Render each non-blank line of an equation block to its own tightly
    cropped PNG. Returns a list the same length as `lines`, where a blank
    input line becomes None (a vertical spacer marker) and every other entry
    is a Path to that line's rendered image."""
    out = []
    for i, ln in enumerate(lines):
        if ln.strip() == "":
            out.append(None)
            continue
        is_caption = i in caption_indices or "$" not in ln
        _EQ_COUNTER["n"] += 1
        p = ASSET_DIR / f"eq_{_EQ_COUNTER['n']:03d}.png"
        _render_math_line(p, ln, fontsize, color, is_caption)
        out.append(p)
    return out


def eq_image(slide, x, y, w, h, lines, fontsize=19, color=NAVY, fill=PALE,
             border=LINE, caption_indices=(), gap=0.06):
    """Replacement for eqbox(): draws the same box chrome, but the equation
    body is a stack of real rendered-math PNGs (matplotlib mathtext) placed
    one per line, each independently sized from its own measured bounding
    box, then uniformly scaled to fit the available box — this guarantees
    lines never overlap regardless of how tall a fraction or subscript is.
    """
    rect(slide, x, y, w, h, fill=fill, line_color=border)
    paths = render_equation(lines, fontsize=fontsize, color=_rgb_to_hex(color),
                             caption_indices=caption_indices)
    from PIL import Image
    box_w, box_h = w - 0.32, h - 0.24
    infos = []
    for p in paths:
        if p is None:
            infos.append(None)
            continue
        im = Image.open(p)
        iw_in, ih_in = im.size[0] / 200.0, im.size[1] / 200.0
        im.close()
        infos.append((p, iw_in, ih_in))

    spacer_h = 0.10

    def total_height(scale):
        th = 0.0
        for idx, info in enumerate(infos):
            th += spacer_h if info is None else info[2] * scale
            if idx > 0:
                th += gap
        return th

    max_w1 = max((info[1] for info in infos if info), default=1.0)
    scale = min(box_w / max_w1, 1.6) if max_w1 > 0 else 1.0
    scale = max(scale, 0.01)
    for _ in range(40):
        if total_height(scale) <= box_h or scale <= 0.22:
            break
        scale *= 0.92

    cy = y + 0.12
    for idx, info in enumerate(infos):
        if idx > 0:
            cy += gap
        if info is None:
            cy += spacer_h
            continue
        p, iw_in, ih_in = info
        dw, dh = iw_in * scale, ih_in * scale
        px = x + 0.16 + max(0, (box_w - dw) / 2)
        slide.shapes.add_picture(str(p), Inches(px), Inches(cy), Inches(dw), Inches(dh))
        cy += dh


def eqbox(slide, x, y, w, h, lines, size=11.5, fill=PALE, color=NAVY):
    rect(slide, x, y, w, h, fill=fill, line_color=LINE)
    box = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.12),
                                   Inches(w - 0.32), Inches(h - 0.24))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.22
        r = p.add_run()
        r.text = ln
        r.font.name = "Consolas"
        r.font.size = Pt(size)
        r.font.color.rgb = color
    return box


def arrow(slide, x, y, w, h, fill=TEAL):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def chevron(slide, x, y, w, h, n, title, body, accent):
    rect(slide, x, y, w, h, fill=WHITE, line_color=LINE)
    rect(slide, x, y, w, 0.05, fill=accent)
    circ = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.18), Inches(y + 0.18),
                                  Inches(0.36), Inches(0.36))
    circ.fill.solid()
    circ.fill.fore_color.rgb = accent
    circ.line.fill.background()
    circ.shadow.inherit = False
    _tf(circ, n, 11, WHITE, True, PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(slide, title, x + 0.64, y + 0.20, w - 0.82, 0.34, 12, NAVY, True, spacing=1.0)
    txt(slide, body, x + 0.18, y + 0.66, w - 0.36, h - 0.84, 10, INK, spacing=1.16)


# ----------------------------------------------------------------------------- charts
def _style_ax(ax, ylabel=""):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(HEX["line"])
    ax.tick_params(colors=HEX["muted"], labelsize=9, length=3)
    ax.set_ylabel(ylabel, color=HEX["muted"], fontsize=9)
    ax.grid(axis="y", color=HEX["line"], alpha=0.45, linewidth=0.7)
    ax.set_axisbelow(True)


def chart_bands(path):
    bands = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
    base = [46.57, 39.02, 23.15, 14.78, 7.64]
    coup = [39.53, 29.73, 15.66, 12.57, 8.66]
    leg = [52.77, 43.74, 22.73, 12.78, 3.46]
    x = range(len(bands))
    fig, ax = plt.subplots(figsize=(8.6, 3.5), dpi=200)
    wd = 0.27
    ax.bar([i - wd for i in x], base, wd, label="Base physics V2", color=HEX["muted"])
    ax.bar(list(x), coup, wd, label="Coupled V3", color=HEX["teal"])
    ax.bar([i + wd for i in x], leg, wd, label="Saved legacy hybrid", color=HEX["gold"])
    for i, (b, c, l) in enumerate(zip(base, coup, leg)):
        for off, v in ((-wd, b), (0, c), (wd, l)):
            ax.text(i + off, v + 1.0, f"{v:.1f}", ha="center", fontsize=7.5,
                    color=HEX["ink"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(bands)
    _style_ax(ax, "MAE (rejection points)")
    ax.set_ylim(0, 60)
    ax.legend(frameon=False, fontsize=9, labelcolor=HEX["ink"], ncol=3,
              loc="upper right")
    fig.tight_layout()
    fig.savefig(path, transparent=True)
    plt.close(fig)


def chart_models(path):
    names = ["Physics\nV1", "Physics\nV2", "Hybrid\nV1", "Hybrid\nV2",
             "Coupled\nV3", "Legacy\nhybrid"]
    mae = [15.69, 13.20, 11.71, 12.68, 12.29, 10.55]
    bias = [-3.94, 2.86, -0.51, -5.19, -0.15, 7.03]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.2), dpi=200)
    cols = [HEX["muted"], HEX["muted"], HEX["blue"], HEX["blue"], HEX["teal"],
            HEX["gold"]]
    a1.bar(names, mae, color=cols)
    for i, v in enumerate(mae):
        a1.text(i, v + 0.25, f"{v:.2f}", ha="center", fontsize=8, color=HEX["ink"])
    _style_ax(a1, "Holdout MAE (points)")
    a1.set_ylim(0, 18)
    a1.set_title("Aggregate accuracy", fontsize=10, color=HEX["navy"], loc="left")

    bcols = [HEX["red"] if abs(v) > 2.5 else HEX["green"] for v in bias]
    a2.bar(names, bias, color=bcols)
    a2.axhline(0, color=HEX["navy"], linewidth=0.9)
    for i, v in enumerate(bias):
        a2.text(i, v + (0.35 if v >= 0 else -0.85), f"{v:+.2f}", ha="center",
                fontsize=8, color=HEX["ink"])
    _style_ax(a2, "Bias (points)")
    a2.set_ylim(-8, 9)
    a2.set_title("Systematic bias  (0 = unbiased)", fontsize=10,
                 color=HEX["navy"], loc="left")
    fig.tight_layout()
    fig.savefig(path, transparent=True)
    plt.close(fig)


def chart_pfas(path):
    bands = ["0–20", "20–40", "40–60", "60–80", "80–100"]
    n = [6, 25, 85, 239, 1815]
    bias = [76.38, 58.15, 29.77, 9.68, -5.10]
    fig, ax = plt.subplots(figsize=(8.4, 3.2), dpi=200)
    cols = [HEX["red"] if b > 20 else (HEX["gold"] if b > 0 else HEX["green"])
            for b in bias]
    ax.bar(bands, bias, color=cols, width=0.55)
    ax.axhline(0, color=HEX["navy"], linewidth=0.9)
    for i, (b, c) in enumerate(zip(bias, n)):
        ax.text(i, b + (2.5 if b >= 0 else -6.0), f"{b:+.1f}", ha="center",
                fontsize=9, color=HEX["ink"], fontweight="bold")
        ax.text(i, -14, f"n = {c:,}", ha="center", fontsize=8, color=HEX["muted"])
    _style_ax(ax, "Hybrid bias (points)")
    ax.set_ylim(-20, 92)
    ax.set_xlabel("Measured rejection band (%)", color=HEX["muted"], fontsize=9)
    fig.tight_layout()
    fig.savefig(path, transparent=True)
    plt.close(fig)


def chart_movement(path):
    labs = ["pore-diffusion scale", "pore scale", "NF defect prior",
            "conc. polarization", "dielectric scale", "dehydration scale",
            "Donnan scale", "RO defect prior", "contact wetting",
            "high-rejection", "solution-diffusion", "hydrophobic passage"]
    vals = [0.3410, 0.1952, 0.0242, 0.0221, 0.0204, 0.0174, 0.00460, 0.00407,
            0.00139, 0.000554, 0.000214, 0.000133]
    cols = [HEX["teal"], HEX["teal"]] + [HEX["muted"]] * 10
    fig, ax = plt.subplots(figsize=(8.0, 3.5), dpi=200)
    ax.barh(labs[::-1], vals[::-1], color=cols[::-1], height=0.62)
    ax.set_xscale("log")
    for i, v in enumerate(vals[::-1]):
        ax.text(v * 1.25, i, f"{v:.4g}", va="center", fontsize=8, color=HEX["ink"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(HEX["line"])
    ax.tick_params(colors=HEX["muted"], labelsize=8.5, length=3)
    ax.set_xlabel("mean |Δ log θ|  (log scale)", color=HEX["muted"], fontsize=9)
    ax.grid(axis="x", color=HEX["line"], alpha=0.45, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlim(5e-5, 2.0)
    fig.tight_layout()
    fig.savefig(path, transparent=True)
    plt.close(fig)


def chart_shapley(path):
    labs = ["Steric /\norientation", "Dehydration", "Dielectric", "Donnan"]
    mean = [65.9, 5.1, 1.2, 0.05]
    med = [85.0, 0.0, 0.02, 0.0]
    x = range(len(labs))
    fig, ax = plt.subplots(figsize=(7.4, 3.0), dpi=200)
    ax.bar([i - 0.19 for i in x], mean, 0.36, label="Mean contribution",
           color=HEX["red"])
    ax.bar([i + 0.19 for i in x], med, 0.36, label="Median contribution",
           color=HEX["gold"])
    for i, (a, b) in enumerate(zip(mean, med)):
        ax.text(i - 0.19, a + 1.8, f"{a:.1f}", ha="center", fontsize=8.5,
                color=HEX["ink"], fontweight="bold")
        ax.text(i + 0.19, b + 1.8, f"{b:.2f}", ha="center", fontsize=8.5,
                color=HEX["ink"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labs)
    _style_ax(ax, "Rejection points")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9, labelcolor=HEX["ink"])
    fig.tight_layout()
    fig.savefig(path, transparent=True)
    plt.close(fig)


def chart_gate(path):
    labs = ["Lowest gate\n0.546  (n=108)", "Middle gate\n0.768  (n=89)",
            "Highest gate\n0.861  (n=172)"]
    gain = [-0.69, 1.59, 1.57]
    fig, ax = plt.subplots(figsize=(6.4, 2.9), dpi=200)
    cols = [HEX["red"], HEX["teal"], HEX["teal"]]
    ax.bar(labs, gain, color=cols, width=0.5)
    ax.axhline(0, color=HEX["navy"], linewidth=0.9)
    for i, v in enumerate(gain):
        ax.text(i, v + (0.08 if v >= 0 else -0.22), f"{v:+.2f}", ha="center",
                fontsize=10, color=HEX["ink"], fontweight="bold")
    _style_ax(ax, "Mean row gain (points)")
    ax.set_ylim(-1.2, 2.1)
    fig.tight_layout()
    fig.savefig(path, transparent=True)
    plt.close(fig)


# ----------------------------------------------------------------------------- deck
def build():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    c_bands = ASSET_DIR / "bands.png"
    c_models = ASSET_DIR / "models.png"
    c_pfas = ASSET_DIR / "pfas.png"
    c_move = ASSET_DIR / "movement.png"
    c_shap = ASSET_DIR / "shapley.png"
    c_gate = ASSET_DIR / "gate.png"
    chart_bands(c_bands)
    chart_models(c_models)
    chart_pfas(c_pfas)
    chart_movement(c_move)
    chart_shapley(c_shap)
    chart_gate(c_gate)

    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    # ---------------------------------------------------------------- 1 title
    s = new_slide(prs)
    rect(s, 0, 0, W, H, fill=NAVY)
    rect(s, 0, 0, 0.26, H, fill=TEAL)
    rect(s, 8.55, 0, 4.78, H, fill=RGBColor(0x0B, 0x1F, 0x33))
    txt(s, "HEATDRAFT  ·  THESIS PRESENTATION", 1.05, 0.95, 7.2, 0.3, 12.5, TEAL, True)
    txt(s, "Automated Contaminant\nRemoval-Rate Prediction for\nNF and RO Membranes",
        1.05, 1.50, 7.3, 2.3, 34, WHITE, True, spacing=1.06)
    hline(s, 1.05, 4.05, 3.6, TEAL, 2.25)
    txt(s, "A hybrid physics–machine-learning architecture in which learning may act\n"
           "only through named, bounded, auditable physical parameters.",
        1.05, 4.28, 7.1, 0.9, 14, RGBColor(0xB8, 0xCD, 0xDC), spacing=1.2)
    txt(s, "Four architectures  ·  1,501 internal observations  ·  2,449 external PFAS rows\n"
           "Feb – Aug 2026  ·  22 commits  ·  14,706 lines of Python",
        1.05, 5.55, 7.1, 0.9, 11.5, MUTED, spacing=1.25)

    kpis = [("12.29", "Coupled V3 holdout MAE", "369 molecule-disjoint rows"),
            ("−0.15", "Holdout bias", "effectively unbiased"),
            ("10.58", "External PFAS hybrid MAE", "2,170 uncensored rows"),
            ("FALSE", "Promotion decision", "architecture accepted")]
    ky = 1.40
    for v, l, n in kpis:
        rect(s, 9.15, ky, 3.62, 1.12, fill=RGBColor(0x14, 0x33, 0x50))
        rect(s, 9.15, ky, 0.045, 1.12, fill=TEAL)
        txt(s, v, 9.40, ky + 0.14, 1.65, 0.48, 25, TEAL if v != "FALSE" else GOLD, True)
        txt(s, l, 11.05, ky + 0.20, 1.6, 0.5, 9.5, WHITE, True, spacing=1.1)
        txt(s, n, 9.40, ky + 0.72, 3.2, 0.3, 8.5, MUTED)
        ky += 1.22
    txt(s, "Repository: github.com/AAP16403/heatdraft-local   ·   Report compiled 22 September 2026",
        1.05, 6.85, 7.2, 0.3, 9.5, MUTED)

    # ---------------------------------------------------------------- 2 agenda
    s = page(prs, "How this presentation is organised",
             "Five movements, from the data audit that reoriented the project to the promotion decision that closed it.",
             "Full detail: docs/HeatDraft_Master_Technical_Report.md (4,200+ lines).")
    items = [
        ("I", "FOUNDATIONS", "The problem, the dataset, and the audit that proved\nthe cleaning rule was destroying the science.", BLUE, "Slides 3–9"),
        ("II", "FOUR ARCHITECTURES", "Pure ML → pure physics → residual hybrid →\ncoupled gated hybrid, and why each one was replaced.", TEAL, "Slides 10–22"),
        ("III", "THE AUTOPSIES", "Saturation catastrophe, the four equation defects,\nand why a flag is not a gate.", RED, "Slides 23–28"),
        ("IV", "VALIDATION", "Molecule-disjoint protocol, a 16-row transfer check,\nand a 2,449-row external PFAS stress test.", GOLD, "Slides 29–34"),
        ("V", "JUDGEMENT", "Consolidated results, the promotion gate, limitations\nstated without softening, and the forward programme.", GREEN, "Slides 35–40"),
    ]
    y = 1.52
    for num, name, body, col, rng in items:
        rect(s, 0.58, y, 12.17, 0.96, fill=WHITE, line_color=LINE)
        rect(s, 0.58, y, 0.055, 0.96, fill=col)
        txt(s, num, 0.85, y + 0.24, 0.7, 0.5, 22, col, True)
        txt(s, name, 1.60, y + 0.16, 3.3, 0.32, 13.5, NAVY, True)
        txt(s, body, 1.60, y + 0.48, 8.2, 0.42, 10.5, INK, spacing=1.14)
        txt(s, rng, 11.05, y + 0.34, 1.55, 0.3, 10, MUTED, True, PP_ALIGN.RIGHT)
        y += 1.06

    # ================================================================ MOVEMENT I
    section(prs, "I", "Foundations",
            "What was the problem, what data existed, and was that data trustworthy?")

    # 3 — the physical problem
    s = page(prs, "The physical question and the nine coupled mechanisms",
             "Predicting rejection for an arbitrary contaminant–membrane–condition triple requires resolving nine interacting transport effects simultaneously.",
             "Source: docs/Engine_Equations_Calibrated.md; docs/Membrane_Equations_Comprehensive_Flows.md.")
    eq_image(s, 0.58, 1.46, 5.5, 0.72,
             [r"$R = 100 \times \left(1 - \dfrac{C_{permeate}}{C_{feed}}\right)$",
              "expressed in percentage points"], fontsize=20, caption_indices=(1,))
    mechs = [
        ("01", "Steric / size exclusion", "Ferry–Renkin partitioning, hindered transport", BLUE),
        ("02", "Orientational exclusion", "Boltzmann solid-angle average over ellipsoid tilt", BLUE),
        ("03", "Donnan exclusion", "Fixed membrane charge repelling co-ions", TEAL),
        ("04", "Dielectric (Born) exclusion", "Solvation penalty in confined low-ε water", TEAL),
        ("05", "Dehydration", "Energy cost of stripping the hydration shell", TEAL),
        ("06", "Solution–diffusion", "Dissolution and diffusion through dense polymer", GREEN),
        ("07", "Hydrophobic partition", "Greasy solutes dissolving into the matrix", GREEN),
        ("08", "Defect passage", "Non-selective transport through imperfections", GOLD),
        ("09", "Sorption / breakthrough", "Time-dependent adsorption, then saturation", GOLD),
    ]
    x0, y0 = 0.58, 2.42
    for i, (n, t, d, col) in enumerate(mechs):
        cx = x0 + (i % 3) * 4.11
        cy = y0 + (i // 3) * 1.44
        rect(s, cx, cy, 3.92, 1.28, fill=WHITE, line_color=LINE)
        rect(s, cx, cy, 3.92, 0.05, fill=col)
        txt(s, n, cx + 0.18, cy + 0.18, 0.5, 0.26, 11, col, True)
        txt(s, t, cx + 0.18, cy + 0.48, 3.56, 0.3, 12, NAVY, True)
        txt(s, d, cx + 0.18, cy + 0.80, 3.56, 0.4, 9.5, INK, spacing=1.14)
    txt(s, "…then layered with concentration polarization, module mass balance, pressure drop, "
           "membrane compaction and plasticization.", 6.35, 1.62, 6.4, 0.5, 11, MUTED,
        italic=True, spacing=1.2)

    # 4 — why it's hard
    s = page(prs, "Why the problem defeats naive ML and naive physics alike",
             "Mechanisms multiply, so one near-zero factor masks every other; and 65% of the data sits in a single rejection band.",
             "Sources: results/equation_failure_trace.json; results/simulation_error_categories.json.")
    card(s, 0.58, 1.46, 6.05, 2.18, RED, "THE MASKING PROBLEM",
         "Partition factors multiply, not add",
         "When any single factor approaches zero the product approaches zero and downstream "
         "sensitivity to every other parameter collapses.\n\n"
         "Measured consequence: reducing Donnan strength by 90% changed failed-row MAE by "
         "0.003 points — the mechanism was not unimportant, it was masked.")
    eq_image(s, 0.80, 2.92, 5.6, 0.52,
             [r"$\Phi_{total} = \Phi_{steric}\cdot\Phi_{dielectric}\cdot\Phi_{Donnan}\cdot\Phi_{dehydration}$"],
             fontsize=17)
    card(s, 6.88, 1.46, 5.87, 2.18, GOLD, "THE IMBALANCE TRAP",
         "65.2% of rows are 80–100% rejection",
         "A model that simply predicts \"high rejection\" scores well on aggregate MAE and is "
         "useless for the only question that matters: which contaminants break through?\n\n"
         "In the 369-row holdout the concentration is worse still — 260 rows (70.5%) sit in "
         "the 80–100% band.")
    rows = [["Measured band", "Rows", "Share", "Physics MAE", "Physics bias"],
            ["0–20%", "107", "7.1%", "38.44", "+37.43"],
            ["20–40%", "99", "6.6%", "35.53", "+29.88"],
            ["40–60%", "115", "7.7%", "25.95", "+16.45"],
            ["60–80%", "202", "13.5%", "20.48", "+4.86"],
            ["80–100%", "978", "65.2%", "6.28", "−3.43"]]
    table(s, 0.58, 3.88, 6.05, rows, col_w=[1.5, .7, .8, 1.0, 1.0], bold_rows=(5,))
    card(s, 6.88, 3.88, 5.87, 2.02, BLUE, "CONSEQUENCE FOR THE METHOD",
         "Every evaluation is band-stratified",
         "One-at-a-time ablation is invalid on a multiplicative graph, so interaction-aware "
         "Shapley attribution over all 2⁴ mechanism combinations was used instead.\n\n"
         "The promotion gate explicitly blocks any model that improves aggregate MAE while "
         "degrading the low-rejection bands.")

    # 5 — objective and scope
    s = page(prs, "Research objective, automation boundary and non-goals",
             "One workflow from user input to a traceable removal-rate percentage — with the exclusions stated up front.",
             "Source: docs/HeatDraft_Master_Technical_Report.md §3.")
    rect(s, 0.58, 1.46, 12.17, 0.82, fill=CYAN)
    rect(s, 0.58, 1.46, 0.055, 0.82, fill=TEAL)
    txt(s, "RESEARCH OBJECTIVE", 0.85, 1.58, 3.0, 0.24, 9.5, TEAL, True)
    txt(s, "Automate prediction of contaminant removal rate for NF and RO membranes such that every "
           "prediction is traceable to named physical mechanisms and carries an explicit statement of input confidence.",
        0.85, 1.82, 11.7, 0.4, 12.5, NAVY, True, spacing=1.12)
    steps = [("1", "Collect inputs", "Contaminant or SMILES, membrane identity, pressure, pH, concentration, time"),
             ("2", "Validate identity", "Canonicalize structure; compare supplied and structure-derived MW; quarantine mismatches"),
             ("3", "Generate descriptors", "MW, LogP, TPSA, H-bond counts, rings, asphericity, volume radius via RDKit"),
             ("4", "Resolve conditions", "Four-tier resolution with provenance and confidence for every missing value"),
             ("5", "Standardize state", "Convert units once, enforce physical bounds, record the source of every parameter"),
             ("6", "Gated prediction", "Ten mechanism gates, four parallel passages, bounded coupled parameters, full rerun")]
    x = 0.58
    for n, t, d in steps:
        chevron(s, x, 2.48, 1.93, 1.62, n, t, d, TEAL)
        x += 2.04
    card(s, 0.58, 4.32, 5.95, 1.62, GREEN, "THE WORKFLOW AUTOMATES", "",
         "•  Input validation and single-boundary unit handling\n"
         "•  Deterministic chemical descriptor generation\n"
         "•  Provenance-aware missing-parameter resolution\n"
         "•  Gated removal-rate calculation, mechanism reporting and guard codes")
    card(s, 6.80, 4.32, 5.95, 1.62, RED, "EXPLICITLY OUT OF SCOPE", "",
         "•  Membrane design and manufacturing\n"
         "•  Long-term fouling, biofouling and membrane ageing\n"
         "•  Treatment cost and plant-level optimisation\n"
         "•  Guaranteed accuracy for arbitrary water matrices; causal parameter recovery")
    rect(s, 0.58, 6.08, 12.17, 0.72, fill=AMBER)
    rect(s, 0.58, 6.08, 0.055, 0.72, fill=GOLD)
    txt(s, "The confidence gate g = A · C · D is NOT a calibrated probability that the prediction is correct. "
           "A gate of 0.9 means inputs are near the fitted domain and mechanisms have usable inputs — nothing more.",
        0.85, 6.26, 11.6, 0.4, 11.5, NAVY, True, spacing=1.14)

    # 6 — dataset
    s = page(prs, "The data foundation: 1,501 observations, 47 fields, 191 structures",
             "Grain: one compound–membrane–condition–reference rejection observation. Apparent completeness is not measurement completeness.",
             "Source: data/Nature paper.xlsx; results/deep_data_quality_audit.json.")
    ms = [("1,501", "Source rows", "usable structure + target", BLUE),
          ("47", "Columns", "chemical, membrane, condition", BLUE),
          ("191", "Canonical structures", "from 176 compound names", TEAL),
          ("0", "Exact duplicate rows", "and 0 invalid SMILES", GREEN)]
    x = 0.58
    for v, l, n, col in ms:
        metric(s, x, 1.46, 2.94, 1.34, v, l, n, accent=col, vsize=27)
        x += 3.08
    txt(s, "MISSINGNESS PROFILE", 0.58, 3.02, 5.0, 0.26, 10, TEAL, True)
    rows = [["Field", "Missing", "Rate", "Mechanism at risk"],
            ["pKa1", "218", "14.52%", "ionization / Donnan"],
            ["log D (pH 7.4)", "180", "11.99%", "hydrophobic partition"],
            ["Water solubility", "9", "0.60%", "precipitation override"],
            ["Ionic strength", "not a column", "100%", "Donnan / Debye length"],
            ["All other 16 audited fields", "0", "0.00%", "—"]]
    table(s, 0.58, 3.32, 6.55, rows, col_w=[2.0, .95, .8, 1.9],
          align=["l", "r", "r", "l"], bold_rows=(4,))
    card(s, 7.38, 3.02, 5.37, 1.52, GOLD, "RANGE VALIDITY: ALL PASS",
         "Numerically plausible ≠ chemically correct",
         "Zero violations for rejection outside 0–100%, non-positive pore radius or pressure, "
         "pH outside 0–14, or contact angle outside 0–180°.")
    card(s, 7.38, 4.66, 5.37, 1.72, RED, "TWO LOAD-BEARING ROUTING RULES", "",
         "Reference is NEVER a predictive feature — using a study identifier would let the model "
         "learn \"this paper reports high numbers\".\n\n"
         "Removal rate is NEVER used at inference. The only component permitted to see it at fit "
         "time is the offline BoundedInverseCalibrator.")
    txt(s, "Repeated membrane and compound values may have been propagated from reference tables during the "
           "workbook's own construction — which is why \"measured\" is a provenance tier, not an assumption.",
        0.58, 5.98, 6.55, 0.6, 10.5, MUTED, italic=True, spacing=1.18)

    # 7 — identity audit
    s = page(prs, "Data forensics I: 59 rows describe the wrong molecule",
             "Every SMILES parses. Parsing success does not establish that the structure matches the stated compound.",
             "Script: scripts/deep_data_quality_audit.py → results/chemical_identity_anomalies.csv.")
    eqbox(s, 0.58, 1.46, 5.9, 0.86,
          ["high mismatch:   |ΔMW| > 20 g/mol  AND  rel. diff > 10%",
           "medium mismatch: |ΔMW| >  5 g/mol  AND  rel. diff >  5%"], 11)
    metric(s, 6.72, 1.46, 1.90, 0.86, "30", "High", "", accent=RED, vsize=22, lsize=9)
    metric(s, 8.76, 1.46, 1.90, 0.86, "29", "Medium", "", accent=GOLD, vsize=22, lsize=9)
    metric(s, 10.80, 1.46, 1.95, 0.86, "14", "Names hit", "", accent=BLUE, vsize=22, lsize=9)
    rows = [["Compound label", "Rows", "Severity", "Diagnosis"],
            ["Bromoform", "24", "High", "Stored SMILES is an ethyl-ester (MW ≈ 186) not CHBr₃ (MW ≈ 253)"],
            ["Glucose", "8", "Medium", "Disconnected water component; hydrate convention differs"],
            ["Phenylalanine", "6", "Medium", "Stored connectivity / protonation needs reconciliation"],
            ["Chlortoluron · Diuron", "8", "Medium", "Structure/name or molecular-weight disagreement"],
            ["Heptafluorobutyric acid", "3", "Medium", "SMILES begins with disconnected FF — malformed salt notation"],
            ["Benzyl alcohol", "1", "High", "Row uses acetic-acid SMILES  CC(=O)O"],
            ["Diatrizoate · Dikegulac · TCA · Urea", "5", "High", "Multi-component or mismatched iodinated structures"]]
    table(s, 0.58, 2.52, 12.17, rows, col_w=[2.6, .6, .8, 5.6],
          align=["l", "r", "c", "l"], bold_rows=(1, 6), row_h=0.32)
    card(s, 0.58, 5.12, 6.05, 1.65, RED, "WHY BENZYL ALCOHOL IS THE WORST",
         "A model-failure molecule mixed with a different chemical",
         "Benzyl alcohol already fails 3 holdout rows (max error 42.9 pp). At least one row "
         "labelled benzyl alcohol IS acetic acid at the SMILES level — so molecule-level "
         "aggregation combines two chemistries and blames the model.")
    card(s, 6.88, 5.12, 5.87, 1.65, GOLD, "ENTITY CARDINALITY",
         "16 names map to multiple structures",
         "Hydrocortisone: 4 structures.  17α-Ethynilestradiol: 3.  Fourteen others: 2 each. "
         "Legitimate only with an explicit entity layer declaring parent, exact species, salt/"
         "hydrate form, stereoisomer and descriptor policy.")

    # 8 — contradiction scrubber
    s = page(prs, "Data forensics II: the cleaning rule was deleting the science",
             "The original contradiction scrubber removed 383 rows — 25.5% of the workbook. Only two were genuinely contradictory.",
             "Script: scripts/deep_data_quality_audit.py → results/condition_aware_contradictions.csv.")
    rect(s, 0.58, 1.46, 5.85, 1.84, fill=ROSE, line_color=RED)
    txt(s, "THE COARSE RULE", 0.82, 1.60, 3.0, 0.24, 9.5, RED, True)
    txt(s, "Same SMILES  +  same rounded pore radius  +  >1 observation  +  rejection spread > 30 pp",
        0.82, 1.88, 5.4, 0.46, 11.5, NAVY, True, spacing=1.14)
    txt(s, "Holds NOTHING else constant: not membrane identity, pressure, pH, ionic strength, "
           "concentration, time, temperature, or study reference.",
        0.82, 2.42, 5.4, 0.6, 10.5, INK, spacing=1.16)
    txt(s, "→  67 groups flagged,  383 rows deleted", 0.82, 3.00, 5.4, 0.26, 11.5, RED, True)

    rect(s, 6.90, 1.46, 5.85, 1.84, fill=MINT, line_color=GREEN)
    txt(s, "THE CONDITION-COMPLETE RULE", 7.14, 1.60, 4.0, 0.24, 9.5, GREEN, True)
    txt(s, "Molecule + membrane name & type + pore radius + pressure + pH + ionic strength + "
           "concentration + time + temperature + reference",
        7.14, 1.88, 5.4, 0.60, 11.5, NAVY, True, spacing=1.14)
    txt(s, "Rows with important missing conditions are labelled under-specified, not contradictory.",
        7.14, 2.54, 5.4, 0.45, 10.5, INK, spacing=1.16)
    txt(s, "→  1 group,  2 rows", 7.14, 3.00, 5.4, 0.26, 11.5, GREEN, True)

    rect(s, 0.58, 3.50, 12.17, 1.04, fill=NAVY)
    txt(s, "99.478%", 0.95, 3.62, 2.6, 0.7, 34, GOLD, True)
    txt(s, "false-positive rate of the original cleaning rule", 3.55, 3.70, 4.4, 0.6,
        13, WHITE, True, spacing=1.1)
    txt(s, "381 of 383 deleted rows were exonerated once\n"
           "membrane, pressure, pH, concentration, time and\n"
           "reference were held constant — the rule removed\n"
           "the very variation the model had to learn.",
        8.30, 3.62, 4.3, 0.80, 9.5, RGBColor(0xB8, 0xCD, 0xDC), spacing=1.14)

    txt(s, "THE FIVE DOWNSTREAM HARMS", 0.58, 4.74, 5.0, 0.26, 10, TEAL, True)
    bullets(s, ["Selection bias — difficult membrane-dependent rows preferentially removed",
                "Artificially simplified residual target — less within-molecule condition variation",
                "Incorrect anomaly attribution — chemistry blamed for omitted grouping dimensions",
                "Sample-size loss — a quarter of the workbook",
                "Validation distortion — variable molecule groups became underrepresented"],
            0.58, 5.06, 6.2, 1.6, 10.5, lh=0.26, gap=0.03)
    txt(s, "THE CONDITION-COMPLETE RULE, AS CODE", 7.10, 4.74, 5.65, 0.26, 10, TEAL, True)
    eqbox(s, 7.10, 5.06, 5.65, 1.54,
          ["if exact_condition_match and spread > tol:",
           "    flag = duplicate_measurement_conflict",
           "    retain rows with conflict_group_id",
           "elif important_conditions_missing:",
           "    flag = under_specified_comparison",
           "else:",
           "    flag = legitimate_condition_variation"], 10.5)

    # 9 — guard layer
    s = page(prs, "The guard layer and unit registry that resulted",
             "Six validation guards were specified and implemented as a direct consequence of the audit.",
             "Sources: src/parameter_resolution.py; docs/Equation_Error_Flow_and_Gated_Refinement.md §7.")
    guards = [("Chemical identity", "Wrong name/SMILES/MW entering descriptors",
               "Parse → canonicalize → recompute MW → tolerance test → quarantine", RED),
              ("Unit integrity", "Double conversions, invalid ratios",
               "Single conversion boundary; source and simulator units declared", RED),
              ("Parameter provenance", "Defaults treated like measurements",
               "Value, bounds, units, tier, confidence, source, missingness reason", BLUE),
              ("Charge / speciation", "Henderson–Hasselbalch applied twice",
               "Source recorded: effective_input | pka_ph_speciation | nominal_unresolved", BLUE),
              ("Condition-complete conflict", "Deleting legitimate variation",
               "Full condition key before any row is labelled contradictory", TEAL),
              ("Missingness / domain", "Unknown state treated as known",
               "Missing time disables time correction; missing solubility disables precipitation", TEAL)]
    y = 1.46
    for i, (t, p, im, col) in enumerate(guards):
        cx = 0.58 + (i % 2) * 6.30
        cy = 1.46 + (i // 2) * 1.16
        rect(s, cx, cy, 6.05, 1.02, fill=WHITE, line_color=LINE)
        rect(s, cx, cy, 0.05, 1.02, fill=col)
        txt(s, t, cx + 0.20, cy + 0.14, 5.6, 0.28, 12, NAVY, True)
        txt(s, "Prevents:  " + p, cx + 0.20, cy + 0.44, 5.6, 0.26, 9.5, RED)
        txt(s, im, cx + 0.20, cy + 0.70, 5.6, 0.28, 9.5, INK)
    txt(s, "THE UNIT REGISTRY — every conversion happens exactly once, at the boundary",
        0.58, 5.06, 8.0, 0.26, 10, TEAL, True)
    rows = [["Input", "Source unit", "Equation unit", "Required check"],
            ["Pore radius", "nm", "m", "positive and plausible range"],
            ["Pressure", "kPa / bar", "Pa", "detect from schema, never by magnitude"],
            ["Diffusivity", "cm²/s", "m²/s", "multiply by 1e−4 exactly once"],
            ["Concentration", "mg/L", "mol/m³", "requires verified molecular weight"],
            ["Radius ratio", "same / same", "dimensionless", "reject mixed units"]]
    table(s, 0.58, 5.38, 8.0, rows, col_w=[1.6, 1.3, 1.3, 2.6],
          align=["l", "l", "l", "l"], row_h=0.26, fsize=10, bold_rows=(5,))
    card(s, 8.88, 5.06, 3.87, 1.60, RED, "NOT THEORETICAL",
         "The LSER unit bug",
         "size_ratio = r_s / (r_p * 1e-9)  with both already in metres — making the apparent "
         "size ratio 10⁹ times too large and collapsing chemical-affinity weighting to zero.")

    # ================================================================ MOVEMENT II
    section(prs, "II", "The four architectures",
            "What was built, in what order, and what each one actually achieved.")

    # 10 — chronology
    s = page(prs, "The turmoil: three architectures reached, three abandoned",
             "22 commits across seven months. Build, diagnose, refuse to promote, rebuild — the pattern is the method.",
             "Source: git history, 19 Feb 2026 – 25 Aug 2026.")
    phases = [("PHASE 1", "19–26 Feb", "Diagnostics-first exploration",
               "Low-zone diagnostics, VIF and feature-gap analysis from week one.\n"
               "Commit 49a2d95 is titled \"BEtter??\" — the crisis of confidence.", BLUE),
              ("GAP", "Feb – Jun", "Four months, zero commits",
               "The conclusion of Phase 1 absorbed and the physics route researched.\n"
               "Product: the 266-line membrane equation handbook.", MUTED),
              ("PHASE 2", "21 Jun – 1 Jul", "Inverse design and the full ML pipeline",
               "Four commits on 30 June alone. Steric_Hindrance_Ratio is the first\n"
               "physics injection. Flask backend and dashboard ship on 1 July.", TEAL),
              ("PHASE 3", "17–18 Aug", "Restructure and physics integration",
               "Workspace split into src/scripts/data/models/results/docs. LSER descriptors\n"
               "and thermodynamic state flags added — correct, complete, and wired to nothing.", GOLD),
              ("PHASE 4", "25 Aug", "The gated rewrite and coupling",
               "One commit carries the 897-line gated simulator, V2 wiring and\n"
               "coupled V3 — after a 1,119-line failure autopsy.", GREEN)]
    y = 1.46
    for tag, when, title, body, col in phases:
        rect(s, 0.58, y, 12.17, 1.02, fill=WHITE, line_color=LINE)
        rect(s, 0.58, y, 0.055, 1.02, fill=col)
        txt(s, tag, 0.85, y + 0.16, 1.3, 0.24, 10, col, True)
        txt(s, when, 0.85, y + 0.44, 1.5, 0.26, 11, MUTED, True)
        txt(s, title, 2.55, y + 0.16, 4.3, 0.3, 13, NAVY, True)
        txt(s, body, 2.55, y + 0.46, 10.0, 0.5, 10, INK, spacing=1.14)
        y += 1.10

    # 11 — legacy ML
    s = page(prs, "Architecture 1a: the result that looked excellent",
             "A conventional tabular pipeline — 49 features, KNN imputation, VIF pruning, Optuna, five candidate models.",
             "Histogram Gradient Boosting selected. 1,501 rows, random 80/20 split by row.")
    rows = [["Pipeline property", "Value"],
            ["Rows / split", "1,501 · random 80/20 by row"],
            ["Training / test rows", "1,200 / 301"],
            ["Raw → retained features", "53 → 49"],
            ["Removed identifiers", "membrane name, contaminant label, CAS, SMILES"],
            ["Imputation", "KNN for numeric fields"],
            ["Dimensionality control", "correlation-cluster reduction + VIF checks"],
            ["Candidates", "HistGB, Random Forest, Extra Trees, XGBoost, stacking"]]
    table(s, 0.58, 1.46, 6.55, rows, col_w=[2.4, 4.0], align=["l", "l"], row_h=0.30)
    rect(s, 7.38, 1.46, 5.37, 2.68, fill=MINT, line_color=GREEN)
    txt(s, "THE HEADLINE RESULT", 7.62, 1.62, 4.0, 0.26, 10, GREEN, True)
    txt(s, "1.31", 7.62, 1.92, 2.2, 0.8, 46, GREEN, True)
    txt(s, "percentage-point MAE\nabove 90% removal", 9.95, 2.02, 2.6, 0.6, 12, NAVY,
        True, spacing=1.14)
    txt(s, "99.34%", 7.62, 2.86, 2.2, 0.5, 26, GREEN, True)
    txt(s, "high-zone hit rate", 9.95, 2.98, 2.6, 0.3, 12, NAVY, True)
    txt(s, "760 of 1,501 observations had removal at or above 90%. At face value this is an "
           "outstanding regression result for literature-sourced chemistry data.",
        7.62, 3.46, 4.9, 0.6, 10.5, INK, spacing=1.16)
    rect(s, 0.58, 4.52, 12.17, 1.92, fill=ROSE, line_color=RED)
    txt(s, "THE DIAGNOSTIC THAT KILLED IT — 149 low-zone test rows", 0.85, 4.68, 8.0,
        0.28, 11, RED, True)
    kk = [("28.17", "MAE (pp)"), ("37.42", "RMSE"), ("57.0%", "False-high rate"),
          ("+27.42", "Mean overprediction"), ("0.153", "Global R²"), ("26.36", "Global RMSE")]
    x = 0.85
    for v, l in kk:
        txt(s, v, x, 5.02, 1.85, 0.5, 26, RED, True)
        txt(s, l, x, 5.50, 1.85, 0.3, 10, NAVY, True)
        x += 2.00
    txt(s, "The model learned the dataset's marginal distribution, not the physics. It predicted "
           "\"high rejection\" and was right 65% of the time by construction. On the rows where a "
           "practitioner actually needs an answer — will this contaminant break through? — it was "
           "wrong more than half the time, and wrong in the dangerous direction.",
        0.85, 5.88, 11.6, 0.48, 11, NAVY, spacing=1.16)

    # 12 — consequences + attention net
    s = page(prs, "Architecture 1b: the PyTorch tabular self-attention network",
             "Physics-injected features, deterministic chemical imputation, and zone-balanced loss — still with no concept of transport.",
             "Implementation: src/heatdraft_pipeline.py (1,247 lines).")
    left = [("RDKit deterministic imputation",
             "MW, LogP, TPSA and H-bond counts computed from the molecular graph. A molecular weight "
             "is a physical constant, not the average of its spreadsheet neighbours."),
            ("PubChem REST fallback for pKa",
             "Local pKa prediction is unreliable because it depends on aqueous thermodynamics. "
             "SMILES → CID → empirical laboratory value."),
            ("XGBoost surrogate + calibrated noise",
             "Diffusion coefficients imputed by XGBoost, then Gaussian noise at the surrogate's own "
             "MAE (σ = 0.0931) injected — so the network cannot learn to recognise imputed values.")]
    y = 1.46
    for t, b in left:
        rect(s, 0.58, y, 6.05, 1.24, fill=WHITE, line_color=LINE)
        rect(s, 0.58, y, 0.05, 1.24, fill=BLUE)
        txt(s, t, 0.80, y + 0.14, 5.6, 0.3, 12, NAVY, True)
        txt(s, b, 0.80, y + 0.46, 5.6, 0.7, 10, INK, spacing=1.16)
        y += 1.32
    right = [("Steric Hindrance Ratio — physics injection",
              "S_h = r_contaminant / r_pore. When S_h > 1 the molecule cannot pass. The conceptual "
              "seed of the entire later physics programme."),
             ("Zone-balanced Huber loss",
              "make_zone_labels + make_zone_sample_weights + BalancedZoneHuberLoss. Metrics are "
              "reported per zone, so a low-zone failure cannot hide behind an aggregate score."),
             ("Tandem Shifting Patience early stopping",
              "Standard early stopping killed training because ReduceLROnPlateau takes ever-smaller "
              "steps. Patience now resets on improvement over the previous epoch, not the all-time best.")]
    y = 1.46
    for t, b in right:
        rect(s, 6.88, y, 5.87, 1.24, fill=WHITE, line_color=LINE)
        rect(s, 6.88, y, 0.05, 1.24, fill=TEAL)
        txt(s, t, 7.10, y + 0.14, 5.4, 0.3, 12, NAVY, True)
        txt(s, b, 7.10, y + 0.46, 5.4, 0.7, 10, INK, spacing=1.16)
        y += 1.32
    rect(s, 0.58, 5.44, 12.17, 1.22, fill=PALE)
    rect(s, 0.58, 5.44, 0.055, 1.22, fill=NAVY)
    txt(s, "THE ARCHITECTURE  —  every column becomes a token", 0.85, 5.56, 6.0, 0.26,
        10, TEAL, True)
    txt(s, "Each scalar feature is projected to d_model = 32 and passed through nn.TransformerEncoderLayer "
           "with QKV self-attention. Dense MLPs mix all columns indiscriminately with static weights; "
           "self-attention lets the network attend to Molecule Charge only when Membrane Zeta Potential is "
           "strongly negative — a learned, conditional analogue of electrostatic repulsion.",
        0.85, 5.84, 8.3, 0.74, 10.5, INK, spacing=1.18)
    txt(s, "Optuna TPE over width, heads,\nlayers, LR and dropout, bound to a\npersistent SQLite study so a\n"
           "crashed run resumes with memory.", 9.45, 5.60, 3.2, 0.9, 9.5, MUTED, spacing=1.2)

    # 13 — physics engine overview
    s = page(prs, "Architecture 2: the first-principles RO/NF transport engine",
             "OmniMembraneSimulator — 1,898 lines, 24 learnable parameters, everything else a fixed structural constant.",
             "Implementation: src/simulate_removal.py.  Equation sheet: docs/Engine_Equations_Calibrated.md.")
    chain = [("PART 1–2", "Descriptors and transport properties",
              "Volume-equivalent Stokes radius · hydration shell · Stokes–Einstein diffusivity ·\n"
              "Wilke–Chang cross-check · piecewise temperature correction factor", BLUE),
             ("PART 3–5", "Geometry, orientation and hindrance",
              "Volume-conserving ellipsoid · 32-point Boltzmann solid-angle quadrature ·\n"
              "rotational Péclet / Jeffery-orbit alignment · Renkin and Bungay–Brenner K_d, K_c", BLUE),
             ("PART 6–8", "Partition and reflection",
              "Born dielectric exclusion (ε_pore 30.6 vs bulk 80) · Donnan co-ion exclusion from ζ ·\n"
              "Φ_total = Φ_orient · Φ_diel · Φ_Donnan  →  σ = clamp(1 − K_c Φ_total, 0, 1)", TEAL),
             ("PART 9–11", "Hydrodynamics, flux loop, permeability",
              "Re/Sc/Sh correlations · CP = exp(J_w/k) · Pitzer-lite osmotic non-ideality ·\n"
              "under-relaxed Picard flux loop · hindered pore diffusion + solution–diffusion", TEAL),
             ("PART 12–14", "Rejection, bypass, module and calibration",
              "Spiegler–Kedem–Katchalsky · hydrophobic permeation bypass · 10-node plug-flow\n"
              "mass balance with Darcy–Weisbach drop · global leakage calibration", GREEN)]
    y = 1.46
    for tag, title, body, col in chain:
        rect(s, 0.58, y, 8.55, 1.02, fill=WHITE, line_color=LINE)
        rect(s, 0.58, y, 0.05, 1.02, fill=col)
        txt(s, tag, 0.80, y + 0.16, 1.2, 0.24, 9.5, col, True)
        txt(s, title, 2.05, y + 0.14, 6.9, 0.28, 12, NAVY, True)
        txt(s, body, 2.05, y + 0.44, 6.9, 0.5, 9.5, INK, spacing=1.15)
        y += 1.10
    card(s, 9.40, 1.46, 3.35, 2.12, GOLD, "BASELINE PERFORMANCE", "",
         "Nature full input, 1,501 rows\n   MAE 14.1   ·   R² 0.172\n\n"
         "Nature core per-row\n   MAE 13.92  ·   R² 0.212\n\n"
         "Radjenović external, 16 rows\n   MAE 15.2   ·   R² −0.216")
    card(s, 9.40, 3.72, 3.35, 1.34, RED, "THE DIAGNOSTIC PARAMETER",
         "reject_gain = 0.4400",
         "A very strong global leakage correction. A calibration constant doing this much work "
         "is a symptom, not a solution.")
    card(s, 9.40, 5.20, 3.35, 1.42, RED, "THE PARAMETER THAT NEVER FIRED",
         "hydro_gain = 0.00",
         "A fully implemented, physically coupled hydrophobic bypass — multiplied by zero for "
         "the entire life of the legacy engine.")

    # 14 — key equations
    s = page(prs, "The equation core: orientation, partition and rejection",
             "The most physically sophisticated component — and the exact place where the failure originates.",
             "Source: docs/Engine_Equations_Calibrated.md PART 4, 6–8, 12.")
    txt(s, "ORIENTATIONAL PARTITION  (32-point Boltzmann quadrature)", 0.58, 1.44, 6.0,
        0.26, 10, TEAL, True)
    eq_image(s, 0.58, 1.74, 6.05, 2.02,
             [r"$\dot{\gamma} = 8u/d_h \qquad D_{rot} = k_B T / (8\pi\mu b^3)$",
              r"$Pe_{rot} = \dot{\gamma}/D_{rot}$",
              r"$\alpha = g_{align}\,\ln(1+Pe_{rot})\,(1-0.5\,P_{creep})$",
              r"$r_{eff}(\theta) = \sqrt{(b\cos\theta)^2+(a\sin\theta)^2}$",
              r"$\Phi_{st} = \left(1-r_{eff}/r_{p,eff}\right)^{steric\_exp}$",
              r"$w(\theta) = e^{-\alpha\sin^2\theta}\sin\theta$",
              r"$\Phi_{orient} = \Sigma\,[\Phi_{st}\,w]\;/\;\Sigma\,[w]$"], fontsize=14)
    txt(s, "Shear flow preferentially orients elongated molecules along the flow axis, reducing their "
           "effective blocking radius. Genuine transport physics — but still a rigid-ellipsoid assumption, "
           "which is why flexible polyols such as xylitol fail.",
        0.58, 3.86, 6.05, 0.62, 10, MUTED, italic=True, spacing=1.18)

    txt(s, "PARTITION, REFLECTION AND REJECTION", 6.88, 1.44, 6.0, 0.26, 10, TEAL, True)
    eq_image(s, 6.88, 1.74, 5.87, 2.02,
             [r"$\Delta W_{Born} = \dfrac{z_{eff}^2 e^2}{8\pi\varepsilon_0 r_s}"
              r"\left(\dfrac{1}{\varepsilon_{pore}}-\dfrac{1}{\varepsilon_{bulk}}\right)$",
              r"$\Phi_{diel} = e^{-\Delta W_{Born}/k_B T}$",
              r"$\rho = s_{Donnan}\,|X_d|\,/\,2C$",
              r"$\Phi_{Donnan} = \left(\sqrt{\rho^2+1}-\rho\right)^{|z|}$",
              r"$\Phi_{total} = \Phi_{orient}\,\Phi_{diel}\,\Phi_{Donnan}$",
              r"$\sigma = \mathrm{clamp}(1-K_c\Phi_{total},\,0,\,1)$"], fontsize=14)
    txt(s, "SPIEGLER–KEDEM–KATCHALSKY", 6.88, 3.86, 6.0, 0.26, 10, TEAL, True)
    eq_image(s, 6.88, 4.16, 5.87, 1.16,
             [r"$F = e^{-(1-\sigma)J_w/P_s}$",
              r"$R_{real} = \dfrac{\sigma(1-F)}{1-\sigma F}$",
              r"$R_{obs} = \dfrac{R_{real}}{R_{real}+(1-R_{real})\,CP}$"], fontsize=15.5)

    rect(s, 0.58, 4.62, 6.05, 1.98, fill=ROSE, line_color=RED)
    txt(s, "WHERE THE CATASTROPHE ORIGINATES", 0.82, 4.78, 5.4, 0.26, 10, RED, True)
    txt(s, "Because the partition factors multiply, a single near-zero factor drives Φ_total → 0, "
           "hence σ → 1, hence total rejection — independently of every other mechanism in the model.",
        0.82, 5.06, 5.55, 0.7, 11, NAVY, True, spacing=1.16)
    txt(s, "Median steric partition in the failure cohort:  0.000556.\n"
           "Median Donnan partition:  1.000000.\n"
           "The pore is already closed before electrostatics is consulted.",
        0.82, 5.80, 5.55, 0.68, 10.5, INK, spacing=1.2)
    card(s, 6.88, 5.44, 5.87, 1.16, GOLD, "THE HYDROPHOBIC BYPASS WAS GENUINELY COUPLED", "",
         "D_i carries the hydration shell; J_w is the converged flux, so higher pressure DILUTES the "
         "bypass; LogP raises both K_m and K_hydro; r_s both creates and relaxes rejection. "
         "Not a bolt-on — and never switched on.")

    # 15 — subsystems
    s = page(prs, "Supporting subsystems: bounds, provenance, and inverse calibration",
             "The infrastructure that makes the modelling claims defensible rather than merely plausible.",
             "Sources: src/parameter_resolution.py; src/inverse_calibration.py; docs/Empirical_Conditions.md.")
    card(s, 0.58, 1.46, 3.92, 2.44, BLUE, "BOUNDED EMPIRICAL CONDITIONS",
         "Three categories of number, finally separated",
         "1. Fundamental constants — fixed forever\n"
         "2. Calibrated rejection parameters — fitted, stored in JSON\n"
         "3. Empirical conditions and correlation assumptions — configurable within declared bounds\n\n"
         "Unknown keys and out-of-range values raise. bounds_policy=\"clip\" enables explicit "
         "sensitivity analysis instead.")
    card(s, 4.71, 1.46, 3.92, 2.44, TEAL, "PROVENANCE-AWARE RESOLUTION",
         "Four tiers, first match wins",
         "1. Explicit measured input\n2. Deterministic physical derivation\n"
         "3. Optional fitted / ML estimator\n4. Bounded theory prior or legacy default\n\n"
         "Every parameter carries bounds, units, provenance tier, confidence, source record, "
         "missingness reason — and whether it MAY ACTIVATE A MECHANISM.")
    card(s, 8.84, 1.46, 3.91, 2.44, GOLD, "BOUNDED INVERSE CALIBRATION",
         "The only component allowed to see the target",
         "Sobol multi-start (256 candidates, 8 starts) → bounded L-BFGS-B → differential evolution "
         "fallback.\n\nReturns near-optimal ranges, boundary hits and identifiability classifications. "
         "Fitting must be at a physically meaningful group level.")
    rect(s, 0.58, 4.04, 12.17, 2.72, fill=ROSE, line_color=RED)
    txt(s, "WHAT THE INVERSE CALIBRATOR FOUND — a formal proof that no parameters would do",
        0.85, 4.20, 9.0, 0.28, 11.5, RED, True)
    txt(s, "NF200 group · 8 rows · one reference · three parameters fitted freely AGAINST THE MEASUREMENTS THEMSELVES",
        0.85, 4.50, 9.0, 0.26, 10, MUTED, True)
    eqbox(s, 0.85, 4.82, 6.2, 1.10,
          ["predictions = [75.73, 76.20, 76.52, 76.66,",
           "               76.70, 76.72, 76.73, 76.73]",
           "MAE = 24.72     classification =",
           "      \"equation_structure_failure\""], 10.5, fill=WHITE, color=RED)
    txt(s, "Eight different experimental rows. Three parameters fitted with the answer in hand. "
           "The model returns essentially the same number eight times — a 1.0-point spread — "
           "with a 24.72-point MAE.",
        7.30, 4.82, 5.2, 0.8, 11, NAVY, True, spacing=1.16)
    txt(s, "Both defect_fraction and pore_scale hit their bounds. All three parameters classified "
           "\"undetermined\". Near-optimal ranges collapsed to single points.\n\n"
           "The problem was never a missing parameter value. The equation STRUCTURE was the constraint. "
           "This single result justified the complete rewrite.",
        7.30, 5.70, 5.2, 1.00, 10, INK, spacing=1.18)
    txt(s, "MAE after free fitting:", 0.85, 6.10, 2.6, 0.26, 10, MUTED, True)
    txt(s, "24.72 pp", 3.30, 6.02, 2.0, 0.42, 22, RED, True)

    # 16 — residual hybrid
    s = page(prs, "Architecture 3: the situation-aware residual hybrid",
             "Physics baseline plus a small gradient-boosting model that predicts only the remaining error. It worked numerically and failed philosophically.",
             "Implementation: src/hybrid_rejection.py; scripts/train_hybrid_residual.py.")
    eq_image(s, 0.58, 1.46, 6.05, 0.86,
             [r"$e = R_{observed} - R_{physics}$",
              r"$R_{hybrid} = \mathrm{clip}(R_{physics} + gate \cdot \hat{e},\ 0,\ 100)$"], fontsize=17)
    rows = [["Evaluation", "Physics", "Hybrid"],
            ["Holdout MAE (158 rows)", "29.29", "12.76"],
            ["Holdout RMSE", "43.99", "20.65"],
            ["Holdout bias", "+29.29", "+7.70"],
            ["Holdout R²", "−0.791", "0.606"],
            ["Within ±20 pp", "59.49%", "78.48%"],
            ["Radjenović external MAE", "15.79", "13.46"]]
    table(s, 0.58, 2.50, 6.05, rows, col_w=[2.8, 1.2, 1.2], bold_rows=(1,))
    txt(s, "BAND-STRATIFIED CORRECTION", 6.88, 1.44, 5.0, 0.26, 10, TEAL, True)
    rows2 = [["Actual band", "n", "Physics", "Hybrid", "Change"],
             ["0–20%", "25", "90.72", "36.59", "−54.13"],
             ["20–40%", "9", "71.46", "22.51", "−48.95"],
             ["40–60%", "12", "52.40", "19.55", "−32.84"],
             ["60–80%", "18", "27.19", "14.34", "−12.84"],
             ["80–100%", "94", "6.36", "4.31", "−2.05"]]
    table(s, 6.88, 1.74, 5.87, rows2, col_w=[1.4, .6, 1.0, 1.0, 1.0], bold_rows=(1,))
    rect(s, 6.88, 3.72, 5.87, 1.10, fill=ROSE, line_color=RED)
    txt(s, "A residual model that must apply a −54-point correction is not correcting a model; "
           "it is replacing one.", 7.12, 3.88, 5.4, 0.5, 12, NAVY, True, spacing=1.14)
    txt(s, "Physics bias equalled physics MAE exactly — every failing row was overpredicted.",
        7.12, 4.42, 5.4, 0.3, 10, RED)
    card(s, 0.58, 4.86, 6.05, 1.74, GOLD, "THE GATE THAT COULD NOT BE FITTED", "",
         "The validation cohort contained ZERO rows in the 0–40%, 40–60% and 60–80% "
         "physics-predicted bands. Every validation row's physics prediction landed in 80–100%. "
         "Only one regime gate could be estimated (0.95).\n\n"
         "This is a direct measurement of the saturation problem: the engine essentially never "
         "predicted anything below 80%.")
    card(s, 6.88, 4.98, 5.87, 1.62, RED, "WHY IT WAS REJECTED", "",
         "It can move a prediction from 100% to 45% without answering the only question that "
         "matters for an engineering model: WHICH MECHANISM WAS WRONG?\n\n"
         "Worse, the merged variant's validation sweep monotonically preferred gate floor = 1.0 — "
         "never attenuate. When the physics is this biased, validation always rewards more ML.")

    # ================================================================ MOVEMENT III
    section(prs, "III", "The autopsies",
            "Why each architecture failed — mechanism by mechanism, with the evidence.")

    # 17 — saturation
    s = page(prs, "Autopsy I: the saturation catastrophe",
             "On 34 large-error holdout rows, raw physics has 72.63 pp MAE and 72.63 pp bias — every single row overpredicted.",
             "Script: scripts/trace_equation_failures.py → results/equation_failure_trace.json.")
    ms = [("34", "Large-error rows", "of 158 holdout rows", RED),
          ("19", "Unique molecules", "generating all 34 errors", RED),
          ("32 / 2", "Over / under", "predictions", GOLD),
          ("72.63", "Physics MAE = bias", "all rows overpredicted", RED)]
    x = 0.58
    for v, l, n, col in ms:
        metric(s, x, 1.46, 2.94, 1.28, v, l, n, accent=col, fill=ROSE, vsize=25)
        x += 3.08
    s.shapes.add_picture(str(c_shap), Inches(0.58), Inches(2.94), width=Inches(6.4))
    txt(s, "INTERACTION-AWARE SHAPLEY ATTRIBUTION", 0.58, 2.80, 6.0, 0.24, 9.5, TEAL, True)
    txt(s, "All 2⁴ = 16 mechanism on/off combinations evaluated per row, distributing interaction "
           "effects fairly. One-at-a-time ablation is invalid on a multiplicative graph.",
        0.58, 5.96, 6.4, 0.5, 10, MUTED, italic=True, spacing=1.18)
    rows = [["Median partition factor", "Value", "Interpretation"],
            ["Steric / orientation", "0.000556", "Nearly no entry into the pore"],
            ["Donnan", "1.000000", "Usually no extra exclusion"],
            ["Dielectric", "0.899318", "Mild typical exclusion"],
            ["Dehydration", "1.000000", "Inactive except polyols/parabens"]]
    table(s, 7.20, 2.94, 5.55, rows, col_w=[1.8, 1.0, 2.6],
          align=["l", "r", "l"], bold_rows=(1,), row_h=0.30)
    rect(s, 7.20, 4.66, 5.55, 1.78, fill=NAVY)
    txt(s, "THE AGGREGATE PROOF", 7.45, 4.78, 4.0, 0.26, 10, TEAL, True)
    txt(s, "27.65%", 7.45, 5.06, 2.2, 0.52, 28, GOLD, True)
    txt(s, "mean physics rejection\nwith all four barriers removed", 9.70, 5.10, 2.8, 0.5,
        10, WHITE, True, spacing=1.14)
    txt(s, "27.35%", 7.45, 5.68, 2.2, 0.52, 28, TEAL, True)
    txt(s, "mean MEASURED rejection\nin the same cohort", 9.70, 5.72, 2.8, 0.5, 10,
        WHITE, True, spacing=1.14)
    txt(s, "An aggregate diagnostic, not a licence to remove physics. It proves the present barrier graph "
           "supplies essentially all of the positive bias.",
        7.20, 6.54, 5.55, 0.4, 9.5, MUTED, italic=True, spacing=1.16)

    # 18 — four defects
    s = page(prs, "Autopsy I: the four verified equation defects",
             "Each one independently confirmed by counterfactual sweep or dimensional analysis.",
             "Source: docs/Equation_Error_Flow_and_Gated_Refinement.md §5.")
    d1 = [("01", "Near-unity reflection erases parallel solution–diffusion", RED,
           "if P_s_dynamic <= 1e-15 or sigma >= 0.9999:\n    R_pore = 1.0",
           "The branch ignores P_SD entirely, though the code calls it a parallel dense-polymer "
           "pathway. PROOF: a tenfold polymer-permeability multiplier produces NO aggregate change."),
          ("02", "Hydrophobic bypass is defined but disabled", RED,
           "hydro_gain = 0.0",
           "The pathway never alters rejection. flag_steric_breakdown fires — and becomes only an "
           "ML feature. Counterfactual gain 0.001 improves failed-row MAE by 23.51 points, best for "
           "23 of 34 rows."),
          ("03", "LSER size ratio unit error", GOLD,
           "size_ratio = r_s / (r_p * 1e-9)   # both already in metres",
           "Makes the apparent size ratio ~10⁹ too large; the exponential size weight collapses to "
           "zero. Hits exactly the failing molecules: parabens, phenacetine, bisphenol A, linuron."),
          ("04", "Defect bounds cannot explain very low rejection alone", GOLD,
           "non-selective fraction bounded at 0.20",
           "A 20% defect fraction improves failed-row MAE by 13.81 points, but a baseline near 100% "
           "generally remains near 80%. It cannot reproduce 1–20% measurements by itself.")]
    y = 1.46
    for n, t, col, code, body in d1:
        rect(s, 0.58, y, 8.35, 1.24, fill=WHITE, line_color=LINE)
        rect(s, 0.58, y, 0.05, 1.24, fill=col)
        txt(s, n, 0.80, y + 0.16, 0.5, 0.26, 11, col, True)
        txt(s, t, 1.32, y + 0.14, 7.4, 0.28, 12, NAVY, True)
        eqbox(s, 1.32, y + 0.44, 3.35, 0.66, code.split("\n"), 8.5, fill=GREY)
        txt(s, body, 4.85, y + 0.44, 3.9, 0.72, 9, INK, spacing=1.14)
        y += 1.32
    txt(s, "COUNTERFACTUAL SWEEP", 9.18, 1.44, 4.0, 0.24, 9.5, TEAL, True)
    rows = [["Counterfactual", "MAE", "Δ"],
            ["Current physics", "72.63", "—"],
            ["hydro_gain 1e−5", "71.69", "0.95"],
            ["hydro_gain 1e−4", "65.35", "7.29"],
            ["hydro_gain 1e−3", "49.12", "23.51"],
            ["Defect 0.20", "58.82", "13.81"],
            ["Donnan → 10%", "72.63", "0.003"],
            ["Pore scale 1.50", "71.82", "0.81"]]
    table(s, 9.18, 1.74, 3.57, rows, col_w=[1.8, .9, .9], row_h=0.28, fsize=9.5,
          bold_rows=(4,))
    card(s, 9.18, 4.14, 3.57, 1.24, RED, "THE MASKING PROOF", "",
         "Reducing an entire electrostatic mechanism by 90% changes the answer by "
         "three thousandths of a point. Not unimportant — masked.")
    card(s, 9.18, 5.54, 3.57, 1.24, GOLD, "SENSITIVITY TESTS, NOT PARAMETERS", "",
         "The counterfactual gains are diagnostic sweeps. None is a validated production "
         "value and none was promoted without molecule-disjoint fitting.")

    # 19 — flags are not gates
    s = page(prs, "Autopsy II: a diagnostic flag is not a mechanism gate",
             "The fifth and deepest defect — gate incompleteness and poor wiring. This is the conceptual heart of the project.",
             "Source: docs/Equation_Error_Flow_and_Gated_Refinement.md §5.7, §8.")
    rect(s, 0.58, 1.46, 5.95, 1.62, fill=ROSE, line_color=RED)
    txt(s, "A DIAGNOSTIC FLAG records a condition", 0.82, 1.62, 5.4, 0.26, 11, RED, True)
    eqbox(s, 0.82, 1.94, 5.45, 0.52, ["flag_steric_breakdown = 1.0"], 12, fill=WHITE, color=RED)
    txt(s, "…and is then consumed only as a machine-learning feature. The physics remains saturated "
           "after detecting its own invalid regime.", 0.82, 2.56, 5.45, 0.42, 10, INK, spacing=1.16)
    rect(s, 6.80, 1.46, 5.95, 1.62, fill=MINT, line_color=GREEN)
    txt(s, "A FUNCTIONAL GATE controls a declared consumer", 7.04, 1.62, 5.4, 0.26, 11,
        GREEN, True)
    eq_image(s, 7.04, 1.94, 5.45, 0.66,
             [r"$gate_{hydro} = A \cdot C_{input} \cdot C_{domain}$",
              r"$J_{hydro} = gate_{hydro} \cdot J_{hydrophobic}(state)$"],
             fontsize=14, fill=WHITE, color=GREEN)
    txt(s, "If no downstream consumer changes, the item is observability metadata — not physics.",
        7.04, 2.68, 5.45, 0.3, 10.5, NAVY, True)
    txt(s, "THE FOUR FAILURE TYPES", 0.58, 3.26, 5.0, 0.26, 10, TEAL, True)
    ft = [("1", "Detection without intervention", "A failure condition is recognised but does not alter physics"),
          ("2", "Activation without circulation", "A mechanism is computed but overwritten or short-circuited downstream"),
          ("3", "Activation without evidence", "A mechanism runs from weak proxies or defaults with no confidence attenuation"),
          ("4", "Missing mechanism arbitration", "Competing or parallel mechanisms have no central rule controlling coexistence")]
    y = 3.58
    for n, t, d in ft:
        rect(s, 0.58, y, 6.05, 0.72, fill=WHITE, line_color=LINE)
        txt(s, n, 0.78, y + 0.20, 0.3, 0.3, 14, RED, True)
        txt(s, t, 1.18, y + 0.10, 4.9, 0.26, 11, NAVY, True)
        txt(s, d, 1.18, y + 0.38, 5.2, 0.3, 9.5, INK)
        y += 0.80
    txt(s, "THE GATE-CIRCULATION INVARIANT", 6.88, 3.26, 5.0, 0.26, 10, TEAL, True)
    eq_image(s, 6.88, 3.58, 5.87, 1.12,
             [r"$J_{s,i}^{applied} = g_i \cdot c_i \cdot d_i \cdot J_{s,i}^{raw}$",
              "",
              r"$J_{s,total} = \Sigma_i\ J_{s,i}^{applied}$"], fontsize=17)
    bullets(s, ["Changing a gate must change ONLY its declared contribution and downstream totals",
                "A gate that changes no value is ineffective",
                "A gate that changes undeclared mechanisms is improperly wired"],
            6.88, 4.86, 5.87, 1.0, 10.5, lh=0.26, gap=0.04)
    rect(s, 6.88, 5.84, 5.87, 0.80, fill=AMBER)
    rect(s, 6.88, 5.84, 0.05, 0.80, fill=GOLD)
    txt(s, "Every gate must declare: inputs and units, provenance requirements, applicability and "
           "confidence equations, calibrated domain, controlled flux, fallback behaviour, warnings and tests.",
        7.12, 6.00, 5.4, 0.5, 10, NAVY, True, spacing=1.16)

    # 20 — missing gates
    s = page(prs, "Autopsy II: thirteen gates malfunctioned, twenty were absent",
             "Eight of the missing gates are critical. Two of them cause the entire 72.63-point failure.",
             "Source: docs/Equation_Error_Flow_and_Gated_Refinement.md §5.7 tables.")
    txt(s, "EXISTING GATES THAT DID NOT FUNCTION", 0.58, 1.44, 5.5, 0.26, 10, RED, True)
    rows = [["Gate", "Actual problem"],
            ["flag_steric_breakdown", "Becomes an ML feature only"],
            ["hydro_gain > 0", "Gain is 0.0 — bypass always inactive"],
            ["sigma >= 0.9999", "Forces rejection to 1 and erases parallel P_SD"],
            ["Debye-length Donnan flag", "Ionic strength inferred from trace feed concentration"],
            ["Co-ion sign test", "Incorrect provenance silently disables electrostatics"],
            ["Wenzel gate", "Hydrophilic surfaces treated as automatically active"],
            ["XDLVO threshold", "Hard threshold with uncertain surface-energy inputs"],
            ["Plasticization condition", "No polymer identity, activity or time"],
            ["Sorption breakthrough", "Missing time treated as known steady state"],
            ["LSER completeness", "Does not guard size units or membrane domain"],
            ["Defect fraction presence", "Becomes a generic fitting knob"],
            ["Residual domain gate", "Operates AFTER saturated physics"]]
    table(s, 0.58, 1.74, 6.05, rows, col_w=[2.1, 4.0], align=["l", "l"], row_h=0.275,
          fsize=9.5, head_size=9.5, header_fill=RED, bold_rows=(1, 2, 3))
    txt(s, "NECESSARY GATES THAT WERE ENTIRELY ABSENT", 6.88, 1.44, 5.5, 0.26, 10, TEAL, True)
    rows2 = [["Missing gate", "Severity"],
             ["Chemical identity", "CRITICAL"],
             ["Unit integrity", "CRITICAL"],
             ["Membrane regime", "CRITICAL"],
             ["Steric-saturation escape", "CRITICAL"],
             ["Independent solution–diffusion", "CRITICAL"],
             ["Charge mode", "CRITICAL"],
             ["Calibration domain", "CRITICAL"],
             ["Equation-structure failure", "CRITICAL"],
             ["Parameter provenance · Steric validity", "High"],
             ["Hydrophobic partition · Plasticization", "High"],
             ["Zwitterion · Dehydration validity", "High"],
             ["Sorption stage · Fouling regime · Defect", "High"],
             ["Dielectric / precipitation confidence", "Medium–high"]]
    table(s, 6.88, 1.74, 5.87, rows2, col_w=[4.2, 1.5], align=["l", "c"], row_h=0.255,
          fsize=9.5, head_size=9.5, header_fill=TEAL, bold_rows=(4, 5))
    rect(s, 0.58, 5.62, 12.17, 1.06, fill=NAVY)
    txt(s, "The two highlighted critical gates — steric-saturation escape and independent "
           "solution–diffusion — are the direct cause of the 72.63-point failure-cohort MAE.",
        0.90, 5.78, 11.4, 0.36, 12.5, WHITE, True)
    txt(s, "Saturation guard:   steric_saturation = phi_steric < 1e-4   ·   reflection_saturation = sigma > 0.9999   ·   "
           "prediction_saturation = R > 99.5   ·   parameter_insensitivity = max sweep delta < 2 pp",
        0.90, 6.18, 11.4, 0.3, 9.5, TEAL)
    txt(s, "If two or more hold →  equation_status = \"structure_limited\"  and independent bypass pathways must be evaluated.",
        0.90, 6.42, 11.4, 0.3, 9.5, RGBColor(0xB8, 0xCD, 0xDC))

    # ================================================================ back to II/IV
    # 21 — gated architecture
    s = page(prs, "Architecture 4: the independent condition-gated simulator",
             "Rebuilt from scratch. Six invariants, each a direct negation of a diagnosed failure.",
             "Implementation: src/gated_hybrid_simulator.py (897 lines). The new runtime never imports the old simulator.")
    eqbox(s, 0.58, 1.46, 5.45, 2.92,
          ["SMILES + operating conditions",
           "  -> identity and unit guards",
           "  -> descriptors + charge/logD resolution",
           "  -> raw pore: scaled -> compacted -> swollen",
           "  -> steric, Donnan, dielectric, dehydration",
           "  -> pore + solution-diffusion + hydrophobic",
           "       + defect passages    (INDEPENDENT)",
           "  -> bounded total passage",
           "  -> time-gated sorption -> physics rejection",
           "  -> OOD x input-confidence x structure gate",
           "  -> bounded correction",
           "  == final hybrid rejection"], 9)
    txt(s, "GATE SEMANTICS", 0.58, 4.50, 3.0, 0.24, 9.5, TEAL, True)
    eq_image(s, 0.58, 4.74, 5.45, 0.46,
             [r"$g_m = A_m \cdot C_m \cdot D_m\,,\qquad 0 \leq g_m \leq 1$"], fontsize=17)
    txt(s, ["A = applicability:  is the mechanism physically relevant here?",
            "C = input confidence:  are the required values adequate?",
            "D = domain confidence:  is the equation inside its calibrated domain?"],
        0.58, 5.30, 5.45, 0.70, 9.5, INK, spacing=1.2)

    txt(s, "THE SIX INVARIANTS", 6.28, 1.44, 5.0, 0.24, 9.5, TEAL, True)
    inv = [("Typed, auditable state", "generic pore and charge values silently reused"),
           ("Sequential pore updates in fixed order", "ambiguous ordering of scale / compaction / swelling"),
           ("Every mechanism carries A x C x D", "flags that control nothing"),
           ("Passages evaluated independently, combined once", "sigma >= 0.9999 erasing parallel paths"),
           ("Identity mismatches quarantined before fitting", "Bromoform / benzyl-alcohol contamination"),
           ("Effective charge never speciated twice", "double Henderson–Hasselbalch speciation")]
    y = 1.74
    for t, neg in inv:
        rect(s, 6.28, y, 6.47, 0.66, fill=WHITE, line_color=LINE)
        rect(s, 6.28, y, 0.045, 0.66, fill=GREEN)
        txt(s, t, 6.50, y + 0.08, 6.0, 0.26, 11, NAVY, True)
        txt(s, "negates:  " + neg, 6.50, y + 0.35, 6.1, 0.24, 9, RED)
        y += 0.72
    rect(s, 0.58, 6.06, 12.17, 0.84, fill=MINT, line_color=GREEN)
    txt(s, "THE LOAD-BEARING INVARIANT", 0.85, 6.16, 4.0, 0.24, 9.5, GREEN, True)
    txt(s, "A steric saturation flag cannot set solution-diffusion or defect passage to zero; "
           "a low-confidence mechanism is attenuated, never dropped.",
        0.85, 6.42, 11.6, 0.34, 12.5, NAVY, True)

    # 22 — gate registry + V1/V2 results
    s = page(prs, "The gate registry and the V1 → V2 progression",
             "Ten mechanism gates with declared activation conditions and missing-input behaviour; V2 wired every remaining dataset field.",
             "Sources: docs/Independent_Gated_Hybrid_Simulator.md; docs/Independent_Gated_Hybrid_V2_Parameter_Wiring.md.")
    rows = [["Gate", "Activating condition", "Missing-input behaviour"],
            ["Plasticization", "neutral fraction + high LogD", "LogD→LogP at lower confidence"],
            ["Steric", "valid geometry, pore regime", "estimate cross-section from volume"],
            ["Donnan", "non-zero charge + layer overlap", "infer low-confidence zeta / ionic strength"],
            ["Dielectric", "charged or strongly polar", "attenuated descriptor estimate"],
            ["Dehydration", "hydrated solute under confinement", "attenuated geometry estimate"],
            ["Pore transport", "aqueous selective path", "geometry confidence controls contribution"],
            ["Solution diffusion", "dense RO strongest, NF weaker", "REMAINS ACTIVE under steric saturation"],
            ["Hydrophobic partition", "neutral and hydrophobic solute", "LogP fallback lowers confidence"],
            ["Defect transport", "membrane-regime prior", "deliberately low without row evidence"],
            ["Sorption", "hydrophobicity + measurement time", "no time correction if time absent"]]
    table(s, 0.58, 1.46, 7.75, rows, col_w=[1.8, 2.5, 3.2], align=["l", "l", "l"],
          row_h=0.283, fsize=9.5, head_size=9.5, bold_rows=(7,))
    txt(s, "V1 → V2: THE HIGH-REJECTION FIX", 8.58, 1.44, 4.2, 0.26, 10, TEAL, True)
    rows2 = [["Metric", "V1", "V2"],
             ["Holdout physics MAE", "15.69", "13.20"],
             ["80–100% physics MAE", "13.24", "7.64"],
             ["External physics MAE", "15.33", "13.80"],
             ["Holdout hybrid MAE", "11.71", "12.68"]]
    table(s, 8.58, 1.74, 4.17, rows2, col_w=[2.2, .9, .9], row_h=0.30, fsize=10,
          bold_rows=(2,))
    metric(s, 8.58, 3.34, 4.17, 1.00, "−5.60", "MAE points in the 80–100% band",
           "the largest physics improvement in the project", accent=GREEN, fill=MINT,
           vsize=26)
    card(s, 8.58, 4.50, 4.17, 1.06, TEAL, "HIGH-REJECTION CONSENSUS GATE", "",
         "E = 0.38 E_s + 0.27 E_D + 0.14 E_ε + 0.21 E_h.  Requires threshold 0.6818, "
         "multi-mechanism support, agreement AND input confidence.")
    card(s, 8.58, 5.68, 4.17, 1.06, GOLD, "MECHANISM CLASH GATE", "",
         "108 of 369 holdout rows marked mechanism_conflict. The count is deliberately visible — "
         "it identifies where more measurement is needed.")
    card(s, 0.58, 4.70, 7.75, 2.24, BLUE, "V2 ADDITIONS THAT MATTERED",
         "Contact angle, membrane registry and the completeness guard",
         "•  Contact angle H_m = sigmoid((θ−55)/10) drives FOUR states: pore wetting (scale 0.0508), "
         "polymer/solute affinity (0.7409), hydrophobic passage, sorption applicability\n"
         "•  Exact-membrane registry: median passage-logit offset per membrane from TRAINING ROWS "
         "ONLY, shrunk by confidence n/(n+18) — NF90 −1.109 (n=189), NTR7450 +1.144 (n=30), "
         "AK +2.306 (n=5, only 21.7% applied)\n"
         "•  Completeness guard G = exp(−0.30 Σcost) sits OUTSIDE the tunable residual floor, so "
         "model selection cannot silently disable it — cut unguarded external hybrid MAE from "
         "18.86 to 15.81")

    # 23 — coupled V3
    s = page(prs, "Architecture 4 final form: coupled physics–ML (V3)",
             "Machine learning no longer predicts a residual. It predicts bounded modifiers for 13 named physical parameters, and the full graph reruns.",
             "Implementation: src/gated_hybrid_simulator.py CoupledPhysicsHybrid; scripts/train_coupled_gated_hybrid.py.")
    rect(s, 0.58, 1.46, 12.17, 0.72, fill=NAVY)
    txt(s, "no_additive_residual = true        prediction = coupled_physics_prediction = final physics_prediction",
        0.90, 1.64, 11.5, 0.4, 13, TEAL, True)
    txt(s, "THE COUPLED LOOP", 0.58, 2.34, 4.0, 0.24, 9.5, TEAL, True)
    eqbox(s, 0.58, 2.60, 5.15, 2.66,
          ["validated inputs",
           "   -> base gated equation evaluation",
           "        |",
           "   descriptors, gates, passage values",
           "        |",
           "   ML parameter-modifier model",
           "        |",
           "   OOD x completeness x clash x structure",
           "        |",
           "   bounded parameter overrides",
           "        |",
           "   FULL EQUATION GRAPH RERUN",
           "        |",
           "   one coupled physics prediction"], 8.5)
    txt(s, "There is NO path from ML directly to final rejection. Every learned change must travel "
           "through a named equation parameter.", 0.58, 5.36, 5.15, 0.5, 10.5, NAVY, True,
        spacing=1.16)
    txt(s, "SENSITIVITY-DERIVED TARGETS  —  the methodological core", 5.98, 2.34, 6.0,
        0.24, 9.5, TEAL, True)
    eq_image(s, 5.98, 2.60, 6.77, 1.46,
             [r"$S_j = \dfrac{\partial R}{\partial(\log\theta_j)}$   (bounded $\pm$ perturbation, $\varepsilon=0.08$)",
              r"$e = R_{observed} - R_{base} \qquad \delta = \dfrac{e\,W\,S}{S^TWS+\lambda}$   (minimum-movement solution)",
              "",
              r"$\theta_{j,row} = \mathrm{bound}_j\left[\theta_{j,base}\cdot e^{\,G_{couple}\,s\,\delta_j}\right]$"],
             fontsize=14)
    bullets(s, ["Parameters with no local effect receive NO target movement",
                "Correction is distributed by actual equation sensitivity, not by fit convenience",
                "The model CANNOT learn an arbitrary final rejection offset"],
            5.98, 4.20, 6.77, 0.9, 10.5, lh=0.26, gap=0.03)
    txt(s, "COUPLING CONFIDENCE", 5.98, 5.20, 4.0, 0.24, 9.5, TEAL, True)
    eq_image(s, 5.98, 5.46, 6.77, 0.48,
             [r"$G_{couple} = G_{domain}\cdot G_{complete}\cdot G_{clash}\cdot G_{structure}$"],
             fontsize=17)
    metric(s, 5.98, 6.04, 3.30, 0.78, "0.746", "Mean holdout gate", "", accent=TEAL,
           vsize=20, lsize=9.5)
    metric(s, 9.45, 6.04, 3.30, 0.78, "0.285", "Mean external gate", "", accent=GOLD,
           vsize=20, lsize=9.5)
    txt(s, "The lower external gate is by design: external rows omit several physical inputs, so learned "
           "parameter movement stays close to base equations — the system becomes more conservative when it knows less.",
        0.58, 5.94, 5.15, 0.86, 9.5, MUTED, italic=True, spacing=1.2)

    # 24 — what ML learned to move
    s = page(prs, "What the coupled model actually learned to move",
             "Learned movement is dominated by pore geometry and aqueous transport — an order of magnitude above everything else.",
             "Source: results/coupled_gated_hybrid_results.json; docs/Coupled_Physics_Hybrid_V3.md.")
    s.shapes.add_picture(str(c_move), Inches(0.58), Inches(1.52), width=Inches(7.3))
    card(s, 8.20, 1.52, 4.55, 1.86, TEAL, "THIS IS A SCIENTIFIC RESULT",
         "ML is not freely manipulating every mechanism",
         "Pore-diffusion scale (0.3410) and pore scale (0.1952) dominate. Charge, hydration and "
         "defect parameters provide secondary movement. Solution-diffusion and hydrophobic terms "
         "have almost NO local leverage on the fitting errors.")
    card(s, 8.20, 3.50, 4.55, 1.78, GOLD, "THE OPEN QUESTION",
         "Correct irrelevance, or insufficient sensitivity?",
         "If chemistry suggests those mechanisms should matter more, then their EQUATIONS or "
         "PARAMETERISATION need refinement — not larger ML weights.\n\n"
         "The architecture converts a modelling failure into a specific, actionable physics question.")
    rect(s, 8.20, 5.32, 4.55, 1.34, fill=PALE)
    rect(s, 8.20, 5.32, 0.05, 1.34, fill=BLUE)
    txt(s, "REGIME INTERLOCKS", 8.44, 5.44, 3.0, 0.24, 9.5, BLUE, True)
    txt(s, "NF defect movement is disabled for RO rows; RO defect movement is disabled for non-RO rows. "
           "A learned vector cannot move an inapplicable mechanism. Every value must also remain inside "
           "its original physical bound.",
        8.44, 5.70, 4.1, 0.84, 10, INK, spacing=1.16)
    txt(s, "Validation selected Extra Trees multi-output regression, rejection-band-balanced weighting, coupling strength 1.0 "
           "and a log-movement limit of ±1.0 — from 64 candidate configurations on the 293-row validation cohort (MAE 15.34). "
           "A log limit of 1 permits at most an e⁻¹ to e¹ proposal BEFORE the confidence gate and the original physical bounds apply.",
        0.58, 5.74, 7.3, 0.9, 10, MUTED, spacing=1.2)

    # ================================================================ MOVEMENT IV
    section(prs, "IV", "Validation and delivery",
            "How the model was tested against data it had never seen — and how it is served.")

    # 25 — internal protocol
    s = page(prs, "Internal validation: the molecule-disjoint protocol",
             "With 1,501 rows across only 191 structures, a random row split measures interpolation within a molecule, not generalisation.",
             "A canonical molecule appears in exactly one internal cohort. Splitting is on canonical SMILES, not name.")
    rect(s, 0.58, 1.46, 12.17, 0.78, fill=CYAN)
    txt(s, "1,501", 0.90, 1.58, 1.4, 0.5, 22, NAVY, True)
    txt(s, "source rows", 0.90, 2.00, 1.4, 0.24, 9, MUTED)
    arrow(s, 2.45, 1.72, 0.55, 0.26, RED)
    txt(s, "−59", 3.15, 1.58, 1.3, 0.5, 22, RED, True)
    txt(s, "identity conflicts", 3.15, 2.00, 1.5, 0.24, 9, MUTED)
    arrow(s, 4.75, 1.72, 0.55, 0.26, MUTED)
    txt(s, "−0", 5.45, 1.58, 1.0, 0.5, 22, MUTED, True)
    txt(s, "condition conflicts", 5.45, 2.00, 1.6, 0.24, 9, MUTED)
    arrow(s, 7.20, 1.72, 0.55, 0.26, GREEN)
    txt(s, "1,442", 7.90, 1.58, 1.6, 0.5, 22, GREEN, True)
    txt(s, "eligible rows", 7.90, 2.00, 1.6, 0.24, 9, MUTED)
    txt(s, "Identity errors would generate incorrect descriptors\nand corrupt both equations and learned relationships.",
        9.80, 1.62, 2.9, 0.5, 9, INK, spacing=1.18)
    cohorts = [("Training", "780", "108", "54.1%", "Physics calibration and coupled-model fitting", BLUE),
               ("Validation", "293", "36", "20.3%", "Architecture, gate-strength and hyperparameter selection", TEAL),
               ("Untouched holdout", "369", "36", "25.6%", "Final internal generalisation test", GREEN),
               ("External", "16 / 2,449", "—", "—", "Transfer check and stress test — never used in fitting", GOLD)]
    y = 2.44
    for name, rws, mols, share, use, col in cohorts:
        rect(s, 0.58, y, 12.17, 0.80, fill=WHITE, line_color=LINE)
        rect(s, 0.58, y, 0.05, 0.80, fill=col)
        txt(s, name, 0.82, y + 0.14, 2.3, 0.3, 12.5, NAVY, True)
        txt(s, rws, 3.30, y + 0.14, 1.3, 0.3, 14, col, True)
        txt(s, "rows", 3.30, y + 0.46, 1.3, 0.24, 8.5, MUTED)
        txt(s, mols, 4.70, y + 0.14, 1.0, 0.3, 14, col, True)
        txt(s, "molecules", 4.70, y + 0.46, 1.2, 0.24, 8.5, MUTED)
        txt(s, share, 6.05, y + 0.14, 1.0, 0.3, 14, MUTED, True)
        txt(s, use, 7.30, y + 0.26, 5.3, 0.4, 10.5, INK, spacing=1.14)
        y += 0.88
    for bx, bw, col, head, body in (
        (0.58, 6.05, BLUE, "Metric definitions — all in rejection percentage points",
         "e = R_predicted − R_measured  ·  positive = overprediction  ·  every metric is ALSO "
         "reported stratified by measured-rejection band."),
        (6.88, 5.87, RED, "The outstanding methodological gap",
         "No membrane-disjoint and no publication-disjoint validation has been run. The split "
         "prevents molecule leakage but membranes are shared across cohorts."),
    ):
        rect(s, bx, 6.00, bw, 0.88, fill=WHITE, line_color=LINE)
        rect(s, bx, 6.00, 0.05, 0.88, fill=col)
        txt(s, head, bx + 0.22, 6.12, bw - 0.44, 0.26, 11.5, NAVY, True)
        txt(s, body, bx + 0.22, 6.40, bw - 0.44, 0.42, 9.5, INK, spacing=1.15)

    # 26 — external 1
    s = page(prs, "External validation I: a 16-row check, two sources refused",
             "The Radjenović/WATRES cohort is reported because omitting an inconvenient external result would be dishonest.",
             "Sources: datasets/radjenovic_2008_watres.csv; docs/External_Dataset_Validation.md.")
    rows = [["Model", "MAE", "RMSE", "Bias", "R²", "±20 pp"],
            ["Gated physics V1", "15.33", "21.15", "+1.31", "−0.096", "75.0%"],
            ["Gated physics V2", "13.80", "21.26", "+5.26", "−0.107", "81.25%"],
            ["Gated hybrid V1", "15.25", "21.16", "+3.34", "−0.097", "75.0%"],
            ["Gated hybrid V2", "15.81", "20.47", "+0.96", "−0.026", "81.25%"],
            ["Coupled V3", "14.12", "21.05", "+4.63", "−0.086", "81.25%"],
            ["Saved legacy hybrid", "13.37", "20.71", "+7.32", "−0.051", "75.0%"]]
    table(s, 0.58, 1.46, 7.05, rows, col_w=[2.2, .85, .9, .85, .9, .95], bold_rows=(2, 6))
    card(s, 0.58, 3.72, 7.05, 1.24, RED, "WHAT THIS COHORT CANNOT ESTABLISH", "", "")
    bullets(s, ["ALL models have negative R² — none beats the cohort mean",
                "Five of the compounds overlap training chemistry; 12 of 16 rows sit in a single band",
                "Conclusion: a condition-transfer check, NOT a benchmark for model selection"],
            0.78, 4.18, 6.65, 0.56, 9, lh=0.17, gap=0.01, marker="·")
    card(s, 0.58, 5.06, 7.05, 1.24, GREEN, "WHAT IT DID CATCH", "",
         "The unguarded V2 external hybrid MAE was 18.86 before the completeness gate was added, "
         "falling to 15.81 after. Sixteen rows were enough to detect a real regression — and to show "
         "the legacy hybrid's +7.32 positive bias persists on genuinely external conditions.")
    rect(s, 7.88, 1.46, 4.87, 2.34, fill=ROSE, line_color=RED)
    txt(s, "TWO LARGE SOURCES INSPECTED AND REFUSED", 8.12, 1.62, 4.4, 0.4, 10, RED,
        True, spacing=1.1)
    txt(s, "NF-10K  ·  github.com/ignaczgerg/nf10k", 8.12, 2.06, 4.4, 0.26, 10.5, NAVY, True)
    txt(s, "Contains trained models, molecule inputs and model PREDICTIONS — but not the 9,921 "
           "measured training rows.", 8.12, 2.32, 4.4, 0.5, 9.5, INK, spacing=1.16)
    txt(s, "Jeong PFAS archive  ·  Zenodo 13978802", 8.12, 2.88, 4.4, 0.26, 10.5, NAVY, True)
    txt(s, "Notebooks reference AFFF_data_final_20240308.xlsx, which is absent from the archive.",
        8.12, 3.14, 4.4, 0.5, 9.5, INK, spacing=1.16)
    rect(s, 7.88, 3.96, 4.87, 2.34, fill=NAVY)
    txt(s, "THE PRINCIPLE", 8.12, 4.12, 4.4, 0.26, 10, TEAL, True)
    txt(s, "Scoring a model against another model's predictions measures agreement between models, "
           "not agreement with reality.",
        8.12, 4.42, 4.4, 0.7, 13, WHITE, True, spacing=1.16)
    txt(s, "Their predictions were therefore not misrepresented as experimental external measurements "
           "and neither source was scored.\n\nThe decision cost the project two large apparent "
           "benchmarks. Recording the refusal explicitly is part of the result.",
        8.12, 5.20, 4.4, 1.0, 9.5, RGBColor(0xB8, 0xCD, 0xDC), spacing=1.2)

    # 27 — PFAS
    s = page(prs, "External validation II: the 2,449-row PFAS corpus",
             "Tomsovic et al., ES&T 2026 · 62 references · 37 PFAS labels · CC-BY 4.0 · never used in fitting.",
             "Script: scripts/benchmark_pfas_external.py → results/pfas_external_results.json.")
    ms = [("2,517", "Workbook rows", "164 unreconciled vs paper", MUTED),
          ("2,449", "Eligible RO/NF rows", "after UF and unresolved removal", BLUE),
          ("2,170", "Uncensored scoreable", "306 right-censored held back", TEAL),
          ("933", "Unseen-molecule rows", "the honest external number", GREEN)]
    x = 0.58
    for v, l, n, col in ms:
        metric(s, x, 1.46, 2.94, 1.22, v, l, n, accent=col, vsize=24)
        x += 3.08
    rows = [["Evaluation set", "Rows", "Physics MAE", "Hybrid MAE", "Hybrid RMSE", "Within ±20"],
            ["All scoreable uncensored", "2,170", "10.70", "10.58", "17.03", "85.76%"],
            ["Complete conditions", "1,423", "10.34", "9.92", "16.41", "86.23%"],
            ["Molecules unseen in training", "933", "12.40", "11.83", "18.24", "82.53%"],
            ["Reference-macro-averaged", "60 refs", "11.21", "11.05", "—", "—"],
            ["Censoring-aware one-sided", "2,449", "10.16", "10.33", "—", "86.93%"]]
    table(s, 0.58, 2.90, 7.55, rows, col_w=[2.6, .9, 1.1, 1.05, 1.1, 1.05],
          bold_rows=(3,), row_h=0.32)
    card(s, 8.38, 2.90, 4.37, 1.54, GOLD, "THE PORE-RADIUS PROXY",
         "The workbook reports no pore radius",
         "A bounded proxy maps each membrane's log pure-water-permeance percentile into RO 0.20–0.35 nm "
         "and NF 0.35–0.80 nm. Median prediction change across class endpoints: zero. "
         "90th percentile: 6.01 rejection points.")
    card(s, 8.38, 4.56, 4.37, 1.24, BLUE, "STRUCTURE RESOLUTION",
         "Median relative MW discrepancy: 0%",
         "30 labels checked via PubChem. One exception — PFBS potassium salt (11.26%) — normalised "
         "to its membrane-active parent anion.")
    card(s, 8.38, 5.94, 4.37, 0.94, RED, "TRAINING OVERLAP DISCLOSED", "",
         "6 of 34 unique external molecules overlap training chemistry (1,394 rows). Only the "
         "933-row unseen subset is a clean external measurement.")
    txt(s, "The hybrid improves fully-unseen-molecule MAE by 0.56 points and reduces bias from +4.49 to +0.72. "
           "Across all uncensored rows, errors over 20 points fall from 343 to 309. Both models nonetheless "
           "show negative R² — with 1,815 of 2,170 rows in the 80–100% band, the cohort mean is itself an "
           "excellent predictor. Reporting R² anyway is deliberate.",
        0.58, 4.96, 7.55, 0.84, 10, MUTED, spacing=1.2)
    txt(s, "The PFAS set MUST remain an evaluation set. Any PFAS-specific correction should be trained with "
           "whole-reference holdouts. Tuning on this benchmark would invalidate its external status — which is "
           "why it was not done, despite an obvious 14-point PFECA gap.",
        0.58, 5.94, 7.55, 0.82, 10.5, NAVY, True, spacing=1.2)

    # 28 — PFAS failure
    s = page(prs, "Where the PFAS evaluation succeeds and where it fails",
             "Excellent on RO and high-rejection NF. Catastrophic where PFAS genuinely break through.",
             "Source: results/pfas_external_results.json — by_membrane_class, by_actual_rejection_band, by_pfas_class.")
    s.shapes.add_picture(str(c_pfas), Inches(0.58), Inches(1.74), width=Inches(7.1))
    txt(s, "HYBRID BIAS BY MEASURED REJECTION BAND", 0.58, 1.46, 6.0, 0.26, 10, TEAL, True)
    txt(s, "The model systematically assumes strong PFAS rejection where loose NF, membrane defects, charge "
           "screening, dissolved organic matter or concentration polarization permit substantial transmission. "
           "On the six rows where PFAS genuinely broke through, it is wrong by 76 percentage points.",
        0.58, 5.06, 7.1, 0.74, 10.5, INK, spacing=1.18)
    rows = [["Membrane class", "Rows", "Hybrid MAE"],
            ["RO", "165", "2.96"],
            ["NF", "2,005", "11.20"]]
    table(s, 0.58, 5.92, 3.4, rows, col_w=[1.6, .8, 1.0], row_h=0.28, bold_rows=(1,))
    rows2 = [["PFAS class", "n", "Physics", "Hybrid", "Δ"],
             ["PFECA (ether carboxylates)", "103", "16.22", "14.46", "−1.76"],
             ["FASA (sulfonamides)", "31", "12.00", "12.78", "+0.78"],
             ["PFCA (carboxylates)", "1,009", "12.35", "11.98", "−0.38"],
             ["FTSA (fluorotelomer)", "61", "11.16", "11.26", "+0.09"],
             ["PFSA (sulfonates)", "957", "8.34", "8.61", "+0.27"],
             ["Precursor", "9", "6.28", "6.12", "−0.16"]]
    table(s, 8.00, 1.74, 4.75, rows2, col_w=[2.2, .7, .9, .85, .8], row_h=0.30,
          fsize=9.5, head_size=9.5, bold_rows=(1, 5))
    card(s, 8.00, 3.86, 4.75, 1.26, RED, "PFECA IS THE WEAKEST CLASS", "",
         "14.46 MAE. Perfluoroether carboxylates are the newest-generation replacement chemistry — "
         "exactly the compounds for which a predictive model is most needed.")
    card(s, 8.00, 5.26, 4.75, 1.42, GOLD, "PFSA: ML IS ACTIVELY HARMFUL", "",
         "PFSA performs best overall (8.61) but its hybrid correction is WORSE than physics alone "
         "(8.34). For this class the physics should be used directly.\n\n"
         "Assessment: share with caveats — useful for high-rejection RO and many NF cases, "
         "not a universal PFAS predictor.")

    # 29 — delivery
    s = page(prs, "Delivery: inference server, dashboard and the runtime contract",
             "The research code is connected to a user-facing workflow that returns a prediction plus the evidence behind it.",
             "Implementation: src/server.py; app/index.html, app.js, app_data.js.")
    steps = [("01", "USER INPUT", "Select contaminant and membrane; optionally enter pressure, pH, concentration and time"),
             ("02", "DATA RESOLUTION", "Load profiles, validate the selection and resolve the physical parameters the engine requires"),
             ("03", "PREDICTION", "Run the local backend, the gated equation graph and the coupled parameter model"),
             ("04", "RESULT", "Return predicted removal %, confidence, resolved properties and matching experiments")]
    x = 0.58
    for n, t, d in steps:
        rect(s, x, 1.46, 2.85, 1.34, fill=WHITE, line_color=LINE)
        rect(s, x, 1.46, 2.85, 0.05, fill=TEAL)
        txt(s, n, x + 0.18, 1.62, 0.6, 0.26, 11, TEAL, True)
        txt(s, t, x + 0.18, 1.90, 2.5, 0.28, 12, NAVY, True)
        txt(s, d, x + 0.18, 2.20, 2.5, 0.5, 9.5, INK, spacing=1.14)
        if x < 10:
            arrow(s, x + 2.94, 2.02, 0.28, 0.20, LINE)
        x += 3.22
    card(s, 0.58, 3.00, 6.05, 1.62, BLUE, "GRACEFUL DEGRADATION IS EXPLICIT", "",
         "Startup attempts the hybrid predictor, attaches the JSON parameter-prior provider, then "
         "loads the Optuna study and PyTorch weights.\n\n"
         "If the hybrid fails to load, the neural network serves. If the neural stack fails, the "
         "server still starts and reports why. The system never silently serves a broken model.")
    card(s, 6.88, 3.00, 5.87, 1.62, TEAL, "THE KNN FALLBACK ENGINE", "",
         "A pure-JavaScript K-nearest-neighbours engine normalises the request and computes "
         "multi-dimensional Euclidean distance against 1,140 embedded experimental rows, "
         "returning the 15 closest matches.\n\n"
         "It shows the user which historical experiments resemble their input — arguably more "
         "honest than a bare point prediction.")
    txt(s, "THE API DIAGNOSTIC CONTRACT  —  failures are inspectable without exposing measured rejection",
        0.58, 4.82, 8.0, 0.26, 10, TEAL, True)
    eqbox(s, 0.58, 5.08, 6.05, 1.76,
          ["\"equation_status\": \"ok | structure_limited |",
           "                    invalid_input | out_of_domain\",",
           "\"mechanisms\": {",
           "  \"steric\": {\"active\": true, \"gate\": 0.0,",
           "              \"confidence\": 0.0, \"contribution\": 0.0},",
           "  \"donnan\": {\"active\": false,",
           "              \"reason\": \"neutral_solute\"} },",
           "\"guards\": [], \"warnings\": [], \"model_versions\": {}"], 8.5)
    txt(s, "GUARD CODES", 6.88, 4.82, 4.0, 0.26, 10, TEAL, True)
    eqbox(s, 6.88, 5.08, 5.87, 1.76,
          ["IDENTITY_SMILES_MW_MISMATCH",
           "MULTI_FRAGMENT_STRUCTURE_UNDECLARED",
           "UNIT_CONVERSION_AMBIGUOUS",
           "EFFECTIVE_AND_NOMINAL_CHARGE_CONFLICT",
           "IONIC_STRENGTH_INFERRED_LOW_CONFIDENCE",
           "STERIC_PARTITION_SATURATED   REFLECTION_SATURATED",
           "PARALLEL_PATH_SUPPRESSED     MISSING_MEASUREMENT_TIME",
           "OUTSIDE_MECHANISM_CALIBRATION_DOMAIN",
           "EQUATION_STRUCTURE_FAILURE"], 8.0, fill=ROSE, color=NAVY)

    # ================================================================ MOVEMENT V
    section(prs, "V", "Judgement",
            "What is proven, what is not, and what comes next.")

    # 30 — master results
    s = page(prs, "Consolidated results: no single model wins on every metric",
             "369-row molecule-disjoint holdout. The metrics correctly refuse to agree, because the models serve different purposes.",
             "Sources: results/{independent,coupled}_gated_hybrid_results.json.")
    s.shapes.add_picture(str(c_models), Inches(0.58), Inches(1.48), width=Inches(8.0))
    rows = [["Model", "MAE", "RMSE", "Bias", "R²", "±20 pp"],
            ["Gated physics V1", "15.69", "20.78", "−3.94", "0.274", "66.67%"],
            ["Gated physics V2", "13.20", "19.59", "+2.86", "0.355", "78.05%"],
            ["Gated hybrid V1", "11.71", "17.36", "−0.51", "0.493", "83.47%"],
            ["Gated hybrid V2", "12.68", "17.26", "−5.19", "0.499", "76.42%"],
            ["Coupled physics–ML V3", "12.29", "17.40", "−0.15", "0.491", "78.05%"],
            ["Saved legacy hybrid", "10.55", "18.53", "+7.03", "0.423", "84.55%"]]
    table(s, 0.58, 4.24, 8.0, rows, col_w=[2.6, .95, .95, .95, .95, 1.0],
          bold_rows=(5, 6), row_h=0.30)
    wins = [("Lowest MAE", "Saved legacy — 10.55", "but the worst bias, +7.03", GOLD),
            ("Lowest bias", "Coupled V3 — −0.15", "effectively unbiased", TEAL),
            ("Best R² and RMSE", "Residual V2 — 0.499 / 17.26", "at the cost of −5.19 bias", BLUE),
            ("Best within ±20", "Saved legacy — 84.55%", "driven by the dominant band", GOLD)]
    y = 1.48
    for t, v, n, col in wins:
        rect(s, 8.88, y, 3.87, 0.78, fill=WHITE, line_color=LINE)
        rect(s, 8.88, y, 0.045, 0.78, fill=col)
        txt(s, t, 9.10, y + 0.10, 3.5, 0.24, 9.5, col, True)
        txt(s, v, 9.10, y + 0.32, 3.5, 0.26, 11.5, NAVY, True)
        txt(s, n, 9.10, y + 0.56, 3.5, 0.22, 9, MUTED)
        y += 0.86
    card(s, 8.88, 5.00, 3.87, 1.66, RED, "AN HONEST CAVEAT", "",
         "The comparison with the saved legacy artifact is NOT a fully independent contest. Its "
         "historical training split may include molecules present in this holdout.\n\n"
         "It is retained as an operational baseline, not an unbiased estimate of legacy "
         "generalisation.")

    # 31 — band analysis
    s = page(prs, "The structural insight: aggregate MAE measures band composition",
             "The legacy model is best in the band holding 70.5% of rows and worst in every other band. The gated architectures reverse that profile.",
             "Source: docs/Coupled_Physics_Hybrid_V3.md rejection-band behaviour and row-level diagnostics.")
    s.shapes.add_picture(str(c_bands), Inches(0.58), Inches(1.46), width=Inches(7.3))
    rows = [["Band", "n", "Mean row gain", "Contribution to MAE"],
            ["0–20%", "16", "+7.04", "+0.305"],
            ["20–40%", "24", "+9.29", "+0.604"],
            ["40–60%", "22", "+7.49", "+0.446"],
            ["60–80%", "47", "+2.20", "+0.281"],
            ["80–100%", "260", "−1.02", "−0.722"]]
    table(s, 8.78, 1.46, 3.97, rows, col_w=[1.0, .6, 1.2, 1.4], row_h=0.30, fsize=10,
          bold_rows=(5,))
    card(s, 8.78, 3.38, 3.97, 1.35, RED, "79%", "of the net gain is given back",
         "Low and middle bands create +1.64 MAE points of improvement; the high band returns 0.72. "
         "The aggregate improvement is NOT evidence that high-rejection behaviour is solved.")
    txt(s, "COUPLING HELPS WHERE THE GATE IS HIGH", 0.58, 4.50, 5.6, 0.24, 9.5, TEAL, True)
    s.shapes.add_picture(str(c_gate), Inches(0.58), Inches(4.76), width=Inches(4.70))
    rect(s, 5.60, 4.76, 7.15, 2.14, fill=WHITE, line_color=LINE)
    rect(s, 5.60, 4.76, 7.15, 0.055, fill=TEAL)
    txt(s, "MEMBRANE AND FAMILY DEPENDENCE", 5.80, 4.94, 6.75, 0.24, 10, NAVY, True)
    mem_rows = [["Membrane", "Δ MAE (pp)"],
                ["TS80", "+3.64"], ["UTC60", "+3.03"], ["Desal5DL", "+2.29"],
                ["NF270", "+2.11"], ["BW30", "+1.50"],
                ["Desal51HL", "−4.01"], ["UTC70", "−1.17"]]
    table(s, 5.80, 5.24, 3.25, mem_rows, col_w=[1.9, 1.1], row_h=0.12, head_h=0.16,
          fsize=8.5, head_size=8.5, bold_rows=(6, 7))
    cmp_rows = [["Compound", "Δ (n rows)"],
                ["benzylparaben", "+10.62"], ["lindane", "+7.92"],
                ["PFOS", "+3.85 (44)"], ["sulfamethoxazole", "+2.10 (63)"],
                ["tryptophan", "−5.41 (6)"], ["pentoxifylline", "−4.12 (3)"],
                ["sulfamethazine", "−2.66 (29)"], ["clofibric acid", "−1.21 (21)"]]
    table(s, 9.20, 5.24, 3.35, cmp_rows, col_w=[2.0, 1.35], row_h=0.12, head_h=0.16,
          fsize=8.5, head_size=8.5, bold_rows=(6, 7, 8, 9))
    txt(s, "Repeat-row regressions make zwitterionic chemistry and high-rejection pharmaceuticals "
         "the highest-value next equation targets.",
        5.80, 6.44, 6.75, 0.40, 8, MUTED, italic=True, spacing=1.15)

    # 32 — verification
    s = page(prs, "Verification: the tests that make the architecture falsifiable",
             "37 repository tests pass, 12 exercising the gated engine directly. Each test encodes a failure the project actually suffered.",
             "Source: scripts/test_gated_hybrid_simulator.py and the repository test suite.")
    txt(s, "EQUATION ISOLATION TESTS", 0.58, 1.44, 5.5, 0.26, 10, TEAL, True)
    rows = [["Test", "Expected behaviour"],
            ["Increase pore radius", "Steric rejection must NOT increase"],
            ["Increase defect fraction", "Rejection must NOT increase"],
            ["Increase polymer permeability", "Passage must increase EVEN WHEN pore sigma = 1"],
            ["Set hydrophobic gain to zero", "Hydrophobic flux must be exactly zero"],
            ["Remove all barriers", "Attribution must reconcile to the full prediction"],
            ["Set solute charge to zero", "Donnan contribution must be zero"],
            ["Increase ionic strength", "Co-ion exclusion weakens monotonically in domain"],
            ["Increase measurement time", "Sorption transient moves toward steady state"]]
    table(s, 0.58, 1.74, 6.35, rows, col_w=[2.3, 3.9], align=["l", "l"], row_h=0.285,
          fsize=9.5, head_size=9.5, bold_rows=(3,))
    txt(s, "UNIT AND IDENTITY TESTS", 7.18, 1.44, 5.5, 0.26, 10, TEAL, True)
    rows2 = [["Test", "Invariant"],
             ["Radius ratio", "Same result for equivalent nm and m inputs"],
             ["Pressure conversion", "1 bar = 100 kPa = 100,000 Pa internally"],
             ["Diffusivity conversion", "1 cm²/s → 1e−4 m²/s exactly once"],
             ["MW consistency", "Supplied vs SMILES-derived within tolerance"],
             ["Fragment handling", "Salt/hydrate requires a declared policy"],
             ["Charge mode", "Effective bypasses respeciation; nominal once"]]
    table(s, 7.18, 1.74, 5.57, rows2, col_w=[1.9, 3.4], align=["l", "l"], row_h=0.285,
          fsize=9.5, head_size=9.5)
    txt(s, "RECONCILIATION — checked on every prediction", 7.18, 3.80, 5.5, 0.26, 10, TEAL, True)
    eq_image(s, 7.18, 4.10, 5.57, 0.98,
             [r"$J_{s,total} - \Sigma_i J_{s,i} = 0$",
              r"$R_{full} - R_{no\_barriers} = \Sigma_i\ \phi_i^{Shapley}$"], fontsize=16)
    txt(s, "The runtime FAILS tests when a mechanism is described as parallel but is controlled by "
           "another pathway's reflection coefficient.",
        7.18, 5.20, 5.57, 0.5, 10.5, NAVY, True, spacing=1.16)
    card(s, 0.58, 4.16, 6.35, 2.44, GREEN, "IMPLEMENTED GUARDS AND INVARIANTS", "",
         "•  Invalid SMILES fail immediately; material MW conflicts quarantine the row\n"
         "•  Parameter names allow-listed; every value range-checked\n"
         "•  Effective fractional charge cannot be speciated twice\n"
         "•  Pore state explicitly named at each transformation\n"
         "•  Fallbacks lower confidence and emit warnings\n"
         "•  Every passage and final rejection is bounded\n"
         "•  Parallel passage reconciliation tested numerically\n"
         "•  Solution diffusion tested to remain active under steric saturation\n"
         "•  Runtime feature schema must EXACTLY match the training schema\n"
         "•  ML correction bounded to ±60 pp and further reduced by three gates")
    rect(s, 7.18, 5.76, 5.57, 0.88, fill=WHITE, line_color=LINE)
    rect(s, 7.18, 5.76, 0.05, 0.88, fill=BLUE)
    txt(s, "V2-specific verification", 7.40, 5.88, 5.1, 0.26, 11.5, NAVY, True)
    txt(s, "Contact angle changes both pore and hydrophobic states · pKa proximity recorded · "
           "membrane offsets have the correct passage direction · BW30 aliases resolve consistently.",
        7.40, 6.16, 5.1, 0.42, 9.5, INK, spacing=1.15)

    # 33 — promotion gate
    s = page(prs, "The promotion gate: a complete, better architecture — not promoted",
             "Two hard criteria fail. The decision was made with the result in hand and is not revisited by re-weighting metrics until it passes.",
             "Source: docs/Equation_Error_Flow_and_Gated_Refinement.md §12.6; docs/Coupled_Physics_Hybrid_V3.md.")
    rows = [["Promotion criterion", "Coupled V3", "Target", "Pass"],
            ["Holdout MAE ≤ legacy", "12.29", "≤ 10.55", "✗"],
            ["External MAE ≤ legacy", "14.12", "≤ 13.37", "✗"],
            ["Improved 0–20% band", "39.53", "< 52.77", "✓"],
            ["Improved 20–40% band", "29.73", "< 43.74", "✓"],
            ["No material 80–100% degradation", "8.66", "≈ 7.64", "marginal"],
            ["Bias near zero", "−0.15", "|bias| small", "✓"],
            ["Mechanism flux reconciliation", "passes", "must pass", "✓"]]
    table(s, 0.58, 1.46, 7.35, rows, col_w=[3.2, 1.2, 1.2, .9],
          align=["l", "r", "r", "c"], row_h=0.32, bold_rows=(1, 2))
    rect(s, 8.18, 1.46, 4.57, 2.10, fill=NAVY)
    txt(s, "PROMOTION DECISION", 8.45, 1.64, 4.0, 0.26, 10, TEAL, True)
    txt(s, "FALSE", 8.45, 1.96, 4.0, 0.9, 54, GOLD, True)
    txt(s, "The architectural correction is successful and becomes the basis for future "
           "development. The model is not promoted to production.",
        8.45, 2.88, 4.1, 0.6, 10.5, WHITE, spacing=1.18)
    card(s, 8.18, 3.70, 4.57, 1.54, RED, "PROMOTION IS BLOCKED IF…", "", "")
    bullets(s, ["Aggregate MAE improves but the low band worsens",
                "Uncertainty coverage falls below nominal",
                "Residual corrections grow because physics got worse",
                "Any equation-controlling gate has no verified downstream consumer",
                "A diagnostic flag is presented as an active gate"],
            8.38, 4.20, 4.17, 0.86, 8.7, lh=0.155, gap=0.008, marker="·")
    rect(s, 0.58, 4.12, 7.35, 1.36, fill=AMBER)
    rect(s, 0.58, 4.12, 0.055, 1.36, fill=GOLD)
    txt(s, "THE STANDING INSTRUCTION", 0.85, 4.26, 4.0, 0.26, 10, GOLD, True)
    txt(s, "Do not restore a final additive residual merely to improve one aggregate score.",
        0.85, 4.54, 6.9, 0.36, 14, NAVY, True)
    txt(s, "It is the obvious shortcut, it would improve the headline number, and it would destroy "
           "the property that makes the architecture worth having.",
        0.85, 4.98, 6.9, 0.42, 10.5, INK, spacing=1.16)
    rect(s, 8.18, 5.28, 4.57, 1.40, fill=MINT, line_color=GREEN)
    txt(s, "THE ACCEPTANCE TARGET", 8.42, 5.42, 4.0, 0.26, 10, GREEN, True)
    txt(s, "Preserve V2 physics high-band MAE near 7.64, retain the current low/mid-band advantages, "
           "and bring external MAE below 13.80 — on a genuinely external cohort with more than two "
           "membrane types.", 8.42, 5.70, 4.1, 0.9, 10.5, NAVY, spacing=1.18)
    txt(s, "The project delivers a validated negative result about promotion alongside a validated positive "
           "result about architecture. Both are stated without softening.",
        0.58, 5.66, 7.35, 0.5, 11, MUTED, italic=True, spacing=1.18)

    # 34 — limitations
    s = page(prs, "Limitations, stated without softening",
             "Twenty-four recorded limitations across data, physics and validation. These are the honest boundaries of every claim in this deck.",
             "Source: docs/HeatDraft_Master_Technical_Report.md §22.")
    groups = [("DATA", RED, ["59 rows (3.9%) chemically misidentified; the upstream registry problem is unresolved",
                             "16 compound names map to multiple structures; the entity layer is specified, not built",
                             "Ionic strength is not a column in either dataset — a 10 mM prior is used and warned about",
                             "164-row discrepancy between the PFAS workbook and its paper is unreconciled",
                             "16-row external set has 5 overlapping compounds; 6 of 34 PFAS molecules overlap training",
                             "Variation may reflect adsorption, degradation, volatilization or recovery — not permeation"]),
              ("PHYSICS", GOLD, ["Membrane identity is only RO/NF regime plus an empirical scalar offset",
                                 "Cross-section estimated from spherical volume in most rows; orientation not captured",
                                 "Net scalar charge cannot represent zwitterions — tryptophan and glutamine prove it",
                                 "Hydrophobic passage calibrates to 0.000376 — likely misspecified, not unimportant",
                                 "Downstream transport floors exist: indomethacin stays at 92% with all barriers off",
                                 "PFAS pore radius is a permeance proxy with 6.01 pp 90th-percentile sensitivity"]),
              ("VALIDATION", BLUE, ["NO membrane-disjoint validation has been run — the most serious outstanding gap",
                                    "No publication-disjoint validation on the internal dataset",
                                    "The coupling gate is not a calibrated probability and must never be reported as one",
                                    "Failures cluster by family and membrane, so effective sample size < row count",
                                    "Causal physical parameter recovery is NOT established",
                                    "The mechanism-conflict attenuation factor 0.65 is measurably too permissive"])]
    x = 0.58
    for name, col, items in groups:
        rect(s, x, 1.46, 3.92, 5.18, fill=WHITE, line_color=LINE)
        rect(s, x, 1.46, 3.92, 0.05, fill=col)
        txt(s, name, x + 0.20, 1.62, 3.5, 0.28, 12, col, True)
        cy = 2.00
        for it in items:
            txt(s, "—", x + 0.20, cy, 0.2, 0.24, 10, col, True)
            txt(s, it, x + 0.44, cy, 3.3, 0.72, 9.5, INK, spacing=1.16)
            cy += 0.76
        x += 4.13
    rect(s, 0.58, 6.76, 12.17, 0.18, fill=NAVY)

    # 35 — forward programme
    s = page(prs, "Forward research programme",
             "Ordered by expected value per unit of effort, derived from the failure analysis rather than from general ambition.",
             "Source: docs/HeatDraft_Master_Technical_Report.md §23.")
    prio = [("P1", "The membrane registry", TEAL,
             "Material, skin thickness, measured pore-size DISTRIBUTION, zeta-vs-pH relation, contact angle "
             "with method, defect history, per-property uncertainty.",
             "Addresses: Desal51HL −4.01, UTC70 −1.17 regressions"),
            ("P2", "Molecular geometry beyond the sphere", TEAL,
             "Minimum and maximum projection, shape anisotropy, conformer ensembles. Keep the volume-derived "
             "estimate only as a lower-confidence fallback.",
             "Addresses: xylitol, flexible polyols, orientation"),
            ("P3", "Multi-site and zwitterionic charge", BLUE,
             "Multi-site acid/base state and explicit zwitterion representation. Counter-ion and salt form in "
             "the identity guard.",
             "Addresses: tryptophan −5.41 across 6 rows, glutamine"),
            ("P4", "Expert residuals with a sign guard", BLUE,
             "Split into gated experts — high-rejection NF/RO, low-rejection, charged solutes, neutral "
             "hydrophobes — plus a sign/magnitude guard trained only on validation.",
             "Addresses: sulfamethazine −8.11 bias across 29 rows"),
            ("P5", "Balanced resampling", GOLD,
             "Balanced molecule/family/membrane sampling so the 80–100% band does not dominate while "
             "preserving its accuracy.",
             "Addresses: 79% of net gain given back by the high band"),
            ("P6", "Membrane- and publication-disjoint validation", RED,
             "Add both split types, then expand the external benchmark before any further promotion attempt.",
             "Addresses: the most serious methodological gap")]
    y = 1.44
    for tag, title, col, body, addr in prio:
        rect(s, 0.58, y, 12.17, 0.76, fill=WHITE, line_color=LINE)
        rect(s, 0.58, y, 0.05, 0.76, fill=col)
        txt(s, tag, 0.82, y + 0.22, 0.6, 0.3, 13, col, True)
        txt(s, title, 1.50, y + 0.07, 4.0, 0.26, 12, NAVY, True)
        txt(s, body, 1.50, y + 0.33, 7.3, 0.40, 9.5, INK, spacing=1.14)
        txt(s, addr, 9.05, y + 0.22, 3.6, 0.36, 9.5, col, True, spacing=1.12)
        y += 0.84
    rect(s, 0.58, 6.48, 12.17, 0.44, fill=MINT, line_color=GREEN)
    txt(s, "ALSO QUEUED:  tighten the clash gate for strong clashes  ·  "
           "move to normalised path fractions in true permeability units",
        0.85, 6.58, 11.6, 0.26, 10.5, NAVY, True)

    # 36 — conclusions
    s = page(prs, "Conclusions",
             "HeatDraft set out to build a model and ended up building a method for deciding whether a model deserves to be believed.",
             "Full detail and every traceable figure: docs/HeatDraft_Master_Technical_Report.md.")
    txt(s, "WHAT WAS DELIVERED", 0.58, 1.44, 5.5, 0.26, 10, GREEN, True)
    done = ["A mechanistically complete RO/NF transport engine with 24 calibrated parameters and a full published equation sheet",
            "A data audit that exposed a 99.478% false-positive cleaning rule and 59 misidentified rows",
            "A gated parallel-flux simulator in which one saturated mechanism cannot erase another",
            "A coupled hybrid where ML acts only through 13 named, bounded physical parameters",
            "A 2,170-row external PFAS evaluation the model was never tuned against",
            "37 passing tests, 11 guard codes, and a runtime contract that makes every failure inspectable"]
    y = 1.76
    for d in done:
        txt(s, "✓", 0.58, y, 0.25, 0.26, 12, GREEN, True)
        txt(s, d, 0.90, y, 5.6, 0.52, 10.5, INK, spacing=1.16)
        y += 0.56
    txt(s, "WHAT WAS REFUSED", 6.88, 1.44, 5.5, 0.26, 10, RED, True)
    refused = ["A 1.31 pp headline score that hid a 57% false-high rate in the regime that matters",
               "Scoring against two large public sources whose measurements were unavailable",
               "Tuning on the external benchmark that would have closed the worst remaining gap",
               "Deleting 383 inconvenient rows that a coarse rule had labelled contradictory",
               "Restoring an additive residual to improve one aggregate number",
               "Promoting a complete, better-in-five-of-six-bands architecture when two hard criteria failed"]
    y = 1.76
    for d in refused:
        txt(s, "✕", 6.88, y, 0.25, 0.26, 12, RED, True)
        txt(s, d, 7.20, y, 5.5, 0.52, 10.5, INK, spacing=1.16)
        y += 0.56
    rect(s, 0.58, 5.28, 12.17, 1.40, fill=NAVY)
    rect(s, 0.58, 5.28, 0.06, 1.40, fill=TEAL)
    txt(s, "The promotion decision is FALSE. The architecture is ACCEPTED.",
        0.92, 5.44, 11.4, 0.4, 19, WHITE, True)
    txt(s, "Next: membrane-specific state, zwitterionic charge, molecular orientation, membrane-disjoint validation.",
        0.92, 5.90, 11.4, 0.32, 13, TEAL, True)
    txt(s, "The measurable outputs are real. The more durable outputs are the refusals — because a model "
           "that cannot say why it is wrong cannot be trusted when it is right.",
        0.92, 6.26, 11.4, 0.36, 10.5, RGBColor(0xB8, 0xCD, 0xDC), italic=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    return OUT_PATH, len(prs.slides.__iter__.__self__._sldIdLst)


if __name__ == "__main__":
    path, _ = build()
    from pptx import Presentation as _P

    n = len(_P(str(path)).slides._sldIdLst)
    print(f"Wrote {path}  ({n} slides)")
