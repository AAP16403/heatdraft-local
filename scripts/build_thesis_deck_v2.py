"""Build the plain-language thesis deck: the full HeatDraft journey told as
problems met and solutions applied.

Output: output/HeatDraft_Thesis_Story_Deck.pptx

Every number on the slides is taken from a saved artifact in results/ or from
docs/HeatDraft_Gap_Audit_and_Improvement_Roadmap.md.  Run from the repo root:

    python scripts/build_thesis_deck_v2.py
"""

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "HeatDraft_Thesis_Story_Deck.pptx"

# ---------------------------------------------------------------- palette
INK = "0E2A33"        # deep teal-black: dark slides, titles
TEAL = "117A7A"       # primary
TEAL_2 = "5FB3AE"     # secondary teal
AQUA = "EAF5F4"       # light tint
CORAL = "D9534F"      # problems
CORAL_BG = "FBECEA"
GREEN = "2A9D5C"      # solutions
GREEN_BG = "E7F4EC"
AMBER = "D98E04"      # caution
AMBER_BG = "FDF3DF"
BODY = "33444A"       # body text
MUTED = "6B7C82"      # captions
LINE = "D5DEE0"
WHITE = "FFFFFF"
PALE = "F4F7F8"

FONT = "Calibri"
HEAD = "Calibri"

W, H = 13.333, 7.5
CHAPTERS = ["The question", "The data", "Four attempts", "Testing honestly",
            "The audit", "What comes next"]


def rgb(hex_):
    return RGBColor.from_string(hex_)


# ---------------------------------------------------------------- primitives
def box(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE,
        radius=None, line_w=1.0):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(line_w)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    if shp.has_text_frame:
        shp.text_frame.text = ""
    return shp


def rbox(slide, x, y, w, h, fill=None, line=None, radius=0.08, line_w=1.0):
    return box(slide, x, y, w, h, fill, line, MSO_SHAPE.ROUNDED_RECTANGLE,
               radius, line_w)


def text(slide, x, y, w, h, content, size=16, color=BODY, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=FONT, italic=False,
         spacing=None, margin=0.0, line_spacing=None):
    """content: str, or list of paragraphs; a paragraph is str or list of runs;
    a run is str or (str, {size, color, bold, italic}). Paragraph-level dicts
    may be given as ("__p__", {...}) as the first run: bullet, space_after,
    align, size, color, bold."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    m = Inches(margin)
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = m
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        runs = para if isinstance(para, list) else [para]
        popts = {}
        if runs and isinstance(runs[0], tuple) and runs[0][0] == "__p__":
            popts = runs[0][1]
            runs = runs[1:]
        p.alignment = popts.get("align", align)
        if spacing is not None or "space_after" in popts:
            p.space_after = Pt(popts.get("space_after", spacing or 0))
        if line_spacing:
            p.line_spacing = line_spacing
        if popts.get("bullet"):
            _bullet(p, popts.get("bullet_color", TEAL))
        for run in runs:
            if isinstance(run, tuple):
                t, o = run
            else:
                t, o = run, {}
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", popts.get("size", size)))
            f.bold = o.get("bold", popts.get("bold", bold))
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", popts.get("color", color)))
    return tb


def _bullet(p, color):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.28)))
    pPr.set("indent", str(-Inches(0.22)))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    srgb = etree.SubElement(buClr, qn("a:srgbClr"))
    srgb.set("val", color)
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", "Arial")
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", "•")


def bullets(slide, x, y, w, h, items, size=15, color=BODY, gap=6,
            bullet_color=TEAL):
    paras = []
    for it in items:
        runs = it if isinstance(it, list) else [it]
        paras.append([("__p__", {"bullet": True, "space_after": gap,
                                 "bullet_color": bullet_color})] + runs)
    return text(slide, x, y, w, h, paras, size=size, color=color)


def badge(slide, x, y, d, glyph, fill, color=WHITE, size=None):
    c = box(slide, x, y, d, d, fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = glyph
    r.font.name = FONT
    r.font.bold = True
    r.font.size = Pt(size or max(10, int(d * 30)))
    r.font.color.rgb = rgb(color)
    return c


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=2.0):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1),
                                      Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = rgb(color)
    conn.line.width = Pt(width)
    ln = conn.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return conn


def block_arrow(slide, x, y, w, h, fill=LINE, direction="right"):
    shape = {"right": MSO_SHAPE.RIGHT_ARROW, "down": MSO_SHAPE.DOWN_ARROW}[direction]
    return box(slide, x, y, w, h, fill, shape=shape)


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = body.strip()


# ---------------------------------------------------------------- scaffolds
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(W)
        self.prs.slide_height = Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def new(self, bg=WHITE):
        s = self.prs.slides.add_slide(self.blank)
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(bg)
        self.n += 1
        return s

    def content(self, chapter, title, takeaway=None):
        """Standard light content slide: chapter tag, progress dots, title,
        one-sentence plain-language takeaway, page number."""
        s = self.new(WHITE)
        idx = CHAPTERS.index(chapter)
        text(s, 0.6, 0.38, 7.5, 0.3,
             f"CHAPTER {idx + 1}  ·  {chapter.upper()}", size=11, color=TEAL,
             bold=True)
        # progress dots (motif)
        for i in range(len(CHAPTERS)):
            d = 0.13
            x = W - 0.6 - (len(CHAPTERS) - i) * 0.24 + 0.05
            box(s, x, 0.45, d, d, TEAL if i <= idx else LINE,
                shape=MSO_SHAPE.OVAL)
        text(s, 0.6, 0.72, W - 1.2, 0.75, title, size=30, color=INK, bold=True,
             font=HEAD)
        if takeaway:
            text(s, 0.6, 1.42, W - 1.2, 0.5, takeaway, size=16, color=MUTED)
        text(s, W - 1.1, H - 0.42, 0.5, 0.25, str(self.n), size=10,
             color=MUTED, align=PP_ALIGN.RIGHT)
        return s


def ps_card(slide, x, y, w, h, kind, heading, body, body_size=14):
    """Problem / solution / info / caution card: tinted rounded box with a
    glyph badge. No edge stripes."""
    fill, accent, glyph, label = {
        "problem": (CORAL_BG, CORAL, "!", "THE PROBLEM"),
        "solution": (GREEN_BG, GREEN, "✓", "WHAT I DID"),
        "info": (AQUA, TEAL, "i", ""),
        "caution": (AMBER_BG, AMBER, "?", "STILL OPEN"),
        "result": (PALE, INK, "=", "RESULT"),
    }[kind]
    rbox(slide, x, y, w, h, fill, radius=0.06)
    badge(slide, x + 0.25, y + 0.25, 0.46, glyph, accent, size=18)
    head_runs = []
    if label:
        head_runs.append([(label, {"size": 10, "color": accent, "bold": True})])
    head_runs.append([(heading, {"size": 17, "color": INK, "bold": True})])
    text(slide, x + 0.88, y + 0.2, w - 1.1, 0.8, head_runs, spacing=1)
    if isinstance(body, list):
        bullets(slide, x + 0.88, y + 0.98, w - 1.12, h - 1.1, body,
                size=body_size, bullet_color=accent)
    else:
        text(slide, x + 0.88, y + 0.98, w - 1.12, h - 1.1, body,
             size=body_size, color=BODY)


def stat(slide, x, y, w, number, label, sub=None, color=TEAL, num_size=40,
         fill=None, h=None):
    if fill:
        rbox(slide, x, y, w, h or 1.55, fill, radius=0.08)
        x, w = x + 0.25, w - 0.5
        y = y + 0.15
    text(slide, x, y, w, 0.75, number, size=num_size, color=color, bold=True)
    text(slide, x, y + 0.72, w, 0.35, label, size=14, color=INK, bold=True)
    if sub:
        text(slide, x, y + 1.03, w, 0.35, sub, size=12, color=MUTED)


def style_chart(chart, colors, legend=False, font_size=12, number_format='0.0',
                label_pos=XL_LABEL_POSITION.OUTSIDE_END, gap=60, labels=True):
    chart.font.name = FONT
    chart.font.size = Pt(font_size)
    chart.font.color.rgb = rgb(BODY)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(font_size)
    plot = chart.plots[0]
    plot.gap_width = gap
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = number_format
        dl.number_format_is_linked = False
        dl.position = label_pos
        dl.font.size = Pt(font_size)
        dl.font.color.rgb = rgb(INK)
        dl.font.bold = True
    for i, series in enumerate(plot.series):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
        series.format.line.fill.background()
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E6ECEE")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(font_size - 1)
    va.tick_labels.font.color.rgb = rgb(MUTED)
    ca = chart.category_axis
    ca.format.line.color.rgb = rgb(LINE)
    ca.tick_labels.font.size = Pt(font_size)
    ca.tick_labels.font.color.rgb = rgb(BODY)
    ca.has_major_gridlines = False
    return chart


def color_points(chart, colors):
    series = chart.plots[0].series[0]
    for i, c in enumerate(colors):
        pt = series.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(c)


# ================================================================ SLIDES
def build():
    d = Deck()

    # ------------------------------------------------------------ 1 title
    s = d.new(INK)
    text(s, 0.8, 0.9, 8, 0.4, "HEATDRAFT  ·  THESIS PRESENTATION", size=13,
         color=TEAL_2, bold=True)
    text(s, 0.8, 1.45, 7.3, 2.4,
         "Can a computer predict how well a membrane filter removes a pollutant?",
         size=40, color=WHITE, bold=True, font=HEAD, line_spacing=1.0)
    text(s, 0.8, 3.95, 7.2, 1.0,
         "The full journey: the problems I ran into, and exactly how I solved each one",
         size=20, color="CFE3E1")
    # membrane motif on the right: water drops passing a filter
    rbox(s, 9.6, 1.0, 0.35, 5.2, TEAL, radius=0.5)
    for i, yy in enumerate([1.35, 2.15, 2.95, 3.75, 4.55, 5.35]):
        box(s, 9.6, yy, 0.35, 0.22, INK)
    for (xx, yy, dd, col) in [(8.7, 1.5, 0.42, CORAL), (8.4, 2.6, 0.3, TEAL_2),
                              (8.9, 3.5, 0.5, CORAL), (8.5, 4.6, 0.28, TEAL_2),
                              (8.8, 5.4, 0.36, CORAL), (10.6, 2.2, 0.28, TEAL_2),
                              (11.2, 3.9, 0.26, TEAL_2), (10.8, 5.0, 0.3, TEAL_2)]:
        box(s, xx, yy, dd, dd, col, shape=MSO_SHAPE.OVAL)
    text(s, 8.2, 6.3, 2.2, 0.4, "pollutant stopped", size=11, color=CORAL,
         align=PP_ALIGN.CENTER)
    text(s, 10.2, 6.3, 2.4, 0.4, "clean water through", size=11,
         color=TEAL_2, align=PP_ALIGN.CENTER)
    for i, (num, lab) in enumerate([("1,501", "lab measurements"),
                                    ("4", "model generations"),
                                    ("Feb–Sep 2026", "build + audit")]):
        x = 0.8 + i * 2.55
        text(s, x, 5.35, 2.4, 0.55, num, size=24, color=WHITE, bold=True)
        text(s, x, 5.9, 2.4, 0.4, lab, size=13, color="9FC4C1")
    text(s, 0.8, 6.75, 8, 0.35, "Thesis presentation  ·  September 2026",
         size=11, color="7FA8A5")
    notes(s, """
Opening line: "My thesis asks a simple question with a hard answer — if I give
a computer the name of a pollutant, a membrane filter and the operating
conditions, can it tell me what percentage of that pollutant the filter will
remove, and can it explain why?"
This talk is organised as a story of problems and solutions. Every problem you
will see is one I actually hit, and every solution is what I actually built.
""")

    # ------------------------------------------------------------ 2 journey
    s = d.new(WHITE)
    text(s, 0.6, 0.5, 10, 0.7, "The journey in six chapters", size=32,
         color=INK, bold=True)
    text(s, 0.6, 1.2, 11, 0.5,
         "Each chapter is a set of problems I hit and the fix I applied. The dots on every slide show where we are.",
         size=16, color=MUTED)
    blurbs = [
        "What a membrane filter does and why predicting it matters",
        "1,501 lab results — and three problems hiding inside them",
        "Pure AI → pure physics → physics + AI → gated & coupled",
        "Testing on chemicals the model had never seen",
        "An independent check of the whole project in September",
        "The fixes still to make, and the three lessons I learned",
    ]
    y0 = 2.55
    box(s, 1.05, y0 + 0.42, 11.3, 0.06, LINE)
    for i, (ch, bl) in enumerate(zip(CHAPTERS, blurbs)):
        x = 0.6 + i * 2.1
        badge(s, x + 0.45, y0, 0.9, str(i + 1), TEAL if i < 3 else INK, size=26)
        text(s, x, y0 + 1.1, 1.85, 0.4, ch, size=17, color=INK, bold=True,
             align=PP_ALIGN.CENTER)
        text(s, x, y0 + 1.55, 1.85, 1.4, bl, size=13, color=BODY,
             align=PP_ALIGN.CENTER)
    rbox(s, 0.6, 5.55, 12.1, 1.15, AQUA, radius=0.1)
    text(s, 0.95, 5.7, 11.5, 0.9,
         [[("The one-sentence version:  ", {"bold": True, "color": TEAL}),
           ("I built a predictor that combines physics with AI, discovered that every shortcut "
            "(in the data, the equations and the testing) hid a real problem, and turned each "
            "discovery into a rule the system now enforces.", {})]],
         size=16, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
Walk the audience through the six chapters. Emphasise that chapters 3 and 4
are where most of the problems were found, and chapter 5 is an honest audit I
ran at the end that changed some of my own conclusions.
""")

    # ------------------------------------------------------------ 3 membrane
    s = d.content("The question", "What does a membrane filter actually do?",
                  "It is a very fine sheet that lets water through and holds most pollutant molecules back.")
    # diagram
    rbox(s, 0.6, 2.2, 7.4, 4.3, PALE, radius=0.05)
    text(s, 0.9, 2.35, 2.5, 0.35, "Dirty water in", size=14, color=INK, bold=True)
    text(s, 5.55, 2.35, 2.3, 0.35, "Clean water out", size=14, color=INK,
         bold=True, align=PP_ALIGN.RIGHT)
    block_arrow(s, 0.9, 5.65, 2.8, 0.5, "CFE3E1")
    block_arrow(s, 5.0, 5.65, 2.7, 0.5, "CFE3E1")
    text(s, 1.0, 5.72, 2.6, 0.4, "pressure pushes water", size=11, color=TEAL)
    # membrane
    box(s, 4.15, 2.8, 0.3, 3.4, TEAL)
    for yy in [3.05, 3.65, 4.25, 4.85, 5.45]:
        box(s, 4.15, yy, 0.3, 0.13, PALE)
    text(s, 3.55, 6.12, 1.5, 0.3, "membrane", size=11, color=TEAL,
         align=PP_ALIGN.CENTER)
    # pollutants left, few right
    for (xx, yy) in [(1.2, 3.1), (2.0, 3.6), (1.5, 4.3), (2.8, 3.2), (3.3, 4.0),
                     (2.4, 4.7), (1.1, 5.0), (3.5, 4.9), (2.9, 5.3)]:
        box(s, xx, yy, 0.28, 0.28, CORAL, shape=MSO_SHAPE.OVAL)
    for (xx, yy) in [(6.1, 3.9)]:
        box(s, xx, yy, 0.28, 0.28, CORAL, shape=MSO_SHAPE.OVAL)
    for (xx, yy) in [(5.3, 3.2), (6.8, 3.4), (5.6, 4.6), (7.1, 4.8), (6.4, 5.2)]:
        box(s, xx, yy, 0.18, 0.18, TEAL_2, shape=MSO_SHAPE.OVAL)
    # right: definition
    text(s, 8.4, 2.2, 4.4, 0.4, "The number I want to predict", size=13,
         color=TEAL, bold=True)
    text(s, 8.4, 2.55, 4.4, 0.9, "Rejection (%)", size=36, color=INK, bold=True)
    text(s, 8.4, 3.35, 4.4, 1.0,
         "= how much of the pollutant the membrane stops.", size=16, color=BODY)
    rbox(s, 8.4, 4.05, 4.3, 1.05, AQUA, radius=0.1)
    text(s, 8.65, 4.15, 3.9, 0.9,
         [[("Example: ", {"bold": True}), ("90% rejection means 100 molecules go in and 10 get through.", {})]],
         size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 8.4, 5.3, 4.4, 0.35, "Two kinds of membrane in this work", size=13,
         color=TEAL, bold=True)
    bullets(s, 8.4, 5.65, 4.4, 1.2, [
        [("NF (nanofiltration): ", {"bold": True}), "looser, cheaper, lets more through"],
        [("RO (reverse osmosis): ", {"bold": True}), "tighter, removes almost everything"],
    ], size=14)
    notes(s, """
A membrane is a thin plastic sheet with extremely small openings. Pressure
pushes water through; many pollutant molecules are held back. The single
number we care about is 'rejection': the percentage of the pollutant that does
NOT get through. Nanofiltration membranes are looser than reverse-osmosis
membranes, so they let more through — and they turn out to be the hard case.
""")

    # ------------------------------------------------------------ 4 why predict
    s = d.content("The question", "Why not just test every case in the lab?",
                  "There are far too many combinations — each lab test takes days.")
    items = [("176", "chemicals in my data", "medicines, pesticides, PFAS 'forever chemicals'…", CORAL),
             ("×  44", "membranes", "each with its own pore size and surface charge", TEAL),
             ("×  many", "conditions", "pH, pressure, concentration, time, temperature", AMBER)]
    for i, (num, lab, sub, col) in enumerate(items):
        x = 0.6 + i * 4.15
        rbox(s, x, 2.3, 3.85, 2.2, PALE, radius=0.08)
        text(s, x + 0.3, 2.45, 3.4, 0.9, num, size=44, color=col, bold=True)
        text(s, x + 0.3, 3.35, 3.4, 0.4, lab, size=18, color=INK, bold=True)
        text(s, x + 0.3, 3.8, 3.3, 0.7, sub, size=13, color=MUTED)
    rbox(s, 0.6, 4.85, 12.1, 1.75, INK, radius=0.08)
    text(s, 1.0, 5.0, 3.2, 1.4, "= millions of possible cases", size=24,
         color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 4.5, 5.0, 7.9, 1.45,
         [["Water utilities and regulators need to know quickly whether a membrane will remove a newly "
           "regulated chemical. A trustworthy predictor would answer in seconds — ",
           ("but only if it can also say why, and how sure it is.", {"bold": True, "color": "9FE0D6"})]],
         size=16, color="DCEBEA", anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
The motivation. My dataset alone has 176 chemicals and 44 membranes, and every
change of pH, pressure or concentration changes the answer. Lab testing
cannot keep up, especially for PFAS, which are being regulated right now.
The key requirement I set myself: the predictor must explain its answer.
""")

    # ------------------------------------------------------------ 5 reasons
    s = d.content("The question", "Six reasons a molecule gets stopped — or slips through",
                  "In real membranes all six act at the same time and interact. That is what makes prediction hard.")
    reasons = [
        ("Size", "The sieve", "Molecules bigger than the pores are blocked, like sand in a strainer.", TEAL),
        ("Charge", "Like repels like", "The membrane surface is charged; molecules with the same charge are pushed away.", TEAL),
        ("Water jacket", "Stripping the shell", "Molecules wear a shell of water; squeezing into a tiny pore means losing it, which costs energy.", TEAL),
        ("Dissolving", "Going through the plastic", "Oily molecules can dissolve into the membrane material itself and slip across.", CORAL),
        ("Sticking", "Early false comfort", "Some molecules first stick to the membrane, so it looks better than it is — until it fills up.", AMBER),
        ("Leaks", "Tiny defects", "No membrane is perfect; a small fraction of water sneaks through flaws unfiltered.", CORAL),
    ]
    for i, (name, tag, body, col) in enumerate(reasons):
        r, c = divmod(i, 3)
        x = 0.6 + c * 4.15
        y = 2.2 + r * 2.35
        rbox(s, x, y, 3.85, 2.1, PALE, radius=0.07)
        badge(s, x + 0.25, y + 0.28, 0.62, str(i + 1), col, size=20)
        text(s, x + 1.05, y + 0.22, 2.7, 0.4, name, size=19, color=INK, bold=True)
        text(s, x + 1.05, y + 0.6, 2.7, 0.35, tag, size=12, color=col, bold=True)
        text(s, x + 0.3, y + 1.05, 3.3, 1.0, body, size=13, color=BODY)
    notes(s, """
Plain-language version of the physics. Green-teal ones (size, charge, water
jacket) STOP molecules. Coral ones (dissolving, leaks) let molecules THROUGH.
Amber (sticking) is a trap: it makes early measurements look better than the
steady state. A good model must weigh all six at once.
""")

    # ------------------------------------------------------------ 6 goal
    s = d.content("The question", "My goal: a predictor that explains itself",
                  "Not a black box that only returns a number.")
    rbox(s, 0.6, 2.2, 5.8, 3.3, PALE, radius=0.07)
    badge(s, 0.9, 2.5, 0.6, "×", MUTED, size=24)
    text(s, 1.7, 2.5, 4.5, 0.5, "A typical AI model", size=20, color=INK, bold=True)
    bullets(s, 0.95, 3.3, 5.2, 2.1, [
        "Gives a number: “87% removed”",
        "Cannot say which physical reason produced it",
        "Cannot say when it is out of its depth",
        "Can look accurate by memorising easy cases",
    ], size=15, bullet_color=MUTED)
    rbox(s, 6.9, 2.2, 5.8, 3.3, AQUA, radius=0.07)
    badge(s, 7.2, 2.5, 0.6, "✓", TEAL, size=22)
    text(s, 8.0, 2.5, 4.5, 0.5, "What HeatDraft aims for", size=20, color=INK, bold=True)
    bullets(s, 7.25, 3.3, 5.2, 2.1, [
        "The number, computed by physics equations",
        "Which of the six reasons drove it",
        "Where every input came from, and how much to trust it",
        "A warning when the case is unlike anything it has seen",
    ], size=15)
    rbox(s, 0.6, 5.8, 12.1, 0.95, INK, radius=0.1)
    text(s, 0.95, 5.85, 11.5, 0.85,
         [[("The rule I set:  ", {"bold": True, "color": "9FE0D6"}),
           ("the AI may only turn labelled, limited physics knobs. It may never write the answer directly.", {"color": WHITE})]],
         size=18, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
This is the design principle that runs through the whole thesis. AI is good at
finding patterns but bad at explaining them. Physics explains but is often
wrong in detail. My rule: let the AI adjust named physical settings, then let
the physics compute the answer, so every prediction can be traced back to a
physical cause.
""")

    # ------------------------------------------------------------ 7 data
    s = d.content("The data", "The data: 1,501 lab results collected from 58 research papers",
                  "Most of the results say 'the membrane blocks it' — a trap that shaped the whole project.")
    for i, (num, lab) in enumerate([("1,501", "measurements"), ("58", "research papers"),
                                    ("176", "chemicals"), ("44", "membranes")]):
        y = 2.2 + i * 1.1
        text(s, 0.6, y, 2.0, 0.7, num, size=34, color=TEAL, bold=True)
        text(s, 2.55, y + 0.18, 2.2, 0.5, lab, size=16, color=INK, bold=True)
    cd = CategoryChartData()
    cd.categories = ["0–20%", "20–50%", "50–80%", "80–95%", "95–100%"]
    cd.add_series("Measurements", (109, 150, 270, 489, 483))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(5.0),
                            Inches(2.05), Inches(7.7), Inches(3.55), cd)
    ch = style_chart(gf.chart, [TEAL], number_format='0', font_size=12, gap=45)
    color_points(ch, [CORAL, CORAL, AMBER, TEAL, TEAL])
    ch.has_title = True
    ch.chart_title.text_frame.text = "How many measurements fall in each rejection range"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    rbox(s, 5.0, 5.8, 7.7, 0.95, AMBER_BG, radius=0.1)
    text(s, 5.3, 5.85, 7.2, 0.85,
         [[("Why it matters: ", {"bold": True, "color": AMBER}),
           ("65% of results are 80% or higher. A model can score well just by always saying "
            "“blocked” — and be useless for the leaky cases that matter.", {})]],
         size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
The dataset (the 'Nature paper' workbook) combines 58 published studies.
Look at the chart: only 109 results show low removal (0–20%). Nearly two
thirds are 80% or above. This imbalance is why a naive model can look
excellent while failing on exactly the chemicals that break through.
""")

    # ------------------------------------------------------------ 8 problem 1
    s = d.content("The data", "Problem 1 — Some rows described the wrong molecule",
                  "The chemical name was right, but the structure the computer read was a different chemical.")
    ps_card(s, 0.6, 2.2, 6.0, 2.55, "problem", "Right name, wrong chemistry", [
        "Every ‘Bromoform’ row carried the structure of a completely different molecule",
        "One ‘benzyl alcohol’ row was actually acetic acid (vinegar)",
        "The computer calculates size, charge and oiliness from the structure — so these rows fed it false chemistry",
    ])
    ps_card(s, 6.9, 2.2, 5.8, 2.55, "solution", "An identity check before anything else", [
        "Re-calculate each molecule’s weight from its structure",
        "Compare with the weight listed in the paper",
        "Mismatch → the row is set aside (quarantined), not silently used",
    ])
    stat(s, 0.6, 5.0, 3.8, "59 rows", "set aside (3.9%)", "by the weight check", color=GREEN,
         fill=GREEN_BG, h=1.6, num_size=32)
    ps_card(s, 4.7, 5.0, 8.0, 1.6, "caution", "The later audit found ~20 more",
            "A weight check cannot see a PFOS structure missing one fluorine atom. Next fix: check against official chemical IDs.",
            body_size=13)
    notes(s, """
Problem: the spreadsheet had the correct compound names, but for some rows the
structure code (SMILES) described another molecule. Because every descriptor
the model uses comes from that structure, these rows silently taught it wrong
chemistry. Solution: an identity guard that recomputes molecular weight from
the structure and quarantines mismatches — 59 rows. Honest caveat: in the
September audit I found about 20 more wrong rows that the weight check cannot
detect, so the next step is to check against official identifiers (InChIKey/CAS).
""")

    # ------------------------------------------------------------ 9 problem 2
    s = d.content("The data", "Problem 2 — The cleaning rule was throwing away good science",
                  "A rule meant to remove contradictions deleted a quarter of the data.")
    ps_card(s, 0.6, 2.2, 5.9, 2.75, "problem", "Comparing apples with oranges",
            "The rule said: same chemical + same pore size, but results differ by more than 30 points → contradiction → delete. "
            "It ignored the membrane type, pressure, pH, concentration, time and which lab did the test. "
            "Different conditions naturally give different results.", body_size=14)
    ps_card(s, 0.6, 5.15, 5.9, 1.7, "solution", "Compare like with like",
            "Only call two results contradictory if every condition matches.", body_size=14)
    # big comparison
    rbox(s, 6.9, 2.2, 5.8, 4.65, PALE, radius=0.06)
    text(s, 7.2, 2.4, 5.2, 0.4, "Rows flagged as ‘contradictory’", size=15, color=INK, bold=True)
    box(s, 7.3, 3.05, 3.9, 0.75, CORAL)
    text(s, 11.35, 3.1, 1.3, 0.7, "383", size=30, color=CORAL, bold=True)
    text(s, 7.3, 3.85, 4.5, 0.35, "old rule — 25.5% of all the data deleted", size=12, color=MUTED)
    box(s, 7.3, 4.5, 0.12, 0.75, GREEN)
    text(s, 7.6, 4.55, 1.3, 0.7, "2", size=30, color=GREEN, bold=True)
    text(s, 7.3, 5.3, 5.2, 0.35, "new rule — genuinely contradictory", size=12, color=MUTED)
    text(s, 7.2, 5.8, 5.3, 0.95,
         [[("99.5% ", {"bold": True, "color": CORAL}),
           ("of the deleted rows were legitimate — and they were the hard, membrane-dependent cases the model most needed.", {})]],
         size=13, color=INK)
    notes(s, """
This was the single most important data finding. The original cleaning rule
treated two results for the same chemical as a contradiction if they differed
by more than 30 points — without checking whether they came from different
membranes, pressures or pH values. It deleted 383 rows. When I matched every
condition, only one pair (2 rows) was truly contradictory — and even that
turned out to be a mislabelled molecule. So the 'cleaning' was deleting real
science, preferentially the difficult cases.
""")

    # ------------------------------------------------------------ 10 problem 3
    s = d.content("The data", "Problem 3 — Guesses looked exactly like measurements",
                  "When a value was missing, a default was filled in — and nothing downstream could tell the difference.")
    ps_card(s, 0.6, 2.2, 5.9, 2.2, "problem", "Silent defaults",
            "A missing pH became 7.0, a missing salt level became 10 mM — and the equations treated them as if a lab had measured them.",
            body_size=14)
    ps_card(s, 0.6, 4.6, 5.9, 2.25, "solution", "Every number carries a label", [
        "Where it came from: measured / estimated from similar rows / default",
        "A plausible range and a confidence score",
        "Units converted once, at a single checkpoint",
    ], body_size=14)
    text(s, 6.9, 2.2, 5.8, 0.4, "What a labelled value looks like", size=14, color=TEAL, bold=True)
    for i, (name, val, src, conf, col) in enumerate([
            ("pH", "6.8", "measured", 0.95, GREEN),
            ("Pore size", "0.42 nm", "similar membranes", 0.60, AMBER),
            ("Salt level", "10 mM", "default guess", 0.30, CORAL)]):
        y = 2.7 + i * 1.35
        rbox(s, 6.9, y, 5.8, 1.15, PALE, radius=0.1)
        text(s, 7.15, y + 0.12, 2.2, 0.4, name, size=14, color=MUTED, bold=True)
        text(s, 7.15, y + 0.45, 2.2, 0.6, val, size=24, color=INK, bold=True)
        text(s, 9.4, y + 0.15, 2.0, 0.4, "source", size=11, color=MUTED)
        text(s, 9.4, y + 0.45, 2.0, 0.5, src, size=14, color=col, bold=True)
        text(s, 11.35, y + 0.15, 1.2, 0.4, "trust", size=11, color=MUTED)
        box(s, 11.35, y + 0.6, 1.1, 0.16, LINE)
        box(s, 11.35, y + 0.6, 1.1 * conf, 0.16, col)
    notes(s, """
Problem: missing values were quietly replaced with defaults, so a guessed
salt concentration looked identical to a measured one. Solution: a
provenance system — every value carries its source, a plausible range and a
confidence score, and all unit conversions happen at one checkpoint. This is
what later lets the model reduce its trust when inputs are guessed.
""")

    # ------------------------------------------------------------ 11 timeline
    s = d.content("Four attempts", "Four attempts in seven months — each one taught me something",
                  "Build, test honestly, find the flaw, rebuild. The failures are as much a result as the final model.")
    steps = [
        ("1", "Pure AI", "Feb – Jul", "Learned patterns from the table of results.", "Looked excellent, failed on leaky cases", CORAL),
        ("2", "Pure physics", "Jun – Aug", "Equations for the six reasons.", "Predicted ~100% removal for most failures", CORAL),
        ("3", "Physics + AI fix-up", "Aug", "AI added a correction to the physics answer.", "The AI did all the work", CORAL),
        ("4", "Gated & coupled", "25 Aug", "Rebuilt physics; AI may only turn named knobs.", "Accepted design — still being improved", GREEN),
    ]
    box(s, 1.0, 2.75, 11.3, 0.06, LINE)
    for i, (num, name, when, what, verdict, col) in enumerate(steps):
        x = 0.6 + i * 3.1
        badge(s, x + 0.1, 2.4, 0.8, num, TEAL if i < 3 else GREEN, size=24)
        text(s, x + 1.05, 2.42, 1.9, 0.4, when, size=12, color=MUTED, bold=True)
        rbox(s, x, 3.45, 2.85, 3.3, PALE, radius=0.07)
        text(s, x + 0.22, 3.6, 2.45, 0.5, name, size=19, color=INK, bold=True)
        text(s, x + 0.22, 4.15, 2.45, 1.2, what, size=14, color=BODY)
        rbox(s, x + 0.15, 5.45, 2.55, 1.1, CORAL_BG if col == CORAL else GREEN_BG, radius=0.1)
        text(s, x + 0.3, 5.5, 2.3, 1.0, verdict, size=13, color=col, bold=True,
             anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
The overview of the four attempts. Attempts 1–3 were each replaced because a
careful test exposed a flaw. Attempt 4 is the design I defend: rebuilt
physics with independent pathways and 'gates', plus an AI that can only adjust
named physical settings. In September I also ran an independent audit, which
is chapter 5.
""")

    # ------------------------------------------------------------ 12 attempt 1
    s = d.content("Four attempts", "Attempt 1 — Pure AI looked excellent… on the easy cases",
                  "It learned the shortcut “almost everything is blocked”.")
    rbox(s, 0.6, 2.2, 5.9, 2.35, GREEN_BG, radius=0.07)
    text(s, 0.9, 2.3, 5.3, 0.4, "WHAT THE HEADLINE SAID", size=11, color=GREEN, bold=True)
    text(s, 0.9, 2.65, 2.6, 0.8, "1.3", size=44, color=GREEN, bold=True)
    text(s, 0.9, 3.45, 2.6, 0.9, "points average error on high-removal cases", size=13, color=INK)
    text(s, 3.6, 2.65, 2.7, 0.8, "99.3%", size=44, color=GREEN, bold=True)
    text(s, 3.6, 3.45, 2.7, 0.9, "of high-removal cases called correctly", size=13, color=INK)
    rbox(s, 6.9, 2.2, 5.8, 2.35, CORAL_BG, radius=0.07)
    text(s, 7.2, 2.3, 5.3, 0.4, "WHAT THE LEAKY CASES SHOWED (149 test rows)", size=11, color=CORAL, bold=True)
    text(s, 7.2, 2.65, 2.6, 0.8, "28", size=44, color=CORAL, bold=True)
    text(s, 7.2, 3.45, 2.6, 0.9, "points average error", size=13, color=INK)
    text(s, 9.9, 2.65, 2.7, 0.8, "57%", size=44, color=CORAL, bold=True)
    text(s, 9.9, 3.45, 2.7, 0.9, "wrongly predicted as ‘blocked’", size=13, color=INK)
    ps_card(s, 0.6, 4.8, 5.9, 2.0, "problem", "Two hidden flaws",
            "It guessed ‘high’ because most answers are high. And the test mixed in chemicals it had already seen in training — memory, not understanding.",
            body_size=13)
    ps_card(s, 6.9, 4.8, 5.8, 2.0, "solution", "Two new testing rules",
            "Always report the error band by band (low, middle, high). Always test on chemicals the model has never seen.",
            body_size=13)
    notes(s, """
The first model was a standard machine-learning pipeline. Its headline was
superb: about 1.3 points of error above 90% removal. But on the 149 test rows
with low removal it was off by 28 points on average and called 57% of them
'blocked'. Two causes: the data imbalance, and a random split that let the
same chemical appear in training and testing. The fixes became permanent
rules: band-by-band reporting and chemical-disjoint testing.
""")

    # ------------------------------------------------------------ 13 fair testing
    s = d.content("Four attempts", "The fix: test only on chemicals the model has never seen",
                  "Like an exam with new questions, instead of re-marking the homework.")
    buckets = [("Training", "780", "rows", "108 chemicals", "The model learns from these", TEAL),
               ("Tuning", "293", "rows", "36 chemicals", "Used to choose settings", TEAL_2),
               ("Final exam", "369", "rows", "36 chemicals", "Touched once, at the end", INK)]
    for i, (name, n, u, mol, role, col) in enumerate(buckets):
        x = 0.6 + i * 4.15
        rbox(s, x, 2.3, 3.85, 3.0, PALE, radius=0.07)
        badge(s, x + 0.3, 2.55, 0.55, str(i + 1), col, size=18)
        text(s, x + 1.05, 2.55, 2.6, 0.5, name, size=20, color=INK, bold=True)
        text(s, x + 0.3, 3.25, 3.3, 0.8, [[(n, {"size": 44, "bold": True, "color": col}),
                                           ("  " + u, {"size": 16, "color": MUTED})]])
        text(s, x + 0.3, 4.1, 3.3, 0.4, mol, size=16, color=INK, bold=True)
        text(s, x + 0.3, 4.5, 3.3, 0.6, role, size=14, color=MUTED)
    for i in range(2):
        block_arrow(s, 4.47 + i * 4.15, 3.6, 0.26, 0.4, LINE)
    rbox(s, 0.6, 5.6, 12.1, 1.15, AQUA, radius=0.1)
    text(s, 0.95, 5.65, 11.5, 1.05,
         [[("The rule: ", {"bold": True, "color": TEAL}),
           ("each chemical lives in exactly one bucket. If the model has seen caffeine in training, "
            "caffeine can never appear in its exam.", {})]],
         size=16, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
The molecule-disjoint split. After removing the 59 misidentified rows, 1,442
rows remain. They are split by chemical, not by row: 780 training rows (108
chemicals), 293 tuning rows (36 chemicals), and a final 369-row exam of 36
chemicals the model never saw. This is the only fair way to measure whether it
generalises to new chemicals.
""")

    # ------------------------------------------------------------ 14 attempt 2
    s = d.content("Four attempts", "Attempt 2 — Physics engine: one zero ruins everything",
                  "I wrote equations for each of the six reasons. But they were multiplied together.")
    text(s, 0.6, 2.2, 12, 0.4, "How the engine combined the reasons (simplified)", size=14,
         color=TEAL, bold=True)
    chain = [("size", "0.0006", CORAL), ("charge", "0.9", TEAL), ("water jacket", "0.8", TEAL),
             ("other", "0.95", TEAL)]
    for i, (lab, val, col) in enumerate(chain):
        x = 0.6 + i * 2.35
        rbox(s, x, 2.7, 1.85, 1.3, CORAL_BG if col == CORAL else PALE, radius=0.12)
        text(s, x, 2.8, 1.85, 0.6, val, size=26, color=col, bold=True, align=PP_ALIGN.CENTER)
        text(s, x, 3.4, 1.85, 0.4, lab, size=13, color=INK, align=PP_ALIGN.CENTER)
        if i < 3:
            text(s, x + 1.85, 2.95, 0.5, 0.6, "×", size=28, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, 9.95, 2.95, 0.5, 0.6, "=", size=28, color=MUTED, align=PP_ALIGN.CENTER)
    rbox(s, 10.5, 2.7, 2.2, 1.3, INK, radius=0.12)
    text(s, 10.5, 2.78, 2.2, 0.6, "≈ 0 passes", size=22, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    text(s, 10.5, 3.38, 2.2, 0.5, "→ “100% blocked”", size=13, color="9FE0D6", align=PP_ALIGN.CENTER)
    ps_card(s, 0.6, 4.25, 6.0, 2.65, "problem", "One tiny number hid all the others", [
        "Size factor near zero → answer ~100% removal, whatever else was true",
        "34 worst test rows: all over-predicted, by 72.6 points on average",
        "Charge effect cut by 90% → error changed by only 0.003 points",
    ], body_size=13)
    ps_card(s, 6.9, 4.25, 5.8, 2.65, "solution", "Find out which part is to blame",
            "I switched each reason on and off in every combination (16 per row) and measured its fair share of the error. "
            "The size step caused most of it — which pointed straight at the bugs on the next slide.",
            body_size=13)
    notes(s, """
The physics engine (1,898 lines, 24 tunable constants) multiplied the
'pass-through' factors of each mechanism. Multiplication is fragile: if one
factor is almost zero, the product is almost zero and the other mechanisms stop
mattering. On the 34 largest-error test rows the physics over-predicted every
row by 72.6 points on average. To find the culprit fairly, I used a
Shapley-style attribution: every on/off combination of the four barriers,
16 per row. The size (steric) step carried most of the error.
""")

    # ------------------------------------------------------------ 15 four bugs
    s = d.content("Four attempts", "Four hidden bugs I found inside the physics — and how I fixed each",
                  "Each one was confirmed by a ‘what if’ test: change one thing, see if the answer moves.")
    bugs = [
        ("The backup path was switched off",
         "When the sieve looked closed, the code ignored the ‘dissolve through the plastic’ path entirely. Making the plastic 10× more permeable changed nothing.",
         "Separate paths that add up — one closed path can no longer cancel another."),
        ("The oily-molecule shortcut was disabled",
         "The code had a route for oily molecules, but its strength was set to zero, so it never did anything.",
         "Gave it a proper on/off rule and let calibration set its strength."),
        ("A unit mix-up",
         "Two sizes were compared in different units, making one ratio wrong by a factor of about a billion.",
         "All unit conversions now happen once, at a single checkpoint."),
        ("The leak allowance was too small",
         "Even the maximum allowed leak could not explain chemicals that are barely removed at all.",
         "An explicit, limited ‘defect’ path added after everything else."),
    ]
    for i, (title, prob, fix) in enumerate(bugs):
        r, c = divmod(i, 2)
        x = 0.6 + c * 6.15
        y = 2.2 + r * 2.35
        rbox(s, x, y, 5.95, 2.15, PALE, radius=0.06)
        badge(s, x + 0.22, y + 0.22, 0.5, str(i + 1), CORAL, size=16)
        text(s, x + 0.9, y + 0.22, 4.9, 0.45, title, size=16, color=INK, bold=True)
        text(s, x + 0.9, y + 0.66, 4.85, 0.85, prob, size=12, color=BODY)
        badge(s, x + 0.9, y + 1.62, 0.3, "✓", GREEN, size=11)
        text(s, x + 1.3, y + 1.55, 4.5, 0.55, fix, size=12, color=GREEN, bold=True)
    notes(s, """
Four verified defects (Master report section 13.5).
1) A shortcut: if the reflection coefficient was above 0.9999 the code set
rejection to exactly 1 and ignored the parallel solution-diffusion path —
proven because a tenfold polymer permeability produced zero change.
2) The hydrophobic bypass existed with gain = 0.
3) A unit error in the LSER size ratio.
4) Defect bounds too small to explain very low rejection.
Each fix is structural, not a re-tuning.
""")

    # ------------------------------------------------------------ 16 flag vs gate
    s = d.content("Four attempts", "The biggest lesson: a warning light that isn’t connected to anything",
                  "The engine detected that its own assumption had broken — and carried on unchanged.")
    rbox(s, 0.6, 2.2, 5.9, 3.0, CORAL_BG, radius=0.07)
    badge(s, 0.9, 2.45, 0.6, "!", CORAL, size=22)
    text(s, 1.7, 2.45, 4.6, 0.5, "A flag (what I had)", size=20, color=INK, bold=True)
    text(s, 0.95, 3.25, 5.3, 1.9,
         "The engine raised ‘my size assumption has broken down’ for small oily molecules. "
         "But the flag was only passed to the AI as a hint. The physics itself kept using the broken assumption.",
         size=15, color=BODY)
    rbox(s, 6.9, 2.2, 5.8, 3.0, GREEN_BG, radius=0.07)
    badge(s, 7.2, 2.45, 0.6, "✓", GREEN, size=22)
    text(s, 8.0, 2.45, 4.6, 0.5, "A gate (what I built)", size=20, color=INK, bold=True)
    text(s, 7.25, 3.25, 5.2, 1.9,
         "A gate is a warning wired to something: when it fires, it changes how much a mechanism contributes. "
         "Like a car warning light that is connected to the brakes.",
         size=15, color=BODY)
    rbox(s, 0.6, 5.5, 12.1, 1.25, INK, radius=0.1)
    text(s, 0.95, 5.55, 11.5, 1.15,
         [[("The test I now apply to every warning:  ", {"bold": True, "color": "9FE0D6"}),
           ("if switching it on or off changes nothing downstream, it is decoration, not physics.",
            {"color": WHITE})]],
         size=18, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
This is the conceptual heart of the thesis. A diagnostic flag records a
condition; a gate controls a consumer. My engine had a flag called
'steric breakdown' that correctly fired, but nothing consumed it except the
machine-learning feature list. The audit also found 13 gates that did not work
properly and 20 that were missing. The rule — a gate must change something —
became a test in the code.
""")

    # ------------------------------------------------------------ 17 attempt 3
    s = d.content("Four attempts", "Attempt 3 — Physics plus an AI fix-up: good numbers, wrong reasons",
                  "The physics gives an answer; the AI adds a correction on top.")
    text(s, 0.6, 2.25, 6, 0.4, "How it worked", size=14, color=TEAL, bold=True)
    flow = [("Physics answer", "e.g. 100%", PALE), ("+ AI correction", "e.g. −54", AMBER_BG),
            ("= Final answer", "46%", AQUA)]
    for i, (a, b, f) in enumerate(flow):
        x = 0.6 + i * 2.05
        rbox(s, x, 2.75, 1.8, 1.4, f, radius=0.1)
        text(s, x, 2.85, 1.8, 0.5, a, size=13, color=INK, bold=True, align=PP_ALIGN.CENTER)
        text(s, x, 3.35, 1.8, 0.6, b, size=22, color=INK, bold=True, align=PP_ALIGN.CENTER)
    stat(s, 6.9, 2.2, 2.7, "29 → 13", "points average error", "physics alone → with AI fix-up",
         color=GREEN, num_size=34)
    stat(s, 9.9, 2.2, 2.8, "−54", "points: biggest ‘corrections’", "the AI was overruling physics",
         color=CORAL, num_size=34)
    ps_card(s, 0.6, 4.5, 6.0, 2.3, "problem", "Replacing, not correcting",
            "The physics said ~100% for almost everything (its tuned settings were never actually loaded). "
            "The AI supplied the real answer — so the ‘physics’ label explained nothing.",
            body_size=13)
    ps_card(s, 6.9, 4.5, 5.8, 2.3, "solution", "Ban free-form corrections",
            "The AI is no longer allowed to add points to the answer. It may only act through named physical settings (attempt 4).",
            body_size=13)
    notes(s, """
The residual hybrid reduced its own holdout error from 29.3 to 12.8 points,
which looks like success. But the corrections were enormous — up to −54
points — because the physics output was essentially constant at about 100%.
The audit later showed why: the saved model had been built with default,
uncalibrated physics settings. An AI that overrides physics by 54 points is
replacing the model, not correcting it. So I banned additive corrections.
""")

    # ------------------------------------------------------------ 18 attempt 4 parallel
    s = d.content("Four attempts", "Attempt 4 — Rebuilt the physics as parallel paths",
                  "A molecule can cross the membrane in several independent ways. One closed door no longer locks every door.")
    text(s, 0.6, 2.2, 7, 0.4, "Four independent ways through — their flows add up", size=14, color=TEAL, bold=True)
    rbox(s, 0.6, 2.7, 1.6, 3.6, PALE, radius=0.08)
    text(s, 0.6, 4.1, 1.6, 0.8, "Water + pollutant", size=14, color=INK, bold=True, align=PP_ALIGN.CENTER)
    paths = [("Through the pores", "stopped by size, charge, water jacket", TEAL),
             ("Dissolving through the plastic", "dense membranes", TEAL_2),
             ("Oily-molecule shortcut", "small, oily, uncharged", AMBER),
             ("Leaks / defects", "small, fixed fraction", CORAL)]
    for i, (a, b, col) in enumerate(paths):
        y = 2.7 + i * 0.93
        arrow(s, 2.3, 4.5, 3.05, y + 0.37, MUTED, 1.5)
        rbox(s, 3.1, y, 4.1, 0.78, PALE, radius=0.15)
        box(s, 3.25, y + 0.22, 0.34, 0.34, col, shape=MSO_SHAPE.OVAL)
        text(s, 3.75, y + 0.06, 3.4, 0.35, a, size=13, color=INK, bold=True)
        text(s, 3.75, y + 0.4, 3.4, 0.35, b, size=11, color=MUTED)
        arrow(s, 7.25, y + 0.37, 7.95, 4.5, MUTED, 1.5)
    rbox(s, 8.0, 3.85, 1.6, 1.3, INK, radius=0.1)
    text(s, 8.0, 3.95, 1.6, 1.1, "Total that gets through", size=13, color=WHITE, bold=True,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    stat(s, 10.0, 2.3, 2.7, "−5.6", "points error", "on high-removal cases — the largest physics gain in the project",
         color=GREEN, num_size=40)
    ps_card(s, 10.0, 4.55, 2.7, 1.75, "info", "Built fresh",
            "New code that never reuses the old engine.", body_size=12)
    notes(s, """
The independent gated simulator (src/gated_hybrid_simulator.py). Pore
transport, solution-diffusion, a hydrophobic path and a defect path are
computed separately and ADDED, so a saturated steric factor on one path can
no longer erase the others. Version 2 wired in more dataset fields and a
'consensus' gate for high rejection, improving the 80–100% band by 5.6 points.
""")

    # ------------------------------------------------------------ 19 gates
    s = d.content("Four attempts", "How a gate decides how much a mechanism counts",
                  "Each mechanism gets a dial from 0 (ignore) to 1 (full effect), made from three questions.")
    qs = [("Does this effect apply here?", "Charge repulsion does nothing to an uncharged molecule.", TEAL),
          ("Do I trust the inputs?", "A measured value counts more than a default guess.", AMBER),
          ("Have I seen cases like this?", "Far outside the training data → be cautious.", CORAL)]
    for i, (q, ex, col) in enumerate(qs):
        x = 0.6 + i * 3.35
        rbox(s, x, 2.2, 3.0, 2.55, PALE, radius=0.08)
        badge(s, x + 0.25, 2.4, 0.55, str(i + 1), col, size=18)
        text(s, x + 0.25, 3.05, 2.6, 0.8, q, size=16, color=INK, bold=True)
        text(s, x + 0.25, 3.85, 2.6, 0.9, ex, size=13, color=BODY)
        if i < 2:
            text(s, x + 3.0, 3.1, 0.35, 0.6, "×", size=26, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, 10.65, 3.1, 0.35, 0.6, "=", size=26, color=MUTED, align=PP_ALIGN.CENTER)
    rbox(s, 11.0, 2.2, 1.7, 2.55, INK, radius=0.08)
    text(s, 11.0, 2.5, 1.7, 0.8, "gate", size=16, color="9FE0D6", bold=True, align=PP_ALIGN.CENTER)
    text(s, 11.0, 3.05, 1.7, 0.9, "0 – 1", size=28, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    ps_card(s, 0.6, 5.05, 6.0, 1.75, "info", "14 gates in the final engine",
            "Size, charge, water jacket, dissolving, oily shortcut, leaks, sticking, membrane identity, a ‘consensus’ gate for very high removal and a ‘conflict’ gate when mechanisms disagree.",
            body_size=12)
    ps_card(s, 6.9, 5.05, 5.8, 1.75, "caution", "A gate is not a probability",
            "A gate of 0.9 means ‘inputs look usable’, not ‘90% chance the answer is right’. Turning gates into real confidence ranges is a next step.",
            body_size=12)
    notes(s, """
Every gate in the new engine is applicability × input confidence × domain
confidence. Honest caveat for the committee: these gates are not calibrated
probabilities, and the September audit found that when a gate's confidence
drops, the mechanism fades toward 'no exclusion', which quietly pushes
predictions toward lower removal. Fixing that is in the roadmap.
""")

    # ------------------------------------------------------------ 20 coupled
    s = d.content("Four attempts", "Final design: the AI turns labelled knobs, physics answers",
                  "Like a mechanic adjusting labelled screws — never repainting the speedometer.")
    loop = [("1", "Your inputs", "chemical, membrane, pH, pressure…"),
            ("2", "Physics, first run", "all six reasons, gated"),
            ("3", "AI suggests small tweaks", "to 13 named knobs, each with limits"),
            ("4", "Safety dials shrink tweaks", "when inputs are guessed or unfamiliar"),
            ("5", "Physics, second run", "with the tweaked knobs"),
            ("6", "Answer + explanation", "which mechanism, which knob moved")]
    for i, (n, a, b) in enumerate(loop):
        r, c = divmod(i, 3)
        x = 0.6 + c * 4.15
        y = 2.2 + r * 1.75
        rbox(s, x, y, 3.7, 1.45, AQUA if i in (2, 3) else PALE, radius=0.1)
        badge(s, x + 0.2, y + 0.42, 0.6, n, TEAL if i not in (2, 3) else AMBER, size=18)
        text(s, x + 1.0, y + 0.25, 2.6, 0.45, a, size=15, color=INK, bold=True)
        text(s, x + 1.0, y + 0.72, 2.6, 0.6, b, size=12, color=MUTED)
        if c < 2:
            block_arrow(s, x + 3.75, y + 0.55, 0.33, 0.35, LINE)
    rbox(s, 0.6, 5.85, 12.1, 0.95, INK, radius=0.1)
    text(s, 0.95, 5.9, 11.5, 0.85,
         [[("Guarantee: ", {"bold": True, "color": "9FE0D6"}),
           ("there is no path from the AI to the answer that skips the physics. Every prediction can be traced to a named mechanism.",
            {"color": WHITE})]],
         size=17, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
The coupled V3 model. The AI (an ExtraTrees model) predicts bounded changes to
13 named physical parameters — pore size, pore transport, charge strength,
leak fractions, and so on. Those changes are shrunk when inputs are guessed or
unfamiliar, and the full equation graph is re-run. There is no additive
residual. The one honest footnote: the physics includes a per-membrane
correction learned from training data, which is empirical rather than purely
mechanistic.
""")

    # ------------------------------------------------------------ 21 knobs chart
    s = d.content("Four attempts", "Which knobs did the training ask the AI to turn?",
                  "Almost all the adjustment went into the pores — the model is telling us where the physics is weakest.")
    labels = ["Pore flow", "Pore size", "Leaks (NF)", "Surface build-up", "Water-shell energy",
              "Dehydration", "Charge repulsion", "Leaks (RO)", "Wetting", "High-removal gate",
              "Dissolving (SD)", "Oily shortcut"]
    vals = [0.3410, 0.1952, 0.0242, 0.0221, 0.0204, 0.0174, 0.0046, 0.0041, 0.0014, 0.0006,
            0.0002, 0.0001]
    cd = CategoryChartData()
    cd.categories = list(reversed(labels))
    cd.add_series("Average adjustment", list(reversed(vals)))
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(2.0),
                            Inches(7.6), Inches(4.8), cd)
    ch = style_chart(gf.chart, [TEAL], number_format='0.000', font_size=11, gap=35)
    pts = [LINE] * 10 + [TEAL, TEAL]
    color_points(ch, pts)
    ps_card(s, 8.6, 2.2, 4.1, 2.2, "info", "What it means",
            "Pore flow and pore size are adjusted 10–100× more than anything else. The membrane’s pore description is the weak point.",
            body_size=13)
    ps_card(s, 8.6, 4.6, 4.1, 2.2, "caution", "Honest footnote",
            "These are the adjustments the training targets asked for (average size of the change, log scale), not a proof of cause.",
            body_size=13)
    notes(s, """
Values are the mean absolute log-scale modifier targets by parameter
(results/coupled_gated_hybrid_results.json, final_sensitivity). Pore diffusion
scale 0.341 and pore scale 0.195 dominate; everything else is at least ten
times smaller. The audit found why: the pore-size and molecule-size data use
inconsistent formulas, so the model has to keep correcting the pore.
Footnote: these are training targets, not modifiers measured at test time.
""")

    # ------------------------------------------------------------ 22 results
    s = d.content("Testing honestly", "Results on 369 measurements of never-seen chemicals",
                  "Average miss in percentage points — lower is better.")
    cd = CategoryChartData()
    cd.categories = ["Physics only\n(attempt 4)", "Physics + AI fix-up\n(attempt 4 v2)",
                     "Final design\n(coupled)", "Old production\nmodel *"]
    cd.add_series("Average miss (points)", (13.20, 12.68, 12.29, 10.55))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(2.0),
                            Inches(7.4), Inches(4.4), cd)
    ch = style_chart(gf.chart, [TEAL], number_format='0.00', font_size=12, gap=55)
    color_points(ch, [LINE, TEAL_2, TEAL, "B8C4C7"])
    text(s, 0.6, 6.45, 7.4, 0.4, "* The old model had already seen most of these chemicals — see slide 25.",
         size=11, color=MUTED, italic=True)
    stat(s, 8.5, 2.2, 4.2, "12.3", "points average miss", "final design, on chemicals it never saw",
         color=TEAL, fill=AQUA, h=1.6, num_size=34)
    stat(s, 8.5, 4.0, 4.2, "−0.15", "average bias", "but this hides large opposite errors (next slide)",
         color=AMBER, fill=AMBER_BG, h=1.6, num_size=34)
    text(s, 8.5, 5.8, 4.2, 0.9,
         "Final design beats physics alone by 0.9 points and the free-form AI fix-up by 0.4 points.",
         size=13, color=BODY)
    notes(s, """
From results/coupled_gated_hybrid_results.json. The final coupled design
scores 12.29 points MAE on 369 rows of 36 unseen chemicals, versus 13.20 for
physics alone and 12.68 for the additive-correction version. The old
production model appears better at 10.55 — but chapter 5 shows that
comparison was not fair.
""")

    # ------------------------------------------------------------ 23 by band
    s = d.content("Testing honestly", "The average hides where the model still fails",
                  "It is accurate for chemicals that are mostly blocked, and still far off for the leaky ones.")
    cd = CategoryChartData()
    cd.categories = ["0–20%\n(16 rows)", "20–40%\n(24)", "40–60%\n(22)", "60–80%\n(47)", "80–100%\n(260)"]
    cd.add_series("Physics only", (46.57, 39.02, 23.15, 14.78, 7.64))
    cd.add_series("Final design", (39.53, 29.73, 15.66, 12.57, 8.66))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.95),
                            Inches(7.3), Inches(4.85), cd)
    style_chart(gf.chart, ["B8C4C7", TEAL], legend=True, number_format='0', font_size=12, gap=70)
    gf.chart.value_axis.has_title = False
    text(s, 0.6, 6.8, 7.8, 0.3, "Average miss (points) by the true rejection range", size=11, color=MUTED)
    ps_card(s, 8.3, 2.1, 4.4, 2.35, "problem", "Leaky cases still too high",
            "For chemicals that are barely removed, it still says ‘mostly removed’ — about 40 points too high.",
            body_size=13)
    ps_card(s, 8.3, 4.6, 4.4, 2.2, "info", "Why the average looks good",
            "70% of the test rows are in the 80–100% range, where the model is already accurate.",
            body_size=13)
    notes(s, """
Band-by-band MAE on the same 369 rows. The coupled model improves every band
below 80% substantially (for example 23.1 → 15.7 in the 40–60% band), but
is still about 40 points too high on the 16 rows where almost nothing is
removed — small neutral molecules and weak acids on loose NF membranes. The
average looks good only because 260 of the 369 rows sit in the 80–100% band.
""")

    # ------------------------------------------------------------ 24 external
    s = d.content("Testing honestly", "Tests on data from other research groups",
                  "The toughest check: measurements the model never touched, from different labs.")
    rbox(s, 0.6, 2.2, 7.6, 4.6, PALE, radius=0.05)
    text(s, 0.9, 2.35, 7.0, 0.45, "PFAS ‘forever chemicals’: 2,170 measurements, 62 papers", size=17,
         color=INK, bold=True)
    stat(s, 0.9, 2.95, 2.3, "10.6", "average miss", "old production model", color=TEAL, num_size=34)
    stat(s, 3.45, 2.95, 2.3, "3.0", "on RO membranes", "excellent", color=GREEN, num_size=34)
    stat(s, 5.85, 2.95, 2.2, "11.2", "on NF membranes", "weaker", color=AMBER, num_size=34)
    rbox(s, 0.9, 4.55, 7.0, 2.05, CORAL_BG, radius=0.07)
    text(s, 1.15, 4.65, 6.6, 1.9,
         [[("Honest problem (found in the audit): ", {"bold": True, "color": CORAL}),
           ("always guessing the typical value would miss by only 8.9 — so on PFAS the model is not yet adding value. "
            "The final design has not been run on PFAS yet.", {})],
          [("Fix: ", {"bold": True, "color": GREEN}),
           ("run the final design on PFAS, always show the ‘typical value’ baseline, and learn from the salt and organic-matter data this set contains.", {})]],
         size=13, color=INK, spacing=6)
    rbox(s, 8.5, 2.2, 4.2, 4.6, PALE, radius=0.05)
    text(s, 8.8, 2.35, 3.7, 0.8, "Pharmaceuticals: 16 measurements (Radjenović 2008)", size=16,
         color=INK, bold=True)
    text(s, 8.8, 3.2, 3.7, 0.8, "13 – 14", size=34, color=TEAL, bold=True)
    text(s, 8.8, 3.95, 3.7, 0.4, "points average miss, every model", size=13, color=INK)
    ps_card(s, 8.65, 4.55, 3.9, 2.05, "caution", "Too small to decide",
            "With 16 rows the uncertainty is ±8 points. It should never decide which model wins.",
            body_size=12)
    notes(s, """
External PFAS corpus (Tomsovic et al., ES&T 2026): 2,170 uncensored
measurements. The old production hybrid scores 10.58 MAE — 2.96 on RO and
11.20 on NF. My audit then checked a trivial baseline: predicting the corpus
median for every row gives 8.86, and the model's R² is −0.54. So the
honest statement is that the model is not yet useful on PFAS, and the final
design has not been evaluated there yet. The 16-row Radjenović check has
bootstrap intervals about ±8 points wide, so it cannot separate models.
""")

    # ------------------------------------------------------------ 25 promotion
    s = d.content("Testing honestly", "Was the final design ready to replace the old model?",
                  "In August I said no. The September audit showed the comparison itself was unfair.")
    ps_card(s, 0.6, 2.2, 5.9, 2.1, "result", "August decision: not promoted",
            "The old model scored 10.55 vs 12.29 for the new design, so I refused to promote it.",
            body_size=14)
    ps_card(s, 0.6, 4.5, 5.9, 2.3, "problem", "The old model had seen the exam",
            "It had been trained on 28 of the 36 ‘unseen’ test chemicals — 251 of the 369 exact rows. Its score was partly memory.",
            body_size=14)
    cd = CategoryChartData()
    cd.categories = ["Old production model", "Final design (coupled)"]
    cd.add_series("Average miss (points)", (22.21, 18.97))
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(6.9), Inches(2.55),
                            Inches(5.8), Inches(2.4), cd)
    ch = style_chart(gf.chart, [TEAL], number_format='0.00', font_size=13, gap=40)
    color_points(ch, ["B8C4C7", GREEN])
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = 25
    text(s, 6.9, 2.15, 5.8, 0.4, "On the 42 rows NEITHER model had ever seen", size=15, color=INK, bold=True)
    ps_card(s, 6.9, 5.1, 5.8, 1.7, "solution", "The fair re-test",
            "On genuinely new chemicals the new design is better. Next: retrain the old model on the same split, then decide.",
            body_size=13)
    notes(s, """
I reconstructed the old model's training split exactly (same cleaning rule
and seeds). 327 of the 369 holdout rows involve chemicals it trained on, and
251 rows are literally in its training set. On the 42 rows neither model saw,
the old model misses by 22.21 points and the coupled design by 18.97. So the
August 'not promoted' verdict rested on a contaminated comparison. The proper
fix is to retrain the old model on the same split before making the decision.
""")

    # ------------------------------------------------------------ 26 audit overview
    s = d.content("The audit", "My September audit: equations, data and claims",
                  "The aim: find exactly what is missing, and what every fix would take.")
    stats6 = [("119", "equations in my reference handbook", TEAL),
              ("16", "used exactly in the prediction path", AMBER),
              ("63", "not implemented at all", CORAL),
              ("0 of 1,501", "rows record every condition the full physics needs", CORAL),
              ("15 of 47", "spreadsheet columns the final model actually uses", AMBER),
              ("34", "new equations specified — 19 buildable today", GREEN)]
    for i, (num, lab, col) in enumerate(stats6):
        r, c = divmod(i, 3)
        x = 0.6 + c * 4.15
        y = 2.2 + r * 2.3
        rbox(s, x, y, 3.85, 2.05, PALE, radius=0.08)
        text(s, x + 0.3, y + 0.25, 3.4, 0.9, num, size=38 if len(num) < 6 else 30, color=col, bold=True)
        text(s, x + 0.3, y + 1.15, 3.35, 0.8, lab, size=14, color=INK)
    notes(s, """
Summary of docs/HeatDraft_Gap_Audit_and_Improvement_Roadmap.md. The equation
handbook has 119 entries: 25 implemented exactly (16 live in the rejection
path), 25 simplified, 6 replaced by rough substitutes, 63 missing. No row in
the dataset records the full set of conditions (temperature, salt, water flux,
crossflow speed) that detailed membrane physics needs. The final model uses 15
of 47 spreadsheet columns. I specified 34 new or replacement equations.
""")

    # ------------------------------------------------------------ 27 audit physics problems
    s = d.content("The audit", "Problems the audit found in the physics — and the fix for each",
                  "Most are small code changes with a large effect.")
    rows = [
        ("A key formula had the wrong term", "Tight membranes over-predicted (0.92 instead of 0.48 in one case)", "Correct the exponent — a one-line fix"),
        ("Surface ‘crowding’ ignored", "Pollutant piles up at the membrane surface; the code computed it but never used it", "Add the standard film-theory correction"),
        ("Salt level guessed from the pollutant amount", "About 1,000× too low, so charge effects were wildly exaggerated", "Use real background salt levels, flag when unknown"),
        ("Tuned settings never loaded", "The old engine looked in the wrong folder and silently ran untuned", "Fix the path and stop with an error if missing"),
        ("Final engine has no water-flow equation", "Uses a rough stand-in for how pressure drives water through", "Replace with standard transport equations"),
        ("Pore and molecule sizes don’t match", "77.5% of molecules appear ‘bigger than the pores’", "Re-estimate each membrane’s pore size from its own data"),
    ]
    text(s, 0.95, 2.1, 3.5, 0.35, "What was wrong", size=12, color=CORAL, bold=True)
    text(s, 4.95, 2.1, 4.0, 0.35, "Why it matters", size=12, color=MUTED, bold=True)
    text(s, 9.25, 2.1, 3.4, 0.35, "The fix", size=12, color=GREEN, bold=True)
    for i, (a, b, c) in enumerate(rows):
        y = 2.5 + i * 0.73
        rbox(s, 0.6, y, 12.1, 0.63, PALE if i % 2 == 0 else WHITE, radius=0.15)
        badge(s, 0.7, y + 0.13, 0.37, "!", CORAL, size=12)
        text(s, 1.2, y + 0.06, 3.6, 0.55, a, size=13, color=INK, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 4.95, y + 0.06, 4.1, 0.55, b, size=12, color=BODY, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 9.25, y + 0.06, 3.35, 0.55, c, size=12, color=GREEN, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
Mapping to the audit IDs: ED-1 Spiegler–Kedem exponent uses sigma instead of
(1 − sigma); ED-2 the observed-rejection concentration-polarization correction
is missing; DG-3 the resolver sets ionic strength equal to the trace solute
concentration; SW-1 the calibration loader looks in src/ instead of models/;
ED-13 the V3 engine replaces water flux with P/(P+3); DG-2 pore radius and
Stokes radius come from inconsistent formulas.
""")

    # ------------------------------------------------------------ 28 missing data
    s = d.content("The audit", "The missing information: what the lab papers didn’t record",
                  "Detailed membrane physics needs these conditions — and the spreadsheet has none of them.")
    miss = [("Temperature", "changes water thickness and how fast molecules move"),
            ("Background salt", "controls how strongly charges repel"),
            ("Water flow rate", "how fast water is pushed through the membrane"),
            ("Cross-flow speed", "how well the surface is swept clean"),
            ("Membrane charge vs pH", "only one value per membrane is given"),
            ("Membrane thickness", "needed to turn permeability into transport")]
    for i, (a, b) in enumerate(miss):
        r, c = divmod(i, 2)
        x = 0.6 + c * 3.75
        y = 2.2 + r * 1.52
        rbox(s, x, y, 3.5, 1.32, PALE, radius=0.1)
        text(s, x + 0.2, y + 0.12, 1.2, 0.6, "0%", size=26, color=CORAL, bold=True)
        text(s, x + 1.35, y + 0.17, 2.05, 0.45, a, size=14, color=INK, bold=True)
        text(s, x + 1.35, y + 0.6, 2.05, 0.7, b, size=11, color=MUTED)
    text(s, 8.3, 2.2, 4.4, 0.4, "What I will do about it", size=16, color=GREEN, bold=True)
    fixes = [("Read the methods sections", "of the 58 source papers; the top 20 cover about 80% of the rows"),
             ("Build a ‘membrane passport’", "for the 16 most-used membranes: pore size, thickness, charge vs pH, permeability"),
             ("Use the PFAS dataset for training", "it does record salt, organic matter and temperature")]
    for i, (a, b) in enumerate(fixes):
        y = 2.75 + i * 1.35
        badge(s, 8.3, y + 0.05, 0.5, str(i + 1), GREEN, size=16)
        text(s, 9.0, y, 3.7, 0.4, a, size=14, color=INK, bold=True)
        text(s, 9.0, y + 0.38, 3.7, 0.8, b, size=12, color=BODY)
    notes(s, """
The data audit: flux, pure-water permeability, temperature, ionic strength,
crossflow velocity, isoelectric point and membrane thickness are all 0%
present. Pore radius is computed from MWCO and zeta potential is one number per
membrane even at pH 3. The plan: extract per-paper conditions, build a
membrane registry, and use the Tomsovic PFAS corpus (which has ionic strength
96.5%, DOC 98.6%, permeance 99.9%, temperature 80%) for training.
""")

    # ------------------------------------------------------------ 29 routing
    s = d.content("What comes next", "Next step 1: send each case to the right physics",
                  "One equation set cannot fit every membrane and every molecule. A ‘sorting step’ picks the right one.")
    rbox(s, 0.6, 3.35, 2.3, 1.6, INK, radius=0.1)
    text(s, 0.6, 3.45, 2.3, 1.4, "Sorting step\n(size, charge, oiliness, membrane type)",
         size=13, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    routes = [("Unfamiliar case", "say “I don’t know” + a range", MUTED),
              ("Dense RO, small uncharged", "dissolving-through physics", TEAL),
              ("Loose NF, uncharged", "sieve physics + pore-size spread", TEAL),
              ("Charged molecule", "charge + size physics", TEAL),
              ("Oily, early in the test", "sticking-then-breakthrough", AMBER),
              ("Both charges (zwitterion)", "special charge handling", AMBER),
              ("PFAS", "surfactant-aware PFAS physics", CORAL),
              ("Bigger than the pores", "only leaks can pass", CORAL)]
    block_arrow(s, 3.05, 3.9, 0.5, 0.5, LINE)
    for i, (a, b, col) in enumerate(routes):
        r, c = divmod(i, 2)
        x = 3.7 + c * 4.55
        y = 2.1 + r * 1.2
        rbox(s, x, y, 4.3, 1.0, PALE, radius=0.12)
        box(s, x + 0.2, y + 0.33, 0.34, 0.34, col, shape=MSO_SHAPE.OVAL)
        text(s, x + 0.72, y + 0.1, 3.5, 0.4, a, size=14, color=INK, bold=True)
        text(s, x + 0.72, y + 0.5, 3.5, 0.4, b, size=12, color=MUTED)
    text(s, 0.6, 5.3, 2.5, 1.5, "Soft blending, not hard switches — a borderline case uses a mix of routes.",
         size=12, color=BODY, italic=True)
    notes(s, """
Condition-based routing (Part G of the gap audit, routes R0–R7). A regime
classifier built from physically meaningful quantities — solute/pore size
ratio, Debye length over pore radius, speciation, logD, membrane class, PFAS
flag — assigns soft weights to expert equation chains. Each route has its
own small set of parameters and its own AI adjustment head. Blending is done
on passage fractions so mass is conserved.
""")

    # ------------------------------------------------------------ 30 gates next
    s = d.content("What comes next", "Next step 2: smarter safety dials and honest answer ranges",
                  "The model should give a range it can back up — and say “I don’t know” when it is out of its depth.")
    rbox(s, 0.6, 2.2, 5.9, 4.6, CORAL_BG, radius=0.06)
    text(s, 0.9, 2.35, 5.3, 0.45, "Today", size=20, color=CORAL, bold=True)
    bullets(s, 0.9, 2.95, 5.35, 3.8, [
        "Missing data quietly pushes answers toward ‘less removed’",
        "Trust levels are typed in by hand",
        "‘High / medium / low confidence’ comes from a gate that is not a probability",
        "One far-out input can hide among 37 normal ones",
        "The model always gives an answer",
    ], size=15, bullet_color=CORAL, gap=10)
    block_arrow(s, 6.6, 4.2, 0.3, 0.5, LINE)
    rbox(s, 7.0, 2.2, 5.7, 4.6, GREEN_BG, radius=0.06)
    text(s, 7.3, 2.35, 5.1, 0.45, "After the redesign", size=20, color=GREEN, bold=True)
    bullets(s, 7.3, 2.95, 5.2, 3.8, [
        "Missing data widens the range instead of shifting the answer",
        "Trust comes from where each value came from",
        "A range checked on real data: 80% of true results fall inside",
        "The single most unusual input decides how cautious to be",
        "The model can say “I don’t know” and give only a range",
    ], size=15, bullet_color=GREEN, gap=10)
    notes(s, """
Gating redesign (Part H of the gap audit): provenance-based confidence,
Monte Carlo uncertainty propagation instead of fading mechanisms toward zero,
worst-feature out-of-distribution distance, a clash gate fitted so conflict
rows never worsen, monotonic sign guards, and route-stratified conformal
prediction intervals. The server should report intervals rather than
gate-derived confidence labels.
""")

    # ------------------------------------------------------------ 31 roadmap
    s = d.content("What comes next", "The roadmap: six phases, each with a pass/fail test",
                  "No phase starts until the previous one passes its test.")
    phases = [("0", "Fix bugs", "≈1 week", "Formula fixes, file paths, wrong molecules", "Hand-checked formula values match"),
              ("1", "Fair re-test", "≈3–5 days", "Retrain old model on the same split; add baselines", "One honest comparison table"),
              ("2", "Use data already on hand", "≈2 weeks", "Wire the 30+ unused columns; standard equations", "Leaky-case bias below +25 points"),
              ("3", "Routing", "≈2–3 weeks", "Right physics for each case", "Each route beats the single engine"),
              ("4", "Honest ranges", "≈1–2 weeks", "Smarter gates, calibrated ranges", "80% ranges hold 75–85% of results"),
              ("5", "More data + final test", "≈4–6 weeks", "Paper conditions, membrane passports, PFAS", "All promotion criteria pass")]
    box(s, 1.0, 2.62, 11.3, 0.05, LINE)
    for i, (n, name, dur, what, test) in enumerate(phases):
        x = 0.6 + i * 2.05
        badge(s, x + 0.55, 2.3, 0.7, n, TEAL if i < 3 else INK, size=20)
        rbox(s, x, 3.2, 1.9, 3.6, PALE, radius=0.08)
        text(s, x + 0.15, 3.3, 1.65, 0.7, name, size=14, color=INK, bold=True)
        text(s, x + 0.15, 3.95, 1.65, 0.35, dur, size=11, color=TEAL, bold=True)
        text(s, x + 0.15, 4.3, 1.65, 1.2, what, size=11, color=BODY)
        rbox(s, x + 0.1, 5.55, 1.7, 1.15, GREEN_BG, radius=0.1)
        text(s, x + 0.2, 5.6, 1.5, 1.05, test, size=10, color=GREEN, bold=True,
             anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
Part K of the gap audit. Targets for planning (to be confirmed after the fair
re-test): overall error ≤ 11.5 after phase 2 and ≤ 10 after phase 5;
leaky-case bias ≤ +25 then ≤ +12; membrane-disjoint testing measured for the
first time; PFAS error below the 'typical value' baseline; 80% ranges with
75–85% real coverage.
""")

    # ------------------------------------------------------------ 32 summary table
    s = d.content("What comes next", "Every problem I faced, and exactly what I did about it",
                  "The whole thesis on one slide.")
    table_rows = [
        ("Wrong molecules in the data", "Identity check; 59 rows set aside", "Done"),
        ("Cleaning rule deleted 25% of the data", "Compare like with like: 383 → 2 contradictions", "Done"),
        ("Guesses looked like measurements", "Every value labelled with source, range, trust", "Done"),
        ("AI looked great only on easy cases", "Band-by-band results; never-seen-chemical exams", "Done"),
        ("Physics said ~100% everywhere", "Parallel independent paths", "Done"),
        ("Hidden bugs: disabled paths, unit error", "Found by ‘what if’ tests; fixed", "Done"),
        ("Warnings that did nothing", "Gates that must change the output", "Done"),
        ("AI was replacing the physics", "AI may only turn 13 limited, named knobs", "Done"),
        ("Unfair comparison with the old model", "Fair re-test: 18.97 vs 22.21 on unseen rows", "Found; re-test planned"),
        ("Formula errors + missing conditions", "34 equations, routing, data plan", "Planned"),
    ]
    tbl = s.shapes.add_table(len(table_rows) + 1, 3, Inches(0.6), Inches(2.0),
                             Inches(12.1), Inches(4.85)).table
    tbl.columns[0].width = Inches(4.6)
    tbl.columns[1].width = Inches(5.5)
    tbl.columns[2].width = Inches(2.0)
    heads = ["Problem I faced", "What I did", "Status"]
    for j, hd in enumerate(heads):
        c = tbl.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb(INK)
        c.text = ""
        r = c.text_frame.paragraphs[0].add_run()
        r.text = hd
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.name = FONT
        r.font.color.rgb = rgb(WHITE)
    for i, row in enumerate(table_rows, start=1):
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(PALE if i % 2 else WHITE)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.text = ""
            p = c.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(12)
            if j == 0:
                r.font.color.rgb = rgb(INK)
                r.font.bold = True
            elif j == 1:
                r.font.color.rgb = rgb(BODY)
            else:
                r.font.bold = True
                r.font.color.rgb = rgb(GREEN if val == "Done" else AMBER)
    notes(s, """
Use this slide as the recap. Eight problems are solved and built into the
code as permanent rules; one (the unfair comparison) was discovered by the
audit and has a concrete re-test; the physics gaps and missing conditions
have a specified plan in the gap audit document.
""")

    # ------------------------------------------------------------ 33 lessons
    s = d.new(INK)
    text(s, 0.8, 0.7, 10, 0.4, "WHAT I LEARNED", size=13, color=TEAL_2, bold=True)
    text(s, 0.8, 1.1, 11.5, 0.9, "Three lessons that apply beyond membranes", size=34,
         color=WHITE, bold=True)
    lessons = [("1", "Check the data before trusting the model",
                "The biggest improvements came from finding wrong molecules and a cleaning rule that deleted real science."),
               ("2", "A warning must change something",
                "If switching a flag on or off changes no result, it is decoration — not physics."),
               ("3", "Let AI tune the physics, not replace it",
                "Named, limited knobs keep every prediction explainable — and honest testing beats a good-looking number.")]
    for i, (n, head, body) in enumerate(lessons):
        x = 0.8 + i * 4.05
        rbox(s, x, 2.5, 3.75, 3.6, "16414C", radius=0.08)
        badge(s, x + 0.3, 2.8, 0.75, n, TEAL, size=24)
        text(s, x + 0.3, 3.8, 3.2, 1.0, head, size=19, color=WHITE, bold=True)
        text(s, x + 0.3, 4.85, 3.2, 1.2, body, size=14, color="BFD8D5")
    text(s, 0.8, 6.5, 11.5, 0.5,
         "HeatDraft set out to build a model and ended up building a method for deciding whether a model deserves to be believed.",
         size=15, color="9FE0D6", italic=True)
    notes(s, """
Close with the three lessons. The final sentence is the thesis in one line:
the most valuable output is not a single accuracy number but a method —
guards, gates, fair testing and an audit — for deciding when a prediction can
be trusted.
""")

    # ------------------------------------------------------------ 34 thanks
    s = d.new(WHITE)
    text(s, 0.8, 1.6, 11.5, 1.0, "Thank you — questions welcome", size=40, color=INK, bold=True)
    text(s, 0.8, 2.6, 11.5, 0.6,
         "Everything on these slides can be traced to a file in the project repository.",
         size=18, color=MUTED)
    refs = [("Full technical story", "docs/HeatDraft_Master_Technical_Report.md"),
            ("Gap audit and roadmap", "docs/HeatDraft_Gap_Audit_and_Improvement_Roadmap.md"),
            ("Results and predictions", "results/  (metrics JSON and per-row CSVs)"),
            ("Rebuild this deck", "python scripts/build_thesis_deck_v2.py")]
    for i, (a, b) in enumerate(refs):
        y = 3.6 + i * 0.75
        badge(s, 0.8, y + 0.04, 0.42, str(i + 1), TEAL, size=14)
        text(s, 1.45, y, 3.6, 0.5, a, size=16, color=INK, bold=True)
        text(s, 5.0, y + 0.03, 7.6, 0.5, b, size=15, color=TEAL, font="Consolas")
    notes(s, "Invite questions. Point to the gap-audit document for anything about next steps.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.prs.save(OUT)
    print(f"wrote {OUT} ({d.n} slides)")


if __name__ == "__main__":
    build()
