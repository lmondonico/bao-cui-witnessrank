"""Workshop talk deck (slides/witness_rank_talk.pptx) built on slides/base.pptx (the group slide master with the
title, frame, idea and divider slides), with figures from make_figures.py and reference_images.py and tables from
make_tables.sh."""
import copy
import csv
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

SLIDES = Path(__file__).resolve().parents[1]
BASE, OUT = SLIDES / "base.pptx", SLIDES / "witness_rank_talk.pptx"
FIG, TAB = SLIDES / "figures", SLIDES / "tables"
MODELS, REF = FIG / "models", FIG / "reference"
LOGOS = SLIDES / "logos"
TITLE_SLIDE, FRAME_SLIDE, IDEA_SLIDE, DIVIDER_SLIDE = 1, 2, 3, 4
FOOTER = "AI for Science Workshop 2026"
VENUE = "NeurIPS 2026 AI for Science Workshop · Sydney, 12 December 2026"
NEURIPS, STANFORD = LOGOS / "neurips.png", LOGOS / "stanford.png"
LEFT, TOP, WIDTH, BOTTOM = 0.51, 1.3, 12.32, 6.7
BLACK, GREY, RED = RGBColor(0, 0, 0), RGBColor(0x59, 0x59, 0x59), RGBColor(0x8C, 0x16, 0x14)
WHITE, LIGHT = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xD9, 0xD9, 0xD9)
MODELS_LAB = {"geomix": ("GeoMix", 0.97, RGBColor(0x2F, 0x55, 0x97)),
              "smited": ("SMI-TED-IC", 0.94, RGBColor(0xC5, 0x5A, 0x11))}
TINT = RGBColor(0xF5, 0xDE, 0xDE)


def png(name):
    return FIG / name / f"{name}.png"


def finish(slide):
    for sh in slide.shapes:
        if sh.name.startswith("Title"):
            sh.width = Inches(WIDTH)
        elif sh.name.startswith("Footer"):
            sh.left, sh.top, sh.width, sh.height = Inches(6.65), Inches(6.94), Inches(4.0), Inches(0.22)
            sh.text_frame.paragraphs[0].runs[0].text = FOOTER
            sh.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    picture(slide, NEURIPS, (10.95, 6.84, 1.3, 0.42), dpi=96)
    return slide


def frame(prs, title):
    src = prs.slides[FRAME_SLIDE - 1]
    slide = prs.slides.add_slide(src.slide_layout)
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    for sh in src.shapes:
        if sh.is_placeholder or (title and sh.name.startswith("Title")):
            slide.shapes._spTree.append(copy.deepcopy(sh._element))
    for sh in slide.shapes:
        if sh.name.startswith("Title"):
            sh.text_frame.paragraphs[0].runs[0].text = title
    return finish(slide)


def fit(path, box, dpi=600, grow=1.5):
    """Largest aspect-preserving fit in `box`, at most `grow` times the drawn size; centred. Returns (x, y, w, h)."""
    x, y, w, h = box
    iw, ih = (v / dpi for v in Image.open(path).size)
    scale = min(grow, w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    return x + (w - pw) / 2, y + (h - ph) / 2, pw, ph


def picture(slide, path, box=(LEFT, TOP, WIDTH, BOTTOM - TOP), dpi=600, grow=1.5):
    x, y, w, h = fit(path, box, dpi, grow)
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    return y, y + h


def textbox(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    return tf


def rich(para, text, size, bold=False, color=BLACK, font="Calibri"):
    """Runs from `text`; `_{x}` becomes a subscript, `^{x}` a superscript and `**x**` bold."""
    text = text.replace("R²", "R^{2}")
    for part in re.split(r"(\*\*[^*]*\*\*|[_^]\{[^}]*\})", text):
        if part.startswith("**"):
            rich(para, part[2:-2], size, True, color, font)
            continue
        if not part:
            continue
        shift = part[:2] in ("_{", "^{")
        r = para.add_run()
        r.text = part[2:-1] if shift else part
        r.font.name, r.font.size, r.font.bold = font, Pt(size), bold
        r.font.color.rgb = color
        if shift:
            r.font._element.set("baseline", "30000" if part[0] == "^" else "-25000")


def retext(para, text, size):
    """`rich` text in place of the runs of `para`, keeping the first run's font and colour."""
    tmpl = para.runs[0]._r.find(qn("a:rPr"))
    for r in para.runs:
        para._p.remove(r._r)
    rich(para, text, size)
    for r in para.runs:
        rpr = copy.deepcopy(tmpl)
        for key in ("sz", "b", "baseline"):
            if r._r.rPr.get(key):
                rpr.set(key, r._r.rPr.get(key))
        r._r.replace(r._r.rPr, rpr)


def paragraphs(slide, x, y, w, h, items, size=20, gap=12, bullet=True, anchor=MSO_ANCHOR.TOP):
    tf = textbox(slide, x, y, w, h, anchor)
    for i, item in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_before = Pt(0 if i == 0 else gap)
        if bullet:
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", "285750")
            pPr.set("indent", "-285750")
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        rich(para, item, size)


def line(slide, x, y, w, h, text, size=20, bold=False, color=BLACK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tf = textbox(slide, x, y, w, h, anchor)
    for i, row in enumerate(text.split("\n")):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        rich(para, row, size, bold, color)
    return tf


def lead(slide, text):
    """The sentence under a slide title."""
    line(slide, LEFT, 1.15, WIDTH, 0.45, text, 20, color=GREY)


def refs(slide, *rows):
    """References labelled by what they support, small and grey at the bottom right above the footer."""
    h = 0.14 * len(rows) + 0.06
    line(slide, LEFT + WIDTH - 6.5, 6.8 - h, 6.5, h, "\n".join("  ·  ".join(row) for row in rows), 8, color=GREY,
         align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.BOTTOM)


def block(slide, kind, x, y, w, h, text="", fill=TINT, size=16, color=BLACK):
    sh = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    if text:
        tf = sh.text_frame
        tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.03)
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        rich(tf.paragraphs[0], text, size, color=color)
    return sh


def swatch(slide, x, y, fill, w=0.5, h=0.26):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = BLACK
    sh.line.width = Pt(1)
    sh.shadow.inherit = False


def arrow(slide, x0, x1, y, width=2.5, color=RED):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y), Inches(x1), Inches(y))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))


def title_slide(prs):
    slide = prs.slides[TITLE_SLIDE - 1]
    shapes = {sh.name: sh for sh in slide.shapes}
    title = shapes["TextBox 4"]
    title.left, title.top, title.width, title.height = Inches(LEFT), Inches(2.25), Inches(WIDTH), Inches(1.35)
    title.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    title.text_frame.paragraphs[0].runs[0].text = "Hard to Find, Easy to Fool:"
    title.text_frame._txBody.append(copy.deepcopy(title.text_frame.paragraphs[0]._p))
    title.text_frame.paragraphs[1].runs[0].text = "Witness Rank for Budgeted Scientific Verification"
    for para in title.text_frame.paragraphs:
        para.runs[0].font.size = Pt(32)
    shapes["TextBox 3"]._element.getparent().remove(shapes["TextBox 3"]._element)
    line(slide, LEFT, 3.85, WIDTH, 0.5, "Luca Mondonico, Albert Luo, Yi Cui, Zhenan Bao", 22, align=PP_ALIGN.CENTER)
    line(slide, LEFT, 4.45, WIDTH, 0.4, VENUE, 14, color=GREY, align=PP_ALIGN.CENTER)
    picture(slide, NEURIPS, (0.5, 0.35, 2.6, 1.1), dpi=96)
    picture(slide, STANFORD, (10.23, 0.45, 2.6, 0.9), dpi=96)
    logos = []
    for name in ("bao", "cui"):
        path = LOGOS / f"{name}.png"
        with Image.open(path) as im:
            x0, y0, x1, y1 = im.convert("RGBA").getchannel("A").getbbox()
            iw, ih = im.size
        width = 0.48 * (x1 - x0) / (y1 - y0)
        logos.append((path, width, (x0 / iw, y0 / ih, 1 - x1 / iw, 1 - y1 / ih)))
    x = (prs.slide_width / Inches(1) - sum(item[1] for item in logos) - 0.55) / 2
    for path, width, crop in logos:
        logo = slide.shapes.add_picture(str(path), Inches(x), Inches(5.65), Inches(width), Inches(0.48))
        logo.crop_left, logo.crop_top, logo.crop_right, logo.crop_bottom = crop
        x += width + 0.55
    return slide


def models(prs):
    slide = frame(prs, "The lab bottleneck: thousands ranked, only a few tested")
    left, right, gap = 5.157, 6.863, 0.3
    line(slide, LEFT, 1.2, left, 0.4, "**HELENA** · Li-metal electrolytes", 18, anchor=MSO_ANCHOR.BOTTOM)
    picture(slide, MODELS / "helena_architecture.png", (LEFT, 1.65, left, 1.48), grow=10)
    line(slide, LEFT, 3.3, left, 0.4, "**PerForm** · multicomponent mixtures", 18, anchor=MSO_ANCHOR.BOTTOM)
    picture(slide, MODELS / "perform_framework.png", (LEFT, 3.75, left, 2.1), grow=10)
    x = LEFT + left + gap
    line(slide, x, 1.2, right, 0.4, "**STRAND pipeline** · solid polymer electrolytes", 18, anchor=MSO_ANCHOR.BOTTOM)
    picture(slide, MODELS / "strand_pipeline.png", (x, 1.65, right, 3.56), grow=10)
    line(slide, LEFT, 6.05, WIDTH, 0.5,
         "Which model should we use for this task, and how many lab tests should we budget?",
         20, bold=True, color=RED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    return slide


def problem(prs):
    slide = frame(prs, "Selection failure: the top prediction can miss the true best")
    picture(slide, REF / "surface_slice.png", (0.35, 1.22, 5.75, 4.31), dpi=250)
    line(slide, 5.95, 2.6, 0.95, 0.5, "slice", 20, color=RED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
    arrow(slide, 6.15, 6.72, 3.15)
    _, bottom = picture(slide, REF / "failure_modes.png", (6.8, 1.82, 6.05, 2.15), dpi=300)
    line(slide, 6.79, bottom + 0.1, 2.3, 0.7, "**Search failure**\nmore search fixes it", 16, align=PP_ALIGN.CENTER)
    selection = line(slide, 8.7, bottom + 0.1, 3.8, 0.7, "**Selection failure** (this work)\nmore search cannot fix it",
                     16, align=PP_ALIGN.CENTER)
    selection.paragraphs[0].runs[-1].font.color.rgb = RED
    line(slide, LEFT, 5.85, WIDTH, 0.5,
         "Even on a fixed candidate list, prediction errors can put the wrong candidate first despite high R^{2}.",
         20, align=PP_ALIGN.CENTER)
    return slide


def idea(prs):
    slide = prs.slides[IDEA_SLIDE - 1]
    shapes = {sh.name: sh for sh in slide.shapes}
    old = next(sh for sh in slide.shapes if sh.shape_type == 13)
    old._element.getparent().remove(old._element)
    top, bottom = picture(slide, REF / "witness_probe.png", (7.3, 1.4, 5.5, 4.2), dpi=300)
    text = shapes["TextBox 7"]
    text._element.getparent().remove(text._element)
    line(slide, LEFT, 1.65, 6.6, 0.5, "#1 is the model's top predicted candidate.", 20, color=GREY)
    paragraphs(slide, LEFT, top, 6.6, bottom - top, [
        "**Prove #1 is best:** test every candidate; **disprove it:** find one better witness.",
        "**Witness rank R_{Δ}:** how many lab tests, in model order, to first beat #1 by > Δ."],
        size=20, gap=24, anchor=MSO_ANCHOR.MIDDLE)
    shapes["TextBox 9"].top = Inches(bottom + 0.2)
    retext(shapes["TextBox 9"].text_frame.paragraphs[0],
           "The third test finds a better candidate: witness rank = 3.", 24)
    return finish(slide)


def testbed(prs):
    slide = frame(prs, "Testbed: four libraries where every candidate was measured")
    _, bottom = picture(slide, TAB / "testbed.png", (LEFT, 1.3, WIDTH, 2.3), grow=1.0)
    line(slide, LEFT, bottom + 0.08, WIDTH, 0.35, "230 audits: ridge, tree-ensemble, ranking and conservative models, "
         "plus two published optimizers", 14, color=GREY, align=PP_ALIGN.CENTER)
    y = bottom + 0.65
    line(slide, LEFT, y, 1.3, 0.55, "One audit:", 16, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    steps = ["Train on 4–5k", "Pick = top prediction", "Measure in model order", "R_{Δ} = first better"]
    for i, step in enumerate(steps):
        kind = MSO_SHAPE.PENTAGON if i == 0 else MSO_SHAPE.CHEVRON
        block(slide, kind, LEFT + 1.3 + i * 2.72, y, 2.85, 0.55, step, size=14)
    line(slide, LEFT, y + 0.85, WIDTH, 0.5,
         "**Why biology:** every candidate is measured, giving exact ground truth to validate R_{Δ}.", 20)
    refs(slide, ["avGFP: Sarkisyan et al. Nature 2016; Notin et al. NeurIPS 2023", "GB1: Wu et al. eLife 2016"],
         ["TF-Bind-8: Barrera et al. Science 2016; Trabucco et al. ICML 2022", "TrpB: Johnston et al. PNAS 2024"],
         ["RaM-ListNet: Tan et al. ICLR 2025", "COMs: Trabucco et al. ICML 2021"])
    return slide


def main_result(prs):
    slide = frame(prs, "Retrospective audits: median witness rank is 3 to 5")
    lead(slide, "230 audits, using existing measurements: 79–97% find a better candidate within 16 checks.")
    x, y, w, h = fit(png("audit"), (LEFT, 2.5, WIDTH, 4.25))
    panels = [((0.0995, 0.4975), "Checks to the first better candidate", "each dot is one audit"),
              ((0.612, 0.991), "Top picks beaten within B checks", "model order (solid) vs random order (dashed)")]
    for (a, b), head, sub in panels:
        centre = x + w * (a + b) / 2
        line(slide, centre - 2.35, 1.75, 4.7, 0.4, head, 18, bold=True, align=PP_ALIGN.CENTER)
        line(slide, centre - 2.35, 2.1, 4.7, 0.35, sub, 15, color=GREY, align=PP_ALIGN.CENTER)
    picture(slide, png("audit"), (LEFT, 2.5, WIDTH, 4.25))
    return slide

def shuffle(prs):
    slide = frame(prs, "Does order matter, or just having good candidates at the top?")
    lead(slide, "Keep the same top 1% candidates, shuffle their positions, and repeat the 16-check audit.")
    chart_width, gap, legend_width = 5.8, 0.75, 2.4
    group_width = chart_width + gap + legend_width
    left = (prs.slide_width / Inches(1) - group_width) / 2
    top, bottom = picture(slide, png("shuffle"), (left, 1.85, chart_width, 4.2))
    x = left + chart_width + gap
    rows = [(BLACK, "Model's order"), (RGBColor(0x7F, 0x7F, 0x7F), "Top 1% shuffled"),
            (RGBColor(0xFF, 0xFF, 0xFF), "Fully random")]
    for i, (fill, text) in enumerate(rows):
        y = (top + bottom) / 2 - 0.7 + i * 0.5
        swatch(slide, x, y + 0.08, fill)
        line(slide, x + 0.7, y, 2.0, 0.4, text, 18)
    line(slide, LEFT, 6.05, WIDTH, 0.5,
         "The model's order finds better candidates more often in 3 of 4 libraries.",
         20, bold=True, color=RED, align=PP_ALIGN.CENTER)
    return slide


def parity(prs):
    slide = frame(prs, "Prospective test: electrolyte ionic conductivity")
    lead(slide, "GeoMix and SMI-TED-IC were trained on CALiSol-23, an ionic conductivity dataset.")
    picture(slide, png("calisol_parity"), (LEFT, 1.7, WIDTH, 4.6))
    refs(slide, ["GeoMix: Li et al. NeurIPS 2025", "SMI-TED-IC: Zohair et al. npj Comput. Mater. 2025"],
         ["CALiSol-23: de Blasio et al. Sci. Data 2024"])
    return slide


def electrolytes(prs):
    slide = frame(prs, "Wet lab: 3 of 4 picks missed the most conductive electrolyte")
    lead(slide, "We measured ionic conductivity once for 5 formulations per family, then compared both models.")
    picture(slide, png("electrolytes"), (LEFT, 1.7, WIDTH, 5.05))
    return slide


def lab_cost(prs):
    slide = frame(prs, "Choose the model that finds higher ionic conductivity within B")
    lead(slide, "A small R can reflect a weak #1, so R alone cannot grade a model.")
    with open(SLIDES / "data/electrolytes.csv") as fh:
        ethers = [r for r in csv.DictReader(fh) if r["pool"] == "ethers"]
    x0, step, bw = 3.5, 1.15, 1.05
    line(slide, LEFT, 1.9, 2.9, 0.35, "Ethers, test no.", 14, color=GREY, align=PP_ALIGN.RIGHT)
    for i in range(5):
        line(slide, x0 + i * step, 1.9, bw, 0.35, str(i + 1), 14, color=GREY, align=PP_ALIGN.CENTER)
    for row, (key, (name, r2, color)) in enumerate(MODELS_LAB.items()):
        y = 2.3 + row * 0.65
        order = sorted(ethers, key=lambda r: -float(r[key]))
        pick = float(order[0]["measured"])
        witness = next(i for i, r in enumerate(order) if float(r["measured"]) > pick)
        line(slide, LEFT, y, 2.9, 0.5, f"**{name}** · R² {r2:.2f}", 18, color=color, align=PP_ALIGN.RIGHT,
             anchor=MSO_ANCHOR.MIDDLE)
        for i, r in enumerate(order):
            fill, ink = (color, WHITE) if i == 0 else (BLACK, WHITE) if i == witness else (LIGHT, BLACK)
            box = block(slide, MSO_SHAPE.RECTANGLE, x0 + i * step, y, bw, 0.5, r["solvent"], fill=fill, size=13,
                        color=ink)
            box.line.color.rgb, box.line.width = BLACK, Pt(1)
        line(slide, x0 + 5 * step, y, 1.3, 0.5, f"**R = {witness + 1}**", 18, anchor=MSO_ANCHOR.MIDDLE)
    budget = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x0 - 0.08), Inches(2.2), Inches(step + bw + 0.16),
                                    Inches(1.35))
    budget.fill.background()
    budget.line.color.rgb, budget.line.width, budget.line.dash_style = RED, Pt(2), MSO_LINE.DASH
    budget.shadow.inherit = False
    line(slide, x0, 3.6, step + bw, 0.35, "Budget B = 2", 14, bold=True, color=RED, align=PP_ALIGN.CENTER)
    paragraphs(slide, LEFT, 4.45, WIDTH, 1.7, [
        "**At fixed B = 2:** SMI-TED-IC finds THF; GeoMix misses despite higher R^{2}.",
        "**Median calibration:** median(5, 2) = 3.5; choose B = 4, and SMI-TED-IC still wins."],
        size=22, gap=22)
    refs(slide, ["Autonomous labs: Ruža et al. Chem. Mater. 2025"])
    return slide


def lab_workflow(prs):
    slide = frame(prs, "Choose the model for your chemical task and budget")
    steps = [
        ("Measure one calibration batch",
         "Choose 5–16 candidates from your chemical class, held out of all models' training; measure all once."),
        ("Set the verification budget B",
         "Compute each existing model's R_{Δ} on that batch; set B ≥ median R_{Δ} across models."),
        ("Screen new models at zero extra lab cost",
         "Score the exact same batch; look up the highest measured value among each model's top B picks."),
        ("Choose the model and deploy",
         "Choose the model whose top B picks include the best measured candidate, not the highest R^{2}.\n"
         "On new, unmeasured candidates: test the winner's top B picks in order and keep the best."),
    ]
    for i, (heading, detail) in enumerate(steps):
        y = 1.5 + i * 1.15
        block(slide, MSO_SHAPE.OVAL, LEFT + 0.05, y, 0.48, 0.48,
              str(i + 1), fill=TINT, size=22, color=RED)
        line(slide, 1.25, y, 11.58, 0.55, heading, 22, bold=True, color=RED)
        line(slide, 1.25, y + 0.44, 11.58, 0.85, detail, 20)
    return slide


def conclusion(prs):
    slide = frame(prs, "Takeaways")
    paragraphs(slide, LEFT, 1.6, 9.7, 3.6, [
        "**Witness rank R_{Δ}:** how many tests, in model order, to find a candidate better than the model's top pick.",
        "**Graceful failure:** across proteins, DNA, and electrolytes, better picks appear by tests 2–5.",
        "**Choose your model:** typical R_{Δ} sets B; one measured class batch identifies the best model "
        "for your task within B, at 0 extra lab cost."], size=22, gap=20)
    picture(slide, FIG / "website_qr.png", (10.35, 1.5, 2.55, 2.55), grow=2.0)
    line(slide, 10.35, 4.1, 2.55, 0.5, "lucamondonico.com", 18, color=GREY, align=PP_ALIGN.CENTER)
    line(slide, LEFT, 5.35, WIDTH, 0.9,
         "R^{2} measures average accuracy.\nUse typical R_{Δ} to set B, then choose the best model for your task within B.",
         22, bold=True, color=RED, align=PP_ALIGN.CENTER)
    return slide


def divider(prs):
    slide = prs.slides[DIVIDER_SLIDE - 1]
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip():
            sh.text_frame.paragraphs[0].runs[0].text = "Backup"
    return slide


def backup_quality(prs):
    slide = frame(prs, "Near-perfect rankings: failures rarer, still cheap to catch")
    table, box = TAB / "quality_ladder.png", (LEFT, 1.5, WIDTH, 2.6)
    picture(slide, table, box, grow=1.0)
    x, _, w, _ = fit(table, box, grow=1.0)
    paragraphs(slide, x, 4.5, w, 1.5, ["Higher quality: a witness exists less often",
                                       "When a witness exists: median rank remains 2–4"], size=20)
    return slide


def backup_repair(prs):
    slide = frame(prs, "Keeping the best tested candidate fixes most of the mistake")
    lead(slide, "Test the model's top B candidates and keep the best measured one, with the original pick as the "
         "fallback.")
    top, bottom = picture(slide, png("repair"), (LEFT, 1.75, 6.5, 4.6))
    paragraphs(slide, 7.5, top, 5.33, bottom - top, [
        "**Never worse:** the original pick stays an option",
        "**Gap closed:** 256 tests remove 72–87% of the gap between the pick and the true best (selection regret)",
        "**Often better:** in 82.9% of 7,300 simulated campaigns, the result beats the pick"],
        size=20, gap=18, anchor=MSO_ANCHOR.MIDDLE)
    return slide


def backup_measurements(prs):
    slide = frame(prs, "Electrolyte measurements")
    line(slide, LEFT, 1.2, 6.0, 0.35, "Carbonates", 16, bold=True)
    picture(slide, TAB / "carbonates.png", (LEFT, 1.6, 6.0, 2.3), grow=1.0)
    line(slide, 6.85, 1.2, 6.0, 0.35, "Ethers", 16, bold=True)
    picture(slide, TAB / "ethers.png", (6.85, 1.6, 6.0, 2.3), grow=1.0)
    line(slide, LEFT, 3.95, WIDTH, 0.3,
         "Ionic conductivity (mS cm^{-1}); all formulations: 1 M LiTFSI.",
         14, color=GREY, align=PP_ALIGN.CENTER)
    picture(slide, TAB / "witness_ranks.png", (LEFT, 4.3, WIDTH, 2.0), grow=1.0)
    return slide


def reorder(prs, order):
    ids = prs.slides._sldIdLst
    by_part = {prs.part.related_part(s.get(qn("r:id"))): s for s in ids}
    keep = {s.part for s in order}
    for part, sld in list(by_part.items()):
        if part not in keep:
            prs.part.drop_rel(sld.get(qn("r:id")))
            ids.remove(sld)
    for s in order:
        sld = by_part[s.part]
        ids.remove(sld)
        ids.append(sld)


def number_slides(prs):
    for n, slide in enumerate(prs.slides, 1):
        for fld in slide._element.iter(qn("a:fld")):
            if fld.get("type") == "slidenum":
                fld.find(qn("a:t")).text = str(n)


NOTES = [
    ("0:00–0:20 | Hook", [
        "AI: 100k candidates in seconds; labs: a handful.",
        "How many tests down the model's ranking to beat its top pick?",
    ]),
    ("0:20–0:50 | Real-world stakes", [
        "HELENA / PerForm / STRAND: different models, many candidates, limited lab capacity.",
        "Which model should we use for this chemical task and lab budget?",
        "Calibrate budget: how many tests in model order beat the top pick?",
    ]),
    ("0:50–1:30 | Failure mode", [
        "Left: search missed the peak; more compute can fix it.",
        "Right: noisy proxy selects false peak x_{sel}, even on finite lists.",
        "Our focus: selection failure; high R^{2} does not guarantee the best top pick.",
    ]),
    ("1:30–2:10 | Why witness rank", [
        "#1 = highest prediction; prove best: test all; disprove: one better witness.",
        "R_{Δ} counts lab tests; Δ is the required improvement margin.",
        "Figure: #2 falls short; #3 first clears Δ, so R_{Δ} = 3.",
        "Count includes #1: three total tests, two additional tests.",
    ]),
    ("2:10–2:40 | Complete bio libraries", [
        "Every candidate measured: exact ground truth, uncapped tail.",
        "avGFP / GB1 / TF-Bind-8 / TrpB: train 4–5k, audit 45k–153k.",
        "Model mix: ridge, trees, ranking, conservative methods, plus two published optimizers.",
    ]),
    ("2:40–3:35 | Headline result", [
        "Retrospective audit: reveal existing measurements in model order; no new lab experiments.",
        "230/230 top picks beaten; 228 clear Δ.",
        "Median: 3–5 checks; each check represents one sequential lab test.",
        "Within 16 checks: 79–97%; model order solid, random dashed.",
    ]),
    ("3:35–4:20 | Why shuffle", [
        "Counterfactual ranking: same top 1% candidates; remove the model's ordering by shuffling.",
        "Compare finding a better candidate within 16 checks, using existing measurements.",
        "Ordering helps in 3/4 libraries, beyond grouping good candidates at the top.",
    ]),
    ("4:20–4:50 | Prospective wet lab", [
        "GeoMix / SMI-TED-IC: trained on CALiSol-23 electrolyte ionic conductivity data.",
        "CALiSol test-split R^{2}: 0.97 / 0.94, high average accuracy.",
        "Prospective question: which electrolyte actually gives the highest ionic conductivity?",
    ]),
    ("4:50–5:35 | Shared-batch findings", [
        "Rankings frozen pre-lab; measure ionic conductivity for five formulations per family.",
        "Shared measurements benchmark both models, zero extra lab cost per model.",
        "3/4 top picks miss; black witnesses: rank 2 twice, rank 5 (GeoMix ethers).",
    ]),
    ("5:35–6:15 | Compare models within B", [
        "Raw R caveat: SMI-TED-IC's #1 (1,2-DMB) is weak.",
        "Fixed B = 2: SMI-TED-IC reaches THF; GeoMix misses despite higher R^{2}.",
        "Calibration: median(5, 2) = 3.5; choose B = 4, same winner.",
        "Counterfactual model choice: another model's top-B outcome on this batch, 0 extra tests.",
    ]),
    ("6:15–7:15 | Four-step lab protocol", [
        "Small R motivates 5–16 candidates; hold out from training, measure all once.",
        "Budget: existing models' R_{Δ}; B at least their median, rounded up.",
        "Screen: identical measured batch; highest measured value among each model's top B.",
        "Choose model with best measured top-B result; deploy top B, keep best.",
    ]),
    ("7:15–7:45 | Wrap-up (15 s buffer)", [
        "R_{Δ}: tests in model order until a candidate beats the top pick.",
        "Graceful failure: better witnesses by tests 2–5.",
        "Payoff: choose the model for your chemical task and budget, not global R^{2}.",
    ]),
    ("Backup | Q&A", [
        "NDCG@k / Spearman: unitless ranking scores; R_{Δ}: integer tests to set B.",
        "Simple regret: vertical gap to unknown optimum; R_{Δ}: horizontal test count.",
        "Hold reference batch out of training; rotate / expand periodically.",
        "No witness: expand calibration batch; never count it as zero test cost.",
    ]),
    ("Backup | Near-perfect rankings", [
        "Tail ρ ≈ 0.95: misses fall to 47% (TF-Bind-8), 65% (avGFP).",
        "When a witness exists: median R_{Δ} stays 2–4 tests.",
    ]),
    ("Backup | Keep the best tested", [
        "Keep #1 as fallback; B = 256 removes 72–87% of selection regret.",
        "Beats #1 in 82.9% of 7,300 runs.",
    ]),
    ("Backup | Electrolyte measurements", [
        "1 M LiTFSI: SMI-TED-IC picks PC:DEC 1:1 first (5.91 mS cm^{-1}).",
        "Ethers: THF wins (10.60 mS cm^{-1}).",
    ]),
]


def write_notes(slide, heading, cues):
    """A timing label followed by two to four native PowerPoint bullets."""
    assert 2 <= len(cues) <= 4
    tf = slide.notes_slide.notes_text_frame
    tf.clear()
    rich(tf.paragraphs[0], heading, 14, bold=True)
    for cue in cues:
        para = tf.add_paragraph()
        para.space_before = Pt(6)
        ppr = para._p.get_or_add_pPr()
        ppr.set("marL", "228600")
        ppr.set("indent", "-171450")
        ppr.append(ppr.makeelement(qn("a:buChar"), {"char": "•"}))
        rich(para, cue, 14)


def transcript(prs):
    """Print all editable slide text and presenter cues for review."""
    def readable(para):
        if not para.runs:
            return para.text
        parts = []
        for run in para.runs:
            baseline = int(run.font._element.get("baseline", "0"))
            text = run.text
            if baseline < 0:
                text = "_" + text
            elif baseline > 0:
                text = text.translate(str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"))
            parts.append(text)
        return "".join(parts)

    for n, slide in enumerate(prs.slides, 1):
        print(f"\nSLIDE {n}\nTEXT")
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text.strip():
                print("\n".join(readable(para) for para in shape.text_frame.paragraphs))
        print("NOTES")
        for para in slide.notes_slide.notes_text_frame.paragraphs:
            bullet = para._p.find("a:pPr/a:buChar", namespaces=para._p.nsmap)
            print(("• " if bullet is not None else "") + readable(para))


if __name__ == "__main__":
    prs = Presentation(BASE)
    prs.core_properties.title = "Hard to Find, Easy to Fool: Witness Rank for Budgeted Scientific Verification"
    prs.core_properties.author = "Luca Mondonico, Albert Luo, Yi Cui, Zhenan Bao"
    order = [title_slide(prs), models(prs), problem(prs), idea(prs), testbed(prs), main_result(prs), shuffle(prs),
             parity(prs), electrolytes(prs), lab_cost(prs), lab_workflow(prs), conclusion(prs), divider(prs),
             backup_quality(prs), backup_repair(prs), backup_measurements(prs)]
    for slide, (heading, cues) in zip(order, NOTES, strict=True):
        write_notes(slide, heading, cues)
    reorder(prs, order)
    number_slides(prs)
    prs.save(OUT)
    print("wrote", OUT, len(prs.slides), "slides")
    transcript(prs)
