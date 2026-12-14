"""Regenerate the poster's rounded vector backgrounds (optional).

Requires reportlab: python3 -m pip install reportlab
Run this script only when changing background colors, dimensions, or radius.
The bundled PDFs are sufficient for normal LaTeX compilation.
"""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm

ROOT = Path(__file__).resolve().parents[1]
WIDTH_MM = 582
CORNER_RADIUS_MM = 3
BACKGROUNDS = {
    "ResultWash": (42, "#F1EBF2"),
    "SecondaryWash": (116, "#F6F5F5"),
}
for name, (height_mm, color) in BACKGROUNDS.items():
    path = ROOT / "assets" / f"{name}-box.pdf"
    c = canvas.Canvas(str(path), pagesize=(WIDTH_MM * mm, height_mm * mm), invariant=1)
    c.setTitle(f"{name}: rounded vector background")
    c.setFillColor(HexColor(color))
    c.roundRect(0, 0, WIDTH_MM * mm, height_mm * mm,
                CORNER_RADIUS_MM * mm, stroke=0, fill=1)
    c.showPage()
    c.save()
    print(path)
