"""Reused pictures in slides/figures/reference/: surface_slice.png is the October-deck 3D surface (surface.png) without
its callouts and with a slice plane; failure_modes.png and witness_probe.png are the two panels of the paper's
camera-ready Fig. 1, the first cropped to its curves and the second without its panel label and caption."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SLIDES = Path(__file__).resolve().parents[1]
OUT = SLIDES / "figures/reference"
FIG1 = SLIDES / "data/fig1_framework.png"
PLANE = [(480, 817), (1051, 622), (1051, 82), (480, 277)]
BOXES = [(200, 120, 610, 226), (205, 222, 242, 244), (220, 246, 474, 346), (1094, 178, 1442, 274)]
ARROWS = [(178, 200, 288, 430), (1108, 262, 1200, 358)]
SPLIT = 1914
CURVES = (0, 190, SPLIT, 870)
PANEL_LABEL = (0, 0, 95, 78)
CAPTION_TOP = 1051


def surface():
    rgb = np.array(Image.open(OUT / "surface.png").convert("RGB"))
    for x0, y0, x1, y1 in BOXES:
        rgb[y0:y1, x0:x1] = 255
    for x0, y0, x1, y1 in ARROWS:
        part = rgb[y0:y1, x0:x1].astype(int)
        part[part.max(axis=2) - part.min(axis=2) < 60] = 255
        rgb[y0:y1, x0:x1] = part
    im = Image.fromarray(rgb).convert("RGBA")
    layer = Image.new("RGBA", im.size)
    draw = ImageDraw.Draw(layer)
    draw.polygon(PLANE, fill=(140, 22, 20, 45))
    draw.line(PLANE + PLANE[:1], fill=(140, 22, 20, 220), width=5)
    return Image.alpha_composite(im, layer)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    surface().save(OUT / "surface_slice.png")
    fig1 = Image.open(FIG1).convert("RGB")
    fig1.crop(CURVES).save(OUT / "failure_modes.png")
    panel = fig1.crop((SPLIT, 0, fig1.width, CAPTION_TOP))
    ImageDraw.Draw(panel).rectangle(PANEL_LABEL, fill="white")
    panel.save(OUT / "witness_probe.png")
