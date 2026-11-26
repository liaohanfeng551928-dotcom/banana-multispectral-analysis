# -*- coding: utf-8 -*-
"""黑斑分割示例图：8 个典型果，RGB + ROI + 斑点。"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from roi_final import false_rgb, load_cube  # noqa: E402
from seg_core import fruit_mask  # noqa: E402
from spot_core import spot_mask  # noqa: E402

ROOT = Path(r"L:\竞赛\挑战杯多光谱\banana\data")
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

cases = [("0", "CK", "CK01", "A"), ("3", "SW", "SW13", "A"),
         ("5", "SW", "SW05", "A"), ("7", "CK", "CK20", "A"),
         ("10", "CK", "CK20", "A"), ("10", "LG", "LG08", "A"),
         ("10", "TD", "TD08", "A"), ("10", "SW", "SW01", "A")]

panels = []
for day, grp, sid, side in cases:
    folder = ROOT / f"香蕉{day}" / day / grp / f"{day}-{sid}-{side}"
    bsq = next(folder.glob("*_raw.bsq"))
    c = load_cube(bsq)
    roi = fruit_mask(c)
    sm = spot_mask(c, roi)
    rgb = false_rgb(c)
    ov = rgb.copy()
    ov[roi & ~binary_erosion(roi)] = [0, 1, 1]
    ov[sm] = [1, 0.1, 0]
    im = Image.fromarray((ov * 255).astype("uint8")).resize((432, 324), Image.NEAREST)
    d = ImageDraw.Draw(im)
    frac = sm.sum() / max(roi.sum(), 1)
    d.text((6, 6), f"day{day} {sid}-{side}", fill="white")
    d.text((6, 20), f"spot = {frac*100:.1f}%", fill=(255, 220, 0))
    panels.append(im)
    im.save(OUT / f"spot_example_{day}-{sid}-{side}.png")

cols = 4
rows = int(np.ceil(len(panels) / cols))
sheet = Image.new("RGB", (cols * 432, rows * 324), (10, 10, 10))
for k, im in enumerate(panels):
    sheet.paste(im, ((k % cols) * 432, (k // cols) * 324))
sheet.save(OUT / "fig_spot_examples.png")
print("saved", OUT / "fig_spot_examples.png")
