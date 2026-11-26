# -*- coding: utf-8 -*-
"""全量香蕉 ROI + 光谱/斑点特征（v2：蓝-红指数滞后阈值）。

- 每个采集目录写两个 ROI 文件：<prefix>_ROI_mask.png、<prefix>_ROI_overlay.png
- 白板目录同样写 <prefix>_ROI_mask.png / _ROI_overlay.png
- 逐图指标：final/image_rows.csv；白板：final/white_rows.csv
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, gaussian_filter, label

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from roi_final import false_rgb, load_cube  # noqa: E402
from seg_core import fruit_mask, luminance  # noqa: E402
from white_core import white_mask  # noqa: E402

ROOT = Path(r"L:\竞赛\挑战杯多光谱\banana\data")
OUT = HERE / "final"
OUT.mkdir(exist_ok=True)

BAND_NM = [415.50, 431.50, 441.25, 453.75, 461.00, 476.00, 484.75, 511.00,
           547.25, 575.75, 589.25, 608.50, 627.25, 654.75, 664.50]
NAME_RE = re.compile(r"^(\d+)-(CK|LG|SW|TD)(\d{2})(?:-([AB]))?$")


def spot_features(cube, roi, brown_min, tag):
    r, b = cube[13], cube[4]
    L = luminance(cube)
    dog = gaussian_filter(L, 1.5) - gaussian_filter(L, 6.0)
    brown = (r - b) / (np.abs(r) + np.abs(b) + 1e-6)
    med = float(np.median(L[roi])) if roi.any() else 1.0
    cand = (dog < -0.15 * med) & (brown > brown_min) & roi
    lab, n = label(cand)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
    big = sizes[sizes >= 3]
    keep = np.isin(lab, np.flatnonzero(sizes >= 3) + 1) & cand if n else cand
    area = int(keep.sum())
    out = {f"spot_{tag}_frac": area / max(int(roi.sum()), 1),
           f"spot_{tag}_count": int(len(big)),
           f"spot_{tag}_mean_px": float(big.mean()) if len(big) else 0.0,
           f"spot_{tag}_max_px": int(big.max()) if len(big) else 0}
    yy, xx = np.nonzero(roi)
    sy, sx = np.nonzero(keep)
    if len(yy) and len(sy):
        cy, cx = yy.mean(), xx.mean()
        d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        q1, q2 = np.quantile(d, [1 / 3, 2 / 3])
        sd = np.sqrt((sy - cy) ** 2 + (sx - cx) ** 2)
        out[f"spot_{tag}_ring_in"] = float((sd <= q1).sum() / max((d <= q1).sum(), 1))
        out[f"spot_{tag}_ring_mid"] = float(((sd > q1) & (sd <= q2)).sum() / max(((d > q1) & (d <= q2)).sum(), 1))
        out[f"spot_{tag}_ring_out"] = float((sd > q2).sum() / max((d > q2).sum(), 1))
    return out


def sample_row(cube, mask, day, grp, num, side):
    if not mask.any():
        return None
    rec = dict(image=f"{day}-{grp}{num}-{side}", day=int(day), group=grp,
               fruit=f"{grp}{num}", sample=f"{day}-{grp}{num}", side=side,
               roi_px=int(mask.sum()), roi_frac=float(mask.mean()))
    for i in range(15):
        v = cube[i][mask]
        rec[f"B{i+1:02d}_{BAND_NM[i]:.2f}_mean"] = round(float(v.mean()), 4)
        rec[f"B{i+1:02d}_std"] = round(float(v.std(ddof=0)), 4)
        rec[f"B{i+1:02d}_p10"] = round(float(np.percentile(v, 10)), 4)
        rec[f"B{i+1:02d}_p50"] = round(float(np.percentile(v, 50)), 4)
        rec[f"B{i+1:02d}_p90"] = round(float(np.percentile(v, 90)), 4)
    L = luminance(cube)[mask]
    rec["lum_mean"] = round(float(L.mean()), 3)
    rec["lum_std"] = round(float(L.std(ddof=0)), 3)
    rec["mottle"] = round(float(L.std(ddof=0) / max(L.mean(), 1e-6)), 5)
    rec.update(spot_features(cube, mask, 0.02, "brown"))
    rec.update(spot_features(cube, mask, -0.25, "broad"))
    return rec


def save_roi(cube, mask, folder, prefix, label, color=(0, 1, 1)):
    Image.fromarray((mask * 255).astype(np.uint8)).save(
        folder / f"{prefix}_ROI_mask.png", compress_level=3)
    rgb = false_rgb(cube)
    ov = rgb.copy()
    if mask.any():
        ov[mask & ~binary_erosion(mask)] = color
        ov[mask] = 0.72 * ov[mask] + 0.28 * np.array(color)
    im = Image.fromarray((ov * 255).astype("uint8")).resize((432, 324), Image.NEAREST)
    ImageDraw.Draw(im).text((4, 4), f"{label} {mask.mean()*100:.1f}%", fill="white")
    im.save(folder / f"{prefix}_ROI_overlay.png", compress_level=3)


def main():
    t0 = time.time()
    rows = []
    days = sorted([d for d in ROOT.iterdir() if d.is_dir() and d.name.startswith("香蕉")],
                  key=lambda p: int(re.search(r"(\d+)$", p.name).group(1)))
    for dd in days:
        day = re.search(r"(\d+)$", dd.name).group(1)
        base = dd / day
        for gd in sorted([d for d in base.iterdir() if d.is_dir()]):
            for sd in sorted([d for d in gd.iterdir() if d.is_dir()]):
                m = NAME_RE.match(sd.name)
                if not m:
                    continue
                dno, grp, num, side = m.groups()
                bsqs = sorted(sd.glob("*_raw.bsq"))
                if not bsqs:
                    continue
                j = json.loads((sd / "capture.json").read_text(encoding="utf-8"))
                pref = j.get("savedAt")
                bsq = next((p for p in bsqs if pref and pref in p.name), bsqs[0])
                cube = load_cube(bsq)
                mask = fruit_mask(cube)
                rec = sample_row(cube, mask, day, grp, num, side)
                if rec:
                    rec["file"] = bsq.name
                    rows.append(rec)
                save_roi(cube, mask, sd, bsq.name.replace("_raw.bsq", ""), sd.name)
                if len(rows) % 100 == 0:
                    pd.DataFrame(rows).to_csv(OUT / "image_rows.csv", index=False, encoding="utf-8-sig")
                    print(f"samples {len(rows)} {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "image_rows.csv", index=False, encoding="utf-8-sig")
    print("samples done", len(rows), flush=True)

    wrows = []
    for wd in sorted([d for d in ROOT.iterdir() if d.is_dir() and d.name.startswith("白板")]):
        inner = next(d for d in wd.iterdir() if d.is_dir())
        for dayd in sorted([d for d in inner.iterdir() if d.is_dir()]):
            day = dayd.name
            for gd in sorted([d for d in dayd.iterdir() if d.is_dir()]):
                for sd in sorted([d for d in gd.iterdir() if d.is_dir()]):
                    if not NAME_RE.match(sd.name):
                        continue
                    bsqs = sorted(sd.glob("*_raw.bsq"))
                    if not bsqs:
                        continue
                    bsq = bsqs[0]
                    cube = load_cube(bsq)
                    mask, t = white_mask(cube)
                    rec = dict(day=int(day), group=gd.name, sample=sd.name,
                               roi_px=int(mask.sum()), roi_frac=float(mask.mean()),
                               otsu=round(float(t), 2), file=bsq.name)
                    for i in range(15):
                        v = cube[i][mask] if mask.any() else np.array([np.nan])
                        rec[f"W_B{i+1:02d}_mean"] = round(float(v.mean()), 4)
                        rec[f"W_B{i+1:02d}_cv"] = round(float(v.std(ddof=0) / max(abs(v.mean()), 1e-6)), 5)
                    wrows.append(rec)
                    save_roi(cube, mask, sd, bsq.name.replace("_raw.bsq", ""), "W_" + sd.name, color=(1, 0, 1))
    pd.DataFrame(wrows).to_csv(OUT / "white_rows.csv", index=False, encoding="utf-8-sig")
    print("whites done", len(wrows), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
