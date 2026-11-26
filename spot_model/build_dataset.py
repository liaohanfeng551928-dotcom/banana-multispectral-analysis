# -*- coding: utf-8 -*-
"""把人工标注掩膜整理成训练数据集（特征 + 标签）。"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(PARENT / "annotate"))
from roi_final import load_cube  # noqa: E402
from seg_core import fruit_mask  # noqa: E402
from raster import load_mask  # noqa: E402

ANNOT = PARENT / "annotate" / "spot_annotations"
OUT = HERE / "spot_model" if False else HERE
OUT.mkdir(exist_ok=True)

lst = pd.read_csv(PARENT / "annotate" / "annotation_list.csv", dtype=str)
bsq_by_image = dict(zip(lst.image, lst.bsq))
meta_by_image = dict(zip(lst.image, lst[["image", "day", "group", "fruit", "side"]].to_dict("records")))

wh = pd.read_csv(PARENT / "final" / "white_rows.csv")
wh["sample"] = wh["sample"].astype(str)
wh_by = {(str(r.day), r.sample): r for r in wh.itertuples()}

masks = sorted(ANNOT.glob("*_spotmask.png"))
print("masks", len(masks))

Xs, Ys, Rs, meta = [], [], [], []
for mp in masks:
    image = mp.name[: -len("_spotmask.png")]
    bsq = bsq_by_image.get(image)
    if bsq is None:
        print("no bsq for", image)
        continue
    cube = load_cube(bsq)  # (15,162,216)
    mask = load_mask(mp, (162, 216))  # 0/255
    Y = (mask > 0).astype(np.uint8)
    roi = fruit_mask(cube).astype(np.uint8)
    m = meta_by_image.get(image)
    day, sample = str(m["day"]), f"{m['day']}-{m['fruit']}"
    w = wh_by.get((str(m["day"]), sample))
    r, g, b = cube[13].astype(np.float32), cube[8].astype(np.float32), cube[4].astype(np.float32)
    if w is not None:
        w5 = float(w.W_B05_mean); w9 = float(w.W_B09_mean); w14 = float(w.W_B14_mean)
        cr = r / max(w14, 1e-6); cg = g / max(w9, 1e-6); cb = b / max(w5, 1e-6)
    else:
        cr, cg, cb = r, g, b
    lum = 0.4 * r + 0.5 * g + 0.1 * b
    dog = gaussian_filter(lum, 1.5) - gaussian_filter(lum, 6.0)
    X = np.stack([cr, cg, cb, dog], axis=-1).astype(np.float32)  # (162,216,4)
    Xs.append(X)
    Ys.append(Y)
    Rs.append(roi)
    meta.append(dict(image=image, day=int(m["day"]), group=m["group"], fruit=m["fruit"],
                     side=m["side"], spot_frac=float(Y.mean()), bsq=bsq))

X = np.stack(Xs)   # (N,162,216,4)
Y = np.stack(Ys)   # (N,162,216)
R = np.stack(Rs)   # (N,162,216)
np.savez_compressed(OUT / "spot_dataset.npz", X=X, Y=Y, R=R)
pd.DataFrame(meta).to_csv(OUT / "spot_meta.csv", index=False, encoding="utf-8-sig")

print("X", X.shape, "Y", Y.shape, "spot pixel frac(全图)", round(float(Y.mean()), 4))
print("per-image spot frac: min", round(float(Y.mean(axis=(1, 2)).min()), 4),
      "max", round(float(Y.mean(axis=(1, 2)).max()), 4),
      "median", round(float(np.median(Y.mean(axis=(1, 2)))), 4))
roi_mask = R.astype(bool)
print("ROI 内 spot 占比", round(float(Y[roi_mask].mean()), 4))
print("特征均值（ROI 内：健康 vs 斑）:")
names = ["CR", "CG", "CB", "DoG"]
for i, nm in enumerate(names):
    h = X[..., i][roi_mask & ~Y.astype(bool)].mean()
    s = X[..., i][roi_mask & Y.astype(bool)].mean()
    print(f"  {nm}: healthy {h:.3f}  spot {s:.3f}")
