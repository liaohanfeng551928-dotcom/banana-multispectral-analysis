# -*- coding: utf-8 -*-
"""用已训练的 GPU U-Net 对全部 2,134 张样品图跑黑斑分割，逐一出图 + 指标。"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, gaussian_filter, label

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(PARENT / "annotate"))

import torch
from train_torch import UNet, mu, sd  # noqa: E402  （模块级只做数据准备，不训练）
from roi_final import load_cube, false_rgb  # noqa: E402
from seg_core import fruit_mask  # noqa: E402

# 白板均值表
wh = pd.read_csv(PARENT / "final" / "white_rows.csv")
wh["sample"] = wh["sample"].astype(str)
wh_by = {(str(r.day), r.sample): r for r in wh.itertuples()}

# 样品清单
lst = pd.read_csv(PARENT / "annotate" / "annotation_list.csv", dtype=str)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(4, 32).to(device)
model.load_state_dict(torch.load(HERE / "unet_torch.pt", map_location=device))
model.eval()

OUT = HERE / "predictions_all"
OUT.mkdir(exist_ok=True)


def build_features(cube, w5, w9, w14):
    r = cube[13].astype(np.float32); g = cube[8].astype(np.float32); b = cube[4].astype(np.float32)
    cr = r / max(w14, 1e-6); cg = g / max(w9, 1e-6); cb = b / max(w5, 1e-6)
    lum = 0.4 * r + 0.5 * g + 0.1 * b
    dog = gaussian_filter(lum, 1.5) - gaussian_filter(lum, 6.0)
    X = np.stack([cr, cg, cb, dog], axis=-1).astype(np.float32)
    X = np.clip((X - mu) / sd, -4, 4)
    xp = np.zeros((4, 168, 216), np.float32)
    xp[:, :162] = X.transpose(2, 0, 1)
    return xp


rows, mask_store, mask_ids = [], [], []
t0 = time.time()
for k, r in lst.iterrows():
    image, bsq = r["image"], r["bsq"]
    day = str(r["day"])
    sample = f"{day}-{r['fruit']}"
    w = wh_by.get((day, sample))
    if w is None:
        continue
    cube = load_cube(bsq)
    xp = build_features(cube, float(w.W_B05_mean), float(w.W_B09_mean), float(w.W_B14_mean))
    t = torch.from_numpy(xp[None]).to(device)
    with torch.no_grad():
        p = torch.sigmoid(model(t))[0, 0, :162].cpu().numpy()
    roi = fruit_mask(cube)
    pred = (p > 0.5) & roi
    lab, n = label(pred)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
    big = sizes[sizes >= 3]
    rows.append(dict(image=image, day=int(day), group=r["group"], fruit=r["fruit"], side=r["side"],
                     roi_frac=float(roi.mean()),
                     spot_unet_frac=float(pred.sum() / max(roi.sum(), 1)),
                     spot_unet_count=int(len(big)),
                     spot_unet_max_px=int(big.max()) if len(big) else 0,
                     spot_unet_prob_mean=float(p[roi].mean())))
    mask_store.append(np.packbits(pred.reshape(162, 216), axis=1))
    mask_ids.append(image)
    # 出图
    rgb = false_rgb(cube)
    ov = rgb.copy()
    ov[roi & ~binary_erosion(roi)] = [0, 1, 1]
    ov[pred] = [1, 0.1, 0]
    im = Image.fromarray((ov * 255).astype("uint8")).resize((432, 324), Image.NEAREST)
    ImageDraw.Draw(im).text((5, 5), f"{image}", fill="white")
    ImageDraw.Draw(im).text((5, 19), f"spot={pred.sum()/max(roi.sum(),1)*100:.1f}%", fill=(255, 220, 0))
    im.save(OUT / f"{image}_spot.png")
    if (k + 1) % 200 == 0:
        pd.DataFrame(rows).to_csv(HERE / "spot_unet_all.csv", index=False, encoding="utf-8-sig")
        print(f"{k+1}/{len(lst)} {time.time()-t0:.0f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(HERE / "spot_unet_all.csv", index=False, encoding="utf-8-sig")
np.savez_compressed(HERE / "spot_unet_masks.npz", ids=np.array(mask_ids),
                    masks=np.stack(mask_store))
print("done", len(df), "overlays ->", OUT)
print(df.spot_unet_frac.describe(percentiles=[.05, .5, .95]).round(4).to_string())
