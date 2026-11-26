# -*- coding: utf-8 -*-
"""加载已训练的 torch U-Net，生成 30 张分割结果叠加图供检查。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import torch
from train_torch import UNet, Xp, Yp, Rp, te, tr, mu, sd  # noqa: E402

from roi_final import false_rgb, load_cube  # noqa: E402

d = np.load(HERE / "spot_dataset.npz")
Y, R = d["Y"], d["R"]
meta = pd.read_csv(HERE / "spot_meta.csv")
res = pd.read_csv(HERE / "unet_torch_metrics.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(4, 32).to(device)
model.load_state_dict(torch.load(HERE / "unet_torch.pt", map_location=device))
model.eval()

# 选 30 张：全部测试 + 补训练集（按 Dice 分层）
sel = list(np.where(te)[0])
tr_idx = np.where(tr)[0]
# 训练集里挑 Dice 最高/最低各几张，看模型表现边界
tr_dice = res.loc[tr].sort_values("dice")
sel += list(tr_dice.index[:6]) + list(tr_dice.index[-5:])
sel = sel[:30]

OUT = HERE / "predictions" / "overlays"
OUT.mkdir(parents=True, exist_ok=True)
panels = []
for i in sel:
    x = torch.from_numpy(Xp[i:i + 1]).to(device)
    with torch.no_grad():
        p = torch.sigmoid(model(x))[0, 0, :162].cpu().numpy()
    pred = (p > 0.5) & R[i]
    gt = Y[i] > 0
    roi = R[i]
    cube = load_cube(meta.bsq[i])
    rgb = false_rgb(cube)
    ov = rgb.copy()
    ov[roi & ~binary_erosion(roi)] = [0, 1, 1]
    ov[gt] = [0.2, 1.0, 0.2]           # 真值绿
    ov[pred & ~gt] = [1.0, 0.0, 0.0]   # 误报红
    ov[pred & gt] = [1.0, 0.85, 0.0]   # 命中橙黄
    im = Image.fromarray((ov * 255).astype("uint8")).resize((432, 324), Image.NEAREST)
    dd = ImageDraw.Draw(im)
    dd.text((5, 5), f"{meta.image[i]}", fill="white")
    dd.text((5, 19), f"Dice={res.loc[i, 'dice']:.2f}", fill=(255, 220, 0))
    im.save(OUT / f"{meta.image[i]}.png")
    panels.append(im)

cols = 5
rows = (len(panels) + cols - 1) // cols
sheet = Image.new("RGB", (cols * 432, rows * 324), (12, 12, 12))
for k, im in enumerate(panels):
    sheet.paste(im, ((k % cols) * 432, (k // cols) * 324))
sheet.save(HERE / "predictions" / "contact_sheet.png")
print("overlays", len(panels), "->", OUT)
print("contact sheet ->", HERE / "predictions" / "contact_sheet.png")
