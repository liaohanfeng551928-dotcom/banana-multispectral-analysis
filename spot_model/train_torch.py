# -*- coding: utf-8 -*-
"""GPU(torch) 全分辨率 U-Net 训练 + 指标。

运行：python train_torch.py
被 make_predictions_vis.py 导入时只执行数据加载与模型定义，不训练。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- 数据（模块级，供训练与可视化共用） ----------------
d = np.load(HERE / "spot_dataset.npz")
X, Y, R = d["X"].astype(np.float32), d["Y"].astype(np.uint8), d["R"].astype(bool)
meta = pd.read_csv(HERE / "spot_meta.csv")
N = X.shape[0]

mu = X.reshape(-1, 4).mean(0)
sd = X.reshape(-1, 4).std(0) + 1e-6
X = np.clip((X - mu) / sd, -4, 4)

HT, WT = 168, 216
Xp = np.zeros((N, 4, HT, WT), np.float32)
Xp[:, :, :162] = X.transpose(0, 3, 1, 2)
Yp = np.zeros((N, 1, HT, WT), np.float32)
Yp[:, 0, :162] = Y
Rp = np.zeros((N, 1, HT, WT), np.float32)
Rp[:, 0, :162] = R.astype(np.float32)

fruits = meta.fruit.values
uf = np.unique(fruits)
rng = np.random.default_rng(42)
perm = rng.permutation(len(uf))
te_fruits = set(uf[perm[: max(1, round(len(uf) * 0.2))]])
te = np.isin(fruits, list(te_fruits))
tr = ~te


# ---------------- 模型 ----------------
class DoubleConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.m = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.m(x)


class UNet(nn.Module):
    def __init__(self, inc=4, base=32):
        super().__init__()
        self.inc = DoubleConv(inc, base)
        self.d1 = DoubleConv(base, base * 2)
        self.d2 = DoubleConv(base * 2, base * 4)
        self.d3 = DoubleConv(base * 4, base * 8)
        self.u1 = DoubleConv(base * 8 + base * 4, base * 4)
        self.u2 = DoubleConv(base * 4 + base * 2, base * 2)
        self.u3 = DoubleConv(base * 2 + base, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(F.max_pool2d(x1, 2))
        x3 = self.d2(F.max_pool2d(x2, 2))
        x4 = self.d3(F.max_pool2d(x3, 2))
        y = self.u1(torch.cat([F.interpolate(x4, scale_factor=2, mode="bilinear", align_corners=False), x3], 1))
        y = self.u2(torch.cat([F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False), x2], 1))
        y = self.u3(torch.cat([F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False), x1], 1))
        return self.out(y)


def dice_loss(logit, y, smooth=1.0):
    p = torch.sigmoid(logit)
    num = 2 * (p * y).sum() + smooth
    den = p.sum() + y.sum() + smooth
    return 1 - num / den


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "train", int(tr.sum()), "test", int(te.sum()))
    model = UNet(4, 32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_w = torch.tensor([6.7]).to(device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    Xtr = torch.from_numpy(Xp[tr]); Ytr = torch.from_numpy(Yp[tr]); Rtr = torch.from_numpy(Rp[tr])
    EPOCHS, BS = 40, 8
    for ep in range(EPOCHS):
        model.train()
        idx = np.random.permutation(len(Xtr))
        tot = 0.0
        for b in range(0, len(Xtr), BS):
            j = idx[b:b + BS]
            x = Xtr[j].to(device); y = Ytr[j].to(device)
            logit = model(x)
            loss = 0.5 * bce(logit, y) + 0.5 * dice_loss(logit, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(j)
        print(f"epoch {ep+1}/{EPOCHS} loss {tot/len(Xtr):.4f}", flush=True)

    torch.save(model.state_dict(), HERE / "unet_torch.pt")

    model.eval()
    rows = []
    for i in range(N):
        x = torch.from_numpy(Xp[i:i + 1]).to(device)
        with torch.no_grad():
            p = torch.sigmoid(model(x))[0, 0, :162].cpu().numpy()
        roi, y = R[i], Y[i]
        pred = (p > 0.5) & roi
        t = (y > 0) & roi
        tp = (t & pred).sum(); fp = (~t & pred).sum(); fn = (t & ~pred).sum()
        rows.append(dict(image=meta.image[i], dice=2 * tp / max(2 * tp + fp + fn, 1),
                         iou=tp / max(tp + fp + fn, 1),
                         precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1)))
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "unet_torch_metrics.csv", index=False, encoding="utf-8-sig")
    print("\n=== torch U-Net（全 84 张）===")
    print(res[["dice", "iou", "precision", "recall"]].mean().round(3).to_string())
    print("test mean dice", round(float(res.loc[te].dice.mean()), 3),
          "train mean dice", round(float(res.loc[tr].dice.mean()), 3))


if __name__ == "__main__":
    main()
