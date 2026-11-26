# -*- coding: utf-8 -*-
"""训练 NumPy U-Net + 在同一测试集上与自动法、MLC 对比。"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "annotate"))
from unet import Unet, relu  # noqa: E402
from seg_core import fruit_mask  # noqa: E402
from spot_core import spot_mask  # noqa: E402
from roi_final import load_cube  # noqa: E402

d = np.load(HERE / "spot_dataset.npz")
X, Y, R = d["X"].astype(np.float32), d["Y"].astype(np.uint8), d["R"].astype(bool)
meta = pd.read_csv(HERE / "spot_meta.csv")
N = X.shape[0]

# ---- 降采样 + 特征标准化 ----
def downsample(x, presence=False):
    n, h, w = x.shape[0], x.shape[1], x.shape[2]
    x = x[:, : h // 2 * 2, : w // 2 * 2]
    n, h, w = x.shape[0], x.shape[1], x.shape[2]
    xr = x.reshape(n, h // 2, 2, w // 2, 2, -1)
    if presence:
        return xr.max(axis=(2, 4))
    return xr.mean(axis=(2, 4))


Xh = downsample(X).astype(np.float32)      # (N,81,108,4)
Yh = downsample(Y, presence=True).squeeze(-1).astype(np.uint8)
Rh = downsample(R.astype(np.float32), presence=True).squeeze(-1).astype(bool)

# 划分（按果实分组）
fruits = meta.fruit.values
uf = np.unique(fruits)
rng = np.random.default_rng(42)
perm = rng.permutation(len(uf))
n_te = max(1, int(round(len(uf) * 0.2)))
te_fruits = set(uf[perm[:n_te]])
te_mask = np.isin(fruits, list(te_fruits))
tr_mask = ~te_mask
print("train", int(tr_mask.sum()), "test", int(te_mask.sum()))

# 特征标准化（训练统计）
mu = Xh[tr_mask].reshape(-1, 4).mean(0)
sd = Xh[tr_mask].reshape(-1, 4).std(0) + 1e-6
Xh = (Xh - mu) / sd
Xh = np.clip(Xh, -4, 4)

# 填充到 88×112
HT, WT = 88, 112
Xp = np.zeros((N, HT, WT, 4), np.float32)
Xp[:, :81, :108] = Xh
Yp = np.zeros((N, HT, WT), np.uint8)
Yp[:, :81, :108] = Yh
Rp = np.zeros((N, HT, WT), bool)
Rp[:, :81, :108] = Rh


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def bce_grad(logit, y, roi, pos_w):
    p = sigmoid(logit[..., 0])                     # (N,H,W)
    g = (p - y * (pos_w + (1 - pos_w) * p)) * roi  # (N,H,W)
    n = max(float(roi.sum()), 1.0)
    return (g / n)[..., None]                      # (N,H,W,1)


class Adam:
    def __init__(self, net, lr=1e-3):
        self.lr = lr
        self.ms = [np.zeros_like(L.w) for L in net.layers]
        self.vs = [np.zeros_like(L.w) for L in net.layers]
        self.mb = [np.zeros_like(L.b) for L in net.layers]
        self.vb = [np.zeros_like(L.b) for L in net.layers]
        self.t = 0

    def step(self, net, grads):
        self.t += 1
        for k, L in enumerate(net.layers):
            dw, db = grads[k]
            self.ms[k] = 0.9 * self.ms[k] + 0.1 * dw
            self.vs[k] = 0.999 * self.vs[k] + 0.001 * (dw * dw)
            m = self.ms[k] / (1 - 0.9 ** self.t)
            v = self.vs[k] / (1 - 0.999 ** self.t)
            L.w -= self.lr * m / (np.sqrt(v) + 1e-8)
            self.mb[k] = 0.9 * self.mb[k] + 0.1 * db
            self.vb[k] = 0.999 * self.vb[k] + 0.001 * (db * db)
            mb = self.mb[k] / (1 - 0.9 ** self.t)
            vb = self.vb[k] / (1 - 0.999 ** self.t)
            L.b -= self.lr * mb / (np.sqrt(vb) + 1e-8)


roi_spot = float(Y[tr_mask][R[tr_mask]].mean())
pos_w = min((1 - roi_spot) / max(roi_spot, 1e-4), 15.0)
print("ROI spot frac (train)", round(roi_spot, 4), "pos_w", round(pos_w, 2))

net = Unet(cin=4, c=8)
opt = Adam(net, lr=1e-3)
tr_idx = np.where(tr_mask)[0]
EPOCHS = 25
t0 = time.time()
for ep in range(EPOCHS):
    rng.shuffle(tr_idx)
    for i in tr_idx:
        x = Xp[i:i + 1]; y = Yp[i:i + 1]; r = Rp[i:i + 1]
        logit = net.fwd(x)
        dlogit = bce_grad(logit, y, r, pos_w)
        grads = net.bwd(dlogit)
        opt.step(net, grads)
    print(f"epoch {ep+1}/{EPOCHS} {time.time()-t0:.0f}s", flush=True)


def predict_full(net, idx):
    logit = net.fwd(Xp[idx:idx + 1])
    p = sigmoid(logit[0, :81, :108, 0])
    p = np.repeat(np.repeat(p, 2, axis=0), 2, axis=1)
    return p


def m_metrics(y_true, p, roi, thr=0.5):
    pred = (p > thr) & roi
    t = (y_true > 0) & roi
    tp = (t & pred).sum(); fp = (~t & pred).sum(); fn = (t & ~pred).sum()
    return dict(dice=2 * tp / max(2 * tp + fp + fn, 1), iou=tp / max(tp + fp + fn, 1),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def fit_mlc():
    x = X[tr_mask][R[tr_mask]]
    y = Y[tr_mask][R[tr_mask]]
    pos = x[y > 0]; neg = x[y == 0]
    return ((pos.mean(0), np.cov(pos.T) + 1e-6 * np.eye(4)),
            (neg.mean(0), np.cov(neg.T) + 1e-6 * np.eye(4)))


def mlc_prob(x, params):
    (mp, cp), (mn, cn) = params
    d = x.shape[-1]
    sign_p, ldp = np.linalg.slogdet(cp); sign_n, ldn = np.linalg.slogdet(cn)
    zp = x - mp; zn = x - mn
    qp = np.einsum("...i,ij,...j->...", zp, np.linalg.inv(cp), zp)
    qn = np.einsum("...i,ij,...j->...", zn, np.linalg.inv(cn), zn)
    lp = -0.5 * (d * np.log(2 * np.pi) + ldp + qp)
    ln = -0.5 * (d * np.log(2 * np.pi) + ldn + qn)
    return 1.0 / (1.0 + np.exp(ln - lp))


mlc_params = fit_mlc()
rows = []
for i in np.where(te_mask)[0]:
    p = predict_full(net, i)
    cube = load_cube(meta.bsq[i])
    roi = fruit_mask(cube)
    auto = spot_mask(cube, roi)
    mlc_p = mlc_prob(X[i], mlc_params)
    rows.append(dict(image=meta.image[i],
                     unet=m_metrics(Y[i], p, R[i])["dice"],
                     mlc=m_metrics(Y[i], mlc_p, R[i])["dice"],
                     auto=m_metrics(Y[i], auto, R[i])["dice"],
                     unet_prec=m_metrics(Y[i], p, R[i])["precision"],
                     unet_rec=m_metrics(Y[i], p, R[i])["recall"]))
res = pd.DataFrame(rows)
print("\n=== 测试集 Dice（U-Net / MLC / 自动）===")
print(res[["unet", "mlc", "auto"]].mean().round(3).to_string())
print(res[["unet", "mlc", "auto"]].median().round(3).to_string())
res.to_csv(HERE / "unet_vs_mlc_auto.csv", index=False, encoding="utf-8-sig")
print("saved unet_vs_mlc_auto.csv")

