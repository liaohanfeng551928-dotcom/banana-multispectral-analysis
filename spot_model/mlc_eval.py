# -*- coding: utf-8 -*-
"""最大似然分类（MLC，Gaussian）分割黑斑 + 与旧自动法对比。

5 折按果实分组交叉验证；平衡先验；阈值 0.5。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "annotate"))
from spot_core import spot_mask  # noqa: E402
from roi_final import load_cube  # noqa: E402
from seg_core import fruit_mask  # noqa: E402

d = np.load(HERE / "spot_dataset.npz")
X, Y, R = d["X"].astype(np.float32), d["Y"].astype(np.uint8), d["R"].astype(bool)
meta = pd.read_csv(HERE / "spot_meta.csv")
N = X.shape[0]
print("N", N, "features", X.shape[-1])


def logpdf(x, mu, cov):
    d = x.shape[-1]
    sign, logdet = np.linalg.slogdet(cov)
    cov_inv = np.linalg.inv(cov)
    z = x - mu
    quad = np.einsum("...i,ij,...j->...", z, cov_inv, z)
    return -0.5 * (d * np.log(2 * np.pi) + logdet + quad)


def fit(x, y):
    pos = x[y > 0]
    neg = x[y == 0]
    mu_p, cov_p = pos.mean(0), np.cov(pos.T) + 1e-6 * np.eye(x.shape[-1])
    mu_n, cov_n = neg.mean(0), np.cov(neg.T) + 1e-6 * np.eye(x.shape[-1])
    return (mu_p, cov_p), (mu_n, cov_n)


def predict(x, roi, params, thr=0.5):
    (mu_p, cov_p), (mu_n, cov_n) = params
    lp = logpdf(x, mu_p, cov_p)
    ln = logpdf(x, mu_n, cov_n)
    P = 1.0 / (1.0 + np.exp(ln - lp))
    return P, (P > thr) & roi


def metrics(y_true, y_pred, roi):
    t, p = (y_true > 0) & roi, (y_pred > 0) & roi
    tp = int((t & p).sum()); fp = int((~t & p).sum()); fn = int((t & ~p).sum())
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    pre = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(dice=dice, iou=iou, precision=pre, recall=rec)


# 分组（按果实）
fruits = meta.fruit.values
uf = np.unique(fruits)
rng = np.random.default_rng(42)
perm = rng.permutation(len(uf))
fold_id = np.zeros(len(uf), dtype=int)
for k in range(5):
    fold_id[perm[k::5]] = k
fruit2fold = dict(zip(uf, fold_id))
folds = np.array([fruit2fold[f] for f in fruits])

rows, preds = [], []
for k in range(5):
    tr = folds != k
    te = folds == k
    x_tr = X[tr][R[tr]]
    y_tr = Y[tr][R[tr]]
    params = fit(x_tr, y_tr)
    for i in np.where(te)[0]:
        P, p = predict(X[i], R[i], params, 0.5)
        rows.append(dict(fold=k, image=meta.image[i], **metrics(Y[i], p, R[i])))
        preds.append(p.astype(np.uint8))
df = pd.DataFrame(rows)
print("\n=== MLC 5-fold (per-image, ROI 内像素) ===")
print(df[["dice", "iou", "precision", "recall"]].mean().round(3).to_string())
print("per-image Dice median", round(float(df.dice.median()), 3),
      "min", round(float(df.dice.min()), 3))

# 与旧自动法对比
auto = []
for i in range(N):
    cube = load_cube(meta.bsq[i])
    roi = fruit_mask(cube)
    p = spot_mask(cube, roi)
    auto.append(metrics(Y[i], p, R[i]))
aut = pd.DataFrame(auto)
print("\n=== 旧自动法(DoG+brown) 同集 ===")
print(aut[["dice", "iou", "precision", "recall"]].mean().round(3).to_string())
print("per-image Dice median", round(float(aut.dice.median()), 3))

comp = pd.DataFrame({
    "method": ["MLC", "auto(DoG+brown)"],
    "dice": [float(df.dice.mean()), float(aut.dice.mean())],
    "iou": [float(df.iou.mean()), float(aut.iou.mean())],
    "precision": [float(df.precision.mean()), float(aut.precision.mean())],
    "recall": [float(df.recall.mean()), float(aut.recall.mean())],
})
comp.to_csv(HERE / "mlc_vs_auto.csv", index=False, encoding="utf-8-sig")
df.to_csv(HERE / "mlc_per_image.csv", index=False, encoding="utf-8-sig")
print("\n", comp.round(3).to_string(index=False))
