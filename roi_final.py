# -*- coding: utf-8 -*-
"""香蕉 ROI（最终版）：纹理约束的果面分割。

原理
- 香蕉果面有斑点、棱线、色差 → 局部高频能量 T 明显高于背景与光斑；
- 亮度 L 用于排除暗背景；
- 两者相乘得到种子的候选区，形态学闭运算补上阴影/暗斑造成的缺口，
  填洞后取最大连通域，最后内缩 1 像元避免混入边缘混合像元。

固定参数（同一台相机、固定曝光/增益，故用绝对阈值；写入 manifest 以便复核）：
  T > 10，L > 35，开运算 r=1，闭运算 r=3，填洞，最大连通域，腐蚀 r=1
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation, binary_erosion,
                           binary_fill_holes, binary_opening, gaussian_filter,
                           label, sobel)

PARAMS = dict(
    t_thr=10.0,
    l_thr=35.0,
    close_r=3,
    erode_r=1,
    min_area=400,
)


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def load_cube(path):
    return np.fromfile(path, dtype="<f4").reshape(15, 162, 216)


def luminance(cube):
    return 0.4 * cube[13] + 0.5 * cube[8] + 0.1 * cube[4]


def texture_map(L):
    hp = L - gaussian_filter(L, 2.0)
    return gaussian_filter(np.abs(hp), 3.0)


def build_roi(cube, params=None):
    p = dict(PARAMS)
    if params:
        p.update(params)
    L = luminance(cube)
    T = texture_map(L)
    cand = (T > p["t_thr"]) & (L > p["l_thr"])
    cand = binary_opening(cand, structure=disk(1))
    cand = binary_closing(cand, structure=disk(p["close_r"]))
    cand = binary_fill_holes(cand)
    lab, n = label(cand)
    diag = dict(n_components=int(n), area_px=0, fallback=None)
    if n == 0:
        diag["fallback"] = "empty"
        return np.zeros_like(cand), diag
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    m = lab == int(np.argmax(sizes))
    if m.sum() < p["min_area"]:
        diag["fallback"] = "too_small"
        return np.zeros_like(m), diag
    m = binary_closing(m, structure=disk(p["close_r"]))
    m = binary_fill_holes(m)
    m = binary_erosion(m, structure=disk(p["erode_r"])) if p["erode_r"] else m
    diag["area_px"] = int(m.sum())
    return m, diag


def roi_qc(cube, mask):
    L = luminance(cube)
    area = int(mask.sum())
    if area == 0:
        return dict(area_px=0, area_frac=0.0, ok=False, reason="empty")
    boundary = mask & ~binary_erosion(mask)
    Ls = gaussian_filter(L, 1.5)
    gm = gaussian_filter(np.hypot(sobel(Ls, axis=1, mode="nearest"),
                                  sobel(Ls, axis=0, mode="nearest")), 1.2)
    ring = binary_dilation(mask, structure=disk(4)) & ~mask
    bgrad = float(gm[boundary].mean()) if boundary.any() else 0.0
    rgrad = float(gm[ring].mean()) if ring.any() else 1e-6
    y, x = np.nonzero(mask)
    inside = float(L[mask].mean())
    outside = float(L[~mask].mean()) if (~mask).any() else 0.0
    q = dict(
        area_px=area,
        area_frac=round(area / mask.size, 4),
        bbox=[int(x.min()), int(y.min()), int(x.max()), int(y.max())],
        centroid=[round(float(x.mean()), 1), round(float(y.mean()), 1)],
        touches_edge=bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()),
        boundary_grad_ratio=round(bgrad / max(rgrad, 1e-6), 2),
        lum_inside=round(inside, 1),
        lum_outside=round(outside, 1),
        lum_ratio=round(inside / max(outside, 1e-6), 1),
    )
    q["ok"] = (0.02 <= q["area_frac"] <= 0.20) and (not q["touches_edge"]) and (q["lum_ratio"] >= 2.0)
    if not q["ok"]:
        reasons = []
        if not (0.02 <= q["area_frac"] <= 0.20):
            reasons.append("area")
        if q["touches_edge"]:
            reasons.append("edge")
        if q["lum_ratio"] < 2.0:
            reasons.append("contrast")
        q["reason"] = "+".join(reasons)
    return q


def false_rgb(cube, lo=2, hi=98, gamma=0.7):
    rgb = np.stack([cube[13], cube[8], cube[4]], axis=-1)
    v = np.quantile(rgb, [lo / 100, hi / 100], axis=(0, 1))
    x = (rgb - v[0]) / np.maximum(v[1] - v[0], 1e-6)
    return np.clip(x, 0, 1) ** gamma
