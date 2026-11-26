# -*- coding: utf-8 -*-
"""香蕉褐/黑斑点检测（无副作用）。

思路：斑点 = 局部暗（DoG 负响应）+ 偏棕（R>B），并限制在果面 ROI 内。
DoG 对小尺度暗斑敏感，对大面积阴影/照明梯度不敏感；棕度约束排除蓝影。
"""
import numpy as np
from scipy.ndimage import gaussian_filter, label

DEFAULTS = dict(s1=1.5, s2=6.0, k=0.15, brown_min=0.02, min_px=3)


def spot_mask(cube, roi, **kw):
    p = dict(DEFAULTS)
    p.update(kw)
    r, g, b = cube[13], cube[8], cube[4]
    L = 0.4 * r + 0.5 * g + 0.1 * b
    dog = gaussian_filter(L, p["s1"]) - gaussian_filter(L, p["s2"])
    brown = (r - b) / (np.abs(r) + np.abs(b) + 1e-6)
    med = float(np.median(L[roi])) if roi.any() else 1.0
    cand = (dog < -p["k"] * med) & (brown > p["brown_min"]) & roi
    lab, n = label(cand)
    if n == 0:
        return np.zeros_like(cand)
    sizes = np.bincount(lab.ravel())
    keep = np.isin(lab, np.flatnonzero(sizes >= p["min_px"]))
    return keep & cand
