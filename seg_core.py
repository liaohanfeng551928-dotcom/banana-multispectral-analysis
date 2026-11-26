# -*- coding: utf-8 -*-
"""香蕉 ROI v2（无副作用）：蓝-红归一化差 + 滞后阈值。

原理
- 灯斑/背景由蓝光主导，nd_br = (B−R)/(B+R) 高（约 0.45–0.55）；
- 果体（含阴影、褐斑）nd_br 低（约 0.05–0.40）；
- 高阈值 0.36 定种子，低阈值 0.46 允许长到果缘，但灯斑因 nd 更高被挡住；
- 形态学开/闭 + 小洞填充（限面积）+ 最大连通域 + 内缩 1 px。
"""
import numpy as np
from scipy.ndimage import (binary_closing, binary_erosion, binary_fill_holes,
                           binary_opening, binary_propagation, label)

DEFAULTS = dict(hi=0.36, lo=0.46, l_low=40.0, l_high=30.0, close_r=2, open_r=1,
                max_hole=400, erode_r=0)


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def biggest(m):
    lab, n = label(m)
    if n == 0:
        return m
    s = np.bincount(lab.ravel())
    s[0] = 0
    return lab == int(np.argmax(s))


def fill_small(m, max_area):
    filled = binary_fill_holes(m)
    holes = filled & ~m
    lab, n = label(holes)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())
    return m | (holes & np.isin(lab, np.flatnonzero(sizes <= max_area)))


def nd_br(cube):
    r, b = cube[13], cube[4]
    return (b - r) / (np.abs(b) + np.abs(r) + 1e-6)


def luminance(cube):
    return 0.4 * cube[13] + 0.5 * cube[8] + 0.1 * cube[4]


def fruit_mask(cube, **kw):
    p = dict(DEFAULTS)
    p.update(kw)
    nd = nd_br(cube)
    L = luminance(cube)
    high = (nd < p["hi"]) & (L > p["l_high"])
    low = (nd < p["lo"]) & (L > p["l_low"])
    high = binary_opening(high, structure=disk(1))
    if high.sum() < 50:
        return np.zeros_like(high)
    m = binary_propagation(high, mask=low)
    m = binary_opening(m, structure=disk(p["open_r"]))
    m = binary_closing(m, structure=disk(p["close_r"]))
    m = fill_small(m, p["max_hole"])
    m = biggest(m)
    if p["erode_r"]:
        m = binary_erosion(m, structure=disk(p["erode_r"]))
    return m
