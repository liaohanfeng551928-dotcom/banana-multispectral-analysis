# -*- coding: utf-8 -*-
"""白板面板 ROI（无副作用模块）。"""
import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, binary_opening, label

from roi_final import disk, luminance


def otsu(x, bins=256):
    x = x[np.isfinite(x)]
    hist, edges = np.histogram(x, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    p = hist.astype(float) / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    with np.errstate(invalid="ignore", divide="ignore"):
        sb = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    sb[~np.isfinite(sb)] = -1
    return float(centers[int(np.argmax(sb))])


def white_mask(cube, erode=4):
    L = luminance(cube)
    t = otsu(L)
    m = L > t
    m = binary_opening(m, structure=disk(2))
    m = binary_fill_holes(m)
    lab, n = label(m)
    if n == 0:
        return np.zeros_like(m), t
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    m = lab == int(np.argmax(sizes))
    m = binary_erosion(m, structure=disk(erode))
    return m, t
