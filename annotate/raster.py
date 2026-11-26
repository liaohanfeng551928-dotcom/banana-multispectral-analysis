# -*- coding: utf-8 -*-
"""斑点标注的光栅化核心（无 GUI，可单独测试）。"""
import numpy as np
from PIL import Image, ImageDraw


def new_mask(shape):
    return np.zeros(shape, dtype=np.uint8)


def polygon_mask(shape, pts):
    """pts: [(x,y),...] 图像坐标（列,行）；返回 0/255 mask。"""
    img = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(img)
    if len(pts) >= 3:
        d.polygon([(float(x), float(y)) for x, y in pts], fill=255)
    return np.asarray(img, dtype=np.uint8)


def brush_stroke(shape, p0, p1, radius):
    """p0→p1 的粗笔画（含圆头），返回 0/255 mask。"""
    img = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(img)
    w = max(1, int(2 * radius))
    d.line([(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))], fill=255, width=w)
    for p in (p0, p1):
        d.ellipse([p[0] - radius, p[1] - radius, p[0] + radius, p[1] + radius], fill=255)
    return np.asarray(img, dtype=np.uint8)


def add_stroke(mask, p0, p1, radius):
    s = brush_stroke(mask.shape, p0, p1, radius)
    return np.maximum(mask, s)


def erase_stroke(mask, p0, p1, radius):
    s = brush_stroke(mask.shape, p0, p1, radius)
    return np.where(s > 0, 0, mask)


def add_polygon(mask, pts):
    return np.maximum(mask, polygon_mask(mask.shape, pts))


def erase_polygon(mask, pts):
    s = polygon_mask(mask.shape, pts)
    return np.where(s > 0, 0, mask)


def save_mask(mask, path):
    Image.fromarray((mask > 0).astype(np.uint8) * 255).save(path)


def load_mask(path, shape=None):
    a = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if shape is not None and a.shape != tuple(shape):
        a = np.asarray(Image.fromarray(a).resize((shape[1], shape[0]), Image.NEAREST))
    return (a > 0).astype(np.uint8) * 255


def component_stats(mask):
    """返回连通域统计：数量、平均/最大面积、面积占比。"""
    from scipy.ndimage import label
    if mask.max() == 0:
        return dict(n=0, frac=0.0, mean_px=0.0, max_px=0)
    lab, n = label(mask > 0)
    sizes = np.bincount(lab.ravel())[1:]
    return dict(n=int(n), frac=float((mask > 0).mean()),
                mean_px=float(sizes.mean()), max_px=int(sizes.max()))
