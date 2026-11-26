# -*- coding: utf-8 -*-
"""用白参考校正后的 RGB 重新量化色泽等级。

方程：HSV 色相角
  R=C_B14(655nm), G=C_B09(547nm), B=C_B05(461nm)（均已白参考校正）
  hue = HSV 色相角(R,G,B)；成熟度 = 100 − hue（越大越熟）
分级：Fisher-Jenks 自然断点法，k=7，按成熟度全库断点 → 1..7 整数等级
AB 面：先逐面算 hue，再按果×天取均值，最后分级
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "final"

img = pd.read_csv(OUT / "table_image_level.csv")
r = img["C_B14_mean"].values
g = img["C_B09_mean"].values
b = img["C_B05_mean"].values
mx = np.maximum(np.maximum(r, g), b)
mn = np.minimum(np.minimum(r, g), b)
d = mx - mn
with np.errstate(invalid="ignore", divide="ignore"):
    hue = np.where(d == 0, 0.0,
                   np.where(mx == r, np.mod((g - b) / d, 6) * 60,
                            np.where(mx == g, ((b - r) / d + 2) * 60,
                                     ((r - g) / d + 4) * 60)))
img["color_hue"] = hue

# 果×天：A/B 取均值
fd = img.groupby(["day", "fruit"], as_index=False).agg(
    color_hue=("color_hue", "mean"),
    n_side=("side", "count"))
fd["color_ripeness"] = 100.0 - fd.color_hue


def jenks_breaks(data, k):
    x = np.sort(np.asarray(data, float))
    n = len(x)
    if n == 0:
        return []
    pref = np.concatenate([[0.0], np.cumsum(x)])
    prefsq = np.concatenate([[0.0], np.cumsum(x * x)])
    inf = np.inf
    variance = np.full((k + 1, n + 1), inf)
    lower = np.zeros((k + 1, n + 1), dtype=int)
    # l=1: 全在一个类
    for j in range(1, n + 1):
        cnt = j
        sm = pref[j]
        ssd = prefsq[j]
        variance[1, j] = ssd - sm * sm / cnt
        lower[1, j] = 1
    for l in range(2, k + 1):
        for j in range(2, n + 1):
            best = inf
            best_i = 1
            for i3 in range(1, j + 1):  # i3 = 本类起始（1-based）
                cnt = j - i3 + 1
                sm = pref[j] - pref[i3 - 1]
                ssd = prefsq[j] - prefsq[i3 - 1]
                v = ssd - sm * sm / cnt
                cand = variance[l - 1, i3 - 1] + v
                if cand < best:
                    best = cand
                    best_i = i3
            variance[l, j] = best
            lower[l, j] = best_i
    # 回溯
    brk = [x[-1]]
    kk = n
    lvl = k
    while lvl > 1:
        kk = int(lower[lvl, kk])
        brk.append(x[kk - 1])
        lvl -= 1
    return sorted(brk)


ripeness = fd.color_ripeness.values
breaks = jenks_breaks(ripeness, 7)
breaks = [float(v) for v in breaks]
# 类别：<breaks[0] → 1, <breaks[1] → 2 ... 最后一个断点 = max
grade = np.digitize(ripeness, breaks[:-1], right=False) + 1  # breaks[:-1] 是 6 个内部边界
grade = np.clip(grade, 1, 7)
fd["color_grade_new"] = grade

fd.to_csv(OUT / "color_requant.csv", index=False, encoding="utf-8-sig")
(OUT / "color_breaks.json").write_text(
    json.dumps(dict(method="Fisher-Jenks", k=7, breaks=breaks,
                    note="breaks 为 color_ripeness=100−hue 的 6 个内部边界 + 最大值；grade=1 最绿，7 最熟/褐"),
               ensure_ascii=False, indent=2), encoding="utf-8")

# 与旧主观等级对比
ex = pd.read_csv(OUT / "excel_daily.csv")
m = fd.merge(ex[["day", "fruit", "color"]], on=["day", "fruit"], how="inner")
rho, p = spearmanr(m.color_grade_new, m.color)
print("breakpoints(ripeness):", [round(b, 2) for b in breaks])
print("hue range", round(float(fd.color_hue.min()), 1), round(float(fd.color_hue.max()), 1))
print("grade_new vs old color rho", round(float(rho), 3), "n", len(m))
print("old color by new grade:\n", pd.crosstab(m.color, m.color_grade_new).to_string())
print("new grade distribution:\n", fd.color_grade_new.value_counts().sort_index().to_string())
