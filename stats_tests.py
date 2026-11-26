# -*- coding: utf-8 -*-
"""黑斑/光谱的统计检验：KW、Friedman、Wilcoxon、Spearman、ICC、A/B 重复性。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import (friedmanchisquare, kruskal, mannwhitneyu, spearmanr,
                         wilcoxon)

HERE = Path(__file__).resolve().parent
OUT = HERE / "final"


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1], start=1):
        val = p[i] * n / (n - rank + 1)
        prev = min(prev, val)
        q[i] = prev
    return q


fd = pd.read_csv(OUT / "table_fruit_day_with_excel.csv")
img = pd.read_csv(OUT / "table_image_level.csv")
tests = []
desc = []

VARS = ["spot_brown_frac", "spot_broad_frac", "spot_brown_count", "spot_brown_max_px",
        "mottle", "CAL_YI_655_461", "CAL_NDI_655_547", "CAL_I_K", "roi_frac"]

# 描述统计
for v in VARS:
    g = fd.groupby(["day", "group"])[v]
    d = g.agg(n="count", mean="mean", sd="std", median="median",
              p25=lambda x: np.percentile(x, 25), p75=lambda x: np.percentile(x, 75)).reset_index()
    d["variable"] = v
    desc.append(d)
desc = pd.concat(desc, ignore_index=True)
desc.to_csv(OUT / "stats_descriptive.csv", index=False, encoding="utf-8-sig")

# A. 每天跨组 KW
for v in VARS:
    ps, stats = [], []
    for day in sorted(fd.day.unique()):
        sub = fd[fd.day == day]
        groups = [sub[sub.group == g][v].dropna().values for g in ["CK", "LG", "SW", "TD"]]
        groups = [x for x in groups if len(x) >= 3]
        if len(groups) < 2:
            continue
        H, p = kruskal(*groups)
        n = sum(len(x) for x in groups)
        k = len(groups)
        eps = (H - k + 1) / (n - k) if n > k else np.nan
        ps.append(p)
        stats.append((day, n, H, p, eps))
    if not ps:
        continue
    q = bh(ps)
    for (day, n, H, p, eps), qq in zip(stats, q):
        tests.append(dict(test="Kruskal-Wallis", variable=v, factor="group", comparison=f"day{int(day)}",
                          n=n, statistic=round(float(H), 3), df=3, p=float(p), p_adj=float(qq),
                          effect=round(float(eps), 4), effect_name="epsilon_sq",
                          note="4 组跨组比较；BH 校正按天"))

# B. 组内跨天 Friedman（完整 11 天）
for v in VARS:
    for g in ["CK", "LG", "SW", "TD"]:
        sub = fd[(fd.group == g) & fd[v].notna()]
        piv = sub.pivot_table(index="fruit", columns="day", values=v)
        piv = piv.dropna()
        if piv.shape[0] < 3 or piv.shape[1] < 3:
            continue
        stat, p = friedmanchisquare(*[piv[c].values for c in piv.columns])
        n, k = piv.shape
        W = stat / (n * (k - 1))
        tests.append(dict(test="Friedman", variable=v, factor="day", comparison=g,
                          n=int(n), statistic=round(float(stat), 3), df=int(k - 1),
                          p=float(p), p_adj=np.nan, effect=round(float(W), 4),
                          effect_name="Kendall_W", note=f"仅完整 {k} 天果"))

# C. day0 vs day10 配对 Wilcoxon
for v in VARS:
    for g in ["CK", "LG", "SW", "TD"]:
        sub = fd[(fd.group == g) & fd[v].notna()]
        piv = sub.pivot_table(index="fruit", columns="day", values=v)
        if 0 not in piv.columns or 10 not in piv.columns:
            continue
        pair = piv[[0, 10]].dropna()
        if len(pair) < 3:
            continue
        try:
            stat, p = wilcoxon(pair[10], pair[0])
        except ValueError:
            continue
        diff = pair[10] - pair[0]
        tests.append(dict(test="Wilcoxon signed-rank", variable=v, factor="day",
                          comparison=f"{g}: day10 vs day0", n=int(len(pair)),
                          statistic=round(float(stat), 3), df=np.nan, p=float(p), p_adj=np.nan,
                          effect=round(float(diff.median()), 5), effect_name="median_diff",
                          note="配对：同一果"))

# D. 与 Excel 色泽/失重 的 Spearman
for v in ["spot_brown_frac", "spot_broad_frac", "CAL_YI_655_461", "CAL_NDI_655_547"]:
    for target in ["color", "loss"]:
        sub = fd[[v, target]].dropna()
        if len(sub) < 10:
            continue
        rho, p = spearmanr(sub[v], sub[target])
        tests.append(dict(test="Spearman", variable=v, factor=target, comparison="day1-10",
                          n=int(len(sub)), statistic=round(float(rho), 4), df=np.nan,
                          p=float(p), p_adj=np.nan, effect=round(float(rho), 4),
                          effect_name="rho", note="与 Excel 表观/失重相关"))

# E. E2 vs 非 E2（day7-9）
for v in ["spot_brown_frac", "spot_broad_frac"]:
    sub = fd[(fd.day.between(7, 9)) & fd[v].notna()]
    a = sub[sub.E2 == 1][v]
    b = sub[sub.E2 == 0][v]
    if len(a) >= 3 and len(b) >= 3:
        stat, p = mannwhitneyu(a, b, alternative="two-sided")
        n1, n2 = len(a), len(b)
        rb = 2 * stat / (n1 * n2) - 1
        tests.append(dict(test="Mann-Whitney U", variable=v, factor="E2", comparison="day7-9",
                          n=int(n1 + n2), statistic=round(float(stat), 3), df=np.nan,
                          p=float(p), p_adj=np.nan, effect=round(float(rb), 4),
                          effect_name="rank_biserial", note=f"E2={n1}, 非E2={n2}"))

# F. A/B 重复性（逐图）
def icc11(a, b):
    x = np.vstack([a, b]).T
    n, k = x.shape
    grand = x.mean()
    msb = k * ((x.mean(1) - grand) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    between = (msb - msw) / k
    return float(between / (between + msw)) if (between + msw) > 0 else np.nan


for v in ["spot_brown_frac", "spot_broad_frac", "roi_frac", "mottle"]:
    piv = img.pivot_table(index=["day", "fruit"], columns="side", values=v).dropna()
    if len(piv) < 10:
        continue
    rho, p = spearmanr(piv["A"], piv["B"])
    icc = icc11(piv["A"].values, piv["B"].values)
    tests.append(dict(test="Spearman", variable=v, factor="side", comparison="A vs B",
                      n=int(len(piv)), statistic=round(float(rho), 4), df=np.nan, p=float(p),
                      p_adj=np.nan, effect=round(float(icc), 4), effect_name="ICC(1,1)",
                      note="两面重复性"))

res = pd.DataFrame(tests)
res.to_csv(OUT / "stats_tests.csv", index=False, encoding="utf-8-sig")
print(res.groupby("test").size().to_string())
print(res[res.test == "Friedman"][["variable", "comparison", "n", "statistic", "p", "effect"]].to_string(index=False))
