# -*- coding: utf-8 -*-
"""生存分析：重建事件时间的 KM 曲线 + 组间 log-rank + 中位事件日。"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
OUT = HERE / "final"
ev = pd.read_csv(OUT / "table_events.csv")

# 生存表：时间 = 事件日 或 末次观察日（删失）
surv = ev.copy()
surv["time"] = np.where(surv.event == 1, surv.event_day, surv.last_image_day)
surv["event"] = surv.event.astype(int)
surv.to_csv(OUT / "table_survival.csv", index=False, encoding="utf-8-sig")

GROUPS = ["CK", "LG", "SW", "TD"]


def km(t, e):
    df = pd.DataFrame({"t": t, "e": e}).sort_values("t")
    n = len(df)
    at_risk = n
    S = 1.0
    curve = [(0.0, 1.0, at_risk, 0)]
    for tt, grp in df.groupby("t"):
        d = int(grp.e.sum())
        c = int((grp.e == 0).sum())
        S *= (1 - d / at_risk)
        curve.append((float(tt), float(S), int(at_risk - d), int(d)))
        at_risk -= (d + c)
    return curve


def median_time(curve):
    for t, S, *_ in curve:
        if S <= 0.5:
            return t
    return np.nan


curves = {}
medians = {}
for g in GROUPS:
    s = surv[surv.group == g]
    curves[g] = km(s.time.values, s.event.values)
    medians[g] = median_time(curves[g])

# 组间 log-rank（4 组）
uniq = sorted(surv.time.unique())
O = {g: 0.0 for g in GROUPS}
E = {g: 0.0 for g in GROUPS}
V = {g: {h: 0.0 for h in GROUPS} for g in GROUPS}
for tt in uniq:
    at = {g: int((surv[(surv.group == g) & (surv.time >= tt)]).shape[0]) for g in GROUPS}
    N = sum(at.values())
    d_tot = int((surv[(surv.time == tt) & (surv.event == 1)]).shape[0])
    if N == 0 or d_tot == 0:
        continue
    for g in GROUPS:
        o = int((surv[(surv.group == g) & (surv.time == tt) & (surv.event == 1)]).shape[0])
        O[g] += o
        e = at[g] / N * d_tot
        E[g] += e
        for h in GROUPS:
            V[g][h] += d_tot * (at[g] / N) * (1 - at[g] / N) * (N - d_tot) / (N - 1) * (1 if g == h else 0)
            if g != h:
                V[g][h] += -d_tot * (at[g] / N) * (at[h] / N) * (N - d_tot) / (N - 1)

# 简化：用 k-1 组（丢弃最后一组）的 (O-E) 与协方差
k = len(GROUPS)
keep = GROUPS[:-1]
dvec = np.array([O[g] - E[g] for g in keep])
Vmat = np.array([[V[g][h] for h in keep] for g in keep])
try:
    stat = float(dvec @ np.linalg.inv(Vmat) @ dvec)
    p = float(chi2.sf(stat, k - 1))
except np.linalg.LinAlgError:
    stat, p = np.nan, np.nan

rows = [dict(group=g, n=int((surv.group == g).sum()),
             n_event=int((surv[(surv.group == g)].event == 1).sum()),
             n_censor=int((surv[(surv.group == g)].event == 0).sum()),
             median_event_day=round(float(medians[g]), 2)) for g in GROUPS]
sm = pd.DataFrame(rows)
sm.loc[len(sm)] = dict(group="log-rank", n=len(surv),
                       n_event=int(surv.event.sum()), n_censor=int((surv.event == 0).sum()),
                       median_event_day=np.nan)
sm.to_csv(OUT / "survival_summary.csv", index=False, encoding="utf-8-sig")

# 两两 log-rank
pair_rows = []
for i, a in enumerate(GROUPS):
    for b in GROUPS[i + 1:]:
        s = surv[surv.group.isin([a, b])]
        Oa = Eb = 0.0
        Va = 0.0
        for tt in sorted(s.time.unique()):
            n_a = int((s[(s.group == a) & (s.time >= tt)]).shape[0])
            n_b = int((s[(s.group == b) & (s.time >= tt)]).shape[0])
            N = n_a + n_b
            d = int((s[(s.time == tt) & (s.event == 1)]).shape[0])
            oa = int((s[(s.group == a) & (s.time == tt) & (s.event == 1)]).shape[0])
            if N == 0 or d == 0:
                continue
            Oa += oa
            Eb += n_b / N * d
            Va += d * (n_a / N) * (n_b / N) * (N - d) / (N - 1)
        st = (Oa - Eb) ** 2 / Va if Va > 0 else np.nan
        pair_rows.append(dict(g1=a, g2=b, stat=round(float(st), 3),
                              p=float(chi2.sf(st, 1)), median_a=medians[a], median_b=medians[b]))
pair = pd.DataFrame(pair_rows)
pair.to_csv(OUT / "survival_pairwise.csv", index=False, encoding="utf-8-sig")

print(sm.to_string(index=False))
print("log-rank", round(stat, 3), "p", f"{p:.3g}")
print(pair.to_string(index=False))
