# -*- coding: utf-8 -*-
"""把 U-Net 黑斑占比并入果日表，并用它重建事件评分 + 事件表 + 生存表。"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
OUT = PARENT / "final"

W = dict(w_color=0.5, w_spot=0.3, w_loss=0.2)
THR = dict(color=6.0, spot=0.10, loss=0.10, score=60.0)


def reason(row):
    if row.hit_color:
        return "E1_color"
    if row.hit_spot:
        return "E2_spot"
    if row.hit_loss:
        return "E3_loss"
    return "score"


# 1) 果日基础表 + 色泽重量化 + 积温 + U-Net 斑占比
fd = pd.read_csv(OUT / "table_fruit_day_with_excel.csv")
cr = pd.read_csv(OUT / "color_requant.csv")[["day", "fruit", "color_grade_new", "color_hue", "color_ripeness"]]
dd = pd.read_csv(OUT / "fruit_day_DD.csv").rename(columns={"sample": "fruit"})[["day", "fruit", "DD_cum", "T_at_capture"]]

unet = pd.read_csv(HERE / "spot_unet_all.csv")
fd_unet = unet.groupby(["day", "fruit"], as_index=False).agg(
    spot_unet_frac=("spot_unet_frac", "mean"),
    spot_unet_count=("spot_unet_count", "mean"),
    spot_unet_max_px=("spot_unet_max_px", "max"),
    spot_unet_prob_mean=("spot_unet_prob_mean", "mean"),
    n_side=("side", "count"))

fd = fd.merge(cr, on=["day", "fruit"], how="left")
fd = fd.merge(dd, on=["day", "fruit"], how="left")
fd = fd.merge(fd_unet, on=["day", "fruit"], how="left")
fd["fruit_num"] = fd.fruit.str[2:].astype(int)
fd["role"] = np.where(fd.fruit_num <= 20, "tracked", "destructive")

# 2) 事件评分
fd["c_color"] = ((fd.color_grade_new - 1) / 6).clip(0, 1)
fd["c_spot"] = (fd.spot_unet_frac / THR["spot"]).clip(0, 1)
fd["c_loss"] = (fd.loss / THR["loss"]).clip(0, 1)
fd["event_score"] = 100 * (W["w_color"] * fd.c_color + W["w_spot"] * fd.c_spot + W["w_loss"] * fd.c_loss)
fd["hit_color"] = (fd.color_grade_new >= THR["color"]).astype(int)
fd["hit_spot"] = (fd.spot_unet_frac >= THR["spot"]).astype(int)
fd["hit_loss"] = (fd.loss >= THR["loss"]).astype(int)
fd["event_flag"] = ((fd.event_score >= THR["score"]) | fd.hit_color | fd.hit_spot | fd.hit_loss).astype(int)

# 3) 事件表
img = pd.read_csv(OUT / "table_image_level.csv")
last_img = img.groupby("fruit").day.max().rename("last_image_day")
ev_rows = []
for f, g in fd[fd.role == "tracked"].groupby("fruit"):
    g = g.sort_values("day")
    flag = g[g.event_flag == 1]
    li = int(last_img.get(f, -1))
    removed = 1 if li < 10 else 0
    if len(flag) and (not removed or int(flag.day.min()) <= li):
        d = int(flag.day.min())
        ev_rows.append(dict(fruit=f, group=f[:2], event=1, event_day=d,
                            event_reason=reason(flag.iloc[0]), removed_severe_rot=removed,
                            censor=0, score_day0=float(g.event_score.iloc[0]),
                            score_last=float(g.event_score.iloc[-1]), last_image_day=li))
    elif removed:
        ev_rows.append(dict(fruit=f, group=f[:2], event=1, event_day=li,
                            event_reason="removed_severe_rot", removed_severe_rot=1,
                            censor=0, score_day0=float(g.event_score.iloc[0]),
                            score_last=float(g.event_score.iloc[-1]), last_image_day=li))
    else:
        ev_rows.append(dict(fruit=f, group=f[:2], event=0, event_day=np.nan,
                            event_reason="censor", removed_severe_rot=0, censor=1,
                            score_day0=float(g.event_score.iloc[0]),
                            score_last=float(g.event_score.iloc[-1]), last_image_day=li))
ev = pd.DataFrame(ev_rows)

fd2 = fd.merge(ev[["fruit", "event", "event_day", "event_reason", "removed_severe_rot", "censor"]],
               on="fruit", how="left")
fd2["use_spectra"] = (~((fd2.filter(regex=r"^CAL_B\d{2}_mean") <= 0).any(axis=1))).astype(int)

fd2.to_csv(OUT / "table_analysis_unet.csv", index=False, encoding="utf-8-sig")
ev.to_csv(OUT / "table_events_unet.csv", index=False, encoding="utf-8-sig")

# 4) 生存摘要（log-rank）
from scipy.stats import chi2

surv = ev.copy()
surv["time"] = np.where(surv.event == 1, surv.event_day, surv.last_image_day)
surv.to_csv(OUT / "table_survival_unet.csv", index=False, encoding="utf-8-sig")
GROUPS = ["CK", "LG", "SW", "TD"]
med = {}
for g in GROUPS:
    s = surv[surv.group == g]
    df_s = pd.DataFrame({"t": s.time, "e": s.event}).sort_values("t")
    at = len(df_s); S = 1.0; m = np.nan
    for t, grp in df_s.groupby("t"):
        d = int(grp.e.sum()); c = int((grp.e == 0).sum())
        S *= (1 - d / at)
        if S <= 0.5 and np.isnan(m):
            m = t
        at -= (d + c)
    med[g] = m
uniq = sorted(surv.time.unique())
O = {g: 0.0 for g in GROUPS}; E = {g: 0.0 for g in GROUPS}; V = np.zeros((3, 3))
for tt in uniq:
    at = {g: int((surv[(surv.group == g) & (surv.time >= tt)]).shape[0]) for g in GROUPS}
    N = sum(at.values()); d_tot = int((surv[(surv.time == tt) & (surv.event == 1)]).shape[0])
    if N == 0 or d_tot == 0:
        continue
    keep = GROUPS[:-1]
    dvec = np.array([O[g] - E[g] for g in keep])
    for g in GROUPS:
        o = int((surv[(surv.group == g) & (surv.time == tt) & (surv.event == 1)]).shape[0])
        O[g] += o
        E[g] += at[g] / N * d_tot
    for a, g in enumerate(keep):
        for b, h in enumerate(keep):
            V[a, b] += d_tot * (at[g] / N) * (1 - at[g] / N) * (N - d_tot) / (N - 1) * (1 if g == h else 0)
            if g != h:
                V[a, b] += -d_tot * (at[g] / N) * (at[h] / N) * (N - d_tot) / (N - 1)
dvec = np.array([O[g] - E[g] for g in keep])
try:
    stat = float(dvec @ np.linalg.inv(V) @ dvec)
    p = float(chi2.sf(stat, 3))
except np.linalg.LinAlgError:
    stat, p = np.nan, np.nan

sm = pd.DataFrame([dict(group=g, n=int((surv.group == g).sum()),
                        n_event=int((surv[surv.group == g].event == 1).sum()),
                        n_censor=int((surv[surv.group == g].event == 0).sum()),
                        median_event_day=med[g]) for g in GROUPS])
sm.loc[len(sm)] = dict(group="log-rank", n=len(surv), n_event=int(surv.event.sum()),
                       n_censor=int((surv.event == 0).sum()), median_event_day=np.nan)
sm.to_csv(OUT / "survival_summary_unet.csv", index=False, encoding="utf-8-sig")

print("=== U-Net 事件（80 追踪果）===")
print(ev.groupby("group").event_reason.value_counts().to_string())
print("events", int(ev.event.sum()), "/", len(ev), "censored", int(ev.censor.sum()),
      "removed", int(ev.removed_severe_rot.sum()))
print(sm.to_string(index=False))
print("log-rank chi2", round(stat, 3), "p", f"{p:.3g}")
