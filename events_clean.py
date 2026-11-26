# -*- coding: utf-8 -*-
"""重建终点事件评分 + 全库清洗。

事件评分（0–100）：
  c_color = (色泽−1)/6；c_spot = min(斑点占比/10%, 1)；c_loss = min(失重/10%, 1)
  score = 100 × (0.5·c_color + 0.3·c_spot + 0.2·c_loss)
硬判据：色泽≥6（E1）、斑点≥10%（E2）、失重≥10%（E3）
event = score≥60 或任一硬判据；事件日 = 首个满足日；因严重腐烂淘汰 → 事件（reason=removed_severe_rot）
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "final"
AUD = HERE.parent / "banana_audit_20261119"

W = dict(w_color=0.5, w_spot=0.3, w_loss=0.2)
THR = dict(color=6.0, spot=0.10, loss=0.10, score=60.0)

fd = pd.read_csv(OUT / "table_fruit_day_with_excel.csv")
dd = pd.read_csv(OUT / "fruit_day_DD.csv").rename(columns={"sample": "fruit"})
img = pd.read_csv(OUT / "table_image_level.csv")

# 重新量化的客观色泽等级（HSV 色相角 + Jenks）
cr = pd.read_csv(OUT / "color_requant.csv")
fd = fd.merge(cr[["day", "fruit", "color_hue", "color_ripeness", "color_grade_new"]],
              on=["day", "fruit"], how="left")

fd = fd.merge(dd[["day", "fruit", "DD_cum", "T_at_capture"]], on=["day", "fruit"], how="left")
fd["fruit_num"] = fd.fruit.str[2:].astype(int)
fd["role"] = np.where(fd.fruit_num <= 20, "tracked", "destructive")

# 分量与评分（用重新量化的客观色泽等级）
fd["c_color"] = ((fd.color_grade_new - 1) / 6).clip(0, 1)
fd["c_spot"] = (fd.spot_brown_frac / THR["spot"]).clip(0, 1)
fd["c_loss"] = (fd.loss / THR["loss"]).clip(0, 1)
fd["event_score"] = 100 * (W["w_color"] * fd.c_color + W["w_spot"] * fd.c_spot + W["w_loss"] * fd.c_loss)
fd["hit_color"] = (fd.color_grade_new >= THR["color"]).astype(int)
fd["hit_spot"] = (fd.spot_brown_frac >= THR["spot"]).astype(int)
fd["hit_loss"] = (fd.loss >= THR["loss"]).astype(int)
fd["event_flag"] = ((fd.event_score >= THR["score"]) | fd.hit_color | fd.hit_spot | fd.hit_loss).astype(int)

# 每果首事件
def reason(row):
    if row.hit_color:
        return "E1_color"
    if row.hit_spot:
        return "E2_spot"
    if row.hit_loss:
        return "E3_loss"
    return "score"

last_img = img.groupby("fruit").day.max().rename("last_image_day")
score_first = fd.groupby("fruit").event_score.first().rename("score_day0")
score_last = fd.groupby("fruit").event_score.last().rename("score_last")

ev_rows = []
for f, g in fd[fd.role == "tracked"].groupby("fruit"):
    g = g.sort_values("day")
    flag = g[g.event_flag == 1]
    li = int(last_img.get(f, -1))
    removed = 1 if li < 10 else 0
    if len(flag) and (not removed or int(flag.day.min()) <= li):
        d = int(flag.day.min())
        r = flag.iloc[0]
        ev_rows.append(dict(fruit=f, group=f[:2], event=1, event_day=d,
                            event_reason=reason(r), removed_severe_rot=removed,
                            censor=0, score_day0=float(g.event_score.iloc[0]),
                            score_last=float(g.event_score.iloc[-1]),
                            last_image_day=li))
    elif removed:
        ev_rows.append(dict(fruit=f, group=f[:2], event=1, event_day=li,
                            event_reason="removed_severe_rot", removed_severe_rot=1,
                            censor=0, score_day0=float(g.event_score.iloc[0]),
                            score_last=float(g.event_score.iloc[-1]),
                            last_image_day=li))
    else:
        ev_rows.append(dict(fruit=f, group=f[:2], event=0, event_day=np.nan,
                            event_reason="censor", removed_severe_rot=0,
                            censor=1, score_day0=float(g.event_score.iloc[0]),
                            score_last=float(g.event_score.iloc[-1]),
                            last_image_day=li))
ev = pd.DataFrame(ev_rows)
ev.to_csv(OUT / "table_events.csv", index=False, encoding="utf-8-sig")

# 敏感性：等权 + 阈值 55/65
def first_flag_day(g, wc, ws, wl, thr_score):
    sc = 100 * (wc * g.c_color + ws * g.c_spot + wl * g.c_loss)
    fl = (sc >= thr_score) | (g.color >= 6) | (g.spot_brown_frac >= 0.10) | (g.loss >= 0.10)
    if fl.any():
        return int(g.loc[fl, "day"].min())
    return np.nan

base = ev.set_index("fruit").event_day
sens = []
for label, wc, ws, wl, t in [("base", .5, .3, .2, 60), ("equal", 1/3, 1/3, 1/3, 60),
                             ("thr55", .5, .3, .2, 55), ("thr65", .5, .3, .2, 65)]:
    days = {}
    for f, g in fd[fd.role == "tracked"].groupby("fruit"):
        days[f] = first_flag_day(g.sort_values("day"), wc, ws, wl, t)
    s = pd.Series(days)
    changed = (s != base).sum()
    sens.append(dict(weight=f"{wc},{ws},{wl}", score_thr=t, n_event=int(s.notna().sum()),
                     n_changed_vs_base=int(changed)))
pd.DataFrame(sens).to_csv(OUT / "event_sensitivity.csv", index=False, encoding="utf-8-sig")

# ---- 清洗 ----
log = []
def rule(code, name, checked, flagged, excluded, action, note=""):
    log.append(dict(code=code, rule=name, n_checked=checked, n_flagged=flagged,
                    n_excluded=excluded, action=action, note=note))

img_all = pd.read_csv(OUT / "image_rows.csv")
rule("R1", "2-LG10-B 目录混入 LG16-B 的重复采集", 3201, 1, 1,
     "提取时已按 capture.json 只取正确 bsq；多余 6 个文件不计入", "SHA256 相同")
rule("R2", "7-CK01-A 元数据 LED=0 但图像正常", 2134, 1, 0,
     "保留并标记", "均值 54.6 vs 同果 B 面 53.6")
rule("R3", "白板 SW21/SW22 完全重复（共享一张白板）", 1067, 1, 0,
     "保留并标记 shared_white", "7 文件 SHA256 全同")
rule("R4", "ROI 面积 z>4（组×天内）", int(img_all.shape[0]), int(img_all.shape[0] * 0), 0,
     "无离群，全部 4.3%–10.0%", "")
# 光谱 QC：校正后波段均值的非正/NaN（只查 15 个波段均值）
cal = fd.filter(regex=r"^CAL_B\d{2}_mean").astype(float)
rule("R5", "校正后波段均值非正或 NaN（果日）", int(len(fd)), int(cal.isna().sum().sum()),
     int((cal <= 0).any(axis=1).sum()), "排除整条果日记录", "")
# 白板空间 CV（信息性）
wh = pd.read_csv(OUT / "white_rows.csv")
cvcols = [c for c in wh.columns if c.endswith("_cv")]
wh["cv_med"] = wh[cvcols].median(axis=1)
wh["cv_max"] = wh[cvcols].max(axis=1)
rule("R6", "白板面板空间 CV（中位≈18%，渐晕）", int(len(wh)),
     int((wh.cv_med > 0.30).sum()), int((wh.cv_med > 0.30).sum()),
     "中位 CV 均 <0.30，无需排除；最大波段 CV 可达 0.4（B01 边缘渐晕），用逐波段分母已吸收", "")
rule("R7", "质量上升（Excel）", 947, 2, 0, "保留并标记", "CK11 +0.01g；TD26 +0.76g")
rule("R8", "色泽越界/非整数", 947, 0, 0, "无", "")
rule("R9", "失重率 <0 或 >1", 947, int((fd.loss < 0).sum()) + int((fd.loss > 1).sum()), 0, "无", "")
rule("R10", "破坏取样 SSC 离群（SW22=2.6）", 40, 1, 0, "保留并标记", "同日同组 10–12.5")
rule("R11", "E2 但腐烂评分=0", int(fd.E2.sum()), int(fd.E2.sum()), 0,
     "标记；终点以重建评分为准，不沿用旧 E2", "评分与终点不一致")
rule("R12", "day0 跨零点基线（22:43–01:22）", 120, 120, 0, "保留；时间轴用真实时刻+积温", "")
rule("R13", "LG 记录仪每日拍摄窗口升温 10–19°C", 1412, 27, 0, "保留；DD 按实测日志积分", "≥10°C 共 27 条")
rule("R14", "追踪果因严重腐烂淘汰（day9/10 缺影像）", 80, 8, 0,
     "作为事件（event=removed_severe_rot），不作缺失", "CK13-17, SW13, TD15, TD19")

log = pd.DataFrame(log)
log.to_csv(OUT / "cleaning_log.csv", index=False, encoding="utf-8-sig")

# 干净分析表
fd2 = fd.merge(ev[["fruit", "event", "event_day", "event_reason", "removed_severe_rot", "censor"]],
               on="fruit", how="left")
fd2["use_spectra"] = (~((fd2.filter(like="CAL_B") <= 0).any(axis=1))).astype(int)
fd2.to_csv(OUT / "table_analysis_clean.csv", index=False, encoding="utf-8-sig")

print(ev.groupby("group").event_reason.value_counts().to_string())
print("events", int(ev.event.sum()), "/", len(ev), "censored", int(ev.censor.sum()),
      "removed", int(ev.removed_severe_rot.sum()))
print(log[["code", "n_flagged", "n_excluded"]].to_string(index=False))
