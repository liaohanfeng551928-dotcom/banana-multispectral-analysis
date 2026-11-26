# -*- coding: utf-8 -*-
"""图：KM 生存曲线、事件评分 vs 积温、事件评分 vs 天数。"""
import sys
from pathlib import Path

sys.path.insert(0, r"L:\竞赛\挑战杯多光谱\Codex\analysis\newdata_20261026\deps")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(r"L:\竞赛\挑战杯多光谱\Codex\analysis\banana_pipeline_20261119")
OUT = HERE / "figures"
surv = pd.read_csv(HERE / "final" / "table_survival.csv")
fd = pd.read_csv(HERE / "final" / "table_analysis_clean.csv")
GROUPS = ["CK", "LG", "SW", "TD"]
COLORS = {"CK": "#4C72B0", "LG": "#55A868", "SW": "#C44E52", "TD": "#8172B2"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 180, "savefig.dpi": 180})


def km(t, e):
    df = pd.DataFrame({"t": t, "e": e}).sort_values("t")
    at = len(df); S = 1.0
    out = [(0.0, 1.0)]
    for tt, grp in df.groupby("t"):
        d = int(grp.e.sum()); c = int((grp.e == 0).sum())
        S *= (1 - d / at); out.append((float(tt), S)); at -= (d + c)
    return np.array(out)


# 1. KM
fig, ax = plt.subplots(figsize=(4.8, 3.6))
for g in GROUPS:
    s = surv[surv.group == g]
    arr = km(s.time.values, s.event.values)
    ax.step(arr[:, 0], arr[:, 1], where="post", color=COLORS[g], lw=1.6, label=g)
    cens = s[s.event == 0]
    ax.plot(cens.time.values, [0.5] * len(cens), marker="|", linestyle="", color=COLORS[g], ms=6)
ax.set_xlabel("Days from baseline")
ax.set_ylabel("Survival probability (no event)")
ax.set_ylim(0, 1.02)
ax.set_title("Reconstructed-event survival by group (log-rank p=8e-14)", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_KM.png", bbox_inches="tight")
plt.close(fig)

# 2. score vs DD
fig, ax = plt.subplots(figsize=(5.0, 3.6))
for g in GROUPS:
    s = fd[fd.group == g].dropna(subset=["DD_cum", "event_score"])
    ax.scatter(s.DD_cum, s.event_score, s=7, alpha=0.4, color=COLORS[g], label=g, linewidths=0)
    # 每果末次点连线略
ax.axhline(60, color="grey", ls="--", lw=0.8, label="event=60")
ax.set_xlabel("Accumulated degree-days DD (°C·d, T_base=13)")
ax.set_ylabel("Event score (0–100)")
ax.set_title("Event score vs accumulated heat", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_score_vs_DD.png", bbox_inches="tight")
plt.close(fig)

# 3. score by day
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for g in GROUPS:
    s = fd[fd.group == g].groupby("day").event_score.agg(["mean", "sem"])
    ax.errorbar(s.index, s["mean"], yerr=s["sem"], marker="o", ms=3, lw=1.2, capsize=2,
                color=COLORS[g], label=g)
ax.axhline(60, color="grey", ls="--", lw=0.8)
ax.set_xlabel("Storage day")
ax.set_ylabel("Event score (0–100)")
ax.set_title("Reconstructed event score by day", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_score_by_day.png", bbox_inches="tight")
plt.close(fig)

print("figures saved")
