# -*- coding: utf-8 -*-
"""图：LG 冻害特征——黑斑增多但不黄化。"""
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
fd = pd.read_csv(HERE / "final" / "table_analysis_clean.csv")
GROUPS = ["CK", "LG", "SW", "TD"]
COLORS = {"CK": "#4C72B0", "LG": "#55A868", "SW": "#C44E52", "TD": "#8172B2"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 180, "savefig.dpi": 180})

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
ax = axes[0]
for g in GROUPS:
    s = fd[fd.group == g].dropna(subset=["color", "spot_brown_frac"])
    ax.scatter(s.spot_brown_frac * 100, s.color, s=8, alpha=0.35, color=COLORS[g],
               label=g, linewidths=0)
ax.set_xlabel("Black spot fraction (%)")
ax.set_ylabel("Visual colour grade (1–7)")
ax.set_title("LG: spots appear without yellowing (chilling injury)", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
d10 = fd[fd.day == 10]
x = np.arange(4)
col = [d10[d10.group == g].color.mean() for g in GROUPS]
spot = [d10[d10.group == g].spot_brown_frac.mean() * 100 for g in GROUPS]
ax.bar(x - 0.18, col, 0.34, color="#E6B422", label="colour grade (×1)")
ax.bar(x + 0.18, spot, 0.34, color="#7A4E2D", label="spot %")
ax.set_xticks(x); ax.set_xticklabels(GROUPS)
ax.set_ylabel("Day-10 mean")
ax.set_title("Day 10: LG stays green but spots ≈ others", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25, axis="y")
fig.tight_layout()
fig.savefig(OUT / "fig_chilling.png", bbox_inches="tight")
plt.close(fig)
print("saved")
