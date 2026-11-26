# -*- coding: utf-8 -*-
"""图：色泽重新量化——色相角直方图+Jenks 断点，旧主观 vs 新客观等级。"""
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
cr = pd.read_csv(HERE / "final" / "color_requant.csv")
ex = pd.read_csv(HERE / "final" / "excel_daily.csv")
breaks = [8.2, 14.49, 21.89, 29.65, 36.75, 42.08, 47.12]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 180, "savefig.dpi": 180})

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
ax = axes[0]
ax.hist(cr.color_ripeness, bins=60, color="#8CA3C3", edgecolor="white", lw=0.3)
for b in breaks[:-1]:
    ax.axvline(b, color="#C44E52", lw=1.0, ls="--")
ax.set_xlabel("Color ripeness = 100 − hue (deg)")
ax.set_ylabel("Count (fruit-days)")
ax.set_title("Hue-angle ripeness with Jenks breaks (k=7)", fontsize=9)
ax.grid(alpha=0.25)

m = cr.merge(ex[["day", "fruit", "color"]], on=["day", "fruit"], how="inner")
ax = axes[1]
rng = np.random.default_rng(0)
ax.scatter(m.color + rng.normal(0, 0.08, len(m)), m.color_grade_new + rng.normal(0, 0.08, len(m)),
           s=6, alpha=0.25, color="#4C72B0", linewidths=0)
ax.plot([1, 7], [1, 7], "k--", lw=0.8)
ax.set_xlabel("Old subjective grade (1–7)")
ax.set_ylabel("New objective grade (1–7)")
ax.set_title("Old vs new grade (Spearman ρ=0.923)", fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_recolor.png", bbox_inches="tight")
plt.close(fig)
print("saved")
