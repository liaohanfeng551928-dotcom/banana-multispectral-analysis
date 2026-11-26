# -*- coding: utf-8 -*-
"""统计图：斑点随天数、A/B 重复性、斑点 vs 色泽、白板 CV。"""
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
OUT.mkdir(exist_ok=True)
fd = pd.read_csv(HERE / "final" / "table_fruit_day_with_excel.csv")
img = pd.read_csv(HERE / "final" / "table_image_level.csv")
st = pd.read_csv(HERE / "final" / "stats_tests.csv")

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 180, "savefig.dpi": 180})

GROUPS = ["CK", "LG", "SW", "TD"]
COLORS = {"CK": "#4C72B0", "LG": "#55A868", "SW": "#C44E52", "TD": "#8172B2"}

# 1. spot by day
fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharey=True)
for ax, g in zip(axes.ravel(), GROUPS):
    sub = fd[fd.group == g]
    days = sorted(sub.day.unique())
    data = [sub[sub.day == d].spot_brown_frac.dropna().values * 100 for d in days]
    bp = ax.boxplot(data, positions=days, widths=0.6, patch_artist=True,
                    showfliers=False, medianprops=dict(color="black", lw=1))
    for patch in bp["boxes"]:
        patch.set_facecolor(COLORS[g]); patch.set_alpha(0.45); patch.set_edgecolor("black")
    for i, d in enumerate(days):
        y = data[i]
        if len(y):
            ax.scatter(np.random.default_rng(1).normal(d, 0.08, len(y)), y, s=6,
                       color=COLORS[g], alpha=0.55, linewidths=0)
    ax.set_title(f"{g}", fontsize=10, loc="left")
    ax.set_xticks(days)
    ax.set_xticklabels([str(int(d)) for d in days])
    ax.set_xlabel("Storage day")
    ax.grid(axis="y", alpha=0.25)
axes[0, 0].set_ylabel("Brown/black spot fraction (%)")
axes[0, 1].set_ylabel("")
axes[1, 0].set_ylabel("Brown/black spot fraction (%)")
axes[1, 1].set_ylabel("")
fig.suptitle("Black spot fraction by storage day and group (fruit-day means of A/B)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_spot_by_day.png", bbox_inches="tight")
plt.close(fig)

# 2. A/B repeatability
piv = img.pivot_table(index=["day", "fruit"], columns="side", values="spot_brown_frac").dropna()
rho_row = st[(st.test == "Spearman") & (st.variable == "spot_brown_frac") & (st.factor == "side")]
fig, ax = plt.subplots(figsize=(4.2, 4.0))
ax.scatter(piv["A"] * 100, piv["B"] * 100, s=8, alpha=0.5, color="#4C72B0", linewidths=0)
lim = max(piv["A"].max(), piv["B"].max()) * 100 * 1.05
ax.plot([0, lim], [0, lim], "k--", lw=0.8)
ax.set_xlabel("Side A spot fraction (%)")
ax.set_ylabel("Side B spot fraction (%)")
if len(rho_row):
    r = rho_row.iloc[0]
    ax.set_title(f"A/B repeatability  n={int(r.n)}  rho={r.statistic:.3f}  ICC={r.effect:.3f}", fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_AB_repeatability.png", bbox_inches="tight")
plt.close(fig)

# 3. spot vs color grade
sub = fd.dropna(subset=["color", "spot_brown_frac"])
fig, ax = plt.subplots(figsize=(5.0, 3.8))
grades = sorted(sub.color.unique())
data = [sub[sub.color == c].spot_brown_frac.values * 100 for c in grades]
bp = ax.boxplot(data, positions=grades, widths=0.6, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1))
for patch in bp["boxes"]:
    patch.set_facecolor("#C44E52"); patch.set_alpha(0.4); patch.set_edgecolor("black")
for i, c in enumerate(grades):
    y = data[i]
    ax.scatter(np.random.default_rng(2).normal(c, 0.07, len(y)), y, s=4, color="#444", alpha=0.35, linewidths=0)
rho = st[(st.test == "Spearman") & (st.variable == "spot_brown_frac") & (st.factor == "color")].iloc[0]
ax.set_xlabel("Visual colour grade (1 green – 7 yellow/brown)")
ax.set_ylabel("Spot fraction (%)")
ax.set_title(f"Spot vs colour grade  rho={rho.statistic:.3f}, p={rho.p:.2g}, n={int(rho.n)}", fontsize=9)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_spot_vs_color.png", bbox_inches="tight")
plt.close(fig)

# 4. white CV by day
wh = pd.read_csv(HERE / "final" / "white_rows.csv")
cvcols = [c for c in wh.columns if c.endswith("_cv")]
wh["cv_med"] = wh[cvcols].median(axis=1)
fig, ax = plt.subplots(figsize=(5.0, 3.2))
for g in GROUPS:
    s = wh[wh.group == g].groupby("day").cv_med.agg(["median", "std"])
    ax.errorbar(s.index, s["median"], yerr=s["std"], marker="o", ms=3, lw=1,
                capsize=2, color=COLORS[g], label=g)
ax.set_xlabel("Storage day")
ax.set_ylabel("White-panel median CV across 15 bands")
ax.set_title("White reference spatial uniformity by day", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_white_cv.png", bbox_inches="tight")
plt.close(fig)

# 5. calibrated yellowness by day
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for g in GROUPS:
    s = fd[fd.group == g].groupby("day").CAL_YI_655_461.agg(["mean", "sem"])
    ax.errorbar(s.index, s["mean"], yerr=s["sem"], marker="o", ms=3, lw=1.2, capsize=2,
                color=COLORS[g], label=g)
ax.set_xlabel("Storage day")
ax.set_ylabel("YI = (R655−B461)/(R655+B461)")
ax.set_title("White-corrected yellowness index by day", fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_YI_by_day.png", bbox_inches="tight")
plt.close(fig)

print("figures saved")
