# -*- coding: utf-8 -*-
"""合并白板、计算校正光谱、公式族，输出逐图/果日/果三张表。"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "final"
BAND_NM = [415.50, 431.50, 441.25, 453.75, 461.00, 476.00, 484.75, 511.00,
           547.25, 575.75, 589.25, 608.50, 627.25, 654.75, 664.50]
LAB = [f"B{i+1:02d}" for i in range(15)]

img = pd.read_csv(OUT / "image_rows.csv")
wh = pd.read_csv(OUT / "white_rows.csv")
print("images", img.shape, "whites", wh.shape)

wh_small = wh[["day", "sample"] + [f"W_B{i+1:02d}_mean" for i in range(15)] +
              [f"W_B{i+1:02d}_cv" for i in range(15)]].copy()
df = img.merge(wh_small, on=["day", "sample"], how="left", validate="many_to_one")
print("merged", df.shape, "missing white", int(df.W_B01_mean.isna().sum()))

# 校正：R = S / W（MiniSpec 逐波段均值模式，D=0，rho=1）
for i in range(15):
    w = df[f"W_B{i+1:02d}_mean"]
    df[f"C_B{i+1:02d}_mean"] = df[f"B{i+1:02d}_{BAND_NM[i]:.2f}_mean"] / w
    df[f"C_B{i+1:02d}_std"] = df[f"B{i+1:02d}_std"] / w

# 具名指数
def named(prefix, cols):
    b = {i: df[cols[i]] for i in range(15)}
    out = {}
    out["YI_655_461"] = (b[13] - b[4]) / (b[13] + b[4])
    out["NDI_547_461"] = (b[8] - b[4]) / (b[8] + b[4])
    out["NDI_655_547"] = (b[13] - b[8]) / (b[13] + b[8])
    out["NDI_589_461"] = (b[10] - b[4]) / (b[10] + b[4])
    out["NDI_627_547"] = (b[12] - b[8]) / (b[12] + b[8])
    out["NDI_655_589"] = (b[13] - b[10]) / (b[13] + b[10])
    out["NDI_664_627"] = (b[14] - b[12]) / (b[14] + b[12])
    out["NDI_608_547"] = (b[11] - b[8]) / (b[11] + b[8])
    out["R_655_461"] = b[13] / b[4]
    out["R_547_461"] = b[8] / b[4]
    out["R_655_547"] = b[13] / b[8]
    out["R_589_461"] = b[10] / b[4]
    out["I_K"] = (b[4] + b[13] - 2 * b[7]) / (b[4] + b[13] + 2 * b[7])
    out["I_A"] = (b[4] + b[5] - 2 * b[2]) / (b[4] + b[5] + 2 * b[2])
    out["BI_brown"] = (b[13] - b[8]) / (b[4] + b[8] + b[13])
    out["CI_green"] = (b[8] - b[13]) / (b[8] + b[13])
    out["Brightness"] = sum(b[i] for i in range(15)) / 15
    out["NDI_575_511"] = (b[9] - b[7]) / (b[9] + b[7])
    for k, v in out.items():
        df[f"{prefix}{k}"] = v
    return [f"{prefix}{k}" for k in out]


raw_cols = [f"B{i+1:02d}_{BAND_NM[i]:.2f}_mean" for i in range(15)]
cal_cols = [f"C_B{i+1:02d}_mean" for i in range(15)]
named_raw = named("RAW_", raw_cols)
named_cal = named("CAL_", cal_cols)

# 全公式族（比值 + 归一化差）
fam_rows = {}
for i in range(15):
    for j in range(i + 1, 15):
        for prefix, cols in [("RAW_", raw_cols), ("CAL_", cal_cols)]:
            a, b = df[cols[i]], df[cols[j]]
            fam_rows[f"{prefix}ND_{LAB[i]}_{LAB[j]}"] = (a - b) / (a + b)
            fam_rows[f"{prefix}RATIO_{LAB[i]}_{LAB[j]}"] = a / b
fam = pd.DataFrame(fam_rows)
print("family cols", fam.shape)

# 逐图表
base_cols = ["image", "day", "group", "fruit", "sample", "side", "roi_px", "roi_frac",
             "lum_mean", "lum_std", "mottle", "file"] + \
            [f"spot_{t}_{k}" for t in ["brown", "broad"] for k in
             ["frac", "count", "mean_px", "max_px", "ring_in", "ring_mid", "ring_out"]]
image_level = pd.concat([df[base_cols], df[raw_cols], df[[f"B{i+1:02d}_std" for i in range(15)]],
                         df[cal_cols],
                         df[[f"C_B{i+1:02d}_std" for i in range(15)]],
                         df[[f"W_B{i+1:02d}_cv" for i in range(15)]],
                         df[named_raw + named_cal]], axis=1)
image_level.to_csv(OUT / "table_image_level.csv", index=False, encoding="utf-8-sig")
pd.concat([df[["image", "day", "group", "fruit", "side"]], fam], axis=1).to_csv(
    OUT / "table_formula_family.csv", index=False, encoding="utf-8-sig")

# 果日表：A/B 平均
num_cols = [c for c in image_level.columns if c not in ("image", "group", "fruit", "sample", "side", "file")]
fd = image_level.groupby(["day", "fruit"], as_index=False)[num_cols].mean()
fd["group"] = fd.fruit.str[:2]
fd["n_sides"] = image_level.groupby(["day", "fruit"]).size().values
fd.to_csv(OUT / "table_fruit_day.csv", index=False, encoding="utf-8-sig")

# 果表：基线、末次、斜率
rows = []
for f, g in fd.groupby("fruit"):
    g = g.sort_values("day")
    rec = dict(fruit=f, group=f[:2], n_days=len(g),
               day_first=int(g.day.min()), day_last=int(g.day.max()))
    for col in ["spot_brown_frac", "spot_broad_frac", "roi_frac", "mottle",
                "CAL_YI_655_461", "CAL_NDI_655_547", "CAL_I_K"]:
        y = g[col].values
        x = g.day.values
        rec[f"{col}_first"] = float(y[0])
        rec[f"{col}_last"] = float(y[-1])
        rec[f"{col}_delta"] = float(y[-1] - y[0])
        if len(x) >= 3 and np.ptp(x) > 0:
            rec[f"{col}_slope"] = float(np.polyfit(x, y, 1)[0])
    rec["spot_brown_max"] = float(g.spot_brown_frac.max())
    rows.append(rec)
fruit_level = pd.DataFrame(rows)
fruit_level.to_csv(OUT / "table_fruit_level.csv", index=False, encoding="utf-8-sig")

# 附 Excel 终点/色泽/失重
dump = json.loads((HERE.parent / "banana_audit_20261119" / "excel_dump.json").read_text(encoding="utf-8"))
recs = []
for k in dump:
    m = re.search(r"D(\d+)$", k)
    if not m:
        continue
    d = int(m.group(1))
    for r in dump[k]:
        sid = r[0].strip()
        if re.fullmatch(r"(CK|LG|SW|TD)\d{2}", sid):
            recs.append(dict(day=d, fruit=sid, mass=r[1], loss=r[2], color=r[3],
                             shrink=r[4], rot=r[5], endpoint=r[6], note=r[7]))
ex = pd.DataFrame(recs)
for c in ["mass", "loss", "color", "shrink", "rot"]:
    ex[c] = pd.to_numeric(ex[c].replace("", None), errors="coerce")
ex = ex[ex.mass.notna()].copy()
ex["E2"] = ex.endpoint.str.contains("E2", na=False).astype(int)
ex.to_csv(OUT / "excel_daily.csv", index=False, encoding="utf-8-sig")
fd2 = fd.merge(ex[["day", "fruit", "mass", "loss", "color", "E2"]], on=["day", "fruit"], how="left")
fd2.to_csv(OUT / "table_fruit_day_with_excel.csv", index=False, encoding="utf-8-sig")

print("image_level", image_level.shape, "fruit_day", fd.shape, "fruit", fruit_level.shape)
print("named", len(named_raw), "family", fam.shape)
