# -*- coding: utf-8 -*-
"""破坏取样表 + 首日 SSC 失误标注 + LG 冻害特征统计。"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "final"
AUD = HERE.parent / "banana_audit_20261119"

dump = json.loads((AUD / "excel_dump.json").read_text(encoding="utf-8"))
dest_sheet = [k for k in dump if "破坏" in k][0]
rows = []
for r in dump[dest_sheet][1:]:
    sid = r[1].strip()
    if not re.fullmatch(r"(CK|LG|SW|TD)\d{2}", sid):
        continue
    ssc = [x for x in r[2:5]]
    ssc_num = [pd.to_numeric(x, errors="coerce") for x in ssc]
    rows.append(dict(date=r[0], fruit=sid, group=sid[:2],
                     SSC1=r[2], SSC2=r[3], SSC3=r[4],
                     SSC_avg=round(float(np.nanmean(ssc_num)), 3) if any(np.isfinite(ssc_num)) else np.nan,
                     firmness_avg=round(float(pd.to_numeric(r[9], errors="coerce")), 3) if pd.notna(pd.to_numeric(r[9], errors="coerce")) else np.nan,
                     flesh_g=pd.to_numeric(r[10], errors="coerce"),
                     peel_g=pd.to_numeric(r[11], errors="coerce"),
                     ratio=pd.to_numeric(r[12], errors="coerce"),
                     note=r[13]))
dest = pd.DataFrame(rows)

# 首日 SSC 失误标注
first = dest.date.astype(str).str.contains("11月6", na=False)
flag = np.zeros(len(dest), dtype=int)
flag[first & dest.fruit.isin(["SW21"])] = 1          # 缺失
flag[first & dest.fruit.isin(["SW22"])] = 1          # 异常偏低
dest["SSC_error_firstday"] = flag
dest["annotation"] = ""
dest.loc[dest.fruit == "SW21", "annotation"] = "首日 SSC 缺失（/）"
dest.loc[dest.fruit == "SW22", "annotation"] = "首日 SSC 异常偏低（2.6，同组次日 16–17.7，疑为漏写 1）"
dest["SSC_avg"] = pd.to_numeric(dest.SSC_avg, errors="coerce")
dest.to_csv(OUT / "destructive_quality.csv", index=False, encoding="utf-8-sig")
print(dest[dest.date.astype(str).str.contains("11月6")][["fruit", "SSC1", "SSC2", "SSC3", "SSC_avg", "SSC_error_firstday"]].to_string(index=False))

# LG 冻害特征
fd = pd.read_csv(OUT / "table_analysis_clean.csv")
d10 = fd[fd.day == 10].groupby("group").agg(
    color=("color", "mean"), spot=("spot_brown_frac", "mean"),
    loss=("loss", "mean"), YI=("CAL_YI_655_461", "mean")).round(3)
rows2 = []
for g in ["CK", "LG", "SW", "TD"]:
    s = fd[fd.group == g].dropna(subset=["color", "spot_brown_frac"])
    rho, p = spearmanr(s.spot_brown_frac, s.color)
    rows2.append(dict(group=g, n=len(s), spot_color_rho=round(float(rho), 3),
                      spot_color_p=float(p),
                      day10_color=round(float(d10.loc[g, "color"]), 2),
                      day10_spot=round(float(d10.loc[g, "spot"]), 4),
                      day10_loss=round(float(d10.loc[g, "loss"]), 4),
                      day10_YI=round(float(d10.loc[g, "YI"]), 3),
                      chilling_suspect=1 if g == "LG" else 0))
chill = pd.DataFrame(rows2)
chill.to_csv(OUT / "chilling_injury_summary.csv", index=False, encoding="utf-8-sig")
print()
print(chill.to_string(index=False))
