# -*- coding: utf-8 -*-
"""把 10 天积温日志并入果日表：逐果日累积积温 DD、当前温度、日均温。

DD(t) = Σ max(T − 13, 0) × Δt/24（香蕉 T_base=13 °C）
基线取 day0 首次拍摄时刻 2026-11-06 22:43；日志起点之前的温度用首条记录保持。
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(r"L:\竞赛\挑战杯多光谱\banana\data")
OUT = HERE / "final"
AUD = HERE.parent / "banana_audit_20261119"

TBASE = 13.0
BASELINE = pd.Timestamp("2026-11-06 22:43:22")

xl = pd.read_excel(ROOT / "10天积温" / "积温" / "11.6-11.16积温.xlsx", header=None)
blocks = {"SW": 0, "CK": 4, "LG": 8, "TD": 12}
series = {}
for g, c0 in blocks.items():
    s = pd.DataFrame({
        "date": xl.iloc[2:, c0].astype(str).values,
        "time": xl.iloc[2:, c0 + 1].astype(str).values,
        "T": pd.to_numeric(xl.iloc[2:, c0 + 2], errors="coerce").values,
    }).dropna()
    s["dt"] = pd.to_datetime(s.date + " " + s.time, errors="coerce")
    s = s.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    series[g] = s
    print(g, len(s), s.dt.min(), s.dt.max(), round(s["T"].mean(), 2))

# 逐果日：从 leaf_inventory 取 A 面拍摄时刻
inv = pd.read_csv(AUD / "leaf_inventory.csv", dtype=str, keep_default_na=False)
inv = inv[(inv.kind == "sample") & (inv.side == "A") & (inv.capture_time != "")].copy()
inv["dt"] = pd.to_datetime(inv.capture_date + inv.capture_time, format="%Y%m%d%H%M%S", errors="coerce")
inv = inv.dropna(subset=["dt"])

rows = []
for _, r in inv.iterrows():
    g = r["group"]
    s = series[g]
    t = r["dt"]
    # 基线→首条记录：保持首条温度
    pre_t = s.dt.iloc[0]
    pre_T = float(s["T"].iloc[0])
    if t < pre_t:
        # 只到拍摄时刻
        seg = max((min(t, pre_t) - BASELINE).total_seconds() / 3600, 0)
        dd_pre = max(pre_T - TBASE, 0) * seg / 24
        dd = dd_pre
        T_at = pre_T
    else:
        seg = max((pre_t - BASELINE).total_seconds() / 3600, 0)
        dd_pre = max(pre_T - TBASE, 0) * seg / 24
        # 日志内积分到 t
        tt = s.dt.values.astype("datetime64[ns]")
        T = s["T"].values
        cum = np.concatenate([[0.0], np.cumsum(
            np.maximum((T[1:] + T[:-1]) / 2 - TBASE, 0) *
            (np.diff(tt).astype("timedelta64[m]").astype(float) / 60) / 24)])
        dd = dd_pre + float(np.interp(t.value, tt.astype("int64"), cum))
        T_at = float(np.interp(t.value, tt.astype("int64"), T))
    rows.append(dict(image=r.image if "image" in r else f"{r.day}-{r['sample']}-A",
                     day=int(r.day), group=g, sample=r["sample"],
                     capture_dt=t, T_at_capture=T_at, DD_cum=dd))

dd = pd.DataFrame(rows)
# 果日聚合
fd = dd.groupby(["day", "sample"], as_index=False).agg(
    DD_cum=("DD_cum", "mean"), T_at_capture=("T_at_capture", "mean"),
    capture_dt=("capture_dt", "min"))
fd["day"] = fd.day.astype(int)

# 组×天：日均温、当日 DD
daily = []
for g, s in series.items():
    s = s.copy()
    s["date"] = s.dt.dt.date
    for d, sub in s.groupby("date"):
        daily.append(dict(date=str(d), group=g, T_mean=float(sub["T"].mean()),
                          T_min=float(sub["T"].min()), T_max=float(sub["T"].max()),
                          n=int(len(sub))))
daily = pd.DataFrame(daily)

fd.to_csv(OUT / "fruit_day_DD.csv", index=False, encoding="utf-8-sig")
daily.to_csv(OUT / "temperature_daily.csv", index=False, encoding="utf-8-sig")
print(fd.groupby("day").DD_cum.agg(["mean", "min", "max"]).round(2).to_string())
print("saved", len(fd))
