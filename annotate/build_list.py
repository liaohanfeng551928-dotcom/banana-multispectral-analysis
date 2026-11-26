# -*- coding: utf-8 -*-
"""生成标注清单：全量 + 建议的分层子集。"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(r"L:\竞赛\挑战杯多光谱\banana\data")
NAME_RE = re.compile(r"^(\d+)-(CK|LG|SW|TD)(\d{2})-([AB])$")

rows = []
for dd in sorted([d for d in ROOT.iterdir() if d.is_dir() and d.name.startswith("香蕉")],
                 key=lambda p: int(re.search(r"(\d+)$", p.name).group(1))):
    day = re.search(r"(\d+)$", dd.name).group(1)
    base = dd / day
    for gd in sorted([d for d in base.iterdir() if d.is_dir()]):
        for sd in sorted([d for d in gd.iterdir() if d.is_dir()]):
            m = NAME_RE.match(sd.name)
            if not m:
                continue
            bsqs = sorted(sd.glob("*_raw.bsq"))
            if not bsqs:
                continue
            dno, grp, num, side = m.groups()
            rows.append(dict(image=sd.name, day=int(dno), group=grp,
                             fruit=f"{grp}{num}", side=side, bsq=str(bsqs[0])))
df = pd.DataFrame(rows).sort_values(["day", "group", "fruit", "side"]).reset_index(drop=True)
df.to_csv(HERE / "annotation_list.csv", index=False, encoding="utf-8-sig")
print("full list", len(df), "->", HERE / "annotation_list.csv")

# 建议分层子集：A 面为主，6 个时间点 × 4 组，尽量平衡成熟度
days = [0, 2, 4, 6, 8, 10]
sel = []
rng = np.random.default_rng(20261119)
for d in days:
    for g in ["CK", "LG", "SW", "TD"]:
        sub = df[(df.day == d) & (df.group == g) & (df.side == "A")]
        k = min(3, len(sub))
        if k:
            sel.append(sub.sample(k, random_state=int(d * 10 + len(g) + rng.integers(999))))
# 补几张 B 面
b = df[df.side == "B"].sample(12, random_state=7)
sel.append(b)
sub = pd.concat(sel).drop_duplicates("image").sort_values(["day", "group", "fruit", "side"])
sub.to_csv(HERE / "annotation_subset.csv", index=False, encoding="utf-8-sig")
print("suggested subset", len(sub), "->", HERE / "annotation_subset.csv")
