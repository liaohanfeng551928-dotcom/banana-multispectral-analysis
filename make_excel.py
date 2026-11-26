# -*- coding: utf-8 -*-
"""把最终表写成 Excel 工作簿（含说明与数据字典）。"""
from pathlib import Path

import numpy as np
import pandas as pd
import xlsxwriter

HERE = Path(__file__).resolve().parent
OUT = HERE / "final"
XLSX = OUT / "香蕉多光谱_完整数据_20261119.xlsx"

img = pd.read_csv(OUT / "table_image_level.csv")
fd = pd.read_csv(OUT / "table_fruit_day_with_excel.csv")
fl = pd.read_csv(OUT / "table_fruit_level.csv")
fam = pd.read_csv(OUT / "table_formula_family.csv")
desc = pd.read_csv(OUT / "stats_descriptive.csv")
tests = pd.read_csv(OUT / "stats_tests.csv")
wh = pd.read_csv(OUT / "white_rows.csv")
# 第二轮新增：温度/事件/清洗/生存
dd_fd = pd.read_csv(OUT / "fruit_day_DD.csv")
temp_daily = pd.read_csv(OUT / "temperature_daily.csv")
events = pd.read_csv(OUT / "table_events.csv")
sens = pd.read_csv(OUT / "event_sensitivity.csv")
clean = pd.read_csv(OUT / "cleaning_log.csv")
clean_tab = pd.read_csv(OUT / "table_analysis_clean.csv")
surv_sm = pd.read_csv(OUT / "survival_summary.csv")
surv_pair = pd.read_csv(OUT / "survival_pairwise.csv")
dest_q = pd.read_csv(OUT / "destructive_quality.csv")
chill = pd.read_csv(OUT / "chilling_injury_summary.csv")
cr = pd.read_csv(OUT / "color_requant.csv")
import json as _json
color_breaks = _json.loads((OUT / "color_breaks.json").read_text(encoding="utf-8"))

# 第三轮：GPU U-Net 黑斑（全 2,134 张）
unet_img = pd.read_csv(HERE / "spot_model" / "spot_unet_all.csv")
unet_cols = unet_img[["image", "spot_unet_frac", "spot_unet_count", "spot_unet_max_px", "spot_unet_prob_mean"]]
img = img.merge(unet_cols, on="image", how="left")
unet_fd = unet_img.groupby(["day", "fruit"], as_index=False).agg(
    spot_unet_frac=("spot_unet_frac", "mean"), spot_unet_count=("spot_unet_count", "mean"))
fd = fd.merge(unet_fd, on=["day", "fruit"], how="left")
tab_unet = pd.read_csv(OUT / "table_analysis_unet.csv")
ev_unet = pd.read_csv(OUT / "table_events_unet.csv")
surv_unet = pd.read_csv(OUT / "survival_summary_unet.csv")

BAND = [415.5, 431.5, 441.25, 453.75, 461.0, 476.0, 484.75, 511.0, 547.25,
        575.75, 589.25, 608.5, 627.25, 654.75, 664.5]

README = [
    ("香蕉多光谱数据：ROI、白参考校正、光谱与黑斑特征", ""),
    ("生成日期", "2026-11-19"),
    ("数据源", r"L:\竞赛\挑战杯多光谱\banana\data"),
    ("", ""),
    ("一、ROI", ""),
    ("判据", "nd_br=(B461-R655)/(B461+R655)；高阈值 0.36 定种子，低阈值 0.46 允许长到果缘"),
    ("后处理", "开运算 r=1，闭运算 r=2，仅填 ≤400 px 小洞，最大连通域，不内缩"),
    ("ROI 文件", "每个采集目录内：<prefix>_ROI_mask.png（0/255 掩膜）、<prefix>_ROI_overlay.png（叠加图）"),
    ("覆盖", "2,134 张样品 + 1,067 张白板（白板为面板 ROI，内缩 4 px）"),
    ("", ""),
    ("二、白参考校正（MiniSpec 思路）", ""),
    ("公式", "R_b = (S_b - D_b) / (W_b - D_b) * rho_b；无暗场 D=0，rho=1"),
    ("S_b", "样品 ROI 内第 b 波段均值"),
    ("W_b", "同一果同一天白板 ROI 内第 b 波段均值"),
    ("模式", "逐波段均值（per-band mean）；未做逐像元平场"),
    ("", ""),
    ("三、黑斑", ""),
    ("检测", "DoG(σ1=1.5, σ2=6) 负响应 < -0.15×ROI 中位亮度，且 R655>B461（棕色约束）"),
    ("后处理", "连通域 ≥3 px；输出面积占比、个数、平均/最大面积、内中外三等面积环占比"),
    ("broad 版", "放宽棕色约束（brown>-0.25），用于纳入偏蓝的冷害暗斑，作为对照列"),
    ("", ""),
    ("四、表结构", ""),
    ("01_逐图指标", "一行 = 一张图（果×天×面），含 ROI、原始 15 波段统计、校正 15 波段、斑点、精选指数"),
    ("02_果日汇总", "A/B 两面平均后一行 = 果×天，附 Excel 质量/色泽/终点"),
    ("03_果汇总", "一行 = 一个果：首末值、变化量、线性斜率、斑点最大值"),
    ("04-05", "原始 / 校正的 15 波段均值与标准差（宽表）"),
    ("06", "精选 18 个具名指数（原始 + 校正）"),
    ("07-08", "105 个两波段归一化差 + 105 个比值（原始 / 校正）"),
    ("09-10", "描述统计与统计检验结果"),
    ("11", "白板 QC（OTS 阈值、面积、逐波段均值与 CV）"),
    ("", ""),
    ("五、统计检验", ""),
    ("组间", "每天 4 组 Kruskal-Wallis，BH 校正"),
    ("组内", "每组跨天 Friedman（仅完整 11 天果），Kendall's W"),
    ("配对", "day0 vs day10 Wilcoxon signed-rank，配对同一果"),
    ("相关", "斑点/黄度 vs Excel 色泽、失重（Spearman）"),
    ("终点", "E2 vs 非 E2（day7-9）Mann-Whitney U"),
    ("重复性", "A/B 两面 Spearman + ICC(1,1)"),
    ("", ""),
    ("六、注意", ""),
    ("无暗场", "所有数值是白参考归一化比值，不是可追溯反射率"),
    ("边界像元", "ROI 未内缩，边界为果/背景混合像元；如需更纯光谱可自行按 1 px 内缩重算"),
    ("样本量", "独立果实 120（80 追踪 + 40 破坏），统计单位是果，不是像元"),
    ("", ""),
    ("七、终点事件重建（替代旧 E1/E2/E3/E4）", ""),
    ("评分", "event_score = 100 × (0.5·c_color + 0.3·c_spot + 0.2·c_loss)；c_color=(色泽−1)/6；c_spot=min(斑点/10%,1)；c_loss=min(失重/10%,1)"),
    ("事件", "event_score≥60 即事件；事件日 = 首个满足日"),
    ("严重腐烂淘汰", "追踪果最后影像日 <10 者记 removed_severe_rot=1（共 8 果：CK13-17、SW13、TD15、TD19），作为事件而非缺失"),
    ("结果", "事件 71/80，删失 9（全部 LG）；中位事件日 SW 4、CK 5、TD 5、LG 10；log-rank p=8e-14"),
    ("", ""),
    ("八、数据清洗", ""),
    ("R1", "2-LG10-B 混入 LG16-B 的 6 个重复文件 → 提取时已按 capture.json 只取正确 bsq（排除 1 处）"),
    ("R2", "7-CK01-A LED=0 但图像正常 → 保留并标记"),
    ("R3", "白板 SW21/22 完全重复 → 保留并标记 shared_white"),
    ("R4/R5", "ROI 面积离群 0；校正波段非正/NaN 0 → 无整条排除"),
    ("R6", "白板空间 CV 中位≈18%（渐晕），非排除项"),
    ("R7", "质量上升 2 条（CK11 +0.01g、TD26 +0.76g）→ 保留并标记"),
    ("R10", "SSC 离群 1 条（SW22=2.6）→ 保留并标记"),
    ("R11", "45 条 E2 但腐烂评分=0 → 终点以重建评分为准，不沿用旧 E2"),
    ("R12/R13", "day0 跨零点、LG 每日拍摄升温 → 保留，时间轴用真实时刻+积温"),
    ("", ""),
    ("九、实验设计", "每组 20 根完整观测（追踪，编号 01–20）+ 10 根破坏果（破坏取样，编号 21–30）；共 120 果"),
    ("十、首日 SSC 失误", "11月6 破坏取样中 SW21 SSC 缺失、SW22 SSC=2.6（异常偏低，同组次日 16–17.7），已在 24_破坏取样SSC 表标注 SSC_error_firstday=1"),
    ("十一、LG 冻害", "LG（冷藏 5.8 °C）day10 色泽仍为 3（绿）但黑斑 9.4%，斑点-色泽相关仅 ρ=0.196（其他组 0.68–0.73），判定为冻害型褐变，已在 25_冻害特征 表标注"),
    ("", ""),
    ("十二、色泽重新量化（客观）", ""),
    ("方程", "用白参考校正后的伪 RGB（R=655nm, G=547nm, B=461nm）计算 HSV 色相角 hue；成熟度 color_ripeness = 100 − hue（越大越熟）"),
    ("分级", "Fisher-Jenks 自然断点法，k=7，全库 947 个果日；断点(ripeness)=8.2/14.5/21.9/29.7/36.8/42.1/47.1"),
    ("等级", "color_grade_new=1..7 整数（1 最绿，7 最熟/褐）；AB 面先算 hue 再取果日均值"),
    ("校验", "color_grade_new 与旧主观等级 Spearman ρ=0.923；新等级分布更均衡（256/164/97/82/91/142/235）"),
    ("事件影响", "事件评分改用以 color_grade_new 计算 c_color；事件总数不变（71/80，删失 9，淘汰 8），中位事件日 CK/SW 4、TD 5、LG 10"),
]

DICT = [
    ("image", "标识", "图像名 {day}-{fruit}-{side}", "", ""),
    ("day", "设计", "存放天数 0–10", "d", "day0 为基线"),
    ("group", "设计", "CK/LG/SW/TD", "", "表2：SW室温、CK阴凉、LG冷藏、TD门口"),
    ("fruit", "标识", "果号 {group}{NN}", "", "NN=01–30"),
    ("side", "标识", "A/B 两面", "", ""),
    ("roi_px / roi_frac", "ROI", "ROI 像元数 / 占画面比例", "px, –", ""),
    ("B01..B15_mean", "光谱", "ROI 内 15 波段均值（原始）", "DN", "波段见 415.5–664.5 nm"),
    ("B01..B15_std", "光谱", "ROI 内逐波段标准差（原始）", "DN", ""),
    ("B01..B15_p10/p50/p90", "光谱", "ROI 内逐波段分位数（原始）", "DN", ""),
    ("C_B01..C_B15_mean", "光谱", "白参考校正后逐波段均值", "比值", "S/W，rho=1"),
    ("C_B01..C_B15_std", "光谱", "白参考校正后逐波段标准差", "比值", "std/W"),
    ("W_B01..W_B15_cv", "QC", "白板面板逐波段空间 CV", "–", "越大越不均匀"),
    ("lum_mean/lum_std/mottle", "表观", "ROI 亮度均值/标准差/变异系数", "DN, –", "L=0.4R655+0.5G547+0.1B461"),
    ("spot_brown_frac", "黑斑", "褐/黑斑面积占 ROI 比例", "–", "DoG+R>B"),
    ("spot_brown_count", "黑斑", "斑块个数（≥3 px）", "个", ""),
    ("spot_brown_mean_px / max_px", "黑斑", "斑块平均/最大面积", "px", ""),
    ("spot_brown_ring_in/mid/out", "黑斑", "内/中/外三等面积环内斑点占比", "–", "环按 ROI 质心距离等分"),
    ("spot_broad_*", "黑斑", "放宽棕色约束的对照版", "–", "brown>-0.25"),
    ("RAW_YI_655_461", "指数", "(B14−B05)/(B14+B05)", "–", "黄度"),
    ("RAW_NDI_547_461", "指数", "(B09−B05)/(B09+B05)", "–", "绿-蓝"),
    ("RAW_NDI_655_547", "指数", "(B14−B09)/(B14+B09)", "–", "红-绿"),
    ("RAW_NDI_589_461", "指数", "(B11−B05)/(B11+B05)", "–", ""),
    ("RAW_NDI_627_547", "指数", "(B13−B09)/(B13+B09)", "–", ""),
    ("RAW_NDI_655_589", "指数", "(B14−B11)/(B14+B11)", "–", ""),
    ("RAW_NDI_664_627", "指数", "(B15−B13)/(B15+B13)", "–", ""),
    ("RAW_NDI_608_547", "指数", "(B12−B09)/(B12+B09)", "–", ""),
    ("RAW_NDI_575_511", "指数", "(B10−B08)/(B10+B08)", "–", ""),
    ("RAW_R_655_461", "指数", "B14/B05", "–", ""),
    ("RAW_R_547_461", "指数", "B09/B05", "–", ""),
    ("RAW_R_655_547", "指数", "B14/B09", "–", ""),
    ("RAW_R_589_461", "指数", "B11/B05", "–", ""),
    ("RAW_I_K", "指数", "(B05+B14−2B08)/(B05+B14+2B08)", "–", "前期猕猴桃指数"),
    ("RAW_I_A", "指数", "(B05+B06−2B03)/(B05+B06+2B03)", "–", "前期苹果指数"),
    ("RAW_BI_brown", "指数", "(B14−B09)/(B05+B09+B14)", "–", "褐变代理"),
    ("RAW_CI_green", "指数", "(B09−B14)/(B09+B14)", "–", "绿度"),
    ("RAW_Brightness", "指数", "15 波段均值", "DN", ""),
    ("RAW_ND_Bxx_Byy", "公式族", "(Bxx−Byy)/(Bxx+Byy)", "–", "105 对"),
    ("RAW_RATIO_Bxx_Byy", "公式族", "Bxx/Byy", "–", "105 对"),
    ("CAL_*", "公式族", "同上，但输入为校正后波段", "–", ""),
    ("mass/loss/color", "Excel", "质量/累计失重率/色泽等级", "g, %, 1–7", "来自实验数据.xlsx"),
    ("E2", "Excel", "是否记录 E2 终点", "0/1", ""),
    ("statistic/p/effect", "统计", "检验统计量/p/效应量", "", "见 10_统计检验"),
]


def write_sheet(wb, name, df, fmt, widths=None, autofilter=True):
    ws = wb.add_worksheet(name[:31])
    ws.freeze_panes(1, 0)
    for j, c in enumerate(df.columns):
        ws.write_string(0, j, str(c), fmt["header"])
    for i, row in enumerate(df.itertuples(index=False), start=1):
        vals = []
        for v in row:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                vals.append(None)
            elif isinstance(v, (np.integer,)):
                vals.append(int(v))
            elif isinstance(v, (np.floating,)):
                vals.append(float(v))
            else:
                vals.append(v)
        ws.write_row(i, 0, vals, fmt["cell"])
    if autofilter and len(df):
        ws.autofilter(0, 0, len(df), len(df.columns) - 1)
    ws.set_column(0, 0, 20)
    if len(df.columns) > 1:
        ws.set_column(1, len(df.columns) - 1, 10)
    if widths:
        for j, w in widths.items():
            ws.set_column(j, j, w)
    return ws


def main():
    wb = xlsxwriter.Workbook(str(XLSX))
    fmt = {
        "header": wb.add_format({"bold": True, "bg_color": "#1F3864", "font_color": "white",
                                 "border": 1, "text_wrap": True, "valign": "vcenter"}),
        "cell": wb.add_format({"font_size": 9, "num_format": "0.0000"}),
        "title": wb.add_format({"bold": True, "font_size": 14}),
        "h2": wb.add_format({"bold": True, "font_size": 11, "font_color": "#1F3864"}),
        "text": wb.add_format({"font_size": 10, "text_wrap": True, "valign": "top"}),
    }

    # 00 说明
    ws = wb.add_worksheet("00_说明")
    ws.set_column(0, 0, 26)
    ws.set_column(1, 1, 110)
    ws.write(0, 0, README[0][0], fmt["title"])
    for i, (k, v) in enumerate(README[1:], start=1):
        if k and not v:
            ws.write(i, 0, k, fmt["h2"])
        elif k:
            ws.write(i, 0, k, fmt["cell"])
            ws.write(i, 1, v, fmt["text"])

    # 01-03
    write_sheet(wb, "01_逐图指标", img, fmt)
    write_sheet(wb, "02_果日汇总", fd, fmt)
    write_sheet(wb, "03_果汇总", fl, fmt)

    # 04-05 波段宽表
    raw_b = ["image", "day", "group", "fruit", "side"] + \
            [f"B{i+1:02d}_{BAND[i]:.2f}_mean" for i in range(15)] + \
            [f"B{i+1:02d}_std" for i in range(15)]
    cal_b = ["image", "day", "group", "fruit", "side"] + \
            [f"C_B{i+1:02d}_mean" for i in range(15)] + \
            [f"C_B{i+1:02d}_std" for i in range(15)]
    write_sheet(wb, "04_波段均值_原始", img[raw_b], fmt)
    write_sheet(wb, "05_波段均值_校正", img[cal_b], fmt)

    # 06 精选
    named = [c for c in img.columns if c.startswith(("RAW_", "CAL_"))]
    write_sheet(wb, "06_公式指标_精选", img[["image", "day", "group", "fruit", "side"] + named], fmt)

    # 07-08 公式族
    fam_raw = [c for c in fam.columns if c.startswith("RAW_")]
    fam_cal = [c for c in fam.columns if c.startswith("CAL_")]
    meta = fam[["image", "day", "group", "fruit", "side"]]
    write_sheet(wb, "07_公式族_原始", pd.concat([meta, fam[fam_raw]], axis=1), fmt)
    write_sheet(wb, "08_公式族_校正", pd.concat([meta, fam[fam_cal]], axis=1), fmt)

    # 09-11
    write_sheet(wb, "09_斑点描述统计", desc, fmt)
    write_sheet(wb, "10_统计检验", tests, fmt)
    write_sheet(wb, "11_白板QC", wh, fmt)

    # 12 字典
    d = pd.DataFrame(DICT, columns=["变量/列", "类别", "定义", "单位/范围", "备注"])
    write_sheet(wb, "12_数据字典", d, fmt, widths={0: 34, 2: 52, 4: 40})

    # 13 主要结果
    mr = pd.read_csv(OUT / "main_results.csv")
    write_sheet(wb, "13_主要结果", mr, fmt, widths={0: 40, 1: 30, 2: 50})

    # 15-20 温度 / 事件 / 清洗 / 生存
    write_sheet(wb, "15_果日积温", dd_fd, fmt)
    write_sheet(wb, "16_逐日温度", temp_daily, fmt)
    write_sheet(wb, "17_事件表", events, fmt)
    write_sheet(wb, "18_事件敏感性", sens, fmt)
    write_sheet(wb, "19_清洗日志", clean, fmt, widths={1: 60, 2: 20, 4: 60})
    write_sheet(wb, "20_生存汇总", surv_sm, fmt)
    write_sheet(wb, "21_生存两两", surv_pair, fmt)
    slim = [c for c in clean_tab.columns if c.startswith(("day", "group", "fruit", "role", "event",
            "removed", "censor", "DD_", "T_at", "c_color", "c_spot", "c_loss", "event_score",
            "hit_", "spot_brown_frac", "loss", "color", "mass", "use_spectra", "roi_frac",
            "color_grade", "color_hue", "color_ripeness"))]
    write_sheet(wb, "22_干净分析表", clean_tab[slim], fmt)
    write_sheet(wb, "24_破坏取样SSC", dest_q, fmt, widths={2: 60})
    write_sheet(wb, "25_冻害特征", chill, fmt, widths={2: 40})
    write_sheet(wb, "26_色泽重量化", cr, fmt, widths={2: 44})

    # 27-30 GPU U-Net 黑斑与重建事件
    write_sheet(wb, "27_逐图U-Net黑斑", unet_img, fmt)
    slim2 = [c for c in tab_unet.columns if c.startswith(("day", "group", "fruit", "role", "event",
             "removed", "censor", "DD_", "T_at", "c_color", "c_spot", "c_loss", "event_score",
             "hit_", "spot_unet", "spot_brown", "loss", "color", "mass", "roi_frac", "color_grade"))]
    write_sheet(wb, "28_果日U-Net分析", tab_unet[slim2], fmt)
    write_sheet(wb, "29_事件表_U-Net", ev_unet, fmt)
    write_sheet(wb, "30_生存_U-Net", surv_unet, fmt)

    # 23 图
    ws = wb.add_worksheet("23_图")
    ws.set_column(0, 0, 4)
    ws.write(0, 0, "黑斑分割与统计图", fmt["title"])
    figs = [("fig_spot_examples.png", "图1  黑斑分割示例（day0→day10；红=检出斑点，青=ROI 边界）"),
            ("fig_spot_by_day.png", "图2  各组斑点占比随贮藏天数的变化（果日 A/B 均值）"),
            ("fig_spot_vs_color.png", "图3  斑点占比与目视色泽等级（Spearman ρ=0.477）"),
            ("fig_AB_repeatability.png", "图4  A/B 两面斑点占比重复性（ρ=0.638，ICC=0.587）"),
            ("fig_YI_by_day.png", "图5  白参考校正后的黄度指数随天数（LG 冷藏组明显分离）"),
            ("fig_white_cv.png", "图6  白板逐日空间均匀性（中位 CV≈18%）"),
            ("fig_KM.png", "图7  重建事件时间的生存曲线（log-rank p=8e-14）"),
            ("fig_score_by_day.png", "图8  重建事件评分随天数（阈值 60）"),
            ("fig_score_vs_DD.png", "图9  事件评分与累积积温（检验积温收敛假设）"),
            ("fig_chilling.png", "图10  LG 冻害特征：黑斑增多但不黄化（斑点-色泽关系与其他组分离）")]
    row = 1
    for fn, cap in figs:
        p = HERE / "figures" / fn
        if not p.exists():
            continue
        ws.write(row, 0, cap, fmt["h2"])
        ws.insert_image(row + 1, 0, str(p), {"x_scale": 0.42, "y_scale": 0.42})
        row += 22

    wb.close()
    print("xlsx", XLSX, round(XLSX.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
