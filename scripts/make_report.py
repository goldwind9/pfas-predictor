# -*- coding: utf-8 -*-
"""Generate Chinese validation report and Excel prediction workbook."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

# The DSH runtime contains pure-Python docx/openpyxl and a compatible Pillow;
# append it after the local site-packages so the local rdkit/sklearn are used.
bundled = Path.home() / ".dsh" / "dsh-runtimes" / "dsh-primary-runtime" / "dependencies" / "python" / "Lib" / "site-packages"
if bundled.exists():
    sys.path.append(str(bundled))

from openpyxl import load_workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from pfas.chemistry import standardized_smiles  # noqa: E402
from pfas.endpoints import ENDPOINTS  # noqa: E402

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RESULTS = ROOT / "results" / "inventory"

CN_NAME = {
    "logKow": "辛醇-水分配系数",
    "logWS": "水溶解度",
    "logVP": "蒸气压",
    "logHL": "亨利定律常数",
    "pKa_acid": "酸性 pKa",
    "pKa_base": "碱性 pKa",
    "MP": "熔点",
    "BP": "沸点",
    "logKoc": "有机碳吸附系数",
    "logKoa": "辛醇-空气分配系数",
    "logBCF": "鱼类生物富集因子",
    "logOH": "OH 自由基反应速率",
    "logHalfLife": "生物降解半衰期",
    "readyBiodeg": "快速生物降解性",
    "LD50_oral": "大鼠口服 LD50",
    "GHS_acute": "急性口服 GHS 类别",
    "ER_binding": "雌激素受体结合活性",
    "ER_agonist": "雌激素受体激动活性",
    "ER_antagonist": "雌激素受体拮抗活性",
    "AR_binding": "雄激素受体结合活性",
    "AR_agonist": "雄激素受体激动活性",
    "AR_antagonist": "雄激素受体拮抗活性",
    "LC50_fish": "鱼类急性 LC50",
    "EC50_daphnia": "水蚤急性 EC50",
}
SUPPORT_CN = {
    "good": "较好", "moderate": "中等", "limited": "有限",
    "very limited": "很有限", "none": "无",
}


def pfas_perf(meta: dict) -> str:
    if int(meta.get("n_pfas_train", 0)) == 0:
        return "none"
    oof = meta.get("metrics_oof", {}).get("pfas", {})
    n = int(oof.get("n", 0) or 0)
    if n < 20:
        return "unknown"
    if meta["task"] == "regression":
        r2 = oof.get("r2")
        if r2 is not None and np.isfinite(r2):
            return "good" if r2 >= 0.7 else "moderate" if r2 >= 0.4 else "poor"
        return "unknown"
    if len(meta.get("classes") or []) == 2:
        auroc = oof.get("auroc")
        if auroc is not None and np.isfinite(auroc):
            return "good" if auroc >= 0.8 else "moderate" if auroc >= 0.7 else "poor"
        return "unknown"
    qwk = oof.get("quadratic_kappa")
    if qwk is not None and np.isfinite(qwk):
        return "good" if qwk >= 0.6 else "moderate" if qwk >= 0.4 else "poor"
    return "unknown"


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    if isinstance(x, (np.integer, int)):
        return str(int(x))
    if isinstance(x, (np.floating, float)):
        if abs(x) >= 10000 or (abs(x) < 0.001 and x != 0):
            return f"{x:.3g}"
        return f"{x:.{nd}f}"
    return str(x)


def md_table(df: pd.DataFrame) -> str:
    d = df.copy()
    cols = list(d.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def _set_east_asian(run, font_name="微软雅黑", size=None, bold=None):
    run.font.name = "Calibri"
    r = run._element
    rPr = r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), font_name)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_docx_table(doc, df: pd.DataFrame, font_size=7.0, col_widths=None):
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for j, col in enumerate(df.columns):
        hdr[j].text = str(col)
        for p in hdr[j].paragraphs:
            for r in p.runs:
                _set_east_asian(r, size=font_size, bold=True)
        _shade_cell(hdr[j], "D9E2F3")
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for j, col in enumerate(df.columns):
            cells[j].text = fmt(row[col], nd=3)
            for p in cells[j].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    _set_east_asian(r, size=font_size, bold=False)
    if col_widths:
        for row in table.rows:
            for j, w in enumerate(col_widths):
                if j < len(row.cells):
                    row.cells[j].width = Cm(w)
    return table


def _shade_cell(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def _bar_chart(labels, overall, pfas, title, out_path):
    rows = []
    for lab, a, b in zip(labels, overall, pfas):
        if math.isnan(a) and math.isnan(b):
            continue
        rows.append((lab, a, b))
    if not rows:
        return
    row_h = 34
    top = 90
    height = top + row_h * len(rows) + 50
    width = 1400
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    try:
        f_title = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 26)
        f_label = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
        f_small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    except Exception:
        f_title = f_label = f_small = ImageFont.load_default()
    d.text((30, 20), title, fill="black", font=f_title)
    # legend
    d.rectangle([30, 60, 55, 74], fill="#4C72B0")
    d.text((62, 57), "Overall test", fill="black", font=f_small)
    d.rectangle([220, 60, 245, 74], fill="#DD8452")
    d.text((252, 57), "PFAS subset", fill="black", font=f_small)
    left, right = 300, width - 120
    x0 = left
    for xv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        x = left + (right - left) * xv
        d.line([(x, top - 15), (x, height - 35)], fill="#DDDDDD")
        d.text((x - 15, height - 30), f"{xv:.1f}", fill="#555555", font=f_small)
    for i, (lab, a, b) in enumerate(rows):
        y = top + i * row_h
        d.text((10, y + 5), lab, fill="black", font=f_label)
        for k, (val, color) in enumerate([(a, "#4C72B0"), (b, "#DD8452")]):
            if math.isnan(val):
                continue
            v = max(0.0, min(1.0, float(val)))
            yy = y + 2 + k * 14
            x_end = left + (right - left) * v
            d.rectangle([left, yy, x_end, yy + 11], fill=color)
            d.text((x_end + 4, yy - 3), f"{val:.2f}", fill="#333333", font=f_small)
    img.save(out_path)


def style_workbook(path: Path):
    wb = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="D9E2F3")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        if ws.max_row >= 1 and ws.max_column >= 1:
            try:
                ws.auto_filter.ref = ws.dimensions
            except Exception:
                pass
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for col in range(1, ws.max_column + 1):
            letter = get_column_letter(col)
            max_len = 0
            for row in range(1, min(ws.max_row, 300) + 1):
                val = ws.cell(row=row, column=col).value
                if val is not None:
                    max_len = max(max_len, len(str(val)))
            ws.column_dimensions[letter].width = min(max(11, max_len + 2), 42)
    wb.save(path)


def read_prediction_data():
    summary = pd.read_csv(ROOT / "models" / "training_summary.csv")
    wide = pd.read_csv(RESULTS / "predictions_wide.csv")
    long = pd.read_csv(RESULTS / "predictions_long.csv")
    meta = {}
    for ep in summary["endpoint"]:
        p = ROOT / "models" / ep / "metadata.json"
        meta[ep] = json.loads(p.read_text(encoding="utf-8"))
    return summary, wide, long, meta


def make_tables(summary, meta):
    def _int_or_zero(v):
        try:
            return 0 if v is None or pd.isna(v) else int(v)
        except Exception:
            return 0

    rows = []
    for _, s in summary.iterrows():
        ep = s["endpoint"]
        m = meta[ep]
        rows.append({
            "endpoint": ep,
            "端点": CN_NAME.get(ep, ep),
            "任务": "回归" if s["task"] == "regression" else "分类",
            "单位": s["unit"],
            "n_train": int(s["n_train"]),
            "n_test": int(s["n_test"]),
            "n_PFAS_train": int(s["n_pfas_train"]),
            "n_PFAS_test": int(m.get("n_pfas_test", 0)),
            "support": SUPPORT_CN.get(s["pfas_support"], s["pfas_support"]),
            "PFAS_OOF性能": pfas_perf(m),
        })
    endpoint_table = pd.DataFrame(rows)

    reg_rows, cls_rows = [], []
    for _, s in summary.iterrows():
        ep = s["endpoint"]
        if s["task"] == "regression":
            reg_rows.append({
                "endpoint": ep,
                "端点": CN_NAME.get(ep, ep),
                "n_train": int(s["n_train"]),
                "n_test": int(s["n_test"]),
                "PFAS_test": _int_or_zero(s.get("test_pfas_n", 0)),
                "support": SUPPORT_CN.get(s["pfas_support"], s["pfas_support"]),
                "R2": s.get("test_r2"),
                "RMSE": s.get("test_rmse"),
                "MAE": s.get("test_mae"),
                "PFAS_R2": s.get("test_pfas_r2"),
                "PFAS_RMSE": s.get("test_pfas_rmse"),
                "PFAS_MAE": s.get("test_pfas_mae"),
            })
        else:
            cls_rows.append({
                "endpoint": ep,
                "端点": CN_NAME.get(ep, ep),
                "n_train": int(s["n_train"]),
                "n_test": int(s["n_test"]),
                "PFAS_test": _int_or_zero(s.get("test_pfas_n", 0)),
                "support": SUPPORT_CN.get(s["pfas_support"], s["pfas_support"]),
                "AUROC": s.get("test_auroc"),
                "AUPRC": s.get("test_auprc"),
                "log_loss": s.get("test_log_loss"),
                "Brier": s.get("test_brier"),
                "F1": s.get("test_f1"),
                "Accuracy": s.get("test_accuracy"),
                "Macro_F1": s.get("test_f1_macro"),
                "QWK": s.get("test_quadratic_kappa"),
                "PFAS_AUROC": s.get("test_pfas_auroc"),
                "PFAS_AUPRC": s.get("test_pfas_auprc"),
                "PFAS_Accuracy": s.get("test_pfas_accuracy"),
                "PFAS_QWK": s.get("test_pfas_quadratic_kappa"),
            })
    return endpoint_table, pd.DataFrame(reg_rows), pd.DataFrame(cls_rows)


def make_comparison(wide):
    pj = WORKSPACE / "report" / "pred_data.json"
    if not pj.exists():
        return pd.DataFrame(), pd.DataFrame()
    data = json.loads(pj.read_text(encoding="utf-8"))
    mapping = {
        "logKow": ("LogP", 1.0),
        "logWS": ("LogWS", 1.0),
        "logVP": ("LogVP", 1.0),
        "logHL": ("LogHL", 1.0),
        "logKoc": ("LogKOC", 1.0),
        "logBCF": ("LogBCF", 1.0),
        "MP": ("MP", 1.0),
        "BP": ("BP", 1.0),
    }
    rows = []
    for key, val in data.items():
        names = val.get("names", {})
        raw = val.get("raw", {})
        smi = names.get("smiles")
        if not smi:
            continue
        std = standardized_smiles(smi)
        matches = wide[wide["smiles_std"] == std]
        name = names.get("en") or names.get("cn") or key
        if matches.empty:
            continue
        w = matches.iloc[0]
        for ep, (raw_key, scale) in mapping.items():
            if raw_key not in raw or ep not in wide.columns:
                continue
            try:
                old = float(raw[raw_key]["value"])
            except Exception:
                continue
            new = w.get(ep)
            if pd.isna(new):
                continue
            rows.append({
                "substance": key, "name": name, "endpoint": ep,
                "端点": CN_NAME.get(ep, ep), "unit": raw[raw_key].get("unit", ""),
                "prior_value": old, "this_model": float(new),
                "difference": float(new) - old,
            })
        # LD50: prior value is mg/kg, convert to log10 for comparison.
        if "CATMoS_LD50" in raw and "LD50_oral" in wide.columns:
            try:
                old = math.log10(float(raw["CATMoS_LD50"]["value"]))
                new = float(w["LD50_oral"])
                if np.isfinite(old) and np.isfinite(new):
                    rows.append({
                        "substance": key, "name": name, "endpoint": "LD50_oral",
                        "端点": CN_NAME["LD50_oral"], "unit": "log10(mg/kg) 换算",
                        "prior_value": old, "this_model": new, "difference": new - old,
                    })
            except Exception:
                pass
    comp = pd.DataFrame(rows)
    return comp, comp


def build_excel(wide, long, summary, endpoint_table, reg_table, cls_table, comp, info_lines, inventory):
    out = REPORTS / "PFAS_预测结果与模型验证.xlsx"
    key_cols = [
        "compound_id", "name", "smiles_std", "formula", "mw", "is_pfas", "pfas_class",
        "logKow", "logKow_lower90", "logKow_upper90", "Kow",
        "logWS", "WS_mgL", "logVP", "VP_Pa", "logHL", "H_dimensionless",
        "logKoc", "logKoa", "logKoa_derived", "logBCF", "BCF", "logOH",
        "OH_half_life_h", "logHalfLife", "biodeg_half_life_days",
        "LD50_oral", "LD50_mgkg", "LD50_mgkg_lower90", "LD50_mgkg_upper90",
        "GHS_acute_class", "GHS_acute_prob",
        "ER_binding_prob", "ER_agonist_prob", "ER_antagonist_prob",
        "AR_binding_prob", "AR_agonist_prob", "AR_antagonist_prob",
        "LC50_fish", "LC50_fish_mgL", "EC50_daphnia", "EC50_daphnia_mgL",
        "LC50_fish_narcosis_mgL", "logD_pH5.5", "logD_pH7.4",
        "worst_endpoint_confidence", "min_max_similarity",
    ]
    key_cols = [c for c in key_cols if c in wide.columns]
    inv_cols = [c for c in ["compound_id", "name", "smiles", "roles", "source"] if c in inventory.columns]
    merged = wide.merge(inventory[inv_cols].rename(columns={"smiles": "inventory_smiles"}),
                        on="compound_id", how="left") if "compound_id" in wide.columns else wide.copy()
    terminal_cols = ["compound_id", "name", "roles", "logKow", "logKow_lower90", "logKow_upper90",
                     "logWS", "WS_mgL", "logVP", "VP_Pa", "logHL", "H_dimensionless",
                     "logKoc", "logKoa_derived", "logBCF", "BCF", "logOH", "OH_half_life_h",
                     "LD50_oral", "LD50_mgkg", "GHS_acute_class", "GHS_acute_prob",
                     "ER_binding_prob", "AR_binding_prob", "LC50_fish", "LC50_fish_mgL",
                     "EC50_daphnia", "EC50_daphnia_mgL", "logKow_confidence",
                     "LD50_oral_confidence", "LC50_fish_confidence", "worst_endpoint_confidence"]
    terminal_cols = [c for c in terminal_cols if c in merged.columns]
    if "roles" in merged.columns:
        roles = merged["roles"].fillna("").astype(str)
        role_sets = roles.str.split(";").apply(set)
        terminal_sheet = merged[role_sets.apply(lambda s: "terminal_product" in s)].copy()
        path_sheet = merged[role_sets.apply(lambda s: "pathway_node" in s)].copy()
    else:
        terminal_sheet = merged.iloc[0:0].copy()
        path_sheet = merged.iloc[0:0].copy()
    info = pd.DataFrame({"说明": info_lines})
    field_desc = pd.DataFrame([
        ("logKow / logWS / logVP / logHL / logKoc / logKoa", "原始模型输出；均为 log10 单位，具体见端点说明表。"),
        ("lower90 / upper90", "90% 共形预测区间（由交叉验证残差标定）；分类任务没有该列，改用 conformal_set（见长表）。"),
        ("Kow / WS_mgL / VP_Pa / H_dimensionless / BCF / Koc", "由相应 log 值换算：Kow=10^logKow；WS(mg/L)=10^logWS×MW×1000；VP(Pa)=10^logVP×133.322；H=10^logHL/(R×298.15 K)。"),
        ("logKoa_derived", "热力学一致性推导：logKoa = logKow - log10(H_dimensionless)。已有独立 logKoa 模型，但 PFAS 训练数据极少，建议对照该列。"),
        ("logD_pH5.5 / pH7.4", "由预测 logKow 与 pKa 计算的酸/碱形态分配系数筛选值；未传播 pKa 不确定性。"),
        ("LC50_fish_narcosis_mgL", "经典麻醉基线公式 log10(LC50, mmol/L) = -0.945×logKow - 0.567 换算，仅作参照，不是本程序训练模型。"),
        ("*_AD", "适用域：查询分子与训练集中最近邻的 Morgan 指纹 Tanimoto 相似度，high≥0.55，medium 0.35–0.55，low<0.35。"),
        ("*_confidence", "综合置信度：结合适用域、训练集大小、PFAS 训练覆盖和(位置)自动给出；见长表中的推导字段。"),
        ("pfas_performance", "长表字段：按 PFAS 子集的交叉验证性能划分的等级（good/moderate/poor/unknown/none）。它不依赖测试集，用于提示整体指标是否适用于 PFAS 子集。"),
        ("worst_endpoint_confidence", "该分子在所有已训练端点上的最低置信度；由于部分端点 PFAS 数据极少，通常较低，应按端点分别查看。"),
        ("smiles_std", "RDKit 标准化（最大有机片段、常见电荷中和）后的 SMILES；模型在该结构上计算。"),
    ], columns=["字段", "说明"])
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        info.to_excel(xw, sheet_name="说明", index=False)
        field_desc.to_excel(xw, sheet_name="字段说明", index=False)
        wide[key_cols].round(4).to_excel(xw, sheet_name="关键指标", index=False)
        wide.round(4).to_excel(xw, sheet_name="全部预测_宽表", index=False)
        long.round(4).to_excel(xw, sheet_name="详细预测_长表", index=False)
        reg_table.round(3).to_excel(xw, sheet_name="验证_回归", index=False)
        cls_table.round(3).to_excel(xw, sheet_name="验证_分类", index=False)
        endpoint_table.to_excel(xw, sheet_name="端点说明", index=False)
        if len(terminal_sheet):
            terminal_sheet[terminal_cols].round(4).to_excel(xw, sheet_name="工作区终产物", index=False)
        if len(path_sheet):
            path_sheet[terminal_cols].round(4).to_excel(xw, sheet_name="工作区主路径节点", index=False)
        if len(comp):
            comp.round(3).to_excel(xw, sheet_name="与既有ADMETlab比较", index=False)
    style_workbook(out)
    return out


def build_docx(summary, endpoint_table, reg_table, cls_table, wide, long, comp, meta, info):
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    doc.styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(1.6)
    sec.top_margin = sec.bottom_margin = Cm(1.8)

    title = doc.add_heading("PFAS 理化性质与毒性预测模型", level=0)
    for r in title.runs:
        _set_east_asian(r, size=22, bold=True)
    p = doc.add_paragraph()
    r = p.add_run("验证报告与工作区化合物预测结果")
    _set_east_asian(r, size=14, bold=True)
    p = doc.add_paragraph()
    r = p.add_run("程序：pfas_predictor 0.1.0　｜　数据：EPA/NIEHS OPERA 2.9、AquaSSD　｜　日期：2026-12-14")
    _set_east_asian(r, size=9)

    doc.add_heading("摘要", level=1)
    n_ep = len(summary)
    n_good = int(summary["pfas_support"].isin(["good", "moderate"]).sum())
    n_limited = int(summary["pfas_support"].isin(["limited", "very limited", "none"]).sum())
    n_compounds = int(len(wide))
    n_pfas = int(wide["is_pfas"].sum()) if "is_pfas" in wide.columns else 0
    for text in [
        f"本程序以 SMILES 为输入，输出 {n_ep} 个 PFAS 理化性质、环境归趋和毒性端点的预测值，并同时给出 90% 共形预测区间（回归）、共形预测集合（分类）、适用域（Applicability Domain, AD）、最近邻类似物和目标端点的 PFAS 训练覆盖等级。",
        f"模型在 OPERA 2.9 的 QSAR-ready 实验数据以及 AquaSSD PFAS 水生生态毒性数据上训练。验证优先采用数据源自带的官方训练/测试划分；没有官方划分的端点使用固定随机 80/20 划分。PFAS 子集按结构判定（至少含一个完全氟化碳，如 CF2/CF3）后单独报告指标。",
        f"共生成 {n_compounds} 个去重结构（其中 PFAS {n_pfas} 个）的预测；这些结构覆盖工作区终产物、转化路径节点、CTS 产物树与既有研究物质。",
        f"需要特别说明：虽然整体验证指标可用于判断模型质量，但不同端点的 PFAS 训练样本量差异很大。{n_good} 个端点的 PFAS 覆盖为“较好/中等”，{n_limited} 个端点为“有限/很有限/无”。后一类端点的预测只能作为筛选假设，不能替代实验或监管模型（如 OPERA/OPERA-CTX）的交叉验证。",
    ]:
        p = doc.add_paragraph(text)
        for r in p.runs:
            _set_east_asian(r, size=10)

    doc.add_heading("一、数据与方法", level=1)
    for text in [
        "数据来源：OPERA_Data.zip（NIEHS/OPERA，含 LogKow、WS、VP、HL、MP、BP、KOC、KOA、BCF、AOH、Biodeg、RBiodeg、pKa、CATMoS、CERAPP、CoMPARA 等）；AquaSSD 的 PFAS 淡水/海水生态毒性整理表（Zenodo 23266504）。原始记录经过 RDKit 解析、最大有机片段保留、常见电荷中和，并按标准化 SMILES 去重（回归取中位数，分类取多数标签）。",
        "特征：216 个 RDKit 2D 描述符（去除可能溢出的 Ipc）+ 56 个 PFAS 专属描述符（C/F 计数、CF2/CF3、全氟链长度、头基类型、醚/酯/酸/磺酸等基团计数）+ 对部分端点使用的 512 位 Morgan 指纹（radius 2）。",
        "模型：按端点规模与内部验证选择 HistGradientBoosting 或 ExtraTrees。为降低一般化学品数据对 PFAS 的稀释，对 PFAS 样本施加 1–10 倍权重（目标使 PFAS 占总权重约 15%，仅在 PFAS 训练样本≥20 时启用）。最终模型用全部标注数据重训；报告中的测试指标来自仅用官方训练集拟合的模型，模型选择也只使用训练集内部验证。最终模型输出的共形区间/集合使用全部标注数据的交叉验证残差校准，因此最终校准集包含原测试集；这不影响上表的测试指标，但在独立外部数据上使用时建议重新校准。",
        "不确定性：回归端点使用基于交叉验证残差的 90% 共形区间；分类端点使用共形预测集合（保证名义 90% 覆盖）。适用域用查询分子与训练集最近邻的 Morgan 指纹 Tanimoto 相似度衡量，并结合训练集规模与 PFAS 训练覆盖给出综合置信度。",
        "基本假设：模型在标准化后的中性/母体结构上预测。虽然计算了 pH 5.5/7.4 的 logD 筛选值，但训练目标本身没有显式包含 pH、盐型、混合物或聚合物效应。",
    ]:
        p = doc.add_paragraph(text)
        for r in p.runs:
            _set_east_asian(r, size=10)

    doc.add_paragraph("端点、数据量与 PFAS 覆盖如下（n_train/n_test 为实际使用的划分）：")
    add_docx_table(doc, endpoint_table, font_size=6.5)

    doc.add_heading("二、验证结果", level=1)
    doc.add_paragraph("回归端点（官方或固定 20% 测试集；PFAS 列为测试集中按结构识别为 PFAS 的子集）：")
    reg_show = reg_table[["端点", "n_train", "n_test", "PFAS_test", "support", "R2", "RMSE", "MAE", "PFAS_R2", "PFAS_RMSE"]].copy()
    add_docx_table(doc, reg_show, font_size=6.5)
    doc.add_paragraph("分类端点：")
    cls_show = cls_table[["端点", "n_train", "n_test", "PFAS_test", "support",
                          "AUROC", "AUPRC", "Brier", "F1", "Accuracy", "Macro_F1",
                          "PFAS_AUROC", "PFAS_AUPRC", "PFAS_Accuracy", "PFAS_QWK"]].copy()
    add_docx_table(doc, cls_show, font_size=5.8)
    for fig_name in ["validation_regression.png", "validation_classification.png"]:
        fp = FIGURES / fig_name
        if fp.exists():
            doc.add_picture(str(fp), width=Cm(17.0))
            doc.add_paragraph("图：测试集整体性能与 PFAS 子集性能对比。空白表示该子集样本不足或指标不适用。")

    doc.add_heading("三、主要发现与可靠性分层", level=1)
    # Determine reliability tiers from support.
    support_order = ["good", "moderate", "limited", "very limited", "none"]
    lines = []
    for s in support_order:
        eps = summary.loc[summary["pfas_support"] == s, "endpoint"].tolist()
        if eps:
            lines.append(f"{SUPPORT_CN[s]}：{', '.join(eps)}")
    doc.add_paragraph("按训练集中 PFAS 覆盖划分：")
    for line in lines:
        p = doc.add_paragraph(line, style="List Bullet")
        for r in p.runs:
            _set_east_asian(r, size=10)
    poor_eps = [ep for ep, m in meta.items() if pfas_perf(m) == "poor"]
    if poor_eps:
        p = doc.add_paragraph(
            "需要特别警惕：以下端点的整体测试指标可能看起来不错，但 PFAS 子集的交叉验证性能较差，"
            "说明模型主要学到的是一般有机物的规律，不能外推到 PFAS：" + "、".join(poor_eps) + "。"
        )
        for r in p.runs:
            _set_east_asian(r, size=10, bold=True)
    for text in [
        "建议优先使用 PFAS 覆盖较好/中等且 PFAS 子集（测试集和交叉验证）指标都较好的端点，例如 logKow、logWS、logVP、MP、BP、LD50_oral、GHS_acute、ER_antagonist、AR_binding、AR_antagonist 等；仍应查看每个分子的适用域和区间宽度。",
        "整体指标好不等于 PFAS 子集好：例如 AR_agonist 的整体 AUROC 为 0.942，但 PFAS 子集 AUROC 仅 0.200（PFAS 交叉验证 AUROC 0.467，poor）；ER_binding 的 PFAS 测试 AUROC 为 0.630；pKa_acid 的 PFAS 交叉验证性能为 poor。这些端点不能作为 PFAS 决策依据。",
        "logBCF、logKoc、logKoa、logHalfLife、readyBiodeg、LC50_fish、EC50_daphnia 等端点的经典 PFAS 实验数据很少（有些只有 0–30 个），其预测主要由一般有机物或含氟农药的数理统计规律外推得到。对这些结果应明确标注“低置信度”，建议用实验数据或 OPERA/ECOSAR/TEST 等独立模型交叉核查。",
        "logKoa 提供了热力学推导列 logKoa_derived（由 logKow 与 logHL 计算），当独立 logKoa 模型 PFAS 覆盖不足时，可将其作为交叉检查值，而不是替代实验测量。",
        "LC50_fish_narcosis_mgL 是经典的麻醉基线，用于判断预测的鱼类毒性是否偏离基线数量级，不能当作 PFAS 特异性毒性模型。",
    ]:
        p = doc.add_paragraph(text)
        for r in p.runs:
            _set_east_asian(r, size=10)

    doc.add_heading("四、工作区化合物预测结果", level=1)
    doc.add_paragraph(f"本次共预测 {n_compounds} 个去重结构，其中 {n_pfas} 个被结构规则判定为 PFAS。完整结果见 Excel 的“关键指标”“全部预测_宽表”“详细预测_长表”工作表，以及 results/inventory/predictions_wide.csv 与 predictions_long.csv。")
    # choose representative compounds
    wanted = ["PFOA", "PFOS", "PFHxA", "PFBA", "PFPeA", "PFHpA", "PFDA", "GenX", "6:2 FTOH", "8:2 FTOH"]
    selected = []
    for key in wanted:
        m = wide[wide["name"].astype(str).str.contains(key, case=False, na=False, regex=False)]
        if not m.empty:
            selected.append(m.iloc[0])
    if not selected:
        selected = [wide.iloc[i] for i in range(min(8, len(wide)))]
    sel = pd.DataFrame(selected)
    show_cols = ["name", "logKow", "logKow_lower90", "logKow_upper90",
                 "logWS", "WS_mgL", "logVP", "VP_Pa", "logHL", "H_dimensionless",
                 "logKoc", "logKoa_derived", "logBCF", "BCF", "logOH",
                 "logHalfLife", "LD50_mgkg", "GHS_acute_class", "GHS_acute_prob",
                 "ER_binding_prob", "AR_binding_prob", "LC50_fish_mgL",
                 "logKow_confidence", "LD50_oral_confidence", "LC50_fish_confidence"]
    show_cols = [c for c in show_cols if c in sel.columns]
    add_docx_table(doc, sel[show_cols].round(3), font_size=5.5)
    doc.add_paragraph("注：表中只展示代表性物质；未列出的结构请在 Excel/CSV 中查询。logKoa_derived 为推导列。")

    doc.add_heading("五、与既有 ADMETlab 类预测的比较", level=1)
    if len(comp):
        # Show only a compact subset in docx; full table in Excel.
        cshow = comp[comp["endpoint"].isin(["logKow", "logWS", "logVP", "logHL", "logBCF", "logKoc", "LD50_oral"])].copy()
        cshow = cshow[["substance", "name", "端点", "unit", "prior_value", "this_model", "difference"]]
        doc.add_paragraph("下表对比项目此前工作簿中的 ADMETlab/OPERA 类预测值与本程序预测值。两者模型家族、训练数据与适用域不同，存在差异是正常的；本程序给出的区间和置信度应一起使用。")
        add_docx_table(doc, cshow, font_size=6.0)
    else:
        doc.add_paragraph("未找到可比较的既有预测文件（report/pred_data.json）。")

    doc.add_heading("六、局限性与使用建议", level=1)
    bullets = [
        "训练数据覆盖不足的端点不应被解释为“准确预测”。本程序用 PFAS 训练覆盖等级、适用域、区间宽度和最近邻相似度显式暴露这一风险。",
        "实验值本身存在方法差异（如 logKow 的摇瓶法/电化学法差异、pKa 的离子强度差异）、温度/盐度/物种差异；不同来源合并后仍会有噪声。本程序拟合 OPERA 2.9 的 QSAR-ready 标签，对部分可电离 PFAS（如 PFOA/PFOS）的 logKow 标定值可能与某些文献或商业数据库的常用值存在系统性差异，不能只比较单个点估计。",
        "神经/内分泌终点（ER/AR）来自体外活性标签，活性预测不等于体内毒性或法规结论；GHS 类别由 LD50 阈值派生，边界附近应谨慎。",
        "程序预测的是标准化的中性/母体结构；不处理聚合物、混合物、纳米材料、短链降解产物的非加和效应，也不直接给出 PNEC/风险商。",
        "pKa 输出只对可电离基团有明确意义；logD 是由 logKow 与 pKa 推导的筛选值，没有传播 pKa 的不确定性。未覆盖 Ames 致突变、致癌性、发育/免疫毒性、慢性水生毒性和生物放大等端点。",
        "对于关键决策，建议：① 实验测量；② 与 OPERA 独立模型/QSAR Toolbox 交叉；③ 关注适用域与实验验证。",
    ]
    for b in bullets:
        p = doc.add_paragraph(b, style="List Bullet")
        for r in p.runs:
            _set_east_asian(r, size=10)

    doc.add_heading("七、程序使用", level=1)
    for line in [
        "在 pfas_predictor 目录下执行：",
        "  python -m pfas.cli list",
        "  python -m pfas.cli predict --smiles \"O=C(O)C(F)(F)C(F)(F)C(F)(F)F\" --name PFBA --output results/PFBA",
        "  python -m pfas.cli predict --input data/inventory/workspace_pfas_inventory.csv --output results/inventory",
        "",
        "重新训练（可选）：",
        "  python scripts/download_data.py",
        "  python scripts/prepare_data.py",
        "  python scripts/prepare_data.py --skip-opera --map-cas",
        "  python scripts/train_models.py --force",
    ]:
        p = doc.add_paragraph()
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(8.5)

    doc.add_heading("八、数据与工具来源", level=1)
    for line in [
        "NIEHS/OPERA QSAR-ready data: https://github.com/NIEHS/OPERA (OPERA_Data.zip)",
        "AquaSSD PFAS ecotoxicity data: https://doi.org/10.5281/zenodo.23266504",
        "RDKit: https://www.rdkit.org/ ; scikit-learn: https://scikit-learn.org/",
    ]:
        p = doc.add_paragraph(line)
        for r in p.runs:
            _set_east_asian(r, size=8.5)

    out = REPORTS / "PFAS预测模型验证与使用报告.docx"
    doc.save(out)
    return out


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary, wide, long, meta = read_prediction_data()
    inventory = pd.read_csv(ROOT / "data" / "inventory" / "workspace_pfas_inventory.csv", encoding="utf-8-sig")
    endpoint_table, reg_table, cls_table = make_tables(summary, meta)
    comp, _ = make_comparison(wide)
    # Figures
    r = reg_table[reg_table[["R2", "PFAS_R2"]].notna().any(axis=1)]
    if len(r):
        _bar_chart(r["endpoint"].tolist(), r["R2"].tolist(), r["PFAS_R2"].tolist(),
                   "Regression: test R2 (overall vs PFAS subset)",
                   FIGURES / "validation_regression.png")
    c = cls_table[cls_table["AUROC"].notna()]
    if len(c):
        _bar_chart(c["endpoint"].tolist(), c["AUROC"].tolist(), c["PFAS_AUROC"].tolist(),
                   "Classification: test AUROC (overall vs PFAS subset)",
                   FIGURES / "validation_classification.png")
    info = [
        "本工作簿由 pfas_predictor/scripts/make_report.py 自动生成。",
        f"预测结构数：{len(wide)}；PFAS 结构数：{int(wide['is_pfas'].sum()) if 'is_pfas' in wide.columns else 0}。",
        "关键指标表包含推荐用于筛选的核心字段；全部预测_宽表包含所有端点及适用域列；详细预测_长表为每个分子×端点的长表（含置信度和最近邻）。",
        "模型测试指标见验证_回归、验证_分类工作表；端点训练样本数和 PFAS 覆盖见端点说明。",
        "重要：请结合每个端点的 PFAS 训练覆盖、置信度、适用域和 90% 区间使用，不能将低覆盖端点的数值当作实验事实。",
    ]
    xlsx = build_excel(wide, long, summary, endpoint_table, reg_table, cls_table, comp, info, inventory)
    docx = build_docx(summary, endpoint_table, reg_table, cls_table, wide, long, comp, meta, info)
    # Markdown concise report
    md = []
    md.append("# PFAS 性质与毒性预测模型验证报告\n")
    md.append(f"生成日期：2026-12-14；程序：pfas_predictor 0.1.0；共预测 {len(wide)} 个去重结构。\n")
    md.append("## 数据与方法\n")
    md.append("- 数据：NIEHS/OPERA 2.9 QSAR-ready 实验数据；AquaSSD PFAS 水生生态毒性数据。\n")
    md.append("- 特征：216 个 RDKit 2D 描述符 + 56 个 PFAS 专属描述符 + 512 位 Morgan 指纹（部分端点）。\n")
    md.append("- 模型：HistGradientBoosting / ExtraTrees；PFAS 样本加权；90% 共形区间/集合；Tanimoto 适用域。\n")
    md.append("\n## 验证结果（回归）\n")
    md.append(md_table(reg_table[["端点", "n_train", "n_test", "PFAS_test", "support", "R2", "RMSE", "MAE", "PFAS_R2", "PFAS_RMSE"]]) + "\n")
    md.append("\n## 验证结果（分类）\n")
    md.append(md_table(cls_table[["端点", "n_train", "n_test", "PFAS_test", "support",
                                  "AUROC", "AUPRC", "Brier", "F1", "Accuracy", "Macro_F1",
                                  "PFAS_AUROC", "PFAS_AUPRC", "PFAS_Accuracy", "PFAS_QWK"]]) + "\n")
    md.append("\n## 端点说明\n")
    md.append(md_table(endpoint_table[["endpoint", "端点", "任务", "单位", "n_train", "n_test", "n_PFAS_train", "support", "PFAS_OOF性能"]]) + "\n")
    md.append("\n## 重要限制\n")
    md.append("- 训练集中 PFAS 样本很少的端点（如 logBCF、logKoc、logKoa、logHalfLife、LC50_fish、EC50_daphnia 等）只能作为筛选假设，不能替代实验或独立模型交叉验证。\n")
    md.append("- 程序输出包含适用域、置信度、最近邻和区间；请勿只看点估计。\n")
    (REPORTS / "validation_report.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", xlsx)
    print("wrote", docx)
    print("wrote", REPORTS / "validation_report.md")


if __name__ == "__main__":
    main()
