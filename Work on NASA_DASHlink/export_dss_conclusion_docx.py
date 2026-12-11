#!/usr/bin/env python3
"""
Generate high-resolution Vietnamese presentation charts and export an executive
DSS conclusion + slide-authoring Word document (Ket_Luan_Quyet_Dinh_DSS.docx)
at the project root. Uses only verified metrics from Tail 674 outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = WORK_DIR / "Output"
CHART_DIR = OUTPUT_DIR / "slide_charts"
DOCX_PATH = ROOT_DIR / "Ket_Luan_Quyet_Dinh_DSS.docx"

V1_JSON_PATH = OUTPUT_DIR / "gmm_tail674_test_results.json"
V2_JSON_PATH = OUTPUT_DIR / "gmm_tail674_v2_test_results.json"
V2_CSV_PATH = OUTPUT_DIR / "gmm_tail674_v2_test_predictions.csv"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Noto Sans", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Consistent executive color palette
NAVY = "#0f2942"
BLUE = "#1d4ed8"
SLATE = "#64748b"
GREEN = "#15803d"
AMBER = "#b45309"
RED = "#b91c1c"
LIGHT_BG = "#f8fafc"
GRID_COL = "#cbd5e1"


def generate_slide_charts(v1: dict, v2: dict, df_pred: pd.DataFrame) -> dict[str, Path]:
    """Render 4 high-DPI Vietnamese charts ready for direct insertion into PowerPoint."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    v1_ops = v1["frozen_operating_points_test"]["fn0_safe_margin_110pct"]
    v2_ops = v2["test_summary"]["operating_points"]
    v2_p = v2_ops["fn3_allow3"]

    # ------------------------------------------------------------------
    # Chart 1: Before vs After (V1 phase32 vs V2 spd26)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=300)
    labels = [
        "ROC-AUC\n(Tổng thể)",
        "PR-AUC\n(Lớp lỗi)",
        "Accuracy\n(Tại Recall 98.1%)",
        "Specificity\n(Đúng bình thường)",
        "F2-Score\n(Ưu tiên an toàn)",
    ]
    vals_v1 = [
        v1["ranking_metrics_test"]["roc_auc"] * 100.0,
        v1["ranking_metrics_test"]["pr_auc"] * 100.0,
        v1_ops["accuracy"] * 100.0,
        v1_ops["specificity"] * 100.0,
        v1_ops["f2"] * 100.0,
    ]
    vals_v2 = [
        v2["test_summary"]["roc_auc"] * 100.0,
        v2["test_summary"]["pr_auc"] * 100.0,
        v2_p["accuracy"] * 100.0,
        v2_p["specificity"] * 100.0,
        v2_p["f2"] * 100.0,
    ]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, vals_v1, w, color="#94a3b8", edgecolor="white", label="V1: phase32 (32 đặc trưng, k=2)")
    b2 = ax.bar(x + w / 2, vals_v2, w, color=BLUE, edgecolor="white", label="V2: spd26 (26 đặc trưng, k=1 — Đề xuất)")

    for bars, col in [(b1, "#334155"), (b2, NAVY)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.4,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=col,
            )

    # Highlight the +25.1 percentage-point specificity jump cleanly above bar text
    ax.annotate(
        "+25.1 điểm %\n(giảm >50% báo động giả)",
        xy=(3 + w / 2, vals_v2[3] + 6.5),
        xytext=(2.85, 101.0),
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color=GREEN,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor=GREEN, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.3),
    )

    ax.set_ylim(0, 121)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_ylabel("Giá trị (%)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_title(
        "Cải tiến hiệu năng trên tập Test độc lập (633 chuyến bay Tail 674): V1 vs. V2",
        fontsize=12.0,
        fontweight="bold",
        color=NAVY,
        pad=26,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=GRID_COL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COL,
        fontsize=9.3,
    )
    plt.tight_layout()
    c1 = CHART_DIR / "slide_chart1_v1_vs_v2_vi.png"
    fig.savefig(c1, dpi=300)
    plt.close(fig)
    paths["chart1"] = c1

    # ------------------------------------------------------------------
    # Chart 2: Safety vs Specificity Trade-off across 5 Management Thresholds
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=300)
    op_keys = ["fn0_exact", "fn1_allow1", "fn3_allow3", "fn5_allow5", "max_f2"]
    op_labels = [
        "fn0_exact\n(Sót 0 | FAR 59.3%)",
        "fn1_allow1\n(Sót 2 | FAR 33.5%)",
        "fn3_allow3 (Đề xuất)\n(Sót 3 | FAR 23.2%)",
        "fn5_allow5\n(Sót 5 | FAR 20.3%)",
        "max_f2\n(Sót 9 | FAR 17.1%)",
    ]
    recalls = [v2_ops[k]["recall"] * 100.0 for k in op_keys]
    accs = [v2_ops[k]["accuracy"] * 100.0 for k in op_keys]
    specs = [v2_ops[k]["specificity"] * 100.0 for k in op_keys]
    xi = np.arange(len(op_keys))

    ax.axvspan(1.68, 2.32, color="#eff6ff", alpha=0.95, zorder=0)
    ax.plot([2, 2], [30, 96.5], color=BLUE, linestyle=":", linewidth=1.4, zorder=1)

    ax.plot(xi, recalls, marker="o", lw=2.6, ms=7.5, color=RED, label="Tỷ lệ bắt lỗi — Recall (An toàn bay)", zorder=4)
    ax.plot(xi, accs, marker="s", lw=2.5, ms=7.0, color=BLUE, label="Độ chính xác chung — Accuracy", zorder=4)
    ax.plot(xi, specs, marker="^", lw=2.3, ms=7.0, ls="--", color=GREEN, label="Đúng chuyến bình thường — Specificity", zorder=4)

    for idx in range(len(xi)):
        lbl_bbox = dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85) if idx == 2 else None
        ax.text(xi[idx], recalls[idx] + 2.1, f"{recalls[idx]:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=RED, bbox=lbl_bbox, zorder=5)
        ax.text(xi[idx], accs[idx] + 2.2, f"{accs[idx]:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=BLUE, bbox=lbl_bbox, zorder=5)
        y_off = -4.2 if idx == 0 else -4.4
        ax.text(xi[idx], specs[idx] + y_off, f"{specs[idx]:.1f}%", ha="center", va="top", fontsize=9.0, fontweight="bold", color=GREEN, bbox=lbl_bbox, zorder=5)

    ax.text(
        2,
        41.0,
        "Điểm cân bằng khuyến nghị\n(Recall 98.1% | TN 364/474)",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=BLUE, lw=1.1),
    )

    ax.set_ylim(30, 111)
    ax.set_xticks(xi)
    ax.set_xticklabels(op_labels, fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_ylabel("Tỷ lệ (%)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_title(
        "Đường đánh đổi An toàn vs. Chi phí kiểm tra theo 5 ngưỡng quản lý (Test: 633 chuyến)",
        fontsize=11.8,
        fontweight="bold",
        color=NAVY,
        pad=12,
    )
    ax.grid(True, linestyle="--", alpha=0.35, color=GRID_COL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=9.0)
    plt.tight_layout()
    c2 = CHART_DIR / "slide_chart2_safety_tradeoff_vi.png"
    fig.savefig(c2, dpi=300)
    plt.close(fig)
    paths["chart2"] = c2

    # ------------------------------------------------------------------
    # Chart 3: Density Separation & Confusion Matrix on 633 Test Flights
    # ------------------------------------------------------------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 4.5), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    p_vals = df_pred["p_x"].values
    y_vals = df_pred["y_true"].values
    logp_n = np.log10(np.clip(p_vals[y_vals == 0], 1e-12, None))
    logp_a = np.log10(np.clip(p_vals[y_vals == 1], 1e-12, None))
    bins = np.linspace(-12.3, -0.7, 36)

    ax_l.hist(logp_n, bins=bins, density=True, alpha=0.68, color="#2563eb", edgecolor="white", lw=0.4, label=f"Bình thường thật (n={(y_vals==0).sum()})")
    ax_l.hist(logp_a, bins=bins, density=True, alpha=0.68, color="#dc2626", edgecolor="white", lw=0.4, label=f"Bất thường thật (n={(y_vals==1).sum()})")
    tau_fn3 = float(v2_p["tau"])
    tau_fn0 = float(v2_ops["fn0_exact"]["tau"])
    ax_l.axvline(np.log10(tau_fn3), color=GREEN, lw=2.3, ls="-", label=f"Ngưỡng Đỏ fn3 (τ={tau_fn3:.2e})")
    ax_l.axvline(np.log10(tau_fn0), color=AMBER, lw=2.0, ls="--", label=f"Ngưỡng Xanh fn0 (τ={tau_fn0:.2e})")
    ax_l.set_xlabel(r"Điểm mật độ $\log_{10} p(x)$ từ mô hình GMM", fontsize=10.0, fontweight="bold", color=NAVY)
    ax_l.set_ylabel("Mật độ phân bố", fontsize=10.0, fontweight="bold", color=NAVY)
    ax_l.set_title("Khả năng tách lớp mật độ trên tập Test", fontsize=11.0, fontweight="bold", color=NAVY, pad=10)
    ax_l.grid(True, linestyle="--", alpha=0.30, color=GRID_COL)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.legend(loc="upper center", fontsize=8.3, frameon=True, facecolor="white", edgecolor=GRID_COL)

    cm = np.array([[v2_p["tn"], v2_p["fp"]], [v2_p["fn"], v2_p["tp"]]])
    cell_titles = [
        [f"{v2_p['tn']}\nCho bay an toàn (TN)", f"{v2_p['fp']}\nCảnh báo nhầm (FP)"],
        [f"{v2_p['fn']}\nBỏ sót lỗi (FN)", f"{v2_p['tp']}\nChặn đúng lỗi (TP)"],
    ]
    cell_colors = [["#dbeafe", "#fef3c7"], ["#fee2e2", "#bbf7d0"]]
    text_colors = [[NAVY, AMBER], [RED, GREEN]]

    ax_r.set_xlim(0, 2)
    ax_r.set_ylim(0, 2)
    for r in range(2):
        for c in range(2):
            rect = patches.Rectangle((c, 1 - r), 1, 1, facecolor=cell_colors[r][c], edgecolor="white", lw=3.0)
            ax_r.add_patch(rect)
            ax_r.text(
                c + 0.5,
                1.5 - r,
                cell_titles[r][c],
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=text_colors[r][c],
            )
    ax_r.set_xticks([0.5, 1.5])
    ax_r.set_xticklabels(["Dự báo: Bình thường", "Dự báo: Bất thường"], fontsize=9.3, fontweight="bold", color=NAVY)
    ax_r.set_yticks([1.5, 0.5])
    ax_r.set_yticklabels(["Thực tế:\nBình thường", "Thực tế:\nBất thường"], fontsize=9.3, fontweight="bold", color=NAVY)
    ax_r.tick_params(length=0)
    for sp in ax_r.spines.values():
        sp.set_visible(False)
    ax_r.set_title("Ma trận nhầm lẫn tại fn3_allow3\n(Recall = 98.11% | Acc = 82.15%)", fontsize=11.0, fontweight="bold", color=NAVY, pad=10)

    plt.tight_layout()
    c3 = CHART_DIR / "slide_chart3_density_and_cm_vi.png"
    fig.savefig(c3, dpi=300)
    plt.close(fig)
    paths["chart3"] = c3

    # ------------------------------------------------------------------
    # Chart 4: Executive 3-Zone Traffic Light DSS Policy
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.4, 4.4), dpi=300)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    ax.text(
        5.3,
        4.42,
        "QUY TRÌNH RA QUYẾT ĐỊNH 3 VÙNG (TÍCH HỢP VÀO HỆ THỐNG DSS — TAIL 674 TEST: 633 CHUYẾN)",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=NAVY,
    )

    zones = [
        (
            0.25,
            RED,
            "#fef2f2",
            "VÙNG ĐỎ — GIỮ LẠI KIỂM TRA SÂU",
            "p(x) <= 9.82e-07  (log10 p <= -6.01)",
            "266 chuyến bay (42.0% tập Test)",
            "• Bắt đúng: 156 / 159 lỗi (98.11%)\n• Xác minh thêm: 110 ca bình thường\n• Hành động: Giữ kiểm tra chuyên sâu\n  hoặc tháo kiểm tra ngay tại xưởng",
        ),
        (
            3.75,
            AMBER,
            "#fffbeb",
            "VÙNG VÀNG — KỸ SƯ RÀ SOÁT NHANH",
            "9.82e-07 < p(x) <= 2.13e-04",
            "174 chuyến bay (27.5% tập Test)",
            "• Gồm: 171 bình thường + 3 lỗi nhẹ\n• Tránh tháo rã oan 171 chuyến bay\n• Hành động: Rà soát nhật ký dữ liệu\n  & cảm biến trước khi quyết định",
        ),
        (
            7.25,
            GREEN,
            "#f0fdf4",
            "VÙNG XANH — TỰ ĐỘNG KÝ DUYỆT",
            "p(x) > 2.13e-04  (log10 p > -3.67)",
            "193 chuyến bay (30.5% tập Test)",
            "• Gồm: 193 bình thường | 0 ca lỗi lọt!\n• An toàn tuyệt đối (FN = 0)\n• Hành động: Tự động thông qua\n  (Auto Sign-off) không cần giữ lại",
        ),
    ]

    for x0, col, bg, title, cond, count_txt, body in zones:
        box = patches.FancyBboxPatch(
            (x0, 0.30),
            3.10,
            3.68,
            boxstyle="round,pad=0.08,rounding_size=0.16",
            facecolor=bg,
            edgecolor=col,
            linewidth=2.0,
        )
        ax.add_patch(box)
        header = patches.FancyBboxPatch(
            (x0, 3.30),
            3.10,
            0.68,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=col,
            edgecolor=col,
            linewidth=1.0,
        )
        ax.add_patch(header)
        ax.text(x0 + 1.55, 3.64, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
        ax.text(x0 + 1.55, 2.93, cond, ha="center", va="center", fontsize=8.6, fontweight="bold", color=NAVY)
        ax.text(x0 + 1.55, 2.47, count_txt, ha="center", va="center", fontsize=9.6, fontweight="bold", color=col)
        ax.text(x0 + 0.14, 1.32, body, ha="left", va="center", fontsize=8.3, color="#1e293b", linespacing=1.45)

    plt.tight_layout()
    c4 = CHART_DIR / "slide_chart4_3zone_decision_vi.png"
    fig.savefig(c4, dpi=300)
    plt.close(fig)
    paths["chart4"] = c4

    return paths


# ------------------------------------------------------------------
# DOCX styling helpers
# ------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=100, bottom=100, left=140, right=140) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1", sz="6") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths_cm: list[float], highlight_row: int | None = None) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    for idx, text in enumerate(headers):
        hdr_cells[idx].width = Cm(col_widths_cm[idx])
        set_cell_shading(hdr_cells[idx], "0F2942")
        set_cell_margins(hdr_cells[idx], top=110, bottom=110, left=110, right=110)
        hdr_cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[idx].paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Noto Sans"
        run.font.size = Pt(9.0)
        run.font.color.rgb = RGBColor(255, 255, 255)

    # Data rows (prevent mid-row page splits)
    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        row_cells = row.cells
        bg = "EFF6FF" if (highlight_row is not None and r_idx == highlight_row) else ("F8FAFC" if r_idx % 2 == 1 else "FFFFFF")
        for c_idx, val in enumerate(row_vals):
            row_cells[c_idx].width = Cm(col_widths_cm[c_idx])
            set_cell_shading(row_cells[c_idx], bg)
            set_cell_margins(row_cells[c_idx], top=90, bottom=90, left=110, right=110)
            row_cells[c_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = row_cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(val)
            run.font.name = "Noto Sans"
            run.font.size = Pt(8.8)
            run.bold = (highlight_row is not None and r_idx == highlight_row) or (c_idx == 0)
            run.font.color.rgb = RGBColor(15, 41, 66) if run.bold else RGBColor(30, 41, 59)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_callout(doc: Document, title: str, lines: list[str], fill_hex: str = "EFF6FF", border_hex: str = "1D4ED8") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(16.6)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=130, bottom=130, left=180, right=160)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_hex}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(4)
    r_title = p0.add_run(title)
    r_title.bold = True
    r_title.font.name = "Noto Sans"
    r_title.font.size = Pt(10.5)
    r_title.font.color.rgb = RGBColor(15, 41, 66)

    for idx, txt in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2 if idx < len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(txt)
        r.font.name = "Noto Sans"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(30, 41, 59)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_section_heading(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="3" w:color="1D4ED8"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Noto Sans"
    r.font.size = Pt(13.0)
    r.font.color.rgb = RGBColor(15, 41, 66)


def add_sub_heading(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Noto Sans"
    r.font.size = Pt(10.8)
    r.font.color.rgb = RGBColor(29, 78, 216)


def add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1.5)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.24
    r1 = p.add_run(lead)
    r1.bold = True
    r1.font.name = "Noto Sans"
    r1.font.size = Pt(9.8)
    r1.font.color.rgb = RGBColor(15, 41, 66)
    r2 = p.add_run(body)
    r2.font.name = "Noto Sans"
    r2.font.size = Pt(9.8)
    r2.font.color.rgb = RGBColor(30, 41, 59)


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 16.0) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(6)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Noto Sans"
    r.font.size = Pt(8.6)
    r.font.color.rgb = RGBColor(100, 116, 139)


def build_docx(charts: dict[str, Path], v1: dict, v2: dict) -> Path:
    doc = Document()

    # Configure A4 page margins
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.1)
    section.right_margin = Cm(2.1)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Noto Sans"
    normal_style.font.size = Pt(9.8)
    normal_style.font.color.rgb = RGBColor(30, 41, 59)

    # Header / Footer
    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_hdr = hdr.add_run("Hệ Thống Hỗ Trợ Ra Quyết Định (DSS) — Phát Hiện Bất Thường Động Cơ & Chuyến Bay BAe 146")
    r_hdr.font.name = "Noto Sans"
    r_hdr.font.size = Pt(8.0)
    r_hdr.font.color.rgb = RGBColor(100, 116, 139)

    # Title Banner
    p_kicker = doc.add_paragraph()
    p_kicker.paragraph_format.space_before = Pt(0)
    p_kicker.paragraph_format.space_after = Pt(2)
    rk = p_kicker.add_run("TÀI LIỆU NỘI DUNG LÀM SLIDE KẾT LUẬN & QUYẾT ĐỊNH QUẢN LÝ (DSS)")
    rk.bold = True
    rk.font.name = "Noto Sans"
    rk.font.size = Pt(9.2)
    rk.font.color.rgb = RGBColor(29, 78, 216)

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(4)
    rt = p_title.add_run("Kết Luận Bài Toán Phát Hiện Bất Thường Động Cơ Máy Bay (NASA DASHlink — BAe 146 / Tail 674)")
    rt.bold = True
    rt.font.name = "Noto Sans"
    rt.font.size = Pt(17.5)
    rt.font.color.rgb = RGBColor(15, 41, 66)

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(8)
    rs = p_sub.add_run(
        "Tổng hợp kết luận quản lý cuối cùng, kịch bản ngưỡng vận hành và dàn ý từng slide (kèm Speaker Notes & biểu đồ tiếng Việt) để chèn vào phần kết thúc của bộ slide DSS.pptx."
    )
    rs.font.name = "Noto Sans"
    rs.font.size = Pt(9.8)
    rs.font.color.rgb = RGBColor(71, 85, 105)

    # Executive Decision Callout
    add_callout(
        doc,
        "PHÁN QUYẾT QUẢN LÝ CUỐI CÙNG (EXECUTIVE VERDICT): KHẢ THI TRIỂN KHAI CÓ ĐIỀU KIỆN (TIER-1 DSS)",
        [
            "• Kết luận: Nên triển khai mô hình GMM V2 (spd26, k=1, reg_cov=0.002) làm Hệ thống Sàng lọc Cảnh báo Sớm (Tier-1 Screening) theo từng tàu bay đơn lẻ — KHÔNG dùng để ký duyệt hay tháo rã tự động thay thế hoàn toàn kỹ sư.",
            "• Lý do định lượng trên tập Test độc lập (633 chuyến Tail 674): ROC-AUC đạt 0.9613, PR-AUC đạt 0.9029. Tại ngưỡng khuyến nghị fn3_allow3 (τ = 9.82e-07), mô hình bắt đúng 156/159 ca bất thường (Recall = 98.11%), đạt Accuracy = 82.15% và cho qua an toàn 364/474 chuyến bình thường (Specificity = 76.79%).",
            "• Giá trị quản trị lớn nhất: Tinh gọn từ 105 chiều xuống 26 đặc trưng vật lý cốt lõi giúp giảm hơn một nửa số ca báo động giả (từ 229 xuống 110 ca ở cùng mức an toàn 98.11%).",
        ],
        fill_hex="EFF6FF",
        border_hex="1D4ED8",
    )

    # ------------------------------------------------------------------
    # Section 1: Khung tổng quan các slide gợi ý chèn vào DSS.pptx
    # ------------------------------------------------------------------
    add_section_heading(doc, "1. Cấu Trúc Đề Xuất Cho Phần Kết Thúc Của DSS.pptx")
    p_intro = doc.add_paragraph()
    p_intro.paragraph_format.space_after = Pt(4)
    p_intro.add_run(
        "Hiện tại trong DSS.pptx, Mục 07 (Slide 38–45) chỉ hiển thị các biểu đồ scatter/contour đa chiều rồi kết thúc ngay ở Slide 46 (Cảm ơn đã lắng nghe). Để hoàn chỉnh logic của một bài trình bày DSS (nối tiếp câu hỏi 'Ký duyệt hay Tháo lắp lại?' ở Slide 5), bạn nên chèn 4 slide sau vào giữa Slide 45 và Slide 46:"
    )

    add_styled_table(
        doc,
        ["Slide chèn thêm", "Tiêu đề slide gợi ý", "Biểu đồ chính nên đặt trên slide", "Câu hỏi quản lý được trả lời"],
        [
            ["Slide 45A", "Kiểm chứng sạch theo từng tàu bay & Bước nhảy V1 → V2", "Biểu đồ 1: Cột so sánh V1 vs. V2", "Tại sao mô hình 26D (Tail 674) vượt trội bản 105D thô?"],
            ["Slide 45B", "Kết quả Test thực tế trên 633 chuyến bay", "Biểu đồ 3: Tách lớp mật độ & Ma trận nhầm lẫn", "Mô hình bắt được bao nhiêu ca lỗi và nhầm bao nhiêu ca?"],
            ["Slide 45C", "Lựa chọn ngưỡng vận hành theo khẩu vị rủi ro", "Biểu đồ 2: Đường đánh đổi An toàn vs. Báo động giả", "Ban lãnh đạo nên chốt ngưỡng τ nào để cân bằng chi phí?"],
            ["Slide 45D", "Kết luận cuối cùng & Quy trình Đèn Giao Thông 3 Vùng", "Biểu đồ 4: Quy trình DSS Xanh / Vàng / Đỏ", "Áp dụng vào vận hành xưởng/đội bay ra sao, giới hạn là gì?"],
        ],
        col_widths_cm=[2.4, 5.0, 4.7, 4.7],
        highlight_row=3,
    )

    # ------------------------------------------------------------------
    # Section 2: Nội dung chi tiết từng Slide để copy vào PowerPoint
    # ------------------------------------------------------------------
    add_section_heading(doc, "2. Nội Dung Chi Tiết Từng Slide (Kèm Speaker Notes & Biểu Đồ)")

    # Slide 45A
    add_sub_heading(doc, "Slide 45A — Bài học Dữ liệu & Bước nhảy Hiệu năng (V1 phase32 → V2 spd26)")
    add_bullet(doc, "Vấn đề khi dùng toàn tập 99,837 chuyến & 105 chiều: ", "35 tàu bay có đặc tính riêng dễ gây rò rỉ dữ liệu nếu gộp chung; không gian 105 chiều khiến mật độ GMM suy giảm nghiêm trọng (97.7% điểm rơi về ≤ 1e-12 khi chưa tinh gọn).")
    add_bullet(doc, "Giải pháp kiểm chứng chặt trên Tail 674 (3,474 chuyến): ", "Tách hoàn toàn 1 tàu bay; chia chuẩn 70/15/15 không nhiễm bẩn (Train: 2,209 chuyến 100% bình thường; Dev: 632; Test: 633 gồm 474 bình thường & 159 bất thường). Giữ nguyên hoàn toàn thuật toán gốc GaussianMixtures (gmm.py).")
    add_bullet(doc, "Tinh gọn đặc trưng (spd26): ", "Chắt lọc 26 biến động lực học cốt lõi (tốc độ bay, vòng tua động cơ N1, góc chúc mũi, góc tấn theo 5 pha + thời điểm mở cánh tà).")
    add_callout(
        doc,
        "Gợi ý lời thuyết trình (Speaker Notes — Slide 45A):",
        [
            "\"Để đảm bảo kết quả đánh giá không bị ảo bởi việc lẫn dữ liệu giữa 35 tàu bay, nhóm đã cô lập riêng tàu bay số 674 — tàu có nhiều chuyến bay nhất — và tách 100% chuyến bình thường để huấn luyện. Điểm bước ngoặt là việc rút gọn từ 105 xuống 26 đặc trưng cốt lõi giúp giữ nguyên độ an toàn bắt lỗi 98.1%, đồng thời đẩy tỷ lệ cho qua đúng chuyến bình thường từ 51.7% lên 76.8%, tức giảm hơn một nửa số ca báo động giả.\"",
        ],
        fill_hex="F8FAFC",
        border_hex="64748B",
    )
    add_figure(
        doc,
        charts["chart1"],
        "Biểu đồ 1 (slide_chart1_v1_vs_v2_vi.png) — So sánh hiệu năng Test giữa V1 (32D) và V2 (spd26).",
        width_cm=15.6,
    )

    doc.add_page_break()

    # Slide 45B
    add_sub_heading(doc, "Slide 45B — Kết Quả Kiểm Thử Độc Lập Trên 633 Chuyến Bay (Tail 674 Test)")
    add_bullet(doc, "Xếp hạng phân tách tổng thể: ", "ROC-AUC = 0.9613 và PR-AUC = 0.9029 trên 633 chuyến Test chưa từng chạm tới trong quá trình huấn luyện hay chỉnh tham số.")
    add_bullet(doc, "Kết quả tại ngưỡng khuyến nghị fn3_allow3 (τ = 9.82e-07): ", "Độ chính xác chung 82.15%; bắt đúng 156/159 chuyến bất thường (Recall = 98.11%); cho qua đúng 364/474 chuyến bình thường (Specificity = 76.79%).")
    add_bullet(doc, "Chi tiết 2 nhóm sai số còn lại: ", "110 ca cảnh báo nhầm (FP = 23.21% — chủ yếu là các chuyến có gió/chỉnh hướng mạnh) và chỉ 3 ca bất thường bị sót (FN = 1.89% — các chuyến có mật độ trung bình gần vùng biên bình thường).")
    add_callout(
        doc,
        "Gợi ý lời thuyết trình (Speaker Notes — Slide 45B):",
        [
            "\"Nhìn vào biểu đồ bên trái, phần lớn các chuyến bất thường (màu đỏ) dồn hẳn về phía mật độ rất thấp dưới 1e-6, tách biệt rõ với đám mây bình thường (màu xanh). Trên 633 chuyến bay thực tế hoàn toàn mới, nếu đóng băng ngưỡng tại 9.82e-07, hệ thống giúp chúng ta cho bay ngay 364 chuyến an toàn và chặn trúng 156 trên tổng số 159 chuyến bất thường.\"",
        ],
        fill_hex="F8FAFC",
        border_hex="64748B",
    )
    add_figure(
        doc,
        charts["chart3"],
        "Biểu đồ 3 (slide_chart3_density_and_cm_vi.png) — Phân tách mật độ log10 p(x) và Ma trận nhầm lẫn trên tập Test (633 chuyến).",
        width_cm=16.2,
    )

    doc.add_page_break()

    # Slide 45C
    add_sub_heading(doc, "Slide 45C — Bảng Đánh Đổi & Chọn Ngưỡng Quản Lý (fn0 → max_f2)")
    add_styled_table(
        doc,
        ["Ngưỡng (khóa trên Dev)", "τ cắt", "Recall (Bắt lỗi)", "Sót (FN)", "Specificity (TN/474)", "Báo động giả (FP / FAR)", "Accuracy"],
        [
            ["fn0_exact (An toàn 100%)", "2.13e-04", "100.00% (159)", "0", "40.72% (193)", "281 (59.28%)", "55.61%"],
            ["fn1_allow1", "1.05e-05", "98.74% (157)", "2", "66.46% (315)", "159 (33.54%)", "74.57%"],
            ["fn3_allow3 ★ (Khuyến nghị)", "9.82e-07", "98.11% (156)", "3", "76.79% (364)", "110 (23.21%)", "82.15%"],
            ["fn5_allow5", "4.13e-07", "96.86% (154)", "5", "79.75% (378)", "96 (20.25%)", "84.04%"],
            ["max_f2 (Tiết kiệm nhất)", "9.49e-08", "94.34% (150)", "9", "82.91% (393)", "81 (17.09%)", "85.78%"],
        ],
        col_widths_cm=[3.6, 1.9, 2.5, 1.3, 2.7, 2.8, 1.8],
        highlight_row=2,
    )
    add_callout(
        doc,
        "Gợi ý lời thuyết trình (Speaker Notes — Slide 45C):",
        [
            "\"Bảng và biểu đồ đánh đổi này là công cụ trực tiếp để ban lãnh đạo chọn ngưỡng theo mức độ chấp nhận rủi ro. Nếu ép bắt tuyệt đối 100% ở fn0_exact, ta phải kiểm tra lại tới 59.3% chuyến bay bình thường. Ngược lại, tại điểm khuỷu tay khuyến nghị fn3_allow3, chỉ đánh đổi 3 ca biên (1.89% Recall) nhưng tỷ lệ cho qua đúng tăng vọt lên 76.8% — tiết kiệm 171 lượt kiểm tra không cần thiết.\"",
        ],
        fill_hex="F8FAFC",
        border_hex="64748B",
    )
    add_figure(
        doc,
        charts["chart2"],
        "Biểu đồ 2 (slide_chart2_safety_tradeoff_vi.png) — Đường đánh đổi An toàn vs. Chi phí báo động giả theo 5 ngưỡng.",
        width_cm=15.6,
    )

    doc.add_page_break()

    # Slide 45D
    add_sub_heading(doc, "Slide 45D — Kết Luận Cuối Cùng, Quy Trình 3 Vùng DSS & Giới Hạn Cần Lưu Ý")
    add_figure(
        doc,
        charts["chart4"],
        "Biểu đồ 4 (slide_chart4_3zone_decision_vi.png) — Đề xuất Quy trình Đèn Giao Thông 3 Vùng cho hệ thống DSS.",
        width_cm=16.2,
    )

    add_bullet(doc, "1. Quyết định áp dụng cho Ban quản lý: ", "Dùng mô hình V2 (spd26) kết hợp quy tắc 3 Vùng Đèn Giao Thông: Vùng Xanh (p > 2.13e-04) tự động ký duyệt 193 chuyến với 0 lỗi lọt; Vùng Vàng (9.82e-07 < p ≤ 2.13e-04) kỹ sư rà soát nhanh hồ sơ cho 174 chuyến (tránh tháo rã oan 171 chuyến); Vùng Đỏ (p ≤ 9.82e-07) giữ lại kiểm tra sâu 266 chuyến (chặn 98.11% lỗi).")
    add_bullet(doc, "2. Giới hạn về bản chất nhãn lỗi cần minh bạch: ", "Nhãn 1/2/3 của NASA DASHlink đại diện cho bất thường vận hành giai đoạn tiếp cận (Speed High, Path High, Flaps Late), không phải hỏng hóc cơ khí thuần túy (0/9 chuyến sự cố cơ khí trong Known_Anomalies.pdf thuộc Tail 674). Do đó, hệ thống đóng vai trò sàng lọc cảnh báo đa thông số (Tier-1 DSS), luôn kết hợp kỹ sư thẩm định ở Vùng Vàng & Vùng Đỏ.")
    add_bullet(doc, "3. Lộ trình triển khai tiếp theo (3 bước): ", "(i) Huấn luyện riêng một mô hình cho từng số hiệu tàu bay (per-tail calibration) thay vì dùng chung cho 35 tàu; (ii) Tích hợp thêm cảm biến động cơ chi tiết (EGT, lưu lượng nhiên liệu, rung động) nếu triển khai cho bài toán nghiệm thu động cơ thực thụ; (iii) Giám sát định kỳ phân bố p(x) theo quý để cập nhật ngưỡng tránh trôi dữ liệu (concept drift).")

    # Section 3: Quick slide audit notes
    add_section_heading(doc, "3. Lưu Ý Chỉnh Sửa Nhanh Trên Bộ Slide Hiện Tại (DSS.pptx)")
    add_bullet(doc, "Đồng nhất tên tàu bay ở góc slide: ", "Tập dữ liệu nghiên cứu là British Aerospace 146 (BAe 146 / Avro RJ85), nhưng một số slide hiện ghi nhầm phụ đề Boeing 787-10 Dreamliner, Airbus A350-1000, Airbus A321XLR hoặc Boeing 777-300ER (Slide 9–18 và Slide 39).")
    add_bullet(doc, "Phân biệt rõ hai cụm biểu đồ Slide 40–42 và Slide 43–45: ", "Hai cụm slide này đang dùng cùng bộ tiêu đề cặp biến — nên ghi rõ cụm 40–42 là đường đồng mức mật độ tổng (Mixture Contours) và cụm 43–45 là từng cụm Gaussian riêng lẻ (Separate Components).")
    add_bullet(doc, "Chèn bộ 4 ảnh biểu đồ PNG đã xuất sẵn: ", "Toàn bộ 4 biểu đồ tiếng Việt chuẩn 300 DPI đều được lưu sẵn trong thư mục Work on NASA_DASHlink/Output/slide_charts/ để bạn kéo thẳng vào PowerPoint.")

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))
    return DOCX_PATH


def main() -> None:
    with open(V1_JSON_PATH, "r") as f:
        v1 = json.load(f)
    with open(V2_JSON_PATH, "r") as f:
        v2 = json.load(f)
    df_pred = pd.read_csv(V2_CSV_PATH)

    charts = generate_slide_charts(v1=v1, v2=v2, df_pred=df_pred)
    docx_out = build_docx(charts=charts, v1=v1, v2=v2)

    print("Generated charts:")
    for k, p in charts.items():
        print(f"  {k}: {p} ({p.stat().st_size / 1024:.1f} KB)")
    print(f"Generated DOCX: {docx_out} ({docx_out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
