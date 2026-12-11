#!/usr/bin/env python3
"""
Generate a crisp 3-page visual summary PDF for the 105D exact `GaussianMixtures`
model trained on all 105 preprocessed flight features (preprocess.py / tabular/X).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from preprocess import CLASS_NAMES
from train_gmm_anomaly import (
    compute_top_feature_attributions,
    load_sequence_split,
    load_tabular_split,
    predict_flight_probabilities,
)


def scaled_image(path: Path, width: float, max_height: float | None = None, hAlign: str = "LEFT") -> Image:
    """Create a ReportLab Image preserving exact pixel aspect ratio."""
    iw, ih = ImageReader(str(path)).getSize()
    w = width
    h = w * (ih / float(iw))
    if max_height is not None and h > max_height:
        h = max_height
        w = h * (iw / float(ih))
    img = Image(str(path), width=w, height=h)
    img.hAlign = hAlign
    return img


class ReportCanvas(canvas.Canvas):
    """Running header and Page X of Y footer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#444444"))
        self.setStrokeColor(colors.HexColor("#CCCCCC"))
        self.setLineWidth(0.5)
        if self._pageNumber > 1:
            self.drawString(42, letter[1] - 28, "NASA DASHlink 105-Feature Exact GaussianMixtures")
            self.drawRightString(letter[0] - 42, letter[1] - 28, "Visual Evaluation Summary")
            self.line(42, letter[1] - 32, letter[0] - 42, letter[1] - 32)
        self.line(42, 34, letter[0] - 42, 34)
        self.drawString(42, 22, "BAe 146 / Avro RJ85 | Unmodified gmm.py | 105 Preprocessed Features (tabular/X)")
        self.drawRightString(letter[0] - 42, 22, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def make_fig1_profiles_and_stability(
    fig_path: Path,
    te_seq: dict,
    test_probs: dict[str, np.ndarray],
    metrics: dict,
) -> None:
    """Figure 1: Physical approach envelopes grouped by 105D gmm.pred(x) + flagged rates + LL stability."""
    fig = plt.figure(figsize=(14.0, 5.2), dpi=220)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25], hspace=0.48, wspace=0.30)
    t_axis = np.arange(te_seq["X_seq"].shape[1])

    p_x = test_probs["p_x"]
    tau_p05 = metrics["thresholds"]["tau_p05"]
    tau_p02 = metrics["thresholds"]["tau_p02"]

    norm_m = p_x > tau_p05
    mod_m = (p_x <= tau_p05) & (p_x > tau_p02)
    sev_m = p_x <= tau_p02

    sensors = [
        (0, 0, 4, "Computed Airspeed (z)"),
        (0, 1, 2, "Angle of Attack (z)"),
        (1, 0, 8, "T.E. Flap Position (z)"),
        (1, 1, 12, "Engine Core Speed N1 Avg (z)"),
    ]
    tiers = [
        (norm_m, f"Normal (p > {tau_p05:.1e})", "#1d4ed8", 1.9),
        (mod_m, "Tail (p02..p05)", "#ea580c", 1.9),
        (sev_m, f"Severe (p <= {tau_p02:.1e})", "#dc2626", 2.1),
    ]
    for r, c, ch_idx, title in sensors:
        ax = fig.add_subplot(gs[r, c])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for mask, lbl, col, lw in tiers:
            if np.any(mask):
                ax.plot(t_axis, te_seq["X_seq"][mask, :, ch_idx].mean(axis=0), label=lbl, color=col, lw=lw)
        ax.set_title(title, fontsize=9.6, fontweight="bold")
        ax.grid(alpha=0.24, linestyle="--", linewidth=0.65)
        if r == 1:
            ax.set_xlabel("Approach Time (s)", fontsize=8.5)
        if r == 0 and c == 1:
            ax.set_ylim(-0.75, 2.35)
            ax.legend(fontsize=6.8, loc="upper center", framealpha=0.95)

    ax_cls = fig.add_subplot(gs[0, 2])
    ax_cls.spines["top"].set_visible(False)
    ax_cls.spines["right"].set_visible(False)
    pc = metrics["test_evaluation"]["per_class"]
    cls_names = CLASS_NAMES
    vals_p05 = [pc[c]["flagged_fraction_primary"] * 100.0 for c in cls_names]
    xc = np.arange(len(cls_names))
    b1 = ax_cls.bar(xc, vals_p05, width=0.52, color=["#1d4ed8", "#ea580c", "#15803d", "#dc2626"], alpha=0.90)
    for b in b1:
        h = b.get_height()
        ax_cls.text(b.get_x() + b.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_cls.set_xticks(xc)
    ax_cls.set_xticklabels(cls_names, fontsize=7.6)
    ax_cls.set_ylim(0, max(vals_p05) * 1.24)
    ax_cls.set_title("Test Flagged Rate (%) at p(x) <= tau_p05", fontsize=9.4, fontweight="bold")
    ax_cls.set_ylabel("Flagged Flights (%)", fontsize=8.2)
    ax_cls.grid(axis="y", alpha=0.24, linestyle="--", linewidth=0.65)

    ax_ll = fig.add_subplot(gs[1, 2])
    ax_ll.spines["top"].set_visible(False)
    ax_ll.spines["right"].set_visible(False)
    ev = metrics["heldout_ll_evaluation"]
    splits = ["Train Fit", "Dev Nominal", "Test Nominal"]
    vals = [ev["train_mean_ll"], ev["dev_nom_mean_ll"], ev["test_nom_mean_ll"]]
    bars = ax_ll.bar(np.arange(3), vals, width=0.50, color=["#1d4ed8", "#ea580c", "#15803d"], alpha=0.90)
    for b in bars:
        h = b.get_height()
        ax_ll.text(b.get_x() + b.get_width() / 2, h + 4.5, f"{h:+.1f}", ha="center", va="bottom", color="white", fontsize=8.3, fontweight="bold")
    ax_ll.set_xticks(np.arange(3))
    ax_ll.set_xticklabels(splits, fontsize=8.5)
    ax_ll.set_ylim(min(vals) - 11.0, 0)
    ax_ll.set_title("105D Nominal Mean Log-Density log p(x)", fontsize=9.4, fontweight="bold")
    ax_ll.set_ylabel("Mean log p(x)", fontsize=8.5)
    ax_ll.grid(axis="y", alpha=0.24, linestyle="--", linewidth=0.65)

    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2_selection_and_perf(fig_path: Path, metrics: dict) -> None:
    """Figure 2: Generalization Gap vs k + Test Summary Metrics + Per-Class AUC."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 3.7), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.12, 1.12], "wspace": 0.28})
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.24, linestyle="--", linewidth=0.65)

    sw = metrics["k_selection"]
    ks = [r["k"] for r in sw]
    gaps = [r["gap_train_dev"] for r in sw]
    xp = np.arange(len(ks))
    bar_cols = ["#dc2626" if r.get("selected") else "#1d4ed8" for r in sw]
    bars = axes[0].bar(xp, gaps, width=0.54, color=bar_cols, alpha=0.90)
    axes[0].axhline(0.0, color="#334155", lw=0.8)
    for b, g in zip(bars, gaps):
        axes[0].text(b.get_x() + b.get_width() / 2, g + 0.2, f"{g:+.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels([f"k={k}*" if r.get("selected") else f"k={k}" for k, r in zip(ks, sw)], fontsize=8.2)
    axes[0].set_ylim(0, max(gaps) * 1.18)
    axes[0].set_title("Train -> Dev0 105D Gap vs. k", fontsize=9.6, fontweight="bold")
    axes[0].set_ylabel("Mean log p(x) Gap", fontsize=8.5)

    te = metrics["test_evaluation"]
    ap = te["at_primary"]
    m_names = ["ROC-AUC", "Specificity", "Precision", "Recall", "F1"]
    m_vals = [te["roc_auc"], ap["specificity"], ap["precision"], ap["recall"], ap["f1"]]
    xm = np.arange(len(m_names))
    b2 = axes[1].bar(xm, m_vals, width=0.54, color=["#1d4ed8", "#15803d", "#ea580c", "#dc2626", "#6d28d9"], alpha=0.90)
    for b in b2:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_names, fontsize=7.8)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_title(f"Test Metrics (9,984 Flights @ {te['primary_threshold_name']})", fontsize=9.6, fontweight="bold")

    anom_cls = ["Speed High", "Path High", "Flaps Late"]
    aucs = [te["per_class"][c]["roc_auc_vs_nominal"] for c in anom_cls]
    recs = [te["per_class"][c]["recall_primary"] for c in anom_cls]
    xa = np.arange(len(anom_cls))
    b3 = axes[2].bar(xa - 0.18, aucs, width=0.34, color="#1d4ed8", alpha=0.90, label="ROC-AUC vs Nom")
    b4 = axes[2].bar(xa + 0.18, recs, width=0.34, color="#dc2626", alpha=0.90, label=f"Recall @ {te['primary_threshold_name']}")
    for b in list(b3) + list(b4):
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[2].set_xticks(xa)
    axes[2].set_xticklabels(anom_cls, fontsize=8.0)
    axes[2].set_ylim(0, 1.24)
    axes[2].set_title("Per-Class Separation & Recall (105D)", fontsize=9.6, fontweight="bold")
    axes[2].legend(fontsize=7.6, loc="upper left", framealpha=0.95)

    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig5_attribution_and_density(
    fig_path: Path,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_probs: dict[str, np.ndarray],
    feature_names: list[str],
    metrics: dict,
) -> None:
    """Figure 5: Top deviating 105D features on flagged flights + log10 p(x) boxplot by class."""
    flagged_mask = test_probs["is_anomaly"] == 1
    attrs = compute_top_feature_attributions(X_test[flagged_mask], feature_names, top_k=12)
    feats = [a["feature"] for a in attrs][::-1]
    vals = [a["mean_abs_z"] for a in attrs][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.3), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.30})
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    bars = axes[0].barh(feats, vals, color="#dc2626", alpha=0.86)
    for bar in bars:
        w = bar.get_width()
        axes[0].text(w + 0.04, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=7.8, fontweight="bold", color="#1e293b")
    axes[0].set_xlim(0, max(vals) * 1.18)
    axes[0].set_title("Top 12 Deviating 105D Features (Flagged Flights)", fontsize=10.2, fontweight="bold")
    axes[0].set_xlabel("Mean |z-score| vs. Nominal Train Baseline", fontsize=9.0)
    axes[0].tick_params(axis="y", labelsize=7.7)
    axes[0].grid(axis="x", alpha=0.24, linestyle="--", linewidth=0.65)

    log10_p = np.clip(test_probs["log_p_x"] / np.log(10.0), -180.0, 0.0)
    data_by_cls = [log10_p[y_test == cid] for cid in range(4)]
    tick_lbls = [f"{cname}\n(n={len(data_by_cls[cid]):,})" for cid, cname in enumerate(CLASS_NAMES)]
    bp = axes[1].boxplot(
        data_by_cls,
        tick_labels=tick_lbls,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 1.8},
    )
    box_colors = ["#93c5fd", "#fdba74", "#86efac", "#fca5a5"]
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)

    thr = metrics["thresholds"]
    t_p05_10 = np.log10(max(thr["tau_p05"], 1e-300))
    axes[1].axhspan(-98.0, t_p05_10, color="#dc2626", alpha=0.06, zorder=0)
    for tname, col, ls in [("tau_p05", "#0f172a", "--"), ("tau_p02", "#6d28d9", ":")]:
        t10 = np.log10(max(thr[tname], 1e-300))
        axes[1].axhline(t10, color=col, ls=ls, lw=1.7, label=f"{tname} (p={thr[tname]:.1e}, 10^{t10:.1f})")
    axes[1].set_ylim(-98.0, -10.0)
    axes[1].set_title("Test log10 gmm.pred(x) Separation by Class", fontsize=10.2, fontweight="bold")
    axes[1].set_ylabel("log10 p(x) (Higher = Closer to Healthy Core)", fontsize=9.0)
    axes[1].tick_params(axis="x", labelsize=8.0)
    axes[1].legend(fontsize=8.0, loc="lower left", framealpha=0.95)
    axes[1].grid(axis="y", alpha=0.24, linestyle="--", linewidth=0.65)

    fig.savefig(fig_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_results_pdf(output_pdf: Path) -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "Data" / "processed"
    out_dir = base_dir / "Output"
    figs_dir = out_dir / "report_figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "gmm_model.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(out_dir / "gmm_metrics.json", "r") as f:
        metrics = json.load(f)

    gmm = bundle["gmm"]
    te_tab = load_tabular_split(data_dir / "test.h5", healthy_only=False)
    te_seq = load_sequence_split(data_dir / "test.h5")
    test_probs = predict_flight_probabilities(
        gmm, te_tab["X"], bundle["tau_primary"], bundle["ll_train_ref_sorted"], bundle["log_tau_primary"]
    )

    fig1_path = figs_dir / "fig1_single_gmm.png"
    fig2_path = figs_dir / "fig2_single_tails.png"
    fig3_path = out_dir / "gmm_diagnostics.png"
    fig4_path = out_dir / "pca_gmm_test_contours.png"
    fig5_path = figs_dir / "fig5_attr_case.png"
    epoch_path = out_dir / "gmm_epoch_loss.png"

    make_fig1_profiles_and_stability(fig1_path, te_seq, test_probs, metrics)
    make_fig2_selection_and_perf(fig2_path, metrics)
    make_fig5_attribution_and_density(fig5_path, te_tab["X"], te_tab["y"], test_probs, te_tab["feature_names"], metrics)

    doc = SimpleDocTemplate(str(output_pdf), pagesize=letter, leftMargin=38, rightMargin=38, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=14.0, leading=17.5, textColor=colors.HexColor("#111111"))
    sub_st = ParagraphStyle("S", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, leading=12.0, textColor=colors.HexColor("#555555"), spaceAfter=5)
    h1_st = ParagraphStyle("H1", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11, leading=14.5, textColor=colors.HexColor("#111111"), spaceBefore=4, spaceAfter=4)
    cap_st = ParagraphStyle("Cap", parent=styles["Normal"], fontName="Helvetica", fontSize=8.0, leading=10.8, textColor=colors.HexColor("#444444"), spaceBefore=2, spaceAfter=5)
    kpi_lbl = ParagraphStyle("KL", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.0, leading=9.5, alignment=1, textColor=colors.HexColor("#555555"))
    kpi_val = ParagraphStyle("KV", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.0, leading=12.8, alignment=1, textColor=colors.HexColor("#1565c0"))
    tbl_hdr = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.4, leading=9.5, textColor=colors.white)
    tbl_cell = ParagraphStyle("TC", parent=styles["Normal"], fontName="Helvetica", fontSize=7.4, leading=9.5, textColor=colors.HexColor("#222222"))

    story = []
    usable_w = letter[0] - 76
    ev = metrics["heldout_ll_evaluation"]
    te = metrics["test_evaluation"]
    ap = te["at_primary"]
    k_str = ",".join(str(r["k"]) for r in metrics["k_selection"])

    story.append(Paragraph("NASA DASHlink 105-Feature Exact GaussianMixtures — Visual Summary", title_st))
    story.append(Paragraph(f"Unmodified User gmm.py (k*={ev['k']}, D=105 Features) | Rule: p(x) = gmm.pred(x) <= {metrics['primary_threshold_name']} ({metrics['primary_tau']:.2e})", sub_st))
    story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#1565c0"), spaceAfter=7))

    kpi_data = [
        [
            Paragraph("EXACT USER GMM", kpi_lbl),
            Paragraph("TEST ROC-AUC", kpi_lbl),
            Paragraph("SPECIFICITY (NOM)", kpi_lbl),
            Paragraph("PATH HIGH AUC", kpi_lbl),
            Paragraph("FLAPS LATE AUC", kpi_lbl),
            Paragraph("GAP (TR->TE)", kpi_lbl),
        ],
        [
            Paragraph(f"k* = {ev['k']}, D = 105", kpi_val),
            Paragraph(f"{te['roc_auc']:.4f}", kpi_val),
            Paragraph(f"{ap['specificity']*100:.2f}%", kpi_val),
            Paragraph(f"{te['per_class']['Path High']['roc_auc_vs_nominal']:.4f}", kpi_val),
            Paragraph(f"{te['per_class']['Flaps Late']['roc_auc_vs_nominal']:.4f}", kpi_val),
            Paragraph(f"{ev['gap_train_test']:+.2f}", kpi_val),
        ],
    ]
    t_kpi = Table(kpi_data, colWidths=[usable_w / 6.0] * 6)
    t_kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef5fc")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#90caf9")),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbdefb")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_kpi)
    story.append(Spacer(1, 7))

    story.append(Paragraph("1. Physical Sensor Envelopes by 105D GMM Density & Flagged Rates", h1_st))
    story.append(scaled_image(fig1_path, width=usable_w))
    story.append(Paragraph(
        f"<b>Fig 1.</b> Left: Physical approach profiles grouped by 105D <font name='Courier'>gmm.pred(x)</font> tiers. Right: Test flagged rates at <font name='Courier'>{metrics['primary_threshold_name']}</font> ({ap['nominal_fpr']*100:.2f}% Nominal FPR) and 105D nominal log-density stability across splits.",
        cap_st,
    ))

    story.append(Paragraph("2. Model Selection Gap, Overall Test Performance & Per-Class Separation", h1_st))
    story.append(scaled_image(fig2_path, width=usable_w))
    story.append(Paragraph(
        f"<b>Fig 2.</b> Left: Generalization gap across k=[{k_str}]. Middle: Held-out Test metrics across 9,984 flights. Right: Per-class AUC and recall at <font name='Courier'>{metrics['primary_threshold_name']}</font>.",
        cap_st,
    ))
    story.append(PageBreak())

    story.append(Paragraph(f"3. EM Epoch NLL Convergence & Evaluation Dashboard (k*={ev['k']})", h1_st))
    if epoch_path.exists():
        story.append(scaled_image(epoch_path, width=usable_w * 0.68, max_height=2.45 * inch, hAlign="CENTER"))
        story.append(Paragraph(
            f"<b>Fig 3a.</b> Train and Dev negative log-likelihood loss across {len(metrics.get('epoch_history', [])) - 1} EM epochs (k*={ev['k']}).",
            cap_st,
        ))
    story.append(scaled_image(fig3_path, width=usable_w, max_height=3.65 * inch, hAlign="CENTER"))
    story.append(Paragraph(
        "<b>Fig 3b.</b> Held-out log-likelihood curve across k, Test log10 gmm.pred(x) histograms with density thresholds, per-class ROC curves, and sorted mixture weights.",
        cap_st,
    ))

    t_rows = [[
        Paragraph("Test Class", tbl_hdr),
        Paragraph("Flights", tbl_hdr),
        Paragraph("Median p(x)", tbl_hdr),
        Paragraph("Mean log p(x)", tbl_hdr),
        Paragraph("ROC-AUC", tbl_hdr),
        Paragraph("Flagged @ p05", tbl_hdr),
    ]]
    for cname in CLASS_NAMES:
        cf = te["per_class"][cname]
        f_auc = "-" if cname == "Nominal" else f"{cf['roc_auc_vs_nominal']:.3f}"
        f_rate = f"{cf['flagged_fraction_primary']*100:.1f}% (Spec {cf['specificity_primary']*100:.1f}%)" if cname == "Nominal" else f"{cf['recall_primary']*100:.1f}% Recall"
        t_rows.append([
            Paragraph(cname, tbl_cell),
            Paragraph(f"{cf['count']:,}", tbl_cell),
            Paragraph(f"{cf['median_density_p_x']:.2e}", tbl_cell),
            Paragraph(f"{cf['mean_log_p_x']:+.1f}", tbl_cell),
            Paragraph(f_auc, tbl_cell),
            Paragraph(f_rate, tbl_cell),
        ])
    t_sum = Table(t_rows, colWidths=[1.10*inch, 0.85*inch, 1.25*inch, 1.15*inch, 1.00*inch, 2.00*inch])
    t_sum.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565c0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef5fc")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(Spacer(1, 4))
    story.append(t_sum)
    story.append(PageBreak())

    story.append(Paragraph("4. 2D PCA Projection of 9,984 Held-Out Test Flights (105D GMM Contours)", h1_st))
    story.append(scaled_image(fig4_path, width=usable_w * 0.62, max_height=3.6 * inch, hAlign="CENTER"))
    story.append(Paragraph(
        f"<b>Fig 4.</b> All 9,984 Test flights projected from 105D onto Train-fit 2D PCA with exact projected marginal contours of GMM (k*={ev['k']}). Red: {ap['flagged_count']} flagged anomalies (p(x) <= {metrics['primary_tau']:.2e}, {ap['flagged_fraction']*100:.2f}%).",
        cap_st,
    ))

    story.append(Paragraph("5. Top Deviating 105D Features & Density Threshold Separation", h1_st))
    story.append(scaled_image(fig5_path, width=usable_w, max_height=2.25 * inch))
    story.append(Paragraph(
        "<b>Fig 5.</b> Left: Dominant mean |z-score| features among flagged flights. Right: Class distributions of log10 gmm.pred(x) relative to candidate density thresholds.",
        cap_st,
    ))

    fl_rows = [[
        Paragraph("Flight ID", tbl_hdr),
        Paragraph("True Class", tbl_hdr),
        Paragraph("gmm.pred(x)", tbl_hdr),
        Paragraph("log p(x)", tbl_hdr),
        Paragraph("P(Belong)", tbl_hdr),
        Paragraph("Conformal p", tbl_hdr),
        Paragraph("Decision", tbl_hdr),
    ]]
    for rec in metrics["sample_test_predictions"][:8]:
        dec = "Normal" if rec["belongs_to_gmm"] else "Anomaly"
        fl_rows.append([
            Paragraph(str(rec["flight_record"]), tbl_cell),
            Paragraph(rec["true_class"], tbl_cell),
            Paragraph(f"{rec['density_p_x']:.2e}", tbl_cell),
            Paragraph(f"{rec['log_p_x']:+.1f}", tbl_cell),
            Paragraph(f"{rec['p_belong_bayes']:.4f}", tbl_cell),
            Paragraph(f"{rec['p_belong_conformal']:.4f}", tbl_cell),
            Paragraph(dec, tbl_cell),
        ])
    t_fl = Table(fl_rows, colWidths=[1.35*inch, 1.00*inch, 1.15*inch, 0.90*inch, 0.95*inch, 1.00*inch, 1.00*inch])
    t_fl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565c0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef5fc")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(Spacer(1, 5))
    story.append(t_fl)

    doc.build(story, canvasmaker=ReportCanvas)
    print(f"Successfully generated visual summary PDF: {output_pdf}")


if __name__ == "__main__":
    out_pdf = Path(__file__).resolve().parent / "Output" / "NASA_DASHlink_GMM_Results_Report.pdf"
    build_results_pdf(out_pdf)
