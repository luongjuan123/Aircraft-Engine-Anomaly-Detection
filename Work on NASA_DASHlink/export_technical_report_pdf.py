#!/usr/bin/env python3
"""
Export the formal Technical Report PDF for the 105-Feature exact unmodified
`GaussianMixtures` model trained on all 105 preprocessed features from preprocess.py.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from preprocess import CLASS_NAMES


def scaled_image(path: Path, width: float, max_height: float | None = None, hAlign: str = "LEFT") -> Image:
    """Create a ReportLab Image preserving exact aspect ratio."""
    iw, ih = ImageReader(str(path)).getSize()
    w = width
    h = w * (ih / float(iw))
    if max_height is not None and h > max_height:
        h = max_height
        w = h * (iw / float(ih))
    img = Image(str(path), width=w, height=h)
    img.hAlign = hAlign
    return img


class TechnicalReportCanvas(canvas.Canvas):
    """Custom canvas with running headers and Page X of Y footers."""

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
        self.setFillColor(colors.HexColor("#555555"))
        self.setStrokeColor(colors.HexColor("#D0D7DE"))
        self.setLineWidth(0.6)
        if self._pageNumber > 1:
            self.drawString(40, letter[1] - 28, "TECHNICAL REPORT — 105-FEATURE EXACT GAUSSIAN MIXTURES")
            self.drawRightString(letter[0] - 40, letter[1] - 28, "NASA DASHlink Project 85")
            self.line(40, letter[1] - 33, letter[0] - 40, letter[1] - 33)
        self.line(40, 36, letter[0] - 40, 36)
        self.drawString(40, 23, "BAe 146 / Avro RJ85 | Unmodified gmm.py | 105 Preprocessed Flight Features (preprocess.py)")
        self.drawRightString(letter[0] - 40, 23, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def _styled_table(rows, col_widths, header_bg="#154360", stripe_bg="#F2F6FA", pad_v=3.5):
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(stripe_bg)]),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    return tbl


def export_technical_report(output_pdf: Path) -> None:
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "Output"
    figs_dir = out_dir / "report_figs"

    with open(out_dir / "gmm_metrics.json", "r") as f:
        metrics = json.load(f)

    fig1_path = figs_dir / "fig1_single_gmm.png"
    fig2_path = figs_dir / "fig2_single_tails.png"
    fig3_path = out_dir / "gmm_diagnostics.png"
    fig4_path = out_dir / "pca_gmm_test_contours.png"
    fig5_path = figs_dir / "fig5_attr_case.png"
    epoch_path = out_dir / "gmm_epoch_loss.png"

    for p in [fig1_path, fig2_path, fig3_path, fig4_path, fig5_path, epoch_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required report figure: {p}")

    ev = metrics["heldout_ll_evaluation"]
    sw = metrics["k_selection"]
    k_str = ",".join(str(r["k"]) for r in sw)
    thr = metrics["thresholds"]
    te = metrics["test_evaluation"]
    ap = te["at_primary"]
    dr = metrics["drift"]
    cfg = metrics["config"]

    usable_w = letter[0] - 80
    doc = SimpleDocTemplate(str(output_pdf), pagesize=letter, leftMargin=40, rightMargin=40, topMargin=42, bottomMargin=44)
    bs = getSampleStyleSheet()

    kicker_st = ParagraphStyle("Kicker", parent=bs["Normal"], fontName="Helvetica-Bold", fontSize=8.0, leading=10.5, textColor=colors.HexColor("#1B4F72"), spaceAfter=2)
    title_st = ParagraphStyle("TitleM", parent=bs["Normal"], fontName="Helvetica-Bold", fontSize=16.0, leading=19.8, textColor=colors.HexColor("#0F172A"), spaceAfter=3)
    sub_st = ParagraphStyle("SubM", parent=bs["Normal"], fontName="Helvetica", fontSize=9.6, leading=12.8, textColor=colors.HexColor("#475569"), spaceAfter=6)
    h1_st = ParagraphStyle("H1", parent=bs["Normal"], fontName="Helvetica-Bold", fontSize=11.5, leading=14.8, textColor=colors.HexColor("#154360"), spaceBefore=7, spaceAfter=3.5, keepWithNext=True)
    body_st = ParagraphStyle("Body", parent=bs["Normal"], fontName="Helvetica", fontSize=9.0, leading=12.8, textColor=colors.HexColor("#1E293B"), spaceAfter=4.2, alignment=4)
    bullet_st = ParagraphStyle("Bullet", parent=body_st, leftIndent=13, firstLineIndent=-8, spaceAfter=2.8, alignment=0)
    eq_st = ParagraphStyle("Eq", parent=bs["Normal"], fontName="Courier-Bold", fontSize=8.3, leading=12.0, textColor=colors.HexColor("#0F172A"), leftIndent=12, spaceBefore=2, spaceAfter=4.5)
    cap_st = ParagraphStyle("Cap", parent=bs["Normal"], fontName="Helvetica", fontSize=7.9, leading=10.6, textColor=colors.HexColor("#475569"), spaceBefore=2.5, spaceAfter=5)
    kpi_lbl = ParagraphStyle("KL", parent=bs["Normal"], fontName="Helvetica-Bold", fontSize=6.8, leading=9.0, alignment=1, textColor=colors.HexColor("#475569"))
    kpi_val = ParagraphStyle("KV", parent=bs["Normal"], fontName="Helvetica-Bold", fontSize=9.2, leading=12.0, alignment=1, textColor=colors.HexColor("#1565c0"))
    tbl_hdr = ParagraphStyle("TH", parent=bs["Normal"], fontName="Helvetica-Bold", fontSize=7.4, leading=9.4, textColor=colors.white)
    tbl_cell = ParagraphStyle("TC", parent=bs["Normal"], fontName="Helvetica", fontSize=7.4, leading=9.4, textColor=colors.HexColor("#1E293B"))

    story = []

    story.append(Paragraph("TECHNICAL REPORT — 105-FEATURE EXACT GAUSSIAN MIXTURES", kicker_st))
    story.append(Paragraph("Flight-Level Anomaly Detection via Density Thresholding p(x) <= tau on 105 Features", title_st))
    story.append(Paragraph("NASA DASHlink Project 85 | BAe 146 / Avro RJ85 | Unmodified User gmm.py", sub_st))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#154360"), spaceAfter=7))

    meta_rows = [
        [
            Paragraph(f"<b>Training Data:</b> {cfg['n_train_fit']:,} healthy flights (98% Mahalanobis core of {cfg['n_train_healthy_total']:,})", tbl_cell),
            Paragraph(f"<b>Report Date:</b> {datetime.now().strftime('%B %d, %Y')}", tbl_cell),
        ],
        [
            Paragraph(f"<b>Exact Model:</b> <font name='Courier'>GaussianMixtures(k*={ev['k']})</font> in 105D", tbl_cell),
            Paragraph("<b>Held-Out Splits:</b> Dev 19,968 flights | Test 9,984 flights", tbl_cell),
        ],
        [
            Paragraph(f"<b>Anomaly Rule:</b> <font name='Courier'>p(x)=gmm.pred(x) <= {metrics['primary_tau']:.2e}</font> ({metrics['primary_threshold_name']})", tbl_cell),
            Paragraph(f"<b>Hyperparameters:</b> seed={cfg['seed']}, reg_cov={cfg['reg_cov']:.1f}, max_iter={cfg['max_iter']}", tbl_cell),
        ],
    ]
    story.append(_styled_table(meta_rows, [usable_w * 0.56, usable_w * 0.44], header_bg="#F8FAFC", pad_v=3.8))
    story.append(Spacer(1, 6))

    kpi_rows = [
        [
            Paragraph("MODEL (105D)", kpi_lbl),
            Paragraph("TEST ROC-AUC", kpi_lbl),
            Paragraph("NOMINAL SPEC.", kpi_lbl),
            Paragraph("PATH HIGH AUC", kpi_lbl),
            Paragraph("FLAPS LATE AUC", kpi_lbl),
            Paragraph("GAP (TR->TE)", kpi_lbl),
        ],
        [
            Paragraph(f"k*={ev['k']}, D=105", kpi_val),
            Paragraph(f"{te['roc_auc']:.4f}", kpi_val),
            Paragraph(f"{ap['specificity']*100:.2f}%", kpi_val),
            Paragraph(f"{te['per_class']['Path High']['roc_auc_vs_nominal']:.4f}", kpi_val),
            Paragraph(f"{te['per_class']['Flaps Late']['roc_auc_vs_nominal']:.4f}", kpi_val),
            Paragraph(f"{ev['gap_train_test']:+.2f}", kpi_val),
        ],
    ]
    story.append(_styled_table(kpi_rows, [usable_w / 6.0] * 6, header_bg="#EFF6FF", pad_v=4.2))
    story.append(Spacer(1, 5))

    story.append(Paragraph("1. Executive Summary", h1_st))
    story.append(
        Paragraph(
            f"This report evaluates the single density model requested for NASA DASHlink anomaly detection: fitting the user's exact unmodified <font name='Courier'>GaussianMixtures</font> class (<font name='Courier'>gmm.py</font>) directly to all <b>105 preprocessed flight features</b> (<font name='Courier'>tabular/X_healthy</font> &amp; <font name='Courier'>tabular/X</font> from <font name='Courier'>preprocess.py</font>). Because <font name='Courier'>gmm.py</font> evaluates <font name='Courier'>multivariate_normal.pdf</font> directly in raw float64 space inside <font name='Courier'>e_step</font>, trimming only the top 2% extreme healthy tails ({cfg['n_trimmed_train']:,} of {cfg['n_train_healthy_total']:,} healthy training flights) and setting <font name='Courier'>reg_cov={cfg['reg_cov']:.1f}</font> keeps EM numerically exact without modifying <font name='Courier'>gmm.py</font>.",
            body_st,
        )
    )
    story.append(
        Paragraph(
            f"Across all <b>9,984 unseen Test flights</b>, <font name='Courier'>GaussianMixtures(k*={ev['k']})</font> generalizes tightly (Gap = <b>{ev['gap_train_test']:+.2f}</b>, PSI = <b>{dr['psi_dev_to_test_nominal']:.4f}</b>) with <b>ROC-AUC = {te['roc_auc']:.4f}</b> (using raw <font name='Courier'>gmm.pred(x)</font> directly: {te['roc_auc_density']:.4f}), achieving <b>{te['per_class']['Path High']['roc_auc_vs_nominal']:.4f}</b> AUC on Path High and <b>{te['per_class']['Flaps Late']['roc_auc_vs_nominal']:.4f}</b> on Flaps Late. Applying the unsupervised healthy tail gate <font name='Courier'>p(x) <= {metrics['primary_tau']:.2e}</font> (<font name='Courier'>{metrics['primary_threshold_name']}</font>) limits Nominal false alarms cleanly to <b>{ap['nominal_fpr']*100:.2f}%</b> ({ap['flagged_count']:,}/9,984 total flagged = {ap['flagged_fraction']*100:.2f}%).",
            body_st,
        )
    )

    story.append(Paragraph("2. 105-Feature Representation & Density Thresholding p(x) <= tau", h1_st))
    story.append(Paragraph("\u2022 <b>Features (105D per flight):</b> mean, std, min, max, and linear slope across all 20 continuous sensors (100 features) plus 5 engineered domain metrics (<font name='Courier'>glideslope_rms, localizer_rms, airspeed_delta, flap_deploy_time_frac, core_speed_range</font>), standardized against healthy flights in <font name='Courier'>preprocess.py</font>.", bullet_st))
    story.append(Paragraph(f"\u2022 <b>Why 105D p(x) is O(10^-24):</b> Continuous Gaussian normalization in 105 dimensions includes <font name='Courier'>(2*pi)^(-105/2) ~ 1.6e-42</font>, placing median healthy flights at <font name='Courier'>p(x) ~ {te['per_class']['Nominal']['median_density_p_x']:.1e}</font> and abnormal flights 20+ orders of magnitude lower. Setting a raw heuristic like <font name='Courier'>p(x) <= 1e-4</font> in 105D would flag every point; calibrating <font name='Courier'>tau</font> to the 5% / 2% / 1% healthy quantile controls false alarms directly.", bullet_st))
    story.append(Paragraph(f"If gmm.pred(x) <= tau (e.g., tau_p05 = {thr['tau_p05']:.2e} or tau_p02 = {thr['tau_p02']:.2e}): Mark Anomaly; else Normal", eq_st))
    story.append(
        KeepTogether([
            scaled_image(fig1_path, width=usable_w, max_height=2.55 * inch),
            Paragraph("<b>Figure 1.</b> Approach physical envelopes grouped by 105D gmm.pred(x), flagged fractions per class, and Train->Dev0->Test0 log-density stability.", cap_st),
        ])
    )

    story.append(PageBreak())
    story.append(Paragraph("3. Model Selection, EM Epoch Convergence & Threshold Operating Points", h1_st))
    sw_rows = [[
        Paragraph("k", tbl_hdr),
        Paragraph("Train LL", tbl_hdr),
        Paragraph("Dev0 LL (\u00b1SE)", tbl_hdr),
        Paragraph("Gap (Tr->Dv)", tbl_hdr),
        Paragraph("Dev AUC", tbl_hdr),
        Paragraph("Dev PR", tbl_hdr),
        Paragraph("Status", tbl_hdr),
    ]]
    for r in sw:
        k_val = int(r["k"])
        st = "<b>SELECTED (k*)</b>" if k_val == ev["k"] else "Candidate"
        sw_rows.append([
            Paragraph(str(k_val), tbl_cell),
            Paragraph(f"{r['train_mean_ll']:+.2f}", tbl_cell),
            Paragraph(f"{r['dev_nom_mean_ll']:+.2f} (\u00b1{r['dev_nom_ll_se']:.2f})", tbl_cell),
            Paragraph(f"{r['gap_train_dev']:+.2f}", tbl_cell),
            Paragraph(f"{r['dev_roc_auc_density']:.4f}", tbl_cell),
            Paragraph(f"{r['dev_pr_auc']:.4f}", tbl_cell),
            Paragraph(st, tbl_cell),
        ])
    story.append(_styled_table(sw_rows, [0.40*inch, 0.90*inch, 1.50*inch, 1.00*inch, 1.00*inch, 1.00*inch, 1.55*inch], pad_v=3.5))
    story.append(Spacer(1, 5))

    thr_rows = [[
        Paragraph("Threshold", tbl_hdr),
        Paragraph("Cutoff tau on p(x)", tbl_hdr),
        Paragraph("Test Flagged", tbl_hdr),
        Paragraph("Nominal FPR", tbl_hdr),
        Paragraph("Specificity", tbl_hdr),
        Paragraph("Precision", tbl_hdr),
        Paragraph("Recall", tbl_hdr),
        Paragraph("F1", tbl_hdr),
    ]]
    for tname in ["tau_p01", "tau_p02", "tau_p05", "tau_f1"]:
        tr_m = te["thresholds_comparison"][tname]
        lbl = f"<b>{tname}*</b>" if tname == metrics["primary_threshold_name"] else tname
        thr_rows.append([
            Paragraph(lbl, tbl_cell),
            Paragraph(f"{tr_m['tau_p_x']:.2e}", tbl_cell),
            Paragraph(f"{tr_m['flagged_count']:,} ({tr_m['flagged_fraction']*100:.1f}%)", tbl_cell),
            Paragraph(f"{tr_m['nominal_fpr']*100:.2f}%", tbl_cell),
            Paragraph(f"{tr_m['specificity']*100:.2f}%", tbl_cell),
            Paragraph(f"{tr_m['precision']*100:.1f}%", tbl_cell),
            Paragraph(f"{tr_m['recall']*100:.1f}%", tbl_cell),
            Paragraph(f"{tr_m['f1']:.3f}", tbl_cell),
        ])
    story.append(_styled_table(thr_rows, [0.85*inch, 1.05*inch, 1.15*inch, 0.90*inch, 0.90*inch, 0.85*inch, 0.85*inch, 0.80*inch], pad_v=3.3))
    story.append(Spacer(1, 5))

    story.append(
        KeepTogether([
            scaled_image(epoch_path, width=usable_w * 0.68, max_height=2.25 * inch, hAlign="CENTER"),
            Paragraph(f"<b>Figure 2a.</b> Train and Dev loss vs. EM epoch for k*={ev['k']}.", cap_st),
        ])
    )
    story.append(
        KeepTogether([
            scaled_image(fig2_path, width=usable_w, max_height=1.75 * inch, hAlign="CENTER"),
            Paragraph(f"<b>Figure 2b.</b> Generalization gap across k=[{k_str}], held-out Test detection summary, and per-class AUC/recall.", cap_st),
        ])
    )
    story.append(PageBreak())
    story.append(Paragraph(f"4. Full Evaluation Dashboard, 2D PCA & Feature Attributions (k*={ev['k']})", h1_st))
    story.append(
        KeepTogether([
            scaled_image(fig3_path, width=usable_w, max_height=3.85 * inch, hAlign="CENTER"),
            Paragraph(f"<b>Figure 3.</b> Held-out LL curve, Test log10 gmm.pred(x) histogram with thresholds, per-class ROC curves, and sorted component weights (k*={ev['k']}).", cap_st),
        ])
    )
    story.append(
        KeepTogether([
            scaled_image(fig4_path, width=usable_w * 0.56, max_height=3.35 * inch, hAlign="CENTER"),
            Paragraph(f"<b>Figure 4.</b> All 9,984 Test flights in 105D Train-fit 2D PCA with exact projected marginal contours of GMM (k*={ev['k']}). Flagged: {ap['flagged_count']:,} anomalies ({ap['flagged_fraction']*100:.2f}%) at tau_p05={thr['tau_p05']:.2e}.", cap_st),
        ])
    )
    story.append(PageBreak())
    story.append(Paragraph("5. Top Deviating 105D Features & Sample Flight Predictions", h1_st))
    story.append(
        KeepTogether([
            scaled_image(fig5_path, width=usable_w, max_height=2.2 * inch),
            Paragraph("<b>Figure 5.</b> Left: Dominant 105D features (mean |z|) on flagged flights. Right: Class distributions of log10 gmm.pred(x) relative to thresholds.", cap_st),
        ])
    )

    top_rows = [[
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
        top_rows.append([
            Paragraph(str(rec["flight_record"]), tbl_cell),
            Paragraph(rec["true_class"], tbl_cell),
            Paragraph(f"{rec['density_p_x']:.2e}", tbl_cell),
            Paragraph(f"{rec['log_p_x']:+.1f}", tbl_cell),
            Paragraph(f"{rec['p_belong_bayes']:.4f}", tbl_cell),
            Paragraph(f"{rec['p_belong_conformal']:.4f}", tbl_cell),
            Paragraph(dec, tbl_cell),
        ])
    story.append(_styled_table(top_rows, [1.30*inch, 1.00*inch, 1.15*inch, 0.90*inch, 0.95*inch, 1.00*inch, 1.05*inch], pad_v=3.0))

    ep_hist = metrics.get("epoch_history", [])
    if ep_hist:
        story.append(Spacer(1, 8))
        story.append(Paragraph(f"6. EM Epoch Convergence Checkpoints (k*={ev['k']})", h1_st))
        ckpt_epochs = {0, 1, 5, 10, 15, 20, 25, len(ep_hist) - 1}
        ep_rows = [[
            Paragraph("EM Epoch", tbl_hdr),
            Paragraph("Train Fit NLL", tbl_hdr),
            Paragraph("Dev0 NLL", tbl_hdr),
            Paragraph("Gap (Dev0 - Tr)", tbl_hdr),
            Paragraph("Step |Delta NLL|", tbl_hdr),
        ]]
        for r in ep_hist:
            if r["epoch"] in ckpt_epochs:
                d_str = "-" if r["delta_nll"] is None else f"{r['delta_nll']:.4f}"
                ep_rows.append([
                    Paragraph(f"Epoch {r['epoch']}", tbl_cell),
                    Paragraph(f"{r['train_nll']:.3f}", tbl_cell),
                    Paragraph(f"{r['dev_nom_nll']:.3f}", tbl_cell),
                    Paragraph(f"{r['dev_nom_nll'] - r['train_nll']:+.3f}", tbl_cell),
                    Paragraph(d_str, tbl_cell),
                ])
        story.append(_styled_table(ep_rows, [1.20*inch, 1.45*inch, 1.45*inch, 1.65*inch, 1.60*inch], pad_v=3.2))

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, canvasmaker=TechnicalReportCanvas)
    print(f"Exported Technical Report PDF: {output_pdf}")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "Output" / "NASA_DASHlink_GMM_Technical_Report.pdf"
    export_technical_report(out)
