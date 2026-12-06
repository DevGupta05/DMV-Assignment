"""
Build the hardcopy submission PDF (cover page + both topics + printed code).

Usage:
  python run_all.py --roll 2023IT1234
  python build_report.py --name "Your Name" --roll 2023IT1234 \
        --github https://github.com/<user>/<repo> --email you@iiitsonepat.ac.in
"""
import argparse, json, os, textwrap
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image,
                                Table, TableStyle, Preformatted, KeepTogether)
from reportlab.graphics.barcode import qr
from reportlab.graphics.shapes import Drawing

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="__________________")
ap.add_argument("--roll", default="__________________")
ap.add_argument("--email", default="")
ap.add_argument("--github", default="https://github.com/<your-username>/DMV-Assignment")
ap.add_argument("--out", default="DMV_Assignment_Report.pdf")
A = ap.parse_args()

MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
if os.path.exists(MONO):
    pdfmetrics.registerFont(TTFont("Mono", MONO))
    MONO_NAME = "Mono"
else:
    MONO_NAME = "Courier"

BLUE = colors.HexColor("#1f4e8c")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=BLUE, fontSize=16, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=BLUE, fontSize=12, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14, alignment=4)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8.5, leading=11, alignment=0)
CAP = ParagraphStyle("C", parent=SMALL, textColor=colors.HexColor("#555"), alignment=1)
CODE = ParagraphStyle("Code", fontName=MONO_NAME, fontSize=6.2, leading=7.4)
CODE_OUT = ParagraphStyle("Out", fontName=MONO_NAME, fontSize=6.6, leading=7.8)
CENTER = ParagraphStyle("Ctr", parent=BODY, alignment=1)


def P(t, s=BODY):
    return Paragraph(t, s)


def pct(x):
    return f"{100 * x:.1f}%"


def fig(path, caption, width=16.5 * cm):
    w, h = ImageReader(path).getSize()
    return KeepTogether([Image(path, width=width, height=width * h / w), P(caption, CAP), Spacer(1, 6)])


def wrap_code(text, width=118):
    out = []
    for line in text.expandtabs(4).splitlines():
        if len(line) <= width:
            out.append(line)
        else:
            indent = len(line) - len(line.lstrip())
            chunks = textwrap.wrap(line, width=width, subsequent_indent=" " * (indent + 4),
                                   break_long_words=True, break_on_hyphens=False)
            out.extend(chunks)
    return "\n".join(out)


def mono_block(path, style):
    return Preformatted(wrap_code(open(path, encoding="utf-8", errors="replace").read()), style)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#444"))
    canvas.drawString(2 * cm, 1.2 * cm, f"Data Analytics & Visualization - Mandatory Assignments | {A.name} ({A.roll})")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#999")); canvas.line(2 * cm, 1.6 * cm, A4[0] - 2 * cm, 1.6 * cm)
    canvas.restoreState()


def cover():
    s = []
    s += [Spacer(1, 1.2 * cm),
          P("<b>Indian Institute of Information Technology, Sonepat</b>", ParagraphStyle("t", parent=CENTER, fontSize=15)),
          P("Department of Information Technology", CENTER), Spacer(1, 1.2 * cm),
          P("<b>Experiments for Data Analytics and Visualization</b>", ParagraphStyle("t2", parent=CENTER, fontSize=17, textColor=BLUE)),
          Spacer(1, 4),
          P("<b>Mandatory Course Assignments (Hardcopy &amp; GitHub Submission)</b>", ParagraphStyle("t3", parent=CENTER, fontSize=12)),
          Spacer(1, 0.8 * cm),
          P("Topic 28: Conviction Rate in Rape and POCSO Act Cases<br/>"
            "Topic 29: Large Pendency of Court Cases Relating to Crime Against Women and Children", CENTER),
          Spacer(1, 1.0 * cm)]
    t = Table([["Student Name", A.name], ["University Roll No.", A.roll],
               ["Email", A.email or "__________________"], ["Faculty In-charge", "Dr. Mukesh Mann, Head, Dept. of IT"],
               ["Random seed used", "np.random.seed(ROLL_NO)  (see run_all.py)"]],
              colWidths=[5 * cm, 10 * cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.grey), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8eef7")),
                           ("FONTSIZE", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    s += [t, Spacer(1, 0.9 * cm), P("<b>GitHub Repository (verified during evaluation)</b>", CENTER),
          P(f'<font color="#1f4e8c"><u>{A.github}</u></font>', ParagraphStyle("u", parent=CENTER, fontSize=11)), Spacer(1, 6)]
    w = qr.QrCodeWidget(A.github)
    x0, y0, x1, y1 = w.getBounds()
    d = Drawing(4 * cm, 4 * cm, transform=[4 * cm / (x1 - x0), 0, 0, 4 * cm / (y1 - y0), 0, 0])
    d.add(w)
    qt = Table([[d]], colWidths=[17 * cm]); qt.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    s += [qt, Spacer(1, 1.2 * cm)]
    sig = Table([["Student signature: ______________", "Date of submission: ______________"]], colWidths=[8.5 * cm, 8.5 * cm])
    s += [sig, PageBreak()]
    return s


def contents():
    rows = [["Section", "Content"],
            ["Part A", "Topic 28 - problem formulation, data, methodology, console output, visualisations, findings"],
            ["Part B", "Topic 29 - problem formulation, data, methodology, console output, visualisations, findings"],
            ["Part C", "Limitations, reproducibility and academic-integrity note"],
            ["Appendix", "Printed Python source code (dmv_common.py, topic28_conviction_rate.py, topic29_case_pendency.py)"]]
    t = Table(rows, colWidths=[3 * cm, 14 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), .4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return [P("Contents", H1), t, Spacer(1, .5 * cm),
            P("Every chart, number and console listing in this report was produced by the code in the appendix and in the "
              f"GitHub repository ({A.github}). Re-running <font face='{MONO_NAME}'>python run_all.py --roll {A.roll}</font> "
              "regenerates all of them.", BODY), PageBreak()]


METHODS = [
    ["Analytics lifecycle & exploration", "Problem/hypotheses, universe & sample, CSV + nested JSON ingestion, veracity audit (missing %, duplicates, impossible values)", "Steps 0-2"],
    ["Missing values", "Mean / Median / kNN / Regression imputation benchmarked on 10% hidden values; best method chosen by RMSE", "Step 3"],
    ["Outliers", "Z-score (|z|&gt;3) and Tukey IQR fences; handled by winsorising", "Step 4"],
    ["Noise smoothing", "Equal-depth binning: by mean, median and boundaries", "Step 5"],
    ["Integration & redundancy", "Schema integration, entity and conflict resolution, deduplication; Pearson r and chi-square tests", "Steps 0, 6"],
    ["Dimensionality reduction", "PCA with scree plot / explained variance; Haar wavelet compression", "Step 7"],
    ["Numerosity reduction", "Parametric regression, k-Means centroids, stratified sampling", "Step 7"],
    ["Transformation", "Min-max, Z-score, robust and decimal scaling; decision-tree supervised discretisation", "Step 8"],
    ["OLAP data cube", "Roll-up, drill-down, slice, dice, pivot", "Step 9"],
    ["Leakage-free modelling", "scikit-learn Pipeline + ColumnTransformer; imputation and scaling fitted inside each CV fold; Logistic Regression and Random Forest", "Step 10"],
    ["Hypothesis testing", "One-way ANOVA; chi-square", "Steps 6, 11"],
    ["Visualisation & dashboard", "Histogram, ECDF, box, violin, heatmap, scree; six-panel executive dashboard following Tufte's principles", "Steps 12-13"],
]


def methods_table():
    rows = [["Course technique", "What was done", "Console step"]] + [[P(a, SMALL), P(b, SMALL), P(c, SMALL)] for a, b, c in METHODS]
    t = Table(rows, colWidths=[4 * cm, 10.2 * cm, 2.8 * cm], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), .4, colors.grey), ("FONTSIZE", (0, 0), (-1, 0), 9), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def topic28():
    d, m = "output/topic28", json.load(open("output/topic28/metrics.json"))
    s = [P("PART A - Topic 28", H1),
         P("<b>The Study of Conviction Rate in Rape and POCSO Act Cases: Identifying Gaps in Investigation &amp; Prosecution and Strategies to Increase Conviction Rate</b>", BODY),
         P("A.1 Problem formulation", H2),
         P("Low conviction rates in rape and POCSO cases point to weaknesses somewhere between FIR registration and judgment. "
           "This study uses case-level analytics to find which investigative and prosecutorial factors are statistically associated "
           "with conviction, so that improvements can be targeted.", BODY),
         P("<b>Universe:</b> all rape/POCSO cases whose trial concluded in 2018-2023 across 12 states. "
           f"<b>Sample:</b> {m['n']:,} trial-concluded cases (de-duplicated). <b>Target:</b> <i>convicted</i> (1 = conviction, 0 = acquittal/discharge).", BODY),
         P("<b>H1</b>: timely forensic/DNA evidence raises conviction probability. <b>H2</b>: hostile witnesses lower it. "
           "<b>H3</b>: mean trial duration differs across states (one-way ANOVA).", BODY),
         P("A.2 Data", H2),
         P("Source 1 (structured CSV): case records with victim age, FIR delay, medical examination within 24h, DNA collection, "
           "forensic-report delay, chargesheet time, trial duration, adjournments, hostile witness, victim counselling, special-court trial. "
           "Source 2 (semi-structured JSON): state infrastructure (FSL labs, special courts) with a deliberately stale duplicate entry "
           "resolved by keeping the latest reporting year. Data is <b>synthetic</b>, generated in Python with "
           "<font face='%s'>np.random.seed(ROLL_NO)</font>, with injected missing values, outliers, duplicates and one redundant column." % MONO_NAME, BODY),
         P("A.3 Methodology", H2), methods_table(), PageBreak(),
         P("A.4 Console output (complete)", H2), mono_block(f"{d}/console.txt", CODE_OUT), PageBreak(),
         P("A.5 Visualisations", H2),
         fig(f"{d}/01_hist_ecdf.png", "Figure A1. Histogram and ECDF of trial duration", 15 * cm),
         fig(f"{d}/02_box_violin.png", "Figure A2. Box and violin plots of trial duration by outcome", 15 * cm),
         fig(f"{d}/03_correlation.png", "Figure A3. Pearson correlation matrix", 10.5 * cm),
         fig(f"{d}/04_scree.png", "Figure A4. PCA scree plot", 9 * cm), PageBreak(),
         P("A.6 Executive dashboard", H2),
         fig(f"{d}/dashboard.png", "Figure A5. Executive analytics dashboard (Topic 28)", 17 * cm),
         P("A.7 Key findings", H2)]
    bullets = [
        f"Overall conviction rate in the sample is <b>{pct(m['rate'])}</b>.",
        f"<b>H1 supported:</b> conviction is {pct(m['dna_yes'])} when DNA was collected vs {pct(m['dna_no'])} when it was not; "
        f"{pct(m['med_yes'])} vs {pct(m['med_no'])} for medical examination within 24 hours; forensic reports delivered in under 20 days "
        f"convict {pct(m['fsl_fast'])} against {pct(m['fsl_slow'])} for delays above 80 days.",
        f"<b>H2 supported:</b> conviction falls to {pct(m['host_yes'])} when a witness turns hostile (vs {pct(m['host_no'])}).",
        f"Victim counselling is associated with {pct(m['couns_yes'])} vs {pct(m['couns_no'])} conviction.",
        f"State spread: {m['best_state']} highest ({pct(m['best_rate'])}), {m['worst_state']} lowest ({pct(m['worst_rate'])}).",
        f"<b>H3 supported:</b> one-way ANOVA F = {m['anova_F']:.2f}, p = {m['anova_p']:.2g}; mean trial duration differs across states.",
        f"Predictive models are modest (CV AUC: logistic {m['cv_lr']:.2f}, random forest {m['cv_rf']:.2f}; hold-out {m['holdout']:.2f}); "
        f"top numeric drivers: {', '.join(m['top'])}. Outcomes depend on factors not captured here.",
    ]
    s += [P("&bull; " + b, BODY) for b in bullets]
    s += [P("A.8 Strategies to increase conviction", H2)]
    recs = ["Mandate medical examination and evidence collection within 24 hours and track compliance by district.",
            "Set a forensic/DNA turnaround service-level target and monitor FSL backlog.",
            "Strengthen witness protection and early recording of statements to reduce hostile witnesses.",
            "Provide victim counselling and support-person services from FIR stage.",
            "Route cases to special courts and limit adjournments through case-flow management.",
            "Share state-level conviction dashboards for peer learning between best and worst performing states."]
    s += [P("&bull; " + r, BODY) for r in recs] + [PageBreak()]
    return s


def topic29():
    d, m = "output/topic29", json.load(open("output/topic29/metrics.json"))
    s = [P("PART B - Topic 29", H1),
         P("<b>Large Pendency of Court Cases Relating to Crime Against Women and Children: Identifying Systemic Gaps and Delays in Justice Delivery and its Impact on the Criminal Justice System</b>", BODY),
         P("B.1 Problem formulation", H2),
         P("Pendency delays justice, erodes witness cooperation and burdens courts. This study identifies the case-, court- and "
           "state-level factors associated with a case remaining pending for more than one year.", BODY),
         P(f"<b>Universe:</b> pending/disposed cases under crimes against women and children across 12 states. <b>Sample:</b> {m['n']:,} "
           "de-duplicated cases. <b>Target:</b> <i>long_pending</i> (1 if case age exceeds 365 days).", BODY),
         P("<b>H1</b>: judicial vacancy, caseload per judge, adjournments and pending forensic reports increase pendency risk. "
           "<b>H2</b>: mean case age differs across court types (one-way ANOVA). "
           "<b>Leakage control:</b> case age and filing year define the target, so they are excluded from model features.", BODY),
         P("B.2 Data", H2),
         P("Source 1 (CSV): case records (court type, crime category, stage, adjournments, witnesses, absconding accused, forensic report "
           "pending, caseload per judge, case age). Source 2 (nested JSON): state judiciary data (vacancy %, judges per million) with a "
           "stale duplicate resolved by latest-year-wins. Data is <b>synthetic</b>, seeded with the roll number, with injected missing values, "
           "outliers, duplicates and a redundant column (age in months).", BODY),
         P("B.3 Methodology", H2), methods_table(), PageBreak(),
         P("B.4 Console output (complete)", H2), mono_block(f"{d}/console.txt", CODE_OUT), PageBreak(),
         P("B.5 Visualisations", H2),
         fig(f"{d}/01_hist_ecdf.png", "Figure B1. Histogram and ECDF of case age", 15 * cm),
         fig(f"{d}/02_box_violin.png", "Figure B2. Box and violin plots of case age by pendency class", 15 * cm),
         fig(f"{d}/03_correlation.png", "Figure B3. Pearson correlation matrix", 10.5 * cm),
         fig(f"{d}/04_scree.png", "Figure B4. PCA scree plot", 9 * cm), PageBreak(),
         P("B.6 Executive dashboard", H2),
         fig(f"{d}/dashboard.png", "Figure B5. Executive analytics dashboard (Topic 29)", 17 * cm),
         P("B.7 Key findings", H2)]
    bullets = [
        f"<b>{pct(m['pct_long'])}</b> of sampled cases are older than one year.",
        f"Highest long-pendency share: {m['worst_state']} ({pct(m['worst_rate'])}); lowest: {m['best_state']} ({pct(m['best_rate'])}).",
        f"About {pct(m['evidence_share'])} of cases sit at the prosecution-evidence stage, the main bottleneck.",
        f"<b>H1 supported:</b> long pendency affects {pct(m['fsl_yes'])} of cases with a pending forensic report vs {pct(m['fsl_no'])} otherwise; "
        f"{pct(m['abs_yes'])} when the accused is absconding vs {pct(m['abs_no'])}; each adjournment adds roughly {m['slope']:.0f} days.",
        f"<b>H2 supported:</b> ANOVA F = {m['anova_F']:.1f}, p = {m['anova_p']:.2g}. Median case age is {m['med_fast']:.0f} days in Fast Track "
        f"Special Courts vs {m['med_sessions']:.0f} days in Sessions Courts.",
        f"Models identify long-pending cases with CV AUC {m['cv_lr']:.2f} (logistic) / {m['cv_rf']:.2f} (random forest); hold-out {m['holdout']:.2f}. "
        f"Top drivers: {', '.join(m['top'])}.",
    ]
    s += [P("&bull; " + b, BODY) for b in bullets]
    s += [P("B.8 Recommendations", H2)]
    recs = ["Fill judicial vacancies in high-pendency states and rebalance caseload per judge.",
            "Cap adjournments and enforce day-to-day trial for evidence-stage cases.",
            "Set a deadline and escalation process for forensic reports.",
            "Strengthen coordination to trace and produce absconding accused promptly.",
            "Expand Fast Track / special courts for high-pendency case categories.",
            "Publish a state-wise pendency dashboard with age-band alerts for cases older than 365 days."]
    s += [P("&bull; " + r, BODY) for r in recs] + [PageBreak()]
    return s


def closing():
    return [P("PART C - Limitations, Reproducibility and Integrity", H1),
            P("<b>Synthetic data.</b> The datasets are generated by the code in this submission, seeded with the roll number, as permitted "
              "by the assignment. Relationships reported above reflect the generative assumptions and demonstrate the analytics workflow; "
              "they are not empirical claims about Indian courts. Replacing <font face='%s'>make_cases()</font> with NCRB, NJDG or data.gov.in "
              "tables (same column names) reruns the full pipeline on real data." % MONO_NAME, BODY),
            P("<b>Leakage control.</b> All model preprocessing (imputation, scaling, encoding) is fitted inside cross-validation folds through "
              "scikit-learn pipelines. The globally cleaned data frame is used only for descriptive statistics and charts.", BODY),
            P("<b>Reproducibility.</b> <font face='%s'>pip install -r requirements.txt</font>, then <font face='%s'>python run_all.py --roll &lt;ROLL&gt;</font>, "
              "then <font face='%s'>python build_report.py ...</font>." % (MONO_NAME, MONO_NAME, MONO_NAME), BODY),
            PageBreak()]


def appendix():
    s = [P("APPENDIX - Printed Python Source Code", H1)]
    for f in ["dmv_common.py", "topic28_conviction_rate.py", "topic29_case_pendency.py", "run_all.py"]:
        s += [P(f, H2), mono_block(f, CODE), PageBreak()]
    return s[:-1]


story = cover() + contents() + topic28() + topic29() + closing() + appendix()
SimpleDocTemplate(A.out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2.2 * cm,
                  title="DMV Mandatory Assignments - Topics 28 & 29", author=A.name).build(
    story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("Wrote", A.out)
