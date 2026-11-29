"""
make_report.py
--------------
Builds report/Capstone_Report.pdf from the real outputs in results/ (metrics.json,
figures, console output).  All numbers in the report are read from those files, so
re-running train.py and then this script keeps the report consistent.

Usage:
    python src/make_report.py --name "Your Name" --roll "Your Roll No" \
        --program "B.Tech (CSE)" --institute "Your Institute"
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "Capstone_Report.pdf"

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="[Your Name]")
ap.add_argument("--roll", default="[Your Roll No.]")
ap.add_argument("--program", default="[Programme / Semester]")
ap.add_argument("--institute", default="[Institute Name]")
args = ap.parse_args()

M = json.loads((RES / "metrics.json").read_text())
ds, mods, best = M["dataset"], M["models"], M["best_model"]
cm = M["best_confusion_matrix"]
bm = mods[best]

# ------------------------------------------------------------ error analysis
wrong = pd.read_csv(RES / "misclassified_examples.csv")
fp = wrong[(wrong.true == 0) & (wrong.pred == 1)]
fn = wrong[(wrong.true == 1) & (wrong.pred == 0)]
KW = ["login", "signin", "verify", "update", "secure", "account", "confirm", "banking",
      "password", "suspend", "wallet", "validate", "billing", "recover", "unlock"]
fp_kw = int(fp.url.str.lower().apply(lambda u: any(k in u for k in KW)).sum())
fn_https = int(fn.url.str.startswith("https").sum())
fn_short = int((fn.url.str.len() < 45).sum())

# ------------------------------------------------------------------- styles
ss = getSampleStyleSheet()
BLUE = colors.HexColor("#1f4e79")
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=10.2,
                      leading=14.5, alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15,
                    textColor=BLUE, spaceBefore=14, spaceAfter=7, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
                    textColor=BLUE, spaceBefore=9, spaceAfter=4, keepWithNext=1)
cap = ParagraphStyle("cap", parent=body, fontSize=8.8, leading=11, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"), spaceAfter=10)
code = ParagraphStyle("code", fontName="Courier", fontSize=7.6, leading=9.6,
                      backColor=colors.HexColor("#f3f5f8"), borderPadding=5,
                      leftIndent=4, rightIndent=4, spaceAfter=10)
cell = ParagraphStyle("cell", parent=body, fontSize=8.8, leading=11, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=3)


def P(t, s=body): return Paragraph(t, s)
def B(items): return [Paragraph(t, bullet, bulletText="-") for t in items]


def table(rows, widths, header=True, font=8.8):
    data = [[Paragraph(str(c), cellb if (header and i == 0) else cell) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c0cc")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f2"))]
    t.setStyle(TableStyle(st))
    return t


def fig(name, width, caption):
    from PIL import Image as PILImage
    w, h = PILImage.open(RES / name).size
    return [Image(str(RES / name), width=width, height=width * h / w), P(caption, cap)]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(0.8 * inch, 0.5 * inch, "Capstone Project Report - AI in Cyber Security")
    canvas.drawRightString(A4[0] - 0.8 * inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


S = []   # story

# ------------------------------------------------------------------ cover page
S += [Spacer(1, 1.2 * inch),
      P("CAPSTONE PROJECT REPORT", ParagraphStyle("c0", parent=body, fontSize=12, alignment=TA_CENTER,
                                                  textColor=colors.HexColor("#666666"))),
      Spacer(1, 10),
      P("Phishing URL Detection using Machine Learning",
        ParagraphStyle("c1", parent=h1, fontSize=24, leading=30, alignment=TA_CENTER, spaceAfter=8)),
      P("Course: AI in Cyber Security", ParagraphStyle("c2", parent=body, fontSize=13, alignment=TA_CENTER)),
      Spacer(1, 0.7 * inch),
      table([["Submitted by", args.name], ["Roll number", args.roll],
             ["Programme", args.program], ["Institute", args.institute],
             ["Submitted to", "Course Coordinator, AI in Cyber Security"],
             ["Submission date", "30 November 2026"]],
            [1.7 * inch, 4.3 * inch], header=False),
      Spacer(1, 0.6 * inch),
      P("Repository: GitHub (same repository as Assignments 1-5)",
        ParagraphStyle("c3", parent=body, alignment=TA_CENTER, textColor=colors.HexColor("#555555"))),
      PageBreak()]

# --------------------------------------------------------------------- abstract
S += [P("Abstract", h1),
      P("Phishing is one of the most common cyber attacks: a fraudulent link imitates a trusted "
        "website to steal passwords, banking details or personal data. Blacklists cannot keep up "
        "with the thousands of new phishing URLs created every day. This project builds a "
        "machine-learning classifier that decides whether a URL is <b>legitimate</b> or "
        "<b>phishing</b> using only the text of the URL itself, so the decision is instant and "
        "needs no web request. "
        f"{ds['n_features']} lexical and host-based features are extracted from every URL, and four "
        "classifiers (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) are "
        f"trained on {ds['train_size']} URLs and evaluated on {ds['test_size']} unseen URLs. The best "
        f"model, <b>{best}</b>, reaches an accuracy of <b>{bm['accuracy']:.2%}</b>, an F1-score of "
        f"<b>{bm['f1']:.2%}</b> and a ROC-AUC of <b>{bm['roc_auc']:.3f}</b>. "
        "<b>Important:</b> because the lab environment had no internet access, the experiments use a "
        "synthetic, rule-based URL dataset (described in Section 5). The pipeline accepts any real "
        "dataset in the same format, but the figures reported here must not be read as performance "
        "on real-world traffic.")]

# --------------------------------------------------------------- 1 introduction
S += [P("1. Introduction and Problem Statement", h1),
      P("Phishing attacks trick users into visiting a counterfeit page that looks like a bank, "
        "payment service or social network. The attacker's main tool is the URL: it can hide a "
        "brand name in a sub-domain (<font face='Courier'>paypal.secure-login.xyz</font>), use a "
        "raw IP address, insert an '@' symbol, copy a brand with a tiny typo "
        "(<font face='Courier'>paypa1.com</font>), or add urgency words such as "
        "<i>verify</i> and <i>suspend</i>. Traditional blacklists only block URLs that were already "
        "reported, so brand-new phishing links are missed. Machine learning can generalise from the "
        "patterns of known malicious URLs and flag unseen ones."),
      P("<b>Problem statement:</b> Given only a URL string, automatically classify it as legitimate "
        "or phishing with high accuracy, a low false-alarm rate and negligible response time."),
      P("2. Objectives", h1)]
S += B(["Study the lexical characteristics that distinguish phishing URLs from legitimate ones.",
        f"Design a feature-extraction module that converts a URL into {ds['n_features']} numeric features without any network access.",
        "Train and compare several machine-learning classifiers using a proper train/test split and cross-validation.",
        "Evaluate with accuracy, precision, recall, F1-score, ROC-AUC and a confusion matrix, and analyse the errors.",
        "Deliver a reusable command-line tool that scores any URL."])

# ------------------------------------------------------------ 3 proposed solution
S += [P("3. Proposed Solution", h1),
      P("The solution is a supervised-learning pipeline. A URL is parsed into its components "
        "(scheme, host, path, query), converted into a numeric feature vector, and passed to a "
        "classifier that outputs the probability of phishing. A threshold of 0.5 gives the final label.")]
flow = ["URL input", f"Feature extraction ({ds['n_features']} features)", "Stratified 80/20 split",
        "Train 4 models + 5-fold CV", f"Select best by F1 ({best})", "Saved model + predict.py"]
cells, widths = [], []
for i, t in enumerate(flow):
    cells.append(Paragraph(t, ParagraphStyle("f", parent=cell, alignment=TA_CENTER, fontSize=7.6, leading=9.4)))
    widths.append(0.98 * inch)
    if i < len(flow) - 1:
        cells.append(Paragraph("&gt;", ParagraphStyle("a", parent=cell, alignment=TA_CENTER, fontName="Helvetica-Bold")))
        widths.append(0.22 * inch)
ft = Table([cells], colWidths=widths)
sty = [("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
for i in range(0, len(cells), 2):
    sty += [("BOX", (i, 0), (i, 0), 0.8, BLUE), ("BACKGROUND", (i, 0), (i, 0), colors.HexColor("#eaf1f9")),
            ("TOPPADDING", (i, 0), (i, 0), 8), ("BOTTOMPADDING", (i, 0), (i, 0), 8)]
ft.setStyle(TableStyle(sty))
S += [ft, P("Figure 1: System pipeline.", cap)]

# ------------------------------------------------------------ 4 technologies
S += [P("4. Technologies Used", h1),
      table([["Component", "Technology", "Purpose"],
             ["Language", "Python 3", "All code"],
             ["ML library", "scikit-learn", "Models, cross-validation, metrics"],
             ["Data handling", "pandas, NumPy", "Dataset and feature tables"],
             ["Visualisation", "Matplotlib", "Charts and figures"],
             ["Model storage", "joblib", "Saving / loading the trained model"],
             ["Report", "ReportLab", "Generating this PDF"],
             ["Version control", "Git / GitHub", "Submission and documentation"]],
            [1.4 * inch, 1.7 * inch, 3.7 * inch])]

# ------------------------------------------------------------------ 5 dataset
S += [P("5. Dataset", h1),
      P(f"The dataset (<font face='Courier'>data/urls.csv</font>) contains <b>{ds['total']}</b> URLs: "
        f"<b>{ds['legitimate']}</b> legitimate (label 0) and <b>{ds['phishing']}</b> phishing (label 1)."),
      P("<b>Origin and limitation.</b> The URLs are <b>synthetically generated</b> by "
        "<font face='Courier'>src/generate_dataset.py</font> because public sources "
        "(for example PhishTank or Kaggle phishing-URL collections) could not be downloaded without "
        "internet access. The generator follows patterns commonly described in the literature: IP-address "
        "hosts, '@' in the URL, brand names inside sub-domains, suspicious top-level domains, many hyphens, "
        "urgency keywords, URL shorteners and typosquatting. To keep the task realistic, the two classes "
        "deliberately overlap: some legitimate pages contain words like <i>login</i> or <i>account</i> in "
        "the path, and some phishing URLs are short, plain and use HTTPS. Even so, a synthetic set is far "
        "cleaner than real traffic, so the reported scores are optimistic. Replacing the CSV with a real "
        "dataset requires no code change."),
      *fig("01_class_distribution.png", 3.0 * inch, "Figure 2: Class distribution (balanced).")]

# ------------------------------------------------------- 6 feature engineering
S += [P("6. Feature Engineering", h1),
      P(f"Each URL is converted into {ds['n_features']} numeric features by "
        "<font face='Courier'>src/features.py</font>. No DNS, WHOIS or page content is needed.")]
S += [table([["Group", "Features", "Why it helps"],
             ["Length", "url / host / path / query length, longest token", "Phishing URLs are often long or padded with random strings"],
             ["Character counts", "dots, hyphens, digits, digit ratio, special characters, uppercase ratio, entropy", "Obfuscated or machine-generated URLs look random"],
             ["Host structure", "IP host, number of sub-domains, port, '@' symbol, '//' in path", "Attackers hide the real host with extra labels or user-info tricks"],
             ["Protocol / TLD", "HTTPS flag, suspicious TLD, URL shortener", "Cheap TLDs and shorteners are over-represented in phishing"],
             ["Keywords / brands", "count of words such as login, verify, secure; brand in host / path; brand not in registered domain", "Imitation of well-known brands and urgency wording"]],
            [1.2 * inch, 2.9 * inch, 2.7 * inch])]
S += [Spacer(1, 6), Preformatted(
    "# Example: brand name in the host but the registered domain is a different one\n"
    "brand_in_reg = any(b == reg_domain.split('.')[0] for b in BRAND_NAMES)\n"
    "brand_not_in_domain = int(brand_in_host and not brand_in_reg)\n"
    "# paypal.secure-login.xyz -> 1      paypal.com -> 0", code)]

# ---------------------------------------------------------- 7 implementation
S += [P("7. Implementation Details", h1),
      P("<b>Project structure</b>"),
      Preformatted("capstone-phishing-url-detection/\n"
                   "  data/urls.csv                 labelled URLs (url,label)\n"
                   "  src/generate_dataset.py       builds the synthetic dataset\n"
                   "  src/features.py               URL -> feature vector\n"
                   "  src/train.py                  trains, evaluates, saves model and figures\n"
                   "  src/predict.py                command-line URL scoring tool\n"
                   "  src/make_report.py            builds this PDF from results/\n"
                   "  models/best_model.joblib      trained model\n"
                   "  results/                      metrics.json, figures, error analysis\n"
                   "  report/Capstone_Report.pdf    this report", code),
      P("<b>Methodology</b>")]
S += B([f"<b>Split:</b> stratified 80/20 train/test split (random seed 42): {ds['train_size']} training and {ds['test_size']} test URLs. The test set is never used for fitting.",
        "<b>Models:</b> Logistic Regression (with feature standardisation), Decision Tree (max depth 8), Random Forest (200 trees) and Gradient Boosting.",
        "<b>Validation:</b> 5-fold stratified cross-validation on the training portion (F1-score) to check stability.",
        "<b>Selection:</b> the model with the highest F1-score on the test set is saved to <font face='Courier'>models/best_model.joblib</font>.",
        "<b>Metrics:</b> accuracy, precision, recall, F1-score, ROC-AUC and the confusion matrix."])
S += [Preformatted(
    "for name, model in models.items():\n"
    "    cv_f1 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring='f1')\n"
    "    model.fit(X_tr, y_tr)\n"
    "    pred  = model.predict(X_te)\n"
    "    proba = model.predict_proba(X_te)[:, 1]\n"
    "    results[name] = {'accuracy': accuracy_score(y_te, pred),\n"
    "                     'f1': f1_score(y_te, pred),\n"
    "                     'roc_auc': roc_auc_score(y_te, proba), ...}", code)]

# ------------------------------------------------------------------ 8 results
rows = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV F1 (mean +/- sd)"]]
for n, r in mods.items():
    rows.append([("<b>%s</b>" % n) if n == best else n, f"{r['accuracy']:.4f}", f"{r['precision']:.4f}",
                 f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{r['roc_auc']:.4f}",
                 f"{r['cv_f1_mean']:.4f} +/- {r['cv_f1_std']:.4f}"])
S += [P("8. Results", h1),
      P(f"Table 1 lists the test-set results. <b>{best}</b> performs best on every metric. "
        "The cross-validation scores are close to the test scores, which suggests the models are "
        "not overfitting to the particular split."),
      KeepTogether([table(rows, [1.5 * inch, 0.75 * inch, 0.8 * inch, 0.7 * inch, 0.65 * inch, 0.8 * inch, 1.6 * inch]),
                    P("Table 1: Performance of the four classifiers on the held-out test set.", cap)]),
      *fig("02_model_comparison.png", 4.6 * inch, "Figure 3: F1-score of each model on the test set."),
      *fig("03_roc_curves.png", 3.9 * inch, "Figure 4: ROC curves. All models are close to the top-left corner; Random Forest is highest.")]

S += [P("8.1 Confusion matrix and feature importance", h2),
      P(f"On the {ds['test_size']} test URLs the {best} produced {cm['TP']} true positives, {cm['TN']} true "
        f"negatives, {cm['FP']} false positives (legitimate URLs flagged as phishing) and {cm['FN']} false "
        f"negatives (phishing URLs missed). In security work a false negative is usually costlier than a false "
        "positive, so recall deserves attention; the decision threshold can be lowered to catch more phishing "
        "at the price of more false alarms.")]
two = Table([[Image(str(RES / "04_confusion_matrix.png"), width=2.9 * inch, height=2.9 * inch * 3.8 / 4.2),
              Image(str(RES / "05_feature_importance.png"), width=3.6 * inch, height=3.6 * inch * 4.0 / 5.8)]],
            colWidths=[3.1 * inch, 3.7 * inch])
two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
imp = pd.read_csv(RES / "feature_importance_top12.csv", index_col=0).iloc[:, 0]
S += [two, P("Figure 5 (left): confusion matrix of the best model.  Figure 6 (right): the 12 most important features.", cap),
      P(f"The most informative features were <b>{imp.index[0]}</b>, <b>{imp.index[1]}</b> and "
        f"<b>{imp.index[2]}</b>. Note that these rankings reflect how the synthetic data was generated; on real "
        "data the ranking would differ.")]

# console output
sample = (RES / "sample_predictions.txt").read_text().strip()
S += [P("8.2 Console output of the working system", h2),
      P("The command <font face='Courier'>python src/predict.py &lt;url&gt; ...</font> scores URLs with the saved model:"),
      Preformatted(sample, code),
      P("Figure 7: Output of predict.py on six example URLs. The lookalike 'paypa1.com/login' is caught, while the "
        "genuine Google login page is correctly allowed (with a raised probability because its path contains 'login').", cap)]

# error analysis
S += [P("9. Error Analysis", h1),
      P(f"The {M['misclassified_count']} misclassified test URLs ({cm['FP']} false positives, {cm['FN']} false negatives) "
        "are saved in <font face='Courier'>results/misclassified_examples.csv</font>. Inspection shows two patterns:"),
      *B([f"<b>False positives:</b> {fp_kw} of {len(fp)} legitimate URLs flagged as phishing contain a sensitive "
          "keyword such as <i>login</i>, <i>signin</i> or <i>account</i> in the path. The model has learned that "
          "such words are suspicious, but genuine services use them too.",
          f"<b>False negatives:</b> {fn_https} of {len(fn)} missed phishing URLs use HTTPS and {fn_short} of {len(fn)} are "
          "short (under 45 characters). These 'clean-looking' URLs have few of the usual warning signs, so "
          "lexical features alone cannot separate them."]),
      P("These cases show the inherent limit of a URL-only approach and motivate richer signals such as "
        "domain age, page content and certificate details.")]

# ------------------------------------------- 10 limitations / future work
S += [P("10. Limitations and Future Work", h1)]
S += B(["<b>Synthetic data:</b> the main limitation. Results on real traffic will be lower and must be re-measured with a public dataset such as PhishTank-derived collections.",
        "<b>Lexical features only:</b> no WHOIS age, DNS, TLS certificate or page-content features, so attackers who craft clean-looking URLs can evade the model.",
        "<b>Static model:</b> phishing tactics change; the model needs periodic retraining (concept drift).",
        "<b>Adversarial robustness:</b> an attacker who knows the features can tune a URL to slip under the threshold.",
        "<b>Future work:</b> train on real data, add character-level deep models (CNN / LSTM) and host-based features, wrap the model in a REST API or browser extension, and add explainability (SHAP) for each verdict."])

# --------------------------------------------------------------- 11 conclusion
S += [P("11. Conclusion", h1),
      P(f"This project demonstrates an end-to-end machine-learning solution for phishing URL detection: a "
        f"feature-extraction module, a comparison of four classifiers, honest evaluation with a held-out set "
        f"and cross-validation, error analysis, and a command-line tool. The {best} achieved "
        f"{bm['accuracy']:.2%} accuracy and {bm['f1']:.2%} F1 on the synthetic test set. The work shows that "
        "URL text alone carries a strong signal, while the limitations above make clear that the next step is "
        "validation on real-world data before any deployment.")]

# --------------------------------------------------------------- references
S += [P("References", h1)]
S += B(["D. Sahoo, C. Liu, S. C. H. Hoi, <i>Malicious URL Detection using Machine Learning: A Survey</i>, arXiv:1701.07179, 2017.",
        "J. Ma, L. K. Saul, S. Savage, G. M. Voelker, <i>Beyond Blacklists: Learning to Detect Malicious Web Sites from Suspicious URLs</i>, ACM KDD, 2009.",
        "L. Breiman, <i>Random Forests</i>, Machine Learning, 45(1), 5-32, 2001.",
        "F. Pedregosa et al., <i>Scikit-learn: Machine Learning in Python</i>, Journal of Machine Learning Research, 12, 2825-2830, 2011."])

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                        topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                        title="Capstone Project Report - Phishing URL Detection",
                        author=args.name)
doc.build(S, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("Wrote", OUT)
