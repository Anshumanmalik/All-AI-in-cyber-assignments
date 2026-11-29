"""
train.py
--------
Trains and compares four classifiers on data/urls.csv, saves the best model,
metrics (results/metrics.json) and figures (results/*.png).

Run:  python src/train.py
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import FEATURE_NAMES, build_feature_frame

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 42

# Two fixed, colour-blind-safe colours (blue = legitimate, orange = phishing)
C_LEGIT, C_PHISH, C_GREY = "#2a6fb0", "#d9731a", "#8a8f98"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555", "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 130})


def main():
    df = pd.read_csv(ROOT / "data" / "urls.csv")
    X = build_feature_frame(df["url"])
    y = df["label"].values
    urls = df["url"].values

    X_tr, X_te, y_tr, y_te, u_tr, u_te = train_test_split(
        X, y, urls, test_size=0.20, stratify=y, random_state=SEED)

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted, probs = {}, {}, {}
    for name, model in models.items():
        cv_f1 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="f1")
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        results[name] = {
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
        }
        fitted[name], probs[name] = model, proba
        print(f"{name:20s} acc={results[name]['accuracy']:.4f} f1={results[name]['f1']:.4f} "
              f"auc={results[name]['roc_auc']:.4f} cv_f1={cv_f1.mean():.4f}+-{cv_f1.std():.4f}")

    best = max(results, key=lambda k: results[k]["f1"])
    best_model = fitted[best]
    print("\nBest model:", best)

    # ------------------------------------------------------------ save artefacts
    joblib.dump({"model": best_model, "features": FEATURE_NAMES, "name": best},
                ROOT / "models" / "best_model.joblib")
    cm = confusion_matrix(y_te, best_model.predict(X_te))
    tn, fp, fn, tp = cm.ravel()

    # misclassified examples for error analysis
    pred_best = best_model.predict(X_te)
    wrong = pd.DataFrame({"url": u_te, "true": y_te, "pred": pred_best,
                          "phish_prob": probs[best].round(3)})
    wrong = wrong[wrong.true != wrong.pred]
    wrong.to_csv(RES / "misclassified_examples.csv", index=False)

    summary = {
        "dataset": {"total": int(len(df)), "legitimate": int((y == 0).sum()),
                    "phishing": int((y == 1).sum()), "n_features": len(FEATURE_NAMES),
                    "train_size": int(len(y_tr)), "test_size": int(len(y_te))},
        "models": results, "best_model": best,
        "best_confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "misclassified_count": int(len(wrong)),
    }
    (RES / "metrics.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(results).T.round(4).to_csv(RES / "model_comparison.csv")

    # -------------------------------------------------------------------- plots
    # 1. class balance
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    counts = [(y == 0).sum(), (y == 1).sum()]
    ax.bar(["Legitimate", "Phishing"], counts, color=[C_LEGIT, C_PHISH], width=0.5)
    for i, c in enumerate(counts):
        ax.text(i, c + 60, str(c), ha="center", fontsize=9)
    ax.set_ylabel("Number of URLs"); ax.set_title("Dataset class distribution", loc="left")
    ax.grid(axis="x", visible=False); fig.tight_layout()
    fig.savefig(RES / "01_class_distribution.png"); plt.close(fig)

    # 2. model comparison (F1 and accuracy)
    # (dot plot, not bars: the values sit close to 1.0, so a zero baseline is not needed)
    names = list(results)
    order = sorted(names, key=lambda n: results[n]["f1"])
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ypos = np.arange(len(order))
    ax.hlines(ypos, 0.94, [results[n]["f1"] for n in order], color="#c9ced6", lw=1.5)
    ax.scatter([results[n]["f1"] for n in order], ypos, s=70, color=C_LEGIT, zorder=3)
    for yy, n in zip(ypos, order):
        ax.text(results[n]["f1"] + 0.0015, yy, f"{results[n]['f1']:.3f}", va="center", fontsize=9)
    ax.set_yticks(ypos); ax.set_yticklabels(order)
    ax.set_xlim(0.94, 1.0); ax.set_xlabel("F1-score on the test set (axis starts at 0.94)")
    ax.set_title("Model comparison", loc="left"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(RES / "02_model_comparison.png"); plt.close(fig)

    # 3. ROC curves
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    styles = {"Logistic Regression": (C_GREY, "-"), "Decision Tree": (C_GREY, "--"),
              "Random Forest": (C_LEGIT, "-"), "Gradient Boosting": (C_PHISH, "-")}
    for n in names:
        fpr, tpr, _ = roc_curve(y_te, probs[n])
        ax.plot(fpr, tpr, color=styles[n][0], ls=styles[n][1], lw=1.8,
                label=f"{n} (AUC {results[n]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#bbb", lw=1, ls=":")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves", loc="left"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(RES / "03_roc_curves.png"); plt.close(fig)

    # 4. confusion matrix of the best model
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Phishing"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.grid(False); ax.set_title(f"Confusion matrix - {best}", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(RES / "04_confusion_matrix.png"); plt.close(fig)

    # 5. feature importance (tree-based best model, otherwise Random Forest)
    imp_model = best_model if hasattr(best_model, "feature_importances_") else fitted["Random Forest"]
    imp = pd.Series(imp_model.feature_importances_, index=FEATURE_NAMES).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.barh(imp.index, imp.values, color=C_LEGIT, height=0.6)
    ax.set_xlabel("Importance"); ax.set_title("Top 12 features", loc="left")
    ax.grid(axis="y", visible=False); fig.tight_layout()
    fig.savefig(RES / "05_feature_importance.png"); plt.close(fig)
    imp.sort_values(ascending=False).round(4).to_csv(RES / "feature_importance_top12.csv")

    print("\nConfusion matrix (TN, FP, FN, TP):", tn, fp, fn, tp)
    print("Misclassified test URLs:", len(wrong), "of", len(y_te))
    print("Saved model, metrics and 5 figures to", RES)


if __name__ == "__main__":
    main()
