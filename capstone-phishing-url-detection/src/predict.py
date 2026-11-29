"""
predict.py
----------
Command-line demo: classify one or more URLs with the trained model.

Usage:
    python src/predict.py "http://paypal.secure-login-x9f2.xyz/verify"
    python src/predict.py url1 url2 url3
"""
import sys
from pathlib import Path

import joblib

from features import build_feature_frame

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"


def main(urls):
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    X = build_feature_frame(urls)
    proba = model.predict_proba(X)[:, 1]
    print(f"Model: {bundle['name']}\n")
    for u, p in zip(urls, proba):
        verdict = "PHISHING  " if p >= 0.5 else "LEGITIMATE"
        print(f"{verdict}  (phishing probability {p:.2%})  {u}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
