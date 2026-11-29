# Phishing URL Detection using Machine Learning

Capstone project for **AI in Cyber Security**. A classifier that labels a URL as
**legitimate** or **phishing** using only the text of the URL (no web request needed).

> **Data note:** the lab machine had no internet access, so `data/urls.csv` is a
> **synthetic** dataset produced by `src/generate_dataset.py`. Scores below are therefore
> optimistic and are *not* real-world performance. To use real data, replace
> `data/urls.csv` with any CSV that has columns `url,label` (0 = legitimate, 1 = phishing)
> and re-run `python src/train.py`.

## Results (held-out test set, 1991 URLs)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.9608 | 0.9609 | 0.9957 |
| Decision Tree | 0.9663 | 0.9670 | 0.9929 |
| **Random Forest** | **0.9869** | **0.9870** | **0.9990** |
| Gradient Boosting | 0.9749 | 0.9748 | 0.9981 |

Full details, figures and error analysis are in `report/Capstone_Report.pdf`.

## Project structure

```
data/urls.csv               labelled URLs
src/generate_dataset.py     builds the synthetic dataset
src/features.py             URL -> 27 numeric features
src/train.py                trains 4 models, evaluates, saves model + figures
src/predict.py              command-line URL scoring
src/make_report.py          builds the PDF report from results/
models/best_model.joblib    trained model (Random Forest)
results/                    metrics.json, figures, misclassified examples
report/Capstone_Report.pdf  capstone report
VIVA_QA.md                  viva preparation notes
```

## How to run

```bash
pip install -r requirements.txt
python src/generate_dataset.py      # optional: regenerate data
python src/train.py                 # train + evaluate + save figures
python src/predict.py "http://paypal.secure-login-x9f2.xyz/verify" "https://www.google.com"
python src/make_report.py --name "Your Name" --roll "Your Roll No" \
       --program "Your Programme" --institute "Your Institute"
```

## Features (27)

Length measures, character counts and entropy, host structure (IP host, sub-domains, `@`,
port), protocol/TLD signals (HTTPS, suspicious TLD, URL shorteners) and keyword/brand
signals (login, verify, brand name in host but not in the registered domain).

## Limitations

Synthetic data; lexical features only (no WHOIS, DNS, certificate or page content);
a static model that needs retraining as phishing tactics change.
