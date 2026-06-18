# Transaction Labeling — Lydia / Sumeria

Senior Data Scientist Technical Test

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Input Features](#input-features)
4. [Excluded Features](#excluded-features)
5. [EDA Summary](#eda-summary)
6. [Model Benchmark](#model-benchmark)
7. [Model Selection Justification](#model-selection-justification)
8. [Final Results](#final-results)
9. [Ablation Study](#ablation-study)
10. [Installation](#installation)
11. [Training](#training)
12. [Running the API](#running-the-api)
13. [Example Requests](#example-requests)
14. [Known Limitations](#known-limitations)
15. [Potential Improvements](#potential-improvements)

---

## Problem Statement

Card transactions must be automatically classified into standardized Personal Finance Management (PFM) categories to power the SIA assistant embedded in the Sumeria app. Each transaction carries a `minor_category` (12 classes, e.g. supermarkets, restaurants, betting) and a `major_category` (8 classes, derived from minor via a static mapping).

The classifier must be robust to new, unseen merchants — approximately 25% of production transactions involve a merchant never encountered during training.

---

## Dataset

**The dataset provided by Lydia is not included in this repository.**

To run the project, place the file provided by Lydia at the following path:

```
transaction-labeling/
└── data/
    └── transaction-dataset.csv
```

All scripts expect the file at `data/transaction-dataset.csv` relative to the project root. No other configuration is needed.

**Dataset characteristics (for reference):**

| Property | Value |
|---|---|
| Rows | 8,121 synthetic annotated transactions |
| Target | `minor_category` (12 classes) + `major_category` (8 classes, derived) |
| Currency | EUR (100%) |
| Date range | March – June 2026 |
| Class imbalance | 20:1 (supermarkets 29% vs hairdresser 1.5%) |

---

## Input Features

The model uses **6 raw input variables** from the transaction record:

| Variable | Type | Role |
|---|---|---|
| `merchant_name` | string | Merchant name as it appears on the transaction |
| `title` | string | Transaction label displayed to the customer |
| `amount_value` | float | Signed transaction amount in EUR |
| `created_at` | datetime (ISO 8601) | Transaction timestamp |
| `merchant_pan_entry_method` | string | How the card number was captured |
| `digitalization_type` | string | Tokenization / wallet used |

These 6 variables are transformed into **6,369 features** at prediction time:

- **8,000 char n-gram TF-IDF features** (3-4gram, sublinear TF) built from the concatenation of `merchant_name` and `title`. Character-level n-grams generalize to unseen merchant names — a merchant never seen in training still shares sub-string patterns with known merchants.
- **7 numeric features** derived from `amount_value` and `created_at`: `log(|amount|)`, `is_positive`, `is_zero`, `is_round`, `hour`, `day_of_week`, `is_weekend`.
- **2 categorical features** with OOV-safe encoding: `merchant_pan_entry_method`, `digitalization_type`.

In practice the feature vector is very sparse (87.8% of TF-IDF features have zero importance), so inference remains fast despite the high dimensionality.

---

## Excluded Features

The dataset contains 19 columns. 13 were excluded from the final model. The reasoning for each exclusion was validated during the EDA (see `notebooks/01_eda.ipynb`) and confirmed by the ablation study (see `notebooks/03_ablation_study.ipynb`).

**`transaction_id`**
Opaque sequential identifier with no predictive signal. Including it would create a direct memorization of training examples with no generalization value.

**`ref_id`**
120 duplicate values with unclear business semantics. Cannot be used safely without understanding what duplicates represent. Excluded on data quality grounds.

**`member_id` and `member_name`**
Per-user behavioral patterns are predictive in training but do not generalize to new members. A model trained on `member_id` would perform well offline but fail on any user not seen during training — which represents 100% of new Lydia customers. Additionally, using personal identifiers as model features raises GDPR concerns in a production financial system.

**`merchant_id` — specific note**
`merchant_id` was analyzed in depth during the EDA and used to measure OOV performance, but was deliberately excluded from the final model for the following reasons:

- 64.8% of merchant IDs appear only once in the dataset. Their apparent 100% category purity is a statistical artifact, not reliable signal.
- In a temporal split, 40.8% of test merchant IDs are unseen in training — a pure lookup strategy would fail on 1 in 4 production transactions.
- Including `merchant_id` as a raw model feature would cause the model to memorize training merchants rather than learn generalizable text patterns.
- `merchant_name` with char n-gram TF-IDF achieves better OOV generalization than any merchant_id-based approach, while remaining robust to new merchants.

The merchant lookup architecture (deterministic rules for known high-purity merchants) was considered and documented in the modeling design document, but excluded from the final submission in favor of a single, simpler, fully generalizable ML model.

**`card_type`**
Zero variance — 100% of transactions use `lydia-card`. Excluded: no signal possible.

**`card_name`**
30 cosmetic naming variants (e.g. "Carte Lydia bleue", "Lydia blue card"). Chi-squared test confirms no statistically significant association with category (p=0.07). Excluded: spurious feature that adds noise.

**`amount_currency`**
Zero variance — 100% EUR. Excluded: no signal possible.

**`fees`**
Always 0 in this dataset. Excluded: no signal possible.

**`status`**
Takes two values: `completed` and `refunded`. `refunded` perfectly predicts `minor_category = refund` (100% precision and recall). However, `status` is almost certainly assigned *after* classification in any real system — using it as a feature would create a circular dependency (classifying a refund requires knowing it is a refund). Including it would inflate all offline metrics while producing a model that cannot function in production. Excluded unconditionally.

**`pfm_recurring_frequency`**
97.3% missing in this dataset. When present, this field is derived from historical transaction patterns — meaning it may indirectly encode past category labels. Its computation pipeline would need to be formally audited before safe use as a feature. Excluded on leakage and availability grounds.

---

## EDA Summary

See `notebooks/01_eda.ipynb` for the full analysis. Key findings:

- `merchant_name` and `title` are identical in 98.6% of rows — treated as a single text field.
- Character n-gram TF-IDF (3-4gram) generalizes to unseen merchant names; word-level TF-IDF does not (OOV Macro F1: 0.76 vs 0.69 for word-level).
- `amount_value > 0` is a perfect proxy for `refund` on this dataset (100% precision and recall). This assumption must be validated on real production data before deployment.
- `merchant_pan_entry_method` is highly discriminative: `CARD_ON_FILE` → digital subscriptions/transport; `CHIP_CONTACTLESS` → physical commerce.
- `digitalization_type` provides near-deterministic signal for branded wallets (UBER, NETFLIX, SPOTIFY).
- The `minor → major` mapping is a perfect bijection — only one model is needed; `major_category` is derived via static lookup.
- Macro F1 was chosen as the primary metric because it treats all 12 classes equally regardless of frequency. A model that ignores `hairdresser` (1.5%) is penalized identically to one that ignores `supermarkets` (29%).

---

## Model Benchmark

See `notebooks/02_model_benchmark.ipynb` for the full experiment log.

8 experiments compared on a **temporal split** (70/15/15), evaluated by **Macro F1**.

| Experiment | Macro F1 | OOV Macro F1 | Infer (ms) |
|---|---|---|---|
| **E8: Feature Set E + LightGBM** | **0.9148** | **0.8799** | 101 |
| E7: Feature Set D + LightGBM | 0.9041 | 0.8702 | 69 |
| E5: Char TF-IDF + LinearSVM | 0.8387 | 0.7990 | 0.7 |
| E6: Word+Char TF-IDF + LinearSVM | 0.8386 | 0.7984 | 0.7 |
| E3: Word+Char TF-IDF + LR | 0.8312 | 0.7799 | 0.8 |
| E2: Char TF-IDF + LR | 0.8234 | 0.7605 | 0.8 |
| E1: Word TF-IDF + LR | 0.8230 | 0.6916 | 0.5 |

---

## Model Selection Justification

**Selected: LightGBM + Feature Set E**

Feature Set E = Char TF-IDF (3-4gram) + `log_abs_amount`, `is_positive`, `is_zero`, `is_round`, `hour`, `dow`, `is_weekend`, `pan_method`, `dig_type`.

LightGBM outperforms linear models for two reasons:

**1. Structured feature exploitation.** LightGBM captures non-linear interactions between `pan_method`, `log_abs_amount`, `hour`, and the text representation. LinearSVM treats each feature independently. A transaction at 3am with `CARD_ON_FILE` and amount=7.99 is more likely `multimedia` than the same transaction at noon — LightGBM learns this; LinearSVM cannot.

**2. Refund detection.** `is_positive_amount` drives `refund` F1 from 0.000 (LinearSVM, text-only) to 1.000 (LightGBM with structured features). This single class accounts for ~5pp of the 7.6pp Macro F1 advantage over the best linear model.

The OOV penalty is only 2pp (0.9148 → 0.8799), confirming that char n-gram representations generalize well to new merchants.

**Conservative alternative:** If inference latency is a hard constraint (<10ms), Char TF-IDF + LinearSVM (E5, Macro F1=0.8387) is the recommended fallback — optionally combined with a pre-processing rule for refund detection.

---

## Final Results

| Metric | Value |
|---|---|
| Macro F1 | **0.9148** |
| Weighted F1 | 0.9359 |
| Accuracy | 0.9360 |
| OOV Macro F1 | **0.8799** |

**Per-class F1 (test set):**

| Class | F1 | Support |
|---|---|---|
| refund | 1.000 | 21 |
| atm | 0.976 | 61 |
| multimedia | 0.962 | 222 |
| supermarkets | 0.957 | 373 |
| hairdresser | 0.955 | 23 |
| transport_means | 0.921 | 121 |
| travel_means | 0.917 | 24 |
| restaurants | 0.911 | 203 |
| betting | 0.904 | 69 |
| tolls_gas_stations | 0.898 | 59 |
| pharmacies | 0.894 | 22 |
| **others_shopping** | **0.683** | 21 |

`others_shopping` is the hardest class — it is a catch-all category by design, and some misclassification is inherent to its definition.

---

## Ablation Study

See `notebooks/03_ablation_study.ipynb` for the full analysis.

| Removed features | Delta Macro F1 |
|---|---|
| `is_positive_amount` | -9.2pp |
| All structured features | -10.1pp |
| `merchant_pan_entry_method` | -0.4pp |
| `digitalization_type` | -0.2pp |

**Key findings:**

- `is_positive_amount` is the single most impactful individual feature — but its effect is concentrated almost entirely on the `refund` class (SHAP ratio: 6.3x higher for refund than globally). On the 11 other classes, the model is stable without it.
- SHAP analysis: TF-IDF contributes 67.5% of total feature importance. `pan_method` is the highest-ranked structured feature (17% of total SHAP).
- Only 75 features account for 80% of SHAP importance out of 6,369 — the model is sparse and does not memorize.
- LightGBM's advantage over LinearSVM is genuine on structured features, but LinearSVM is competitive on purely text-dominated classes (tolls, pharmacies, travel).

---

## Installation

Python **3.13.14** tested. Python 3.10+ recommended.

**1. Create and activate the virtual environment**

```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate
```

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

The trained pipeline `model.joblib` is **included in this repository** — you can start the API immediately without training.

**3. (Optional) Retrain the model** — only if you have the dataset and want to reproduce training:

```bash
python train.py
```

---

## Training

Place the dataset at `data/transaction-dataset.csv`, then:

```bash
python train.py
```

Outputs `model.joblib` in the current directory. Training takes approximately 15 seconds on a standard laptop.

Expected output:

```
Macro F1      : 0.9148
Weighted F1   : 0.9359
Accuracy      : 0.9360
OOV Macro F1  : 0.8799
```

---

## Running the API

```bash
uvicorn api:app --host 0.0.0.0 --port 8001
```

The API loads `model.joblib` at startup (bundled in the repo root).

Interactive docs: `http://localhost:8001/docs`

---

## Example Requests

> **Windows PowerShell:** copy-paste the **entire line** below (do not split the command). The API must be running (`uvicorn api:app --host 0.0.0.0 --port 8001`).

**Health check:**

```bash
# Linux / macOS / Git Bash
curl http://localhost:8001/health
```

```powershell
# Windows PowerShell — copy this line:
Invoke-RestMethod http://localhost:8001/health
```

Expected output:

```
status
------
ok
```

**Classify a supermarket transaction:**

```bash
# Linux / macOS / Git Bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "merchant_name": "CARREFOUR CITY",
    "title": "CARREFOUR CITY",
    "amount_value": -52.30,
    "created_at": "2026-06-01T12:30:00",
    "merchant_pan_entry_method": "CHIP_CONTACTLESS",
    "digitalization_type": "none"
  }'
```

```powershell
# Windows PowerShell — copy this line:
Invoke-RestMethod -Uri "http://localhost:8001/predict" -Method POST -ContentType "application/json" -Body '{"merchant_name":"CARREFOUR CITY","title":"CARREFOUR CITY","amount_value":-52.30,"created_at":"2026-06-01T12:30:00","merchant_pan_entry_method":"CHIP_CONTACTLESS","digitalization_type":"none"}'
```

Expected output:

```
minor_category major_category confidence
-------------- -------------- ----------
supermarkets   groceries          0.9071
```

**Classify a refund:**

```bash
# Linux / macOS / Git Bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "merchant_name": "NETFLIX.COM",
    "title": "NETFLIX.COM",
    "amount_value": 13.99,
    "created_at": "2026-06-02T03:15:00",
    "merchant_pan_entry_method": "CARD_ON_FILE",
    "digitalization_type": "NETFLIX"
  }'
```

```powershell
# Windows PowerShell — copy this line:
Invoke-RestMethod -Uri "http://localhost:8001/predict" -Method POST -ContentType "application/json" -Body '{"merchant_name":"NETFLIX.COM","title":"NETFLIX.COM","amount_value":13.99,"created_at":"2026-06-02T03:15:00","merchant_pan_entry_method":"CARD_ON_FILE","digitalization_type":"NETFLIX"}'
```

Expected output:

```
minor_category major_category confidence
-------------- -------------- ----------
refund         finance            0.9976
```

---

## Known Limitations

**Refund assumption.** `amount_value > 0` perfectly predicts `refund` on this dataset. In production, positive amounts can arise from cashback, P2P transfers, or fee reversals — none of which are refunds in the PFM sense. This assumption must be validated against real Lydia transaction data before deployment.

**Synthetic data.** All results were obtained on a synthetic dataset. Merchant name formatting, encoding edge cases, and label boundary ambiguities may differ in production. A calibration run on labeled real transactions is recommended before shipping.

**`others_shopping` is a catch-all.** F1=0.683 reflects the inherent ambiguity of the class definition. Monitoring its volume in production can signal emerging uncovered categories (e.g. EV charging, dark kitchens).

**Merchant churn.** ~26% of test merchants are OOV in a 3-month window. OOV Macro F1 degrades by 2pp overall; `tolls_gas_stations` is most affected (OOV F1=0.684). Quarterly retraining is recommended.

**Latency.** ~100ms inference per transaction. Acceptable for a single-transaction API; plan for batched inference at scale.

---

## Potential Improvements

- Validate the `is_positive` / refund rule on real production data.
- Add a merchant-level lookup layer for high-frequency, high-purity merchants (N≥5, purity≥95%) as a pre-classification step — documented in the modeling design, excluded here in favor of a single generalizable model.
- Evaluate sentence embeddings (e.g. `paraphrase-multilingual-MiniLM`) as an alternative to char TF-IDF for better semantic generalization.
- Implement a confidence threshold below which predictions are routed to human review.
- Add per-class monitoring in production: track F1 drift, flag `others_shopping` volume anomalies, alert on OOV rate increases.

---

## Time Spent

Between 3 hours.

## Self-Assessment

Good.
