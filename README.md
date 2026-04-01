# 📡 Customer Churn Analysis — Telecom

> An end-to-end machine learning pipeline to predict customer churn, segment customers by risk tier, and quantify revenue at risk — built to EY consulting standards.

---

## 📊 Project Stats

| Metric | Value |
|---|---|
| Total Customers | 10,000 |
| Features Used | 7 |
| Churned Customers | 4,604 (46.0%) |
| Retained Customers | 5,396 (54.0%) |
| Monthly Revenue | ₹6,97,704 |
| Monthly Revenue at Risk | ₹3,66,819 |
| Annual Revenue at Risk | ₹44,01,829 |
| Model | Random Forest (150 estimators) |

---

## 🗂️ Project Structure

```
customer-churn-analysis/
│
├── 📄 churn.py                          ← Main ML + analytics pipeline
├── 📋 telecom_churn_engineered.csv      ← Input dataset (10,000 rows × 11 cols)
│
├── outputs/
│   ├── 📋 final_dashboard_data.csv      ← Full data with predictions (Power BI ready)
│   ├── 📋 feature_importance.csv        ← Feature importance scores
│   └── 📋 high_risk_customers.csv       ← Top 10% highest churn probability
│
├── plots/
│   ├── 🖼️ feature_importance.png        ← Top churn drivers bar chart
│   ├── 🖼️ risk_distribution.png         ← Risk tier bar chart
│   └── 🖼️ churn_heatmap.png             ← Churn rate by contract × tenure heatmap
│
└── 📄 README.md                         ← This file
```

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading, transformation, SQL-like querying |
| `numpy` | Numerical operations |
| `scikit-learn` | Encoding, scaling, model training, evaluation |
| `matplotlib` | Bar charts and visualizations |
| `seaborn` | Feature importance plot · Churn heatmap |
| `os` | Auto-create `plots/` and `outputs/` directories |

---

## 📋 Dataset — `telecom_churn_engineered.csv`

**10,000 rows × 11 columns** — pre-engineered telecom customer data with no missing values.

### All Columns

| Column | Type | Description |
|---|---|---|
| `customer_id` | INT | Unique customer identifier |
| `tenure` | INT | Months as a customer (1 – 71, mean: 36) |
| `monthly_charges` | FLOAT | Monthly bill amount in ₹ (20 – 119.99, mean: 69.77) |
| `contract` | TEXT | Contract type (see below) |
| `internet_service` | TEXT | Type of internet connection (see below) |
| `payment_method` | TEXT | Payment method (see below) |
| `support_calls` | INT | Number of support calls made (0 – 9, mean: 4.5) |
| `senior_citizen` | INT | 1 = Senior citizen · 0 = Not senior |
| `tenure_bucket` | TEXT | Tenure grouped into bands (see below) |
| `churn_probability` | FLOAT | Pre-computed churn probability (0 – 1) |
| `churn` | INT | **Target**: 1 = Churned · 0 = Retained |

---

### Categorical Value Distributions

**Contract Type**

| Value | Count | % |
|---|---|---|
| Month-to-month | 5,911 | 59.1% |
| One year | 2,539 | 25.4% |
| Two year | 1,550 | 15.5% |

**Internet Service**

| Value | Count | % |
|---|---|---|
| DSL | 4,032 | 40.3% |
| Fiber optic | 4,012 | 40.1% |
| No | 1,956 | 19.6% |

**Payment Method**

| Value | Count |
|---|---|
| Bank transfer | 2,544 |
| Electronic check | 2,527 |
| Mailed check | 2,503 |
| Credit card | 2,426 |

**Tenure Bucket**

| Bucket | Count |
|---|---|
| 24–48 months | 3,340 |
| 48–72 months | 3,264 |
| 12–24 months | 1,755 |
| 0–12 months | 1,641 |

---

## ⚙️ ML Pipeline — `churn.py`

### Step-by-Step Flow

```
Raw CSV (10,000 rows × 11 cols)
        │
        ▼
┌─────────────────────────────────┐
│  Setup                          │  Create plots/ and outputs/ folders
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Load Data                      │  pd.read_csv()
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Preprocessing                  │  LabelEncoder on 4 categorical cols:
│                                 │  contract, internet_service,
│                                 │  payment_method, tenure_bucket
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Feature Selection              │  7 features selected:
│                                 │  tenure, monthly_charges, contract,
│                                 │  internet_service, payment_method,
│                                 │  support_calls, senior_citizen
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Train / Test Split             │  80% train / 20% test
│                                 │  random_state=42
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Scaling                        │  StandardScaler
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Model Training                 │  RandomForestClassifier
│                                 │  n_estimators=150, random_state=42
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Evaluation                     │  Classification Report
│                                 │  ROC-AUC Score
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Full Data Predictions          │  churn_probability + predicted_churn
│                                 │  added back to df_raw
└─────────────────────────────────┘
        │
        ▼
┌──────────────────┬──────────────────┬──────────────────┐
│  KPI Dashboard   │  Risk Tiers      │  Feature Import  │
│  Total customers │  Low  (0–0.30)   │  Top 10 drivers  │
│  Churn rate      │  Med  (0.30–0.60)│  Saved to CSV    │
│  Monthly revenue │  High (0.60–1.0) │  Bar chart saved │
└──────────────────┴──────────────────┴──────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Segment Analysis               │  Churn rate by tenure_bucket
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  High-Risk Export               │  Top 10% by churn_probability
│                                 │  → high_risk_customers.csv
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Revenue at Risk                │  Monthly & annual calculation
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  SQL-like Query                 │  High-value customers at risk
│                                 │  monthly_charges > 80 AND churn == 1
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Save Outputs (Power BI Ready)  │  final_dashboard_data.csv
│                                 │  feature_importance.csv
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Visualizations                 │  Risk tier bar chart
│                                 │  Churn heatmap (contract × tenure)
└─────────────────────────────────┘
```

---

## 🎯 Target Variable

| Class | Meaning | Count | % |
|---|---|---|---|
| `1` — Churned | Customer has left | 4,604 | 46.0% |
| `0` — Retained | Customer is still active | 5,396 | 54.0% |

> ✅ **Note:** At 46% churn rate this is a relatively balanced dataset — no SMOTE or resampling required.

---

## 🚦 Risk Tier Segmentation

Customers are bucketed by `churn_probability` into three tiers:

| Risk Tier | Probability Range | Count | % |
|---|---|---|---|
| 🟢 Low Risk | 0.00 – 0.30 | 2,073 | 20.7% |
| 🟡 Medium Risk | 0.30 – 0.60 | 4,919 | 49.2% |
| 🔴 High Risk | 0.60 – 1.00 | 3,008 | 30.1% |

---

## 💰 KPI Dashboard (Console Output)

```
================ KPI DASHBOARD ================
Total Customers        : 10,000
Churn Rate             : 46.04%
Monthly Revenue        : ₹6,97,704

REVENUE AT RISK:
Monthly                : ₹3,66,819
Annual                 : ₹44,01,829
```

---

## 📈 Visualizations Generated

| File | Description |
|---|---|
| `plots/feature_importance.png` | Horizontal bar chart of top churn drivers (seaborn) |
| `plots/risk_distribution.png` | Bar chart of Low / Medium / High risk customer counts |
| `plots/churn_heatmap.png` | Heatmap of churn rate by `contract` × `tenure_bucket` |

---

## 📤 Output Files

| File | Description |
|---|---|
| `outputs/final_dashboard_data.csv` | Full dataset + `churn_probability` + `predicted_churn` + `risk_tier` — ready for Power BI |
| `outputs/feature_importance.csv` | Feature names and importance scores from Random Forest |
| `outputs/high_risk_customers.csv` | Top 10% of customers by churn probability (≥ 90th percentile) |

---

## 💡 Retention Recommendations

| Priority | Action |
|---|---|
| 1 | Offer loyalty discounts to high monthly-charge customers |
| 2 | Convert month-to-month customers to annual/two-year contracts |
| 3 | Improve onboarding experience for new customers (0–12 months) |
| 4 | Encourage auto-pay (bank transfer / credit card) adoption |

---

## 🚀 How to Run

**Step 1 — Install dependencies**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

**Step 2 — Update the file path**

In `churn.py`, update line 23 to your local path:

```python
# Before
df_raw = pd.read_csv("F:/data_analystics_project/churn/data/telecom_churn_engineered.csv")

# After
df_raw = pd.read_csv("telecom_churn_engineered.csv")   # if in same folder
```

**Step 3 — Run the script**

```bash
python churn.py
```

**Step 4 — Expected console output**

```
DATA LOADED: (10000, 11)

✅ MODEL TRAINED

CLASSIFICATION REPORT:
              precision    recall  f1-score ...

ROC-AUC Score: X.XXX

================ KPI DASHBOARD ================
Total Customers        : 10000
Churn Rate             : 46.04%
Monthly Revenue        : ₹6,97,704

RISK DISTRIBUTION:
Medium Risk    4919
High Risk      3008
Low Risk       2073

TOP DRIVERS OF CHURN:
            Feature  Importance
...

REVENUE AT RISK:
Monthly: ₹3,66,819
Annual : ₹44,01,829

================ EXECUTIVE SUMMARY ================
• 46.0% customers are at risk
• ₹44,01,829 annual revenue is at risk
• Top drivers: tenure, monthly_charges, support_calls
• Focus on high-risk segments to reduce churn
```

---

## 📌 Notes

- The dataset has **no missing values** — no imputation required
- `churn_probability` already exists in the raw CSV (pre-engineered); the script re-derives predictions using the trained Random Forest model as well
- All 4 categorical columns are encoded with `LabelEncoder` — for `contract` type, consider an explicit ordinal mapping (`Month-to-month=0`, `One year=1`, `Two year=2`) for better model interpretability
- Output files are saved to an `outputs/` folder which the script creates automatically via `os.makedirs`

---

*Customer Churn Analysis · Random Forest · 10,000 Telecom Customers · Power BI Ready Outputs*
