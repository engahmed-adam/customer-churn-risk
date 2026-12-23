# 📉 Customer Churn Risk Estimation

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-8A2BE2)

An end-to-end machine learning project that ranks telecom customers by **churn risk**, explains **why** each score was given, and reports **how reliable** the model is. It covers data cleaning, EDA, model comparison, a one-time test evaluation, SHAP explanations and an interactive Streamlit app.

> [!IMPORTANT]
> `Churn` in this dataset means the customer *left in the last month*. There is no prediction horizon, so the project **estimates churn risk**. It does not predict who will leave soon, and it does not show that a retention offer will work. The output is a **risk score, not a probability**.

## Table of Contents
- [Problem](#-problem)
- [Features](#-features)
- [Results](#-results)
- [Key Insights](#-key-insights)
- [Methodology](#-methodology)
- [Explainability](#-explainability)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Deployment](#-deployment)
- [Limitations and Fairness](#-limitations-and-fairness)
- [Future Work](#-future-work)

## 🎯 Problem
Retention teams cannot contact every customer, so they need a ranked list of who is most at risk.

| Item | Detail |
|---|---|
| Task | Binary classification (target: `Churn`) |
| Dataset | [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle sample) |
| Size | 7,043 customers, 21 columns |
| Churn rate | 26.5% |
| Baseline | Always predicting "stays" gives 73.5% accuracy |
| Main metrics | ROC-AUC, PR-AUC, F1 and recall of the churn class |

## ✨ Features
The Streamlit app has a home page and four more pages:

| Page | What it does |
|---|---|
| 🏠 **Home** | Project summary, selected model and decision threshold |
| 📊 **Overview Dashboard** | KPIs, charts and key patterns with filters for contract, internet service and tenure |
| 🔮 **Customer Prediction** | Customer form with input validation, risk score and risk tier |
| 🔍 **Explainability** | Global SHAP plots, plus the top factors and a waterfall chart for one customer |
| 📈 **Model Performance** | Model comparison, confusion matrices, final test result and reliability warning |

**Risk tiers**

| Tier | Score |
|---|---|
| Low | below 0.30 |
| Medium | 0.30 to below 0.57 |
| High | 0.57 and above (flagged for retention outreach) |

**Input validation** checks missing values, numeric ranges, unknown categories and contradictory services (for example, multiple lines without phone service). It also warns when `TotalCharges` is far from `tenure × MonthlyCharges`.

## 🏆 Results

### Cross-validation (5-fold, training data)

| Model | ROC-AUC (default) | ROC-AUC (tuned) | PR-AUC | F1 | Recall | Precision |
|---|---|---|---|---|---|---|
| **Logistic Regression** ✅ | 0.8459 | 0.8462 | 0.6593 | 0.6272 | 0.8000 | 0.5160 |
| Random Forest | 0.8245 | 0.8475 | 0.6619 | 0.6341 | 0.7913 | 0.5291 |
| XGBoost | 0.8209 | 0.8492 | 0.6671 | 0.6313 | 0.8134 | 0.5160 |

PR-AUC, F1, recall and precision are for the tuned models at threshold 0.5.

**Why Logistic Regression?** The rule was fixed in advance: pick the simplest model whose tuned ROC-AUC is within 0.005 of the best. The three models are very close, so this is a choice for simplicity and explainability, not a claim of higher accuracy.

### Final test set (1,409 customers, used once, threshold 0.57)

| ROC-AUC | PR-AUC | Recall | Precision | F1 | Accuracy |
|---|---|---|---|---|---|
| **0.841** | **0.627** | **0.738** | **0.537** | **0.622** | **0.762** |

| | Predicted: stays | Predicted: churns |
|---|---|---|
| **Actually stayed** | 797 | 238 |
| **Actually churned** | 98 | 276 |

![Test evaluation overview](reports/figures/eval_test_overview.png)

## 💡 Key Insights
Based on the training data only:

- **Contract:** month-to-month customers churn at **42.7%**, compared with 11.1% (one year) and 2.9% (two year).
- **Tenure:** **47.3%** of first-year customers churn, compared with 9.9% after four years.
- **Internet service:** fibre optic customers churn at **42.1%**, DSL at 18.7%.
- **Payment method:** electronic check users churn at **45.7%**, other methods at 16.8%.
- **Online security:** internet customers without it churn at **41.9%**, with it at 14.4%.

These are overlapping associations, not causes.

![Churn rate by group](reports/figures/eda_04_churn_rate_by_group.png)

## 🔬 Methodology

```mermaid
flowchart LR
    A[Raw CSV] --> B[Cleaning]
    B --> C[Stratified 80/20 split]
    C --> D[EDA on train]
    D --> E[CV and tuning]
    E --> F[Model and threshold selection]
    F --> G[One-time test evaluation]
    G --> H[SHAP and Streamlit app]
```

**Cleaning**
- `TotalCharges` was stored as text. Its 11 blank values all had `tenure = 0`, so they were filled with 0.
- "No internet service" and "No phone service" were merged into "No".
- `SeniorCitizen` was converted from 0/1 to Yes/No.
- No duplicates or outliers (IQR and z-score) were found.

**Modeling**
- One scikit-learn `Pipeline` per model (`StandardScaler` + `OneHotEncoder` + model), fitted inside cross-validation to prevent leakage.
- Class imbalance is handled with class weights instead of SMOTE.
- Tuning uses `RandomizedSearchCV` scored by ROC-AUC.
- An extra `n_addons` feature was tested and dropped because it added no gain.
- The threshold (0.57) maximizes F1 on out-of-fold training predictions.

The full write-up is in [`reports/report.md`](reports/report.md).

## 🔍 Explainability
SHAP shows that `MonthlyCharges`, fibre optic internet, `tenure` and having no internet service have the largest effects.

![SHAP global importance](reports/figures/eval_shap_global_bar.png)

Billing columns overlap with the service columns and tenure, so read them together. SHAP describes how the **model** behaves, not what **causes** churn.

## 📁 Project Structure
```text
├── app.py                  # Streamlit entry point
├── pages/                  # Dashboard, prediction, explainability, performance
├── src/
│   ├── config.py           # Paths, column lists and constants
│   ├── features.py         # Preprocessing helpers
│   ├── loaders.py          # Cached loading, risk tiers and SHAP helper
│   └── validation.py       # Input checks for the prediction form
├── notebooks/
│   ├── 01_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_evaluation_xai.ipynb
├── data/
│   ├── raw/                # Kaggle CSV goes here (git-ignored)
│   └── processed/          # Cleaned data and train/test splits
├── models/                 # Saved pipeline and metrics (JSON)
├── reports/                # Final report and figures
├── docs/                   # Deployment guide
├── demo/                   # Demo script
├── MANIFEST.txt            # File list
└── requirements.txt        # Pinned dependencies
```

## 🚀 Getting Started

### Prerequisites
- **Python 3.12** (required by the pinned NumPy and SHAP versions)
- Git

### Installation
```bash
git clone https://github.com/engahmed-adam/customer-churn-risk.git
cd customer-churn-risk

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Run the app
```bash
streamlit run app.py
```
The app uses the committed model and data, so no download or training is needed.

### Reproduce the analysis (optional)
1. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and put it in `data/raw/`.
2. Run the notebooks in order from the project root:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_cleaning.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_evaluation_xai.ipynb
```
`test.csv` is created by notebook 01 and opened for evaluation only in notebook 04.

## ☁️ Deployment
The app can be deployed on Streamlit Community Cloud with `app.py` as the main file and Python 3.12. See [`docs/deployment.md`](docs/deployment.md).

## ⚠️ Limitations and Fairness
- The label has no time horizon, and a churner's `tenure` is measured at departure, so forward-looking performance is probably lower.
- This is a sample dataset with a single small test split. Differences of about 0.01 are noise.
- Scores are **not calibrated**: the mean test score is 0.416, while the real churn rate is 0.265. Use them for ranking only.
- The model misses most churners on one-year and two-year contracts, and flags about half of the month-to-month customers who stayed.
- The threshold ignores offer costs and customer value.
- `gender` and `SeniorCitizen` are model inputs. Senior citizens are flagged more often, so using these attributes needs a business and ethics review.

## 🔭 Future Work
- Calibrate the scores so they can be read as probabilities.
- Choose the threshold from offer cost and customer value.
- Compare against a model without `gender` and `SeniorCitizen`.
- Use time-based data with a clear prediction horizon.

## 📄 Data License
Check the dataset's [Kaggle page](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) for its terms of use. The raw CSV is not included in this repository.
