# Customer Churn Risk Estimation - Report

Telco churn project (IBM Telco Customer Churn, Kaggle). Simplified version: same structure, short code. All numbers below come from the executed notebooks (`models/metrics.json`, `models/test_metrics.json`, `data/processed/train.csv`).

## 1. Problem and data
* **Problem:** retention teams cannot contact every customer, so they need a ranked list by **churn risk**.
* **Wording:** `Churn` means the customer *left in the last month*. There is no prediction horizon, so the project **estimates risk**; it does not predict who will leave soon and does not show that a retention offer works.
* **Data:** IBM Telco sample dataset, 7,043 customers, 21 columns (Kaggle, license to be checked on the Kaggle page; the raw CSV is not committed). Task: binary classification, target `Churn`, identifier `customerID` (never a feature).
* **Success criteria:** always answering "stays" gives 73.5% accuracy, so models are judged by ROC-AUC, PR-AUC, F1 and recall of the churn class.

## 2. Cleaning (notebook 01)
| Issue | Decision |
|---|---|
| `TotalCharges` stored as text; 11 blank cells, all with `tenure = 0` | convert to number, fill with 0 (new customers, not billed yet) |
| Duplicates: 0 identical rows, 0 repeated IDs | nothing removed |
| "No internet service" / "No phone service" | merged into "No" (repeats `InternetService` / `PhoneService`) |
| `SeniorCitizen` 0/1 | converted to Yes/No |
| Outliers (IQR and z-score) | none found, everything kept |
| Split | 80/20, stratified, `random_state=42`: train 5,634, test 1,409; churn rate 26.54% in train |

## 3. Exploratory analysis (notebook 02, training data only)
1. **Contract:** month-to-month customers churn at 42.7%, one-year 11.1%, two-year 2.9%.
2. **Tenure:** first-year customers churn at 47.3% vs 9.9% after four years.
3. **Internet and payment:** fibre optic 42.1% (DSL 18.7%); electronic check 45.7% (other methods 16.8%).
4. **Support add-ons:** internet customers without OnlineSecurity churn at 41.9%, with it 14.4%.
5. **Redundancy:** `TotalCharges` is almost `tenure x MonthlyCharges` (high VIF in the notebook), so it shares information with the other two numbers.

These are associations that overlap each other; they are not causes. Figures: `reports/figures/eda_*.png`.

## 4. Modeling (notebook 03, training data only)
* One `Pipeline` per model: `StandardScaler` for numbers, `OneHotEncoder(handle_unknown="ignore")` for categories, then the model; everything is fitted inside cross-validation (no leakage).
* **Imbalance:** class weights instead of SMOTE (simpler; no synthetic customers). Side effect: scores are shifted up, so they are risk scores, not probabilities.
* **Extra feature `n_addons`:** tested with repeated 5-fold CV on Logistic Regression and **not kept** (no gain beyond noise, see notebook 03).
* **Models:** Logistic Regression, Random Forest, XGBoost; default baselines, then a small `RandomizedSearchCV` (5-fold, ROC-AUC) with a documented grid.

| Model | ROC-AUC default | ROC-AUC tuned | PR-AUC tuned | F1 tuned | Recall tuned | Precision tuned | train time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8459 | 0.8462 | 0.6593 | 0.6272 | 0.8000 | 0.5160 | 0.04 |
| Random Forest | 0.8245 | 0.8475 | 0.6619 | 0.6341 | 0.7913 | 0.5291 | 0.52 |
| XGBoost | 0.8209 | 0.8492 | 0.6671 | 0.6313 | 0.8134 | 0.5160 | 0.06 |

* **Selected: Logistic Regression.** Rule fixed in advance: the simplest model whose tuned ROC-AUC is within 0.005 of the best. The three models are close; this is a choice for simplicity and explainability, not a claim that it is more accurate.
* **Threshold 0.57:** best F1 on out-of-fold training predictions (no test data).

## 5. Final evaluation (notebook 04, test set used once)
| ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.8406 | 0.6268 | 0.7615 | 0.5370 | 0.7380 | 0.6216 |

Confusion matrix on 1,409 test customers: 276 churners found, 98 missed, 238 false alarms, 797 correct "stays". Accuracy is only slightly above the "always stays" baseline (73.5%), which is why recall, precision and ROC-AUC matter more.

* **Reliability:** mean score 0.4156 vs real churn rate 0.2654: the scores are **not calibrated probabilities** (figure `eval_test_overview.png`).
* **Error analysis:** the model misses most churners on one-year and two-year contracts and in the 49-72 month tenure group (they look safe in the data), and flags about half of the month-to-month customers who stayed (see notebook 04 for the tables).
* **Fairness:** `gender` and `SeniorCitizen` are model inputs. Notebook 04 shows flag rates and recall per group; senior citizens churn more and are flagged more. Using these attributes for retention decisions needs a business and ethics decision.

## 6. Explainability (SHAP, notebook 04)
* The largest effects: `MonthlyCharges`, fibre-optic internet, `tenure` and "no internet service". Fibre, short tenure and month-to-month contracts raise the score; no internet, long tenure and two-year contracts lower it.
* `MonthlyCharges` has a negative effect for high values (opposite to the raw EDA pattern) because the bill is roughly the sum of the services; billing columns must be read together with the service columns.
* SHAP describes **model behaviour, not causes**. Figures: `eval_shap_global_bar.png`, `eval_shap_beeswarm.png`, `eval_shap_waterfall.png`.

## 7. App
Streamlit app (`app.py` + 4 pages): overview dashboard, customer prediction with input checks (ranges, unknown categories, contradictory services, TotalCharges warning), SHAP explanation, model performance (reads the saved JSON files; nothing is retrained).

## 8. Limitations
* Label = "left in the last month", no horizon; a churner's `tenure` is its tenure at departure, so real forward-looking performance is probably lower.
* Sample (IBM) dataset; associations, not causes.
* Scores are not probabilities; the threshold maximizes F1 and ignores real offer costs and customer value.
* One test split of 1,409 customers: differences of about 0.01 are noise. The three models are statistically hard to tell apart.
* The dashboard is descriptive and uses all 7,043 customers; nothing is trained on it.

## 9. How to reproduce
See `README.md`.
