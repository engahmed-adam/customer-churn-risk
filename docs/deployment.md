# Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (public, or allow Streamlit to access it). Make sure these are committed:
   `app.py`, `pages/`, `src/`, `requirements.txt`, `models/churn_pipeline.joblib`, `models/metrics.json`,
   `models/test_metrics.json`, `data/processed/*.csv`, `reports/figures/`.
2. Go to <https://share.streamlit.io>, sign in with GitHub and choose **Create app**.
3. Repository: yours, branch `main`, main file path `app.py`.
4. In **Advanced settings** choose **Python 3.12** (the pinned pandas needs 3.11 or newer). No secrets are needed.
5. Deploy and test all five pages. Put the URL in `README.md`.

If loading the model fails, the Python or scikit-learn version differs from `requirements.txt`: keep the pinned versions.

## Local launch
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Clean-machine checklist
* `git clone`, new virtual environment, `pip install -r requirements.txt`, `streamlit run app.py` works.
* Customer Prediction: default customer gives a score; PhoneService = No with MultipleLines = Yes shows an error.
