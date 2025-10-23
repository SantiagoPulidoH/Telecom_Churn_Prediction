# Telecom Customer Churn Prediction — Interconnect

**Problem.**  
Forecast customer churn so marketing can proactively offer retention incentives and reduce churn.

**Dataset (not included).**  
Files: `contract.csv`, `personal.csv`, `internet.csv`, `phone.csv` — linked by `customerID`. Data is confidential and not included here. See `data/README.md`.

**Objective.**  
Binary classification: predict customer churn. Evaluation: AUC-ROC, Precision@K, and business KPIs for retention campaigns.

**Stack.**  
Python, Pandas, NumPy, Scikit-Learn, LightGBM, XGBoost, Matplotlib, Jupyter.

**Approach (summary).**
1. Data ingestion & join by `customerID`.
2. EDA & feature engineering (tenure, monthly charges, service flags, interaction features).
3. Handle imbalance (class weights / sampling), time-based splitting.
4. Models: Logistic Regression baseline, RandomForest / XGBoost, final model LightGBM.
5. Evaluation: AUC, Precision@K, calibration, and explainability (feature importance).

**How to run (local).**
```bash
git clone https://github.com/<TU_USUARIO>/<REPO_NAME>.git
cd <REPO_NAME>
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Proyecto_final_telecom.ipynb
