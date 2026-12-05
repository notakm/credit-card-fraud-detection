# Credit Card Fraud Detection

End-to-end ML project: detect fraudulent card transactions in a highly imbalanced dataset (0.17% fraud), explain the predictions with SHAP, and serve the model through a FastAPI service and a Streamlit app, all containerised with Docker.

## Results (test set, 56,746 transactions, 95 frauds)

| Model | PR-AUC | ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| Dummy (always "normal") | 0.002 | 0.500 | 0.000 | 0.000 |
| Logistic Regression | 0.692 | 0.956 | 0.846 | 0.579 |
| Random Forest | 0.797 | 0.928 | 0.972 | 0.726 |
| **XGBoost @ threshold 0.208** | **0.826** | **0.975** | **0.948** | **0.768** |

The final model catches **73 of 95 frauds with about 4 false alarms** out of 56,651 normal transactions.

## Key decisions
- **PR-AUC as the main metric.** With 0.17% fraud, accuracy and ROC-AUC look great even for weak models. PR-AUC focuses on how good the flagged transactions are.
- **Imbalance handling tested, not assumed.** 5-fold CV PR-AUC: plain 0.843 ± 0.028, class weights 0.849 ± 0.028, SMOTE 0.848 ± 0.029, undersampling much worse (0.698 on test). The differences are smaller than the spread, so I kept **plain XGBoost** (simplest).
- **Threshold tuned on out-of-fold training scores** (target 80% recall), never on the test set, then checked on test once.
- **SHAP explainability.** Top features: V14, V4, V12, V10. Low V14/V12/V10 and high V4 push toward fraud.

## Project structure
```
notebooks/   01_eda.ipynb, 02_modeling.ipynb
api/         FastAPI service (/health, /predict)
app/         Streamlit demo + 100 sample test transactions
models/      trained model, scaler, threshold config
Dockerfile, docker-compose.yml
```

## Run it
**With Docker (easiest):**
```
docker compose up --build
```
- API docs: http://127.0.0.1:8000/docs
- Streamlit app: http://localhost:8501

**Without Docker:**
```
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --reload
streamlit run app/streamlit_app.py
```

## Data
[Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle, ULB): 284,807 European card transactions from 2013. Not included in the repo (150 MB). Download `creditcard.csv` into `data/` to rerun the notebooks. 1,081 duplicate rows were removed.

## Limitations
- V1–V28 are PCA-anonymised, so their real-world meaning is unknown.
- Only 95 test frauds, so small metric differences may be noise.
- Data is from 2013 and two days only. Fraud patterns change over time, so a real system would need monitoring and retraining.

## Learning notes
- [ML project checklist](docs/ML_CHECKLIST.md): the 11 questions this project followed, with pitfalls, for building a tabular ML project from scratch.

## Tech stack
Python · pandas · scikit-learn · XGBoost · imbalanced-learn · SHAP · FastAPI · Streamlit · Docker
