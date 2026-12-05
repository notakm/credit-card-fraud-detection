from fastapi import FastAPI
from pydantic import BaseModel, create_model
import joblib
import pandas as pd

model  = joblib.load("models/xgb_model.joblib")
scaler = joblib.load("models/scaler.joblib")
config = joblib.load("models/config.joblib")
FEATURES, THRESHOLD = config["features"], config["threshold"]

Transaction = create_model("Transaction", **{f: (float, ...) for f in FEATURES})

app = FastAPI(title="Credit Card Fraud Detection API")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(tx: Transaction):
    row = pd.DataFrame([tx.model_dump()])[FEATURES]
    score = float(model.predict_proba(scaler.transform(row))[0, 1])
    return {"fraud_probability": round(score, 4),
            "is_fraud": score >= THRESHOLD,
            "threshold": THRESHOLD}