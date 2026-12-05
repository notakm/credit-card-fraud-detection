from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
model  = joblib.load(ROOT / "models" / "xgb_model.joblib")
scaler = joblib.load(ROOT / "models" / "scaler.joblib")
config = joblib.load(ROOT / "models" / "config.joblib")
FEATURES, THRESHOLD = config["features"], config["threshold"]
sample = pd.read_csv(Path(__file__).parent / "sample_transactions.csv")

st.title("💳 Credit Card Fraud Detector")
st.caption(f"XGBoost model · decision threshold {THRESHOLD:.3f}")


i = st.selectbox("Pick a test transaction", sample.index,
                 format_func=lambda k: f"#{k}  (true label: "
                 f"{'FRAUD' if sample.loc[k, 'Class'] == 1 else 'normal'})")
tx = sample.loc[i, FEATURES].copy()


st.subheader("Adjust the most important features")
for f in ["V14", "V4", "V12", "V10"]:
    lo, hi = float(sample[f].min()) - 2, float(sample[f].max()) + 2
    tx[f] = st.slider(f, lo, hi, float(tx[f]))

if st.button("Check transaction", type="primary"):
    score = float(model.predict_proba(scaler.transform(tx.to_frame().T))[0, 1])
    if score >= THRESHOLD:
        st.error(f"🚨 FRAUD: probability {score:.1%}")
    else:
        st.success(f"✅ Normal: probability of fraud {score:.1%}")
    st.progress(score)