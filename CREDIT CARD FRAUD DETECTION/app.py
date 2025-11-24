import streamlit as st
import pandas as pd
import pickle
import numpy as np

st.set_page_config(
    page_title="💳 Credit Card Fraud Detection",
    layout="centered"
)

# ----------------------
# Load trained model
# ----------------------
@st.cache_resource
def load_model():
    with open("models/fraud_model.pkl", "rb") as f:
        data = pickle.load(f)
    return data["model"], data["scaler"], data["features"], data["label_mapping"]

model, scaler, features, label_map = load_model()

st.title("💳 Credit Card Fraud Detection")
st.write("Enter transaction feature values to predict whether the transaction is **fraudulent** or **genuine**.")

# ----------------------
# Build input UI
# ----------------------
input_values = []

st.subheader("Transaction Details")

for feat in features:
    val = st.number_input(
        feat,
        value=0.0,
        step=0.01,
        format="%.6f",
        help="Enter numeric value for this feature"
    )
    input_values.append(val)

# ----------------------
# Prediction Button
# ----------------------
if st.button("Predict Fraud"):
    df = pd.DataFrame([input_values], columns=features)

    # Scale inputs
    df_scaled = scaler.transform(df)

    # Predict
    pred = model.predict(df_scaled)[0]
    label = label_map[pred]

    # Display result
    if label == "Fraud":
        st.error(f"⚠️ **Prediction: FRAUD DETECTED**")
    else:
        st.success(f"✅ **Prediction: GENUINE TRANSACTION**")

    # Show probability
    proba = model.predict_proba(df_scaled)[0][1]
    st.write(f"**Fraud Probability:** {proba:.4f}")
