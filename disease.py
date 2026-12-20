
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🩺",
    layout="centered"
)

# Load trained models
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_models():
    model = joblib.load(
        BASE_DIR / "decision_tree_model.joblib"
    )
    le = joblib.load(
        BASE_DIR / "label_encoder.joblib"
    )
    return model, le

model, le = load_models()

st.title("🩺 Disease Prediction System")
st.write("Enter the age and symptoms below.")

# Patient inputs
age = st.number_input(
    "Age", min_value=1, max_value=120, value=25
)

fever = st.selectbox("Fever", ["No", "Yes"])
cough = st.selectbox("Cough", ["No", "Yes"])
headache = st.selectbox("Headache", ["No", "Yes"])
fatigue = st.selectbox("Fatigue", ["No", "Yes"])
nausea = st.selectbox("Nausea", ["No", "Yes"])
body_pain = st.selectbox("Body Pain", ["No", "Yes"])
sneezing = st.selectbox("Sneezing", ["No", "Yes"])

if st.button("Predict Disease"):

    new_customer = pd.DataFrame([{
        "age": age,
        "fever": fever,
        "cough": cough,
        "headache": headache,
        "fatigue": fatigue,
        "nausea": nausea,
        "body_pain": body_pain,
        "sneezing": sneezing
    }])

    # Encode Yes/No values
    new_customer = new_customer.replace({
        "Yes": 1,
        "No": 0
    })

    # Match training feature order
    new_customer = new_customer[
        model.feature_names_in_
    ]

    # Predict disease
    prediction = model.predict(new_customer)

    predicted_disease = le.inverse_transform(
        prediction
    )

    st.success(
        f"Predicted Disease: {predicted_disease[0]}"
    )

st.warning(
    "Educational demonstration using synthetic data. "
    "Not intended for medical diagnosis or treatment."
)
