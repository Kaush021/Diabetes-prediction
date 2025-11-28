import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Diabetes Prediction System", layout="centered")

st.title("🩺 Diabetes Prediction System")
st.write("Enter patient details below:")

model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

fields = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

values = []
for f in fields:
    val = st.number_input(f, 0.0)
    values.append(val)

if st.button("Predict"):
    arr = np.array([values])
    arr_scaled = scaler.transform(arr)

    pred = model.predict(arr_scaled)[0]
    prob = model.predict_proba(arr_scaled)[0][1]

    if pred == 1:
        st.error(f"⚠ High Diabetes Risk ({prob:.2f} probability)")
    else:
        st.success(f"✔ Low Diabetes Risk ({prob:.2f} probability)")