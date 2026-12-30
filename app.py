
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("heart_disease_model.pkl")

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️"
)

st.title("❤️ Heart Disease Prediction")
st.write("Enter patient details to predict heart disease.")

# Patient inputs
age = st.number_input("Age", 1, 120, 40)

sex = st.selectbox("Sex", ["M", "F"])

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "ASY", "TA"]
)

resting_bp = st.number_input("Resting Blood Pressure", 0, 250, 120)

cholesterol = st.number_input("Cholesterol", 0, 700, 200)

fasting_bs = st.selectbox("Fasting Blood Sugar", [0, 1])

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.number_input("Maximum Heart Rate", 40, 250, 150)

exercise_angina = st.selectbox(
    "Exercise Angina",
    ["N", "Y"]
)

oldpeak = st.number_input(
    "Oldpeak",
    min_value=-3.0,
    max_value=10.0,
    value=0.0
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)

# Prediction button
if st.button("Predict Heart Disease"):

    input_data = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Heart Disease Predicted")
    else:
        st.success("No Heart Disease Predicted")

    st.caption(
        "This is an educational machine-learning prediction, "
        "not a medical diagnosis."
    )
