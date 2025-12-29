import streamlit as st
import pandas as pd
import joblib

# Page setup
st.set_page_config(page_title="Student Risk Predictor")

# Load model and features
model = joblib.load("../models/student_risk_model.pkl")
features = joblib.load("../models/model_features.pkl")

st.title("🎓 Student Academic Risk Predictor")
st.write("Fill in the details to predict academic risk.")

# -------- INPUTS --------
absences = st.number_input("Absences", min_value=0, max_value=50, value=5)
failures = st.number_input("Past Failures", min_value=0, max_value=4, value=0)

weekly_studytime = st.selectbox(
    "Weekly Study Time",
    options=[1, 2, 3, 4],
    help="1: very low, 4: very high"
)

freetime = st.selectbox(
    "Free Time After School",
    options=[1, 2, 3, 4, 5]
)

weekday_alcohol = st.selectbox(
    "Weekday Alcohol Consumption",
    options=[1, 2, 3, 4, 5]
)

weekend_alcohol = st.selectbox(
    "Weekend Alcohol Consumption",
    options=[1, 2, 3, 4, 5]
)

internet = st.selectbox("Internet Access", ["yes", "no"])
family_support = st.selectbox("Family Educational Support", ["yes", "no"])

# -------- FEATURE ENGINEERING --------
attendance_score = 1 - (absences / 50)
study_consistency = weekly_studytime / (freetime + 1)
alcohol_risk = (weekday_alcohol * 0.6) + (weekend_alcohol * 0.4)
academic_risk_index = (1 - attendance_score) + failures + alcohol_risk

input_data = {
    "attendance_score": attendance_score,
    "study_consistency": study_consistency,
    "alcohol_risk": alcohol_risk,
    "academic_risk_index": academic_risk_index,
    "failures": failures,
    "internet_access_yes": 1 if internet == "yes" else 0,
    "family_edu_supp_yes": 1 if family_support == "yes" else 0
}

input_df = pd.DataFrame([input_data])

# Match training feature order
for col in features:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[features]

# -------- PREDICTION --------
if st.button("Predict"):
    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.success("✅ Student is likely to PASS")
    else:
        st.error("⚠️ Student is at ACADEMIC RISK")
