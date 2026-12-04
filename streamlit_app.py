
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("customer_churn_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# App title
st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether a telecommunications customer "
    "is likely to leave the business."
)

st.divider()

# Customer inputs
st.subheader("Enter Customer Information")

tenure = st.number_input(
    "Customer Tenure (Months)",
    min_value=0,
    max_value=72,
    value=12
)

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

monthly_charges = st.number_input(
    "Monthly Charges ($)",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

# Prediction button
if st.button("Predict Customer Churn"):

    customer = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
}])

    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0][1]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Likely to Leave")
    else:
        st.success("✅ Likely to Stay")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "This is a machine learning estimate, "
        "not a guarantee of customer behaviour."
    )
