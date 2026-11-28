import streamlit as st
import joblib
import pandas as pd

model = joblib.load("churn_model.pkl")

st.title("Customer Churn Predictor")
st.write("Enter a customer's details to see if they are likely to leave.")

tenure = st.number_input("Tenure (months with the company)", 0, 72, 12)
contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0)

if st.button("Predict"):
    row = pd.DataFrame(
        [[tenure, contract, monthly]],
        columns=["tenure", "Contract", "MonthlyCharges"],
    )
    prob = model.predict_proba(row)[0][1]
    if prob >= 0.5:
        st.error(f"Likely to leave (probability of leaving: {prob:.0%})")
    else:
        st.success(f"Likely to stay (probability of leaving: {prob:.0%})")