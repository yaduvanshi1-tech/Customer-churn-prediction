import sys
import os
import streamlit as st
import pandas as pd
import joblib
from Feature_engineering import add_features
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))



# Load model safely
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "XGBoost.pkl")

model = joblib.load(MODEL_PATH) #Best model

# Streamlit UI 
st.title("Bank Customer Churn Prediction")

st.markdown("Enter customer details below to predict churn probability:")

# Input fields
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
country = st.selectbox("Country", ["France", "Spain", "Germany"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", min_value=18, max_value=100, value=35)
tenure = st.number_input("Tenure (years)", min_value=0, max_value=10, value=3)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
products_number = st.number_input("Number of Products", min_value=1, max_value=4, value=2)
credit_card = st.selectbox("Has Credit Card?", [0, 1])
active_member = st.selectbox("Is Active Member?", [0, 1])
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

#Prepare Data 
input_dict = {
    "credit_score": [credit_score],
    "age": [age],
    "tenure": [tenure],
    "balance": [balance],
    "products_number": [products_number],
    "credit_card": [credit_card],
    "active_member": [active_member],
    "estimated_salary": [estimated_salary],
    "country_France": [1 if country=="France" else 0],
    "country_Germany": [1 if country=="Germany" else 0],
    "gender_Male": [1 if gender=="Male" else 0]
}

input_df = pd.DataFrame(input_dict)
input_df = add_features(input_df)

# ---------------- Predict ----------------
if st.button("Predict Churn"):
    prob = model.predict_proba(input_df)[:,1][0]
    st.success(f"Churn Probability: {prob*100:.2f}%")
