import streamlit as st
import numpy as np
import pickle

import os
import pickle

BASE_DIR = os.path.dirname(__file__)

model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"), "rb"))
st.title("🏥 Insurance Cost Prediction")

st.write("Enter details to predict insurance charges")

# Inputs
age = st.slider("Age", 18, 65, 25)
bmi = st.slider("BMI", 10.0, 50.0, 25.0)
smoker = st.selectbox("Smoker", ["No", "Yes"])

# Convert input
smoker_yes = 1 if smoker == "Yes" else 0

# Prediction
if st.button("Predict"):
    X = np.array([[age, bmi, smoker_yes]])
    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)

    st.success(f"💰 Predicted Charges: ₹ {prediction[0]:,.2f}")