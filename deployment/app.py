
import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline
model_path = os.path.join(os.path.dirname(__file__), "best_insurance_model_v1.joblib")
model = joblib.load(model_path)

st.title("Insurance Charges Prediction")
st.write("""
This application predicts the insurance charges based on the provided features.
Enter the required information and click on the 'Predict' button to get the prediction.
""")

age = st.number_input("Age", min_value=18, max_value=100, value=25)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0)
children = st.slider("Number of Children", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["northeast", "southeast", "southwest", "northwest"])

input_data = pd.DataFrame({
    "age": [age],
    "sex": [sex],
    "bmi": [bmi],
    "children": [children],
    "smoker": [smoker],
    "region": [region]
})

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    st.subheader("Prediction")
    st.success(f"The predicted insurance charges are: ${prediction[0]:.2f}")
