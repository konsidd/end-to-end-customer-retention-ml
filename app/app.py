import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
from src.predict import predict

st.title("Customer Churn Prediction System")

uploaded_file = st.file_uploader("Upload Customer data CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    result = predict(df)
    st.dataframe(
        result[[
            "customerID",
            "churn_probability",
            "RiskSegment",
            "ActionGroup"
        ]]
    )
    
    
    