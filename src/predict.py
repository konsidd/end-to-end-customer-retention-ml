import joblib
import pandas as pd
import numpy as np
from src.preprocess import preprocess_data

MODEL_PATH = "models/churn_model.pkl"

def predict(raw_df: pd.DataFrame):
    model = joblib.load(MODEL_PATH)

    # 🔑 preprocess raw input
    df = raw_df.copy()

    # Feature engineering (same as training)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()

    df["Monetary"] = df["MonthlyCharges"]
    df["Recency"] = df["tenure"]

    SERVICE_COLS = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]

    df["Frequency"] = df[SERVICE_COLS].apply(
        lambda x: (x == "Yes").sum(), axis=1
    )

    df["ValueSegment"] = pd.qcut(
        df["Monetary"], q=3, labels=["Low Value", "Medium Value", "High Value"]
    )

    # 🔮 Predict
    probs = model.predict_proba(df)[:, 1]
    df["churn_probability"] = probs

    df["RiskSegment"] = pd.cut(
        probs, bins=[0, 0.4, 0.7, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )

    df["ActionGroup"] = np.where(
        (df["RiskSegment"] == "High Risk") & (df["ValueSegment"] == "High Value"),
        "Strong Retention Offer",
        np.where(
            (df["RiskSegment"] == "Low Risk") & (df["ValueSegment"] == "High Value"),
            "Early Access / Loyalty",
            np.where(
                (df["RiskSegment"] == "High Risk") & (df["ValueSegment"] == "Low Value"),
                "Low Priority / Let Churn",
                "Standard Monitoring"
            )
        )
    )

    return df
