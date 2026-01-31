def preprocess_data(data):
    import pandas as pd
    import numpy as np

    SERVICE_COLS = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]

    # Load data
    if isinstance(data, str):
        df = pd.read_csv(data)
        training_mode = True
    else:
        df = data.copy()
        training_mode = False

    # Fix TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()

    # Feature engineering
    df["Monetary"] = df["MonthlyCharges"]
    df["Recency"] = df["tenure"]

    df["Frequency"] = df[SERVICE_COLS].apply(
        lambda x: (x == "Yes").sum(), axis=1
    )

    # Segmentation
    if training_mode:
        df["ValueSegment"] = pd.qcut(
            df["Monetary"], q=3,
            labels=["Low Value", "Medium Value", "High Value"]
        )
        df["EngagementSegment"] = pd.qcut(
            df["Frequency"], q=3,
            labels=["Low Engagement", "Medium Engagement", "High Engagement"]
        )
    else:
        # Rule-based segmentation for single customer
        df["ValueSegment"] = np.where(
            df["Monetary"] >= 70, "High Value",
            np.where(df["Monetary"] >= 40, "Medium Value", "Low Value")
        )

        df["EngagementSegment"] = np.where(
            df["Frequency"] >= 6, "High Engagement",
            np.where(df["Frequency"] >= 3, "Medium Engagement", "Low Engagement")
        )

    return df
