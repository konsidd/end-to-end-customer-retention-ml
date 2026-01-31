End-to-End Customer Churn Prediction (Batch ML System)

📌 Project Overview:

An industry-style batch machine learning system to predict customer churn and recommend retention actions based on customer risk and value.
Designed to mirror real-world data science workflows, where churn models are typically run as scheduled batch jobs, not real-time APIs.


🎯 Business Objective:

Identify customers likely to churn
Prioritize high-value customers
Translate predictions into actionable retention strategies


🧠 Approach:

RFM-style feature engineering (Recency, Frequency, Monetary)
Customer segmentation (Value & Engagement)
Logistic Regression with class weighting
Recall prioritized to minimize missed churners
Business-driven decision rules on top of model output


System Flow:
Raw Data → Preprocessing → Model Prediction
        → Risk & Value Segmentation
        → Retention Action Recommendations


📊 Retention Strategy Logic:
Risk Level	Customer Value	Action
High Risk	High Value	Strong Retention Offer
Low Risk	High Value	Loyalty / Early Access
High Risk	Low Value	Low Priority
Others	    —	        Standard Monitoring


▶️ How to Run:

Install dependencies
pip install -r requirements.txt

Train the model
python src/train_model.py

Run batch predictions
python src/predict.py --input data/new_customers.csv --output predictions.csv


Output includes:

churn probability
risk segment
value segment
recommended retention action


🛠️ Tech Stack:

Python
Pandas, NumPy
Scikit-learn
Joblib
Batch / CLI-based ML workflow


📈 Monitoring & Retraining (Design):

Monitor feature distribution drift (e.g., PSI)
Track recall degradation
Retrain quarterly or upon significant data drift


✅ Key Highlights:

End-to-end ML pipeline
Production-style batch inference
Business-aware evaluation & decisions
Clean, modular, reusable code

🔮 Future Improvements:

Automated retraining
Model versioning
Workflow orchestration (Airflow)
Cloud deployment

📌 Note:

This project focuses on realistic industry practices rather than overengineering with unnecessary APIs or UI layers.
