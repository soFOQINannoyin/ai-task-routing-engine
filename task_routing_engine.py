"""
AI-Assisted Task Routing Engine
-------------------------------
This project simulates an ML-driven routing engine used in Ops / HR / Talent teams
to classify incoming employee/partner requests and route them to the correct team.

Model Used:
- Logistic Regression (multi-class)
- TF-IDF Vectorizer (NLP text features)

Outputs:
- Category prediction
- Team assignment
- Confidence level (probability)
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# -------------------------------------------------------------
# LOAD TRAINING DATA
# -------------------------------------------------------------
def load_training_data():
    return pd.read_csv("../data/training_data.csv")


# -------------------------------------------------------------
# TRAIN MODEL
# -------------------------------------------------------------
def train_model(df):
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df["Request"])
    y = df["Team"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    return model, vectorizer


# -------------------------------------------------------------
# PREDICT TASK ROUTING
# -------------------------------------------------------------
def route_request(model, vectorizer, text: str):
    x = vectorizer.transform([text])
    prediction = model.predict(x)[0]
    confidence = max(model.predict_proba(x)[0])
    return prediction, round(confidence * 100, 2)


# -------------------------------------------------------------
# MAIN REPORTING PIPELINE
# -------------------------------------------------------------
def main():

    print("\n=== AI TASK ROUTING ENGINE ===\n")

    df = load_training_data()
    model, vectorizer = train_model(df)

    test_df = pd.read_csv("../data/test_requests.csv")

    for req in test_df["Request"]:
        team, conf = route_request(model, vectorizer, req)
        print(f"Request: {req}")
        print(f"Routed To: {team} (Confidence: {conf}%)\n")


if __name__ == "__main__":
    main()
