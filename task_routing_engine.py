
---

# ✅ **2. AI-ASSISTED TASK ROUTING ENGINE**

## **📌 task_routing_engine.py**

```python
"""
AI-Assisted Task Routing Engine
-------------------------------
Classifies incoming requests and routes them to
appropriate operational teams using ML (Logistic Regression).
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# ---- TRAINING DATA ----
training_texts = [
    "reset password", "forgot password", "unable to login",
    "course registration issue", "add new subject", "drop course",
    "fee receipt", "payment issue", "refund request"
]

labels = [
    "Account Team", "Account Team", "Account Team",
    "Academic Team", "Academic Team", "Academic Team",
    "Finance Team", "Finance Team", "Finance Team"
]


# ---- TRAIN CLASSIFIER ----
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(training_texts)

model = LogisticRegression()
model.fit(X, labels)


# ---- ROUTING FUNCTION ----
def route_task(text: str) -> str:
    x = vectorizer.transform([text])
    return model.predict(x)[0]


def main():
    test_tasks = [
        "I can't log into my account",
        "Need to change a registered course",
        "Please provide a payment confirmation"
    ]

    print("=== TASK ROUTING ENGINE ===")
    for t in test_tasks:
        print(f"{t} --> {route_task(t)}")


if __name__ == "__main__":
    main()
