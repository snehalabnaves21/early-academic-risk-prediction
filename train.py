import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score

from preprocess import load_and_preprocess

print("Training started...")

# Load data
X_train, X_test, y_train, y_test, feature_names, le = load_and_preprocess(
    "data/student-mat.csv"
)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

results = {}
best_model = None
best_f1 = 0

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    cv_score = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro").mean()

    print(f"\n{name}")
    print("Accuracy:", round(acc, 4))
    print("Macro F1:", round(f1, 4))
    print("5-Fold CV F1:", round(cv_score, 4))

    results[name] = f1

    if f1 > best_f1:
        best_f1 = f1
        best_model = model

# Save best model
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(le, "models/label_encoder.pkl")

print("\nBest model saved successfully!")

# Confusion Matrix
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test)
plt.title("Confusion Matrix - Best Model")
plt.show()