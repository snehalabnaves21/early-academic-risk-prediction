import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_and_preprocess(path):
    # Load dataset
    df = pd.read_csv(path, sep=";")

    # Drop G1 and G2 (avoid data leakage)
    df = df.drop(["G1", "G2"], axis=1)

    # Convert G3 into risk levels
    def risk_label(score):
        if score <= 9:
            return "High"
        elif score <= 13:
            return "Medium"
        else:
            return "Low"

    df["risk_level"] = df["G3"].apply(risk_label)

    # Drop original G3
    df = df.drop("G3", axis=1)

    # Separate features and target FIRST
    X = df.drop("risk_level", axis=1)
    y = df["risk_level"]

    # One-hot encode ONLY features
    X = pd.get_dummies(X, drop_first=True)

    # Encode target labels
    le = LabelEncoder()
    y = le.fit_transform(y)

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test, X.columns, le