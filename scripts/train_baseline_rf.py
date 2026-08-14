import joblib
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

DATA_PATH = "data/processed/training_data/labelled_dataset.csv"

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report

RAW_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

FEATURE_SETS = {
    "full_with_indices": RAW_BANDS + ["ndvi", "ndre", "ndwi", "evi"],
    "leakage_safe": RAW_BANDS + ["evi"],
}

def run_baseline(df, feature_cols, label):
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    X_train, y_train = train_df[feature_cols], train_df["proxy_class"]
    X_val, y_val = val_df[feature_cols], val_df["proxy_class"]

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_val)
    acc = accuracy_score(y_val, preds)
    kappa = cohen_kappa_score(y_val, preds)

    print(f"\n=== Baseline RF — {label} ({len(feature_cols)} features) ===")
    print(f"Features: {feature_cols}")
    print(f"Val accuracy: {acc:.4f}")
    print(f"Val Cohen's Kappa: {kappa:.4f}")
    print(classification_report(y_val, preds))

    return clf

from sklearn.model_selection import GridSearchCV, PredefinedSplit

def tune_leakage_safe(df):
    feature_cols = FEATURE_SETS["leakage_safe"]

    trainval_df = df[df["split"].isin(["train", "val"])].copy()
    X = trainval_df[feature_cols]
    y = trainval_df["proxy_class"]

    # PredefinedSplit: -1 means "always train", 0 means "always validate"
    # this forces GridSearchCV to respect your existing spatial-block train/val split
    # instead of doing its own random k-fold shuffle
    test_fold = trainval_df["split"].map({"train": -1, "val": 0}).values
    ps = PredefinedSplit(test_fold)

    param_grid = {
        "n_estimators": [100, 200, 400],
        "max_depth": [None, 10, 20, 30],
        "min_samples_leaf": [1, 2, 4],
    }

    base_clf = RandomForestClassifier(random_state=42, n_jobs=-1)

    grid = GridSearchCV(
        base_clf,
        param_grid,
        cv=ps,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X, y)

    print("\n=== GridSearchCV results (leakage_safe) ===")
    print(f"Best params: {grid.best_params_}")
    print(f"Best val accuracy: {grid.best_score_:.4f}")

    return grid.best_estimator_, grid.best_params_


from sklearn.metrics import confusion_matrix
import numpy as np

def evaluate_on_test(model, df, feature_cols):
    test_df = df[df["split"] == "test"]
    X_test, y_test = test_df[feature_cols], test_df["proxy_class"]

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    kappa = cohen_kappa_score(y_test, preds)

    print("\n=== FINAL TEST SET EVALUATION (leakage_safe, tuned) ===")
    print(f"Test accuracy: {acc:.4f}")
    print(f"Test Cohen's Kappa: {kappa:.4f}")
    print(classification_report(y_test, preds))

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, preds, labels=labels)
    print("Confusion matrix")
    print("Labels order:", labels)
    print(cm)

    print("\n=== Feature importances ===")
    importances = sorted(
        zip(feature_cols, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    for name, imp in importances:
        print(f"{name:6s} {imp:.4f}")

def main():
    df = pd.read_csv(DATA_PATH)

    for label, feature_cols in FEATURE_SETS.items():
        run_baseline(df, feature_cols, label)

    best_model, best_params = tune_leakage_safe(df)
    feature_cols = FEATURE_SETS["leakage_safe"]
    evaluate_on_test(best_model, df, feature_cols)
    os.makedirs("models", exist_ok=True)
    model_path = "models/rf_baseline.pkl"
    joblib.dump(best_model, model_path)
    print(f"\nSaved tuned model to {model_path}")

if __name__ == "__main__":
    main()