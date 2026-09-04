import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar

DATA_PATH = "data/processed/training_data/labelled_dataset.csv"
RF_MODEL_PATH = "models/rf_baseline.pkl"
CNN_MODEL_PATH = "models/cnn_baseline.pth"

RAW_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
FEATURE_COLS = RAW_BANDS + ["evi"]
CLASS_TO_INT = {"bare_soil": 0, "healthy": 1, "stressed": 2}
INT_TO_CLASS = {v: k for k, v in CLASS_TO_INT.items()}


# --- Same CNN architecture as train_cnn.py, needed to load the saved weights ---
class SpectralCNN(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(128, 64)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.global_pool(x)
        x = x.squeeze(-1)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return x


def no_ml_baseline_predict(df):
    """Naive univariate NDVI threshold, matching the paper's description:
    a simple rule using only NDVI, not the full multi-index labelling logic.
    NDVI < 0.2 -> bare_soil, NDVI > 0.6 -> healthy, else -> stressed.
    Adjust these cutoffs here if your actual no-ML baseline script used
    different ones - this is a best-effort reconstruction from the paper's
    description ("a naive, univariate NDVI threshold")."""
    ndvi = df["ndvi"].values
    preds = np.full(len(df), CLASS_TO_INT["stressed"])  # default middle class
    preds[ndvi < 0.2] = CLASS_TO_INT["bare_soil"]
    preds[ndvi > 0.6] = CLASS_TO_INT["healthy"]
    return preds


def main():
    df = pd.read_csv(DATA_PATH)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    y_true = test_df["proxy_class"].map(CLASS_TO_INT).values

    # --- No-ML baseline ---
    no_ml_preds = no_ml_baseline_predict(test_df)
    no_ml_acc = accuracy_score(y_true, no_ml_preds)
    no_ml_kappa = cohen_kappa_score(y_true, no_ml_preds)
    no_ml_f1 = f1_score(y_true, no_ml_preds, average=None, labels=[0, 1, 2])

    print("=== No-ML Baseline (test set) ===")
    print(f"Accuracy: {no_ml_acc:.4f}")
    print(f"Kappa:    {no_ml_kappa:.4f}")
    print(f"Per-class F1 [bare_soil, healthy, stressed]: {np.round(no_ml_f1, 2)}")

    # --- RF predictions ---
    rf_model = joblib.load(RF_MODEL_PATH)
    X_test_rf = test_df[FEATURE_COLS]
    rf_preds_str = rf_model.predict(X_test_rf)
    rf_preds = pd.Series(rf_preds_str).map(CLASS_TO_INT).values

    # --- CNN predictions ---
    cnn_model = SpectralCNN(n_classes=3)
    cnn_model.load_state_dict(torch.load(CNN_MODEL_PATH, map_location="cpu"))
    cnn_model.eval()
    X_test_cnn = torch.tensor(test_df[FEATURE_COLS].values.astype(np.float32)).unsqueeze(1)
    with torch.no_grad():
        cnn_preds = torch.argmax(cnn_model(X_test_cnn), dim=1).numpy()

    print(f"\nRF test accuracy check:  {accuracy_score(y_true, rf_preds):.4f} (should match paper's 0.9865)")
    print(f"CNN test accuracy check: {accuracy_score(y_true, cnn_preds):.4f} (should match paper's 0.9876)")

    # --- McNemar's test: RF vs CNN on the same test set ---
    # Contingency table of correct/incorrect agreement between the two models
    rf_correct = (rf_preds == y_true)
    cnn_correct = (cnn_preds == y_true)

    both_correct = np.sum(rf_correct & cnn_correct)
    rf_only = np.sum(rf_correct & ~cnn_correct)
    cnn_only = np.sum(~rf_correct & cnn_correct)
    both_wrong = np.sum(~rf_correct & ~cnn_correct)

    table = [[both_correct, rf_only],
             [cnn_only, both_wrong]]

    print("\n=== McNemar's Test: RF vs CNN (test set) ===")
    print(f"Both correct:   {both_correct}")
    print(f"RF only correct: {rf_only}")
    print(f"CNN only correct: {cnn_only}")
    print(f"Both wrong:     {both_wrong}")

    result = mcnemar(table, exact=(rf_only + cnn_only < 25), correction=True)
    print(f"\nMcNemar statistic: {result.statistic:.4f}")
    print(f"p-value: {result.pvalue:.4f}")
    if result.pvalue < 0.05:
        print("=> Statistically significant difference between RF and CNN (p < 0.05)")
    else:
        print("=> No statistically significant difference between RF and CNN (p >= 0.05) "
              "- supports describing them as 'not statistically distinguishable'")


if __name__ == "__main__":
    main()
