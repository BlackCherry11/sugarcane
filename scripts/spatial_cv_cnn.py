import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import copy
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.metrics import accuracy_score, cohen_kappa_score

# --- Config -----------------------------------------------------------------

DATA_PATH = "data/processed/training_data/labelled_dataset.csv"

RAW_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
FEATURE_COLS = RAW_BANDS + ["evi"]  # same leakage-safe set used everywhere else

CLASS_TO_INT = {"bare_soil": 0, "healthy": 1, "stressed": 2}

# Number of CV folds. The RF spatial CV uses all 100 blocks (true leave-one-
# block-out). Retraining a CNN with early stopping 100 times is expensive, so
# this groups the 100 blocks into N_FOLDS larger folds instead - still a
# genuine spatial leave-block-group-out CV, just coarser. Set to 100 for a
# direct match to the RF's granularity if you have the compute time.
N_FOLDS = 20

INTERNAL_VAL_FRACTION = 0.15  # slice of each fold's TRAINING blocks reserved
                               # for early-stopping validation (never touches
                               # the held-out test fold)
RANDOM_SEED = 42


# --- Model (identical to train_cnn.py) ---------------------------------------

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


def rows_to_tensors(df):
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["proxy_class"].map(CLASS_TO_INT).values.astype(np.int64)
    X_tensor = torch.tensor(X).unsqueeze(1)  # (N, 1, 11)
    y_tensor = torch.tensor(y)
    return X_tensor, y_tensor


def train_model_silent(model, X_train, y_train, X_val, y_val,
                        lr=1e-3, batch_size=64, max_epochs=100, patience=10):
    """Same training loop as train_cnn.py's train_model(), with per-epoch
    printing removed since this runs inside a CV loop (would otherwise print
    thousands of lines)."""
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_model_state = None
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_model_state)
    return model


def spatial_cv_cnn(df, n_folds=N_FOLDS):
    X_all = df[FEATURE_COLS]
    y_all = df["proxy_class"]
    groups = df["block_id"]

    n_blocks = groups.nunique()
    print(f"\n=== CNN spatial CV: {n_blocks} blocks grouped into {n_folds} folds ===")

    gkf = GroupKFold(n_splits=n_folds)

    fold_accuracies = []
    fold_kappas = []

    for fold_idx, (trainval_idx, test_idx) in enumerate(gkf.split(X_all, y_all, groups)):
        trainval_df = df.iloc[trainval_idx]
        test_df = df.iloc[test_idx]

        # Carve an internal validation slice out of this fold's training
        # portion only, for early stopping. The held-out test fold is never
        # used for anything but final scoring.
        train_df, val_df = train_test_split(
            trainval_df,
            test_size=INTERNAL_VAL_FRACTION,
            stratify=trainval_df["proxy_class"],
            random_state=RANDOM_SEED,
        )

        X_train, y_train = rows_to_tensors(train_df)
        X_val, y_val = rows_to_tensors(val_df)
        X_test, y_test = rows_to_tensors(test_df)

        torch.manual_seed(RANDOM_SEED + fold_idx)
        model = SpectralCNN(n_classes=3)
        model = train_model_silent(model, X_train, y_train, X_val, y_val)

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_test), dim=1).numpy()
        y_true = y_test.numpy()

        acc = accuracy_score(y_true, preds)
        kappa = cohen_kappa_score(y_true, preds) if len(set(y_true)) > 1 else np.nan

        fold_accuracies.append(acc)
        fold_kappas.append(kappa)

        print(f"Fold {fold_idx + 1:2d}/{n_folds}: "
              f"test blocks={test_df['block_id'].nunique():3d}, "
              f"n_test={len(test_df):5d}, acc={acc:.4f}, kappa={kappa:.4f}")

    fold_accuracies = np.array(fold_accuracies)
    fold_kappas = np.array(fold_kappas)

    print(f"\nMean accuracy across {n_folds} folds: {fold_accuracies.mean():.4f} "
          f"(std: {fold_accuracies.std():.4f})")
    print(f"Mean Kappa across folds (excluding single-class folds): "
          f"{np.nanmean(fold_kappas):.4f}")
    print(f"Min fold accuracy: {fold_accuracies.min():.4f}, "
          f"Max fold accuracy: {fold_accuracies.max():.4f}")

    return fold_accuracies, fold_kappas


def main():
    df = pd.read_csv(DATA_PATH)
    spatial_cv_cnn(df, n_folds=N_FOLDS)


if __name__ == "__main__":
    main()
