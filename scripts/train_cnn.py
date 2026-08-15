import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import copy
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_PATH = "data/processed/training_data/labelled_dataset.csv"

RAW_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
FEATURE_COLS = RAW_BANDS + ["evi"]  # same leakage-safe set as RF, for a fair comparison

CLASS_TO_INT = {"bare_soil": 0, "healthy": 1, "stressed": 2}

def df_to_tensors(df):
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["proxy_class"].map(CLASS_TO_INT).values.astype(np.int64)

    # Conv1d expects (batch, channels, sequence_length) — we treat each pixel's
    # spectral profile as a 1-channel sequence of 11 values
    X_tensor = torch.tensor(X).unsqueeze(1)  # shape: (N, 1, 11)
    y_tensor = torch.tensor(y)

    return X_tensor, y_tensor

class SpectralCNN(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.global_pool = nn.AdaptiveAvgPool1d(1)  # GlobalAvgPool across spectral dimension
        self.fc1 = nn.Linear(128, 64)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        # x shape: (batch, 1, 11)
        x = self.relu1(self.conv1(x))     # -> (batch, 64, 11)
        x = self.relu2(self.conv2(x))     # -> (batch, 128, 11)
        x = self.global_pool(x)           # -> (batch, 128, 1)
        x = x.squeeze(-1)                 # -> (batch, 128)
        x = self.relu3(self.fc1(x))       # -> (batch, 64)
        x = self.fc2(x)                   # -> (batch, n_classes) — raw logits, softmax applied by loss function
        return x

def train_model(model, X_train, y_train, X_val, y_val,
                 lr=1e-3, batch_size=64, max_epochs=100, patience=10):
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_model_state = None
    epochs_without_improvement = 0

    train_losses = []
    val_losses = []

    for epoch in range(max_epochs):
        model.train()
        epoch_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item() * X_batch.size(0)
        epoch_train_loss /= len(train_dataset)

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val).item()

        train_losses.append(epoch_train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1:3d}/{max_epochs} — train loss: {epoch_train_loss:.4f}, val loss: {val_loss:.4f}")

        # early stopping on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

    model.load_state_dict(best_model_state)
    print(f"\nRestored best model (val loss: {best_val_loss:.4f})")

    return model, train_losses, val_losses

def evaluate_cnn(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        preds = torch.argmax(outputs, dim=1).numpy()

    y_true = y_test.numpy()
    int_to_class = {v: k for k, v in CLASS_TO_INT.items()}
    labels_int = sorted(int_to_class.keys())
    labels_str = [int_to_class[i] for i in labels_int]

    acc = accuracy_score(y_true, preds)
    kappa = cohen_kappa_score(y_true, preds)

    print("\n=== CNN TEST SET EVALUATION ===")
    print(f"Test accuracy: {acc:.4f}")
    print(f"Test Cohen's Kappa: {kappa:.4f}")
    print(classification_report(y_true, preds, labels=labels_int, target_names=labels_str))

    cm = confusion_matrix(y_true, preds, labels=labels_int)
    print("Confusion matrix")
    print("Labels order:", labels_str)
    print(cm)

    return acc, kappa

def plot_training_curve(train_losses, val_losses, save_path="docs/cnn_training_curve.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train loss")
    plt.plot(val_losses, label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("1D CNN Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\nSaved training curve to {save_path}")

def main():
    df = pd.read_csv(DATA_PATH)

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    X_train, y_train = df_to_tensors(train_df)
    X_val, y_val = df_to_tensors(val_df)
    X_test, y_test = df_to_tensors(test_df)

    print("Train:", X_train.shape, y_train.shape)
    print("Val:  ", X_val.shape, y_val.shape)
    print("Test: ", X_test.shape, y_test.shape)
    print("\nClass mapping:", CLASS_TO_INT)
    print("Sample y_train values:", y_train[:10])
    print("Sample X_train row:", X_train[0])
    model = SpectralCNN(n_classes=3)
    test_output = model(X_train[:5])  # run 5 samples through untrained model
    print("\nModel output shape (should be [5, 3]):", test_output.shape)
    print("Sample output (raw logits):", test_output)
    model = SpectralCNN(n_classes=3)
    model, train_losses, val_losses = train_model(model, X_train, y_train, X_val, y_val)
    cnn_acc, cnn_kappa = evaluate_cnn(model, X_test, y_test)
    plot_training_curve(train_losses, val_losses)

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/cnn_baseline.pth")
    print("Saved CNN model to models/cnn_baseline.pth")

    print("\n=== RF vs CNN Comparison (test set) ===")
    print(f"{'Model':10s} {'Accuracy':>10s} {'Kappa':>10s}")
    print(f"{'RF':10s} {0.9865:>10.4f} {0.9797:>10.4f}")
    print(f"{'CNN':10s} {cnn_acc:>10.4f} {cnn_kappa:>10.4f}")

if __name__ == "__main__":
    main()