"""
BiLSTM Model using PyTorch (CPU-compatible, no AVX2 required).
Same architecture as the original TF version: 2x Bidirectional LSTM + Dense.
Provides a sklearn-compatible interface (train / predict).
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

torch.manual_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)


# ── PyTorch Module ─────────────────────────────────────────────────────────────
class _BiLSTMNet(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.bilstm1 = nn.LSTM(input_size, 128, batch_first=True, bidirectional=True)
        self.drop1   = nn.Dropout(0.3)
        self.bilstm2 = nn.LSTM(256, 64, batch_first=True, bidirectional=True)
        self.drop2   = nn.Dropout(0.3)
        self.fc1     = nn.Linear(128, 32)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.bilstm1(x)          # (B, T, 256)
        out    = self.drop1(out)
        out, _ = self.bilstm2(out)         # (B, T, 128)
        out    = self.drop2(out[:, -1, :]) # last timestep → (B, 128)
        out    = self.relu(self.fc1(out))
        return self.fc2(out).squeeze(-1)   # (B,)


# ── Sklearn-compatible Wrapper ─────────────────────────────────────────────────
class BiLSTMModel:
    """
    Wraps _BiLSTMNet with train() / predict() / save() / load().
    X arrays are numpy float32, shape (N, T, F).
    y arrays are numpy float32, shape (N,).
    """

    def __init__(self, input_shape: tuple):
        """input_shape = (lookback_window, n_features)"""
        _, n_features = input_shape
        self.device   = torch.device("cpu")
        self.model    = _BiLSTMNet(n_features).to(self.device)
        self.history  = {"loss": [], "val_loss": [], "mae": [], "val_mae": []}

    # ------------------------------------------------------------------
    def _to_tensor(self, arr):
        return torch.tensor(arr, dtype=torch.float32)

    # ------------------------------------------------------------------
    def train(self, X_train, y_train, X_val, y_val):
        """Train the BiLSTM. Returns history dict compatible with Keras-style."""
        train_ds = TensorDataset(self._to_tensor(X_train), self._to_tensor(y_train))
        val_ds   = TensorDataset(self._to_tensor(X_val),   self._to_tensor(y_val))

        train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
        val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE, shuffle=False)

        optimizer = Adam(self.model.parameters(), lr=config.LEARNING_RATE)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                      patience=5, min_lr=1e-6)
        criterion = nn.MSELoss()

        best_val_loss = float('inf')
        best_state    = None
        patience_cnt  = 0

        for epoch in range(config.EPOCHS):
            # ---- train ----
            self.model.train()
            train_loss, train_mae = 0.0, 0.0
            for Xb, yb in train_loader:
                optimizer.zero_grad()
                pred = self.model(Xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(Xb)
                train_mae  += torch.mean(torch.abs(pred - yb)).item() * len(Xb)

            train_loss /= len(train_ds)
            train_mae  /= len(train_ds)

            # ---- validate ----
            self.model.eval()
            val_loss, val_mae = 0.0, 0.0
            with torch.no_grad():
                for Xb, yb in val_loader:
                    pred = self.model(Xb)
                    val_loss += criterion(pred, yb).item() * len(Xb)
                    val_mae  += torch.mean(torch.abs(pred - yb)).item() * len(Xb)

            val_loss /= len(val_ds)
            val_mae  /= len(val_ds)

            scheduler.step(val_loss)

            self.history["loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["mae"].append(train_mae)
            self.history["val_mae"].append(val_mae)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1:3d}/{config.EPOCHS} — "
                      f"loss: {train_loss:.4f}  val_loss: {val_loss:.4f}  "
                      f"mae: {train_mae:.4f}  val_mae: {val_mae:.4f}")

            # ---- early stopping ----
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state    = {k: v.clone() for k, v in self.model.state_dict().items()}
                patience_cnt  = 0
            else:
                patience_cnt += 1
                if patience_cnt >= config.PATIENCE:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        # restore best weights
        if best_state:
            self.model.load_state_dict(best_state)

        # Return a history-like object
        return type("History", (), {"history": self.history})()

    # ------------------------------------------------------------------
    def predict(self, X) -> np.ndarray:
        self.model.eval()
        loader = DataLoader(
            TensorDataset(self._to_tensor(X)),
            batch_size=config.BATCH_SIZE, shuffle=False
        )
        preds = []
        with torch.no_grad():
            for (Xb,) in loader:
                preds.append(self.model(Xb).numpy())
        return np.concatenate(preds)

    # ------------------------------------------------------------------
    def save(self, path: str):
        full_path = os.path.join(config.MODELS_DIR, path)
        torch.save(self.model.state_dict(), full_path)
        print(f"  BiLSTM model saved to {full_path}")

    def load(self, path: str):
        full_path = os.path.join(config.MODELS_DIR, path)
        self.model.load_state_dict(torch.load(full_path, map_location=self.device))
        self.model.eval()
