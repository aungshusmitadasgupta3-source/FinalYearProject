import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import flwr as fl

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from models.mlp_model import create_model, get_model_parameters, set_model_parameters


def compute_class_weights(num_classes: int = 5) -> torch.Tensor:
    """Compute sqrt-smoothed inverse-frequency class weights from train_processed.csv."""
    train_path = BASE_DIR / "dataset" / "processed" / "train_processed.csv"
    df = pd.read_csv(train_path, usecols=["target"])
    counts = df["target"].value_counts().reindex(range(num_classes), fill_value=1).values
    total = counts.sum()

    raw_weights = np.sqrt(total / (num_classes * counts))
    norm_weights = raw_weights / raw_weights.mean()
    return torch.tensor(norm_weights, dtype=torch.float32)


def load_client_dataloader(client_id: int, batch_size: int = 128) -> Tuple[DataLoader, int, int]:
    """Load local CSV partition for a specific client without sharing raw data."""
    csv_path = BASE_DIR / "dataset" / "clients" / f"client_{client_id}.csv"
    df = pd.read_csv(csv_path)

    feature_cols = [c for c in df.columns if c not in ("target", "attack_category")]
    X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
    y = torch.tensor(df["target"].values, dtype=torch.long)

    dataset = TensorDataset(X, y)
    drop_last = len(dataset) > batch_size and (len(dataset) % batch_size == 1)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=drop_last)
    return loader, len(dataset), len(feature_cols)


class NIDSClient(fl.client.NumPyClient):
    """Flower client representing one decentralized institution."""

    def __init__(
        self,
        client_id: int,
        model_name: str = "mlp",
        local_epochs: int = 3,
        lr: float = 1e-3,
        batch_size: int = 128,
        use_class_weights: bool = True,
    ):
        self.client_id = client_id
        self.model_name = model_name
        self.local_epochs = local_epochs
        self.lr = lr
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.train_loader, self.num_samples, self.input_dim = load_client_dataloader(
            client_id=client_id, batch_size=batch_size
        )
        self.model = create_model(
            model_name=self.model_name, input_dim=self.input_dim, num_classes=5
        ).to(self.device)

        if use_class_weights:
            weights = compute_class_weights(num_classes=5).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=weights)
        else:
            self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        return get_model_parameters(self.model)

    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        set_model_parameters(self.model, parameters)
        self.model.train()

        # Optional per-round learning rate decay passed from server
        current_lr = float(config.get("lr", self.lr))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=current_lr, weight_decay=1e-5)

        total_loss = 0.0
        total_batches = 0

        for _ in range(self.local_epochs):
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                total_batches += 1

        avg_loss = total_loss / max(total_batches, 1)
        return (
            get_model_parameters(self.model),
            self.num_samples,
            {"client_id": self.client_id, "train_loss": float(avg_loss)},
        )

    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        set_model_parameters(self.model, parameters)
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                total_loss += loss.item() * y_batch.size(0)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        return float(avg_loss), total, {"accuracy": float(accuracy)}