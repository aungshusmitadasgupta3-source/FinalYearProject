import hashlib
from collections import OrderedDict
from typing import List
import numpy as np
import torch
import torch.nn as nn


class NIDS_MLP(nn.Module):
    """Multi-Layer Perceptron for 5-class Network Intrusion Detection."""

    def __init__(self, input_dim: int = 122, num_classes: int = 5):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def get_model_parameters(model: nn.Module) -> List[np.ndarray]:
    """Extract model parameters as a list of NumPy arrays for Flower."""
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]


def set_model_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Load a list of NumPy arrays into a PyTorch model's state_dict."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict(
        {
            k: torch.tensor(v) if v.ndim > 0 else torch.tensor(v.item())
            for k, v in params_dict
        }
    )
    model.load_state_dict(state_dict, strict=True)


def compute_sha256(filepath: str) -> str:
    """Compute SHA-256 cryptographic hash of a saved model file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()