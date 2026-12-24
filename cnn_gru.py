import torch
import torch.nn as nn


class NIDS_CNN_GRU(nn.Module):
    """1D-CNN + GRU hybrid model for 5-class Network Intrusion Detection."""

    def __init__(self, input_dim: int = 122, num_classes: int = 5):
        super().__init__()
        # Input shape: (batch_size, 1, input_dim)
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),  # -> (batch, 32, 61)

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),  # -> (batch, 64, 30)
        )

        self.gru = nn.GRU(
            input_size=64,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape tabular vector (B, F) -> (B, 1, F)
        x = x.unsqueeze(1)
        x = self.conv_block(x)          # (B, C, L)
        x = x.permute(0, 2, 1)          # (B, L, C) for GRU
        _, h_n = self.gru(x)            # h_n: (1, B, 64)
        out = h_n.squeeze(0)            # (B, 64)
        return self.classifier(out)