import torch
import torch.nn as nn


class NIDS_CNN_BiLSTM(nn.Module):
    """1D-CNN + Bidirectional LSTM hybrid model for 5-class NIDS."""

    def __init__(self, input_dim: int = 122, num_classes: int = 5):
        super().__init__()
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

        self.bilstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        # Bidirectional doubles hidden output to 64 * 2 = 128
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)              # (B, 1, F)
        x = self.conv_block(x)          # (B, C, L)
        x = x.permute(0, 2, 1)          # (B, L, C) for BiLSTM
        lstm_out, _ = self.bilstm(x)    # (B, L, 128)
        # Global average pooling across sequence steps for stable aggregation
        pooled = lstm_out.mean(dim=1)   # (B, 128)
        return self.classifier(pooled)