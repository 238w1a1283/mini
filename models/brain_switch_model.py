import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGWordClassifier(nn.Module):
    def __init__(self, n_channels=68, n_classes=6):
        super(EEGWordClassifier, self).__init__()

        # Smaller CNN
        self.conv1 = nn.Conv1d(n_channels, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)

        self.dropout = nn.Dropout(0.3)

        # Smaller BiLSTM
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=64,      # Reduced
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(64 * 2, n_classes)

    def forward(self, x):
        # x shape: (batch, channels, time)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool1d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool1d(x, 2)

        x = self.dropout(x)

        # Convert to (batch, time, features)
        x = x.permute(0, 2, 1)

        lstm_out, _ = self.lstm(x)

        # Global temporal average instead of last timestep
        x = torch.mean(lstm_out, dim=1)

        x = self.fc(x)

        return x