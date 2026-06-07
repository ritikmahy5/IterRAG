import torch
import torch.nn as nn


class FusionMLP(nn.Module):
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        return self.net(scores)
