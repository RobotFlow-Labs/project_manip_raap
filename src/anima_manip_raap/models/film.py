from __future__ import annotations

import torch
from torch import nn


class FiLMModulation(nn.Module):
    def __init__(self, hidden_dim: int, conditioning_dim: int = 2) -> None:
        super().__init__()
        inner_dim = max(hidden_dim // 2, conditioning_dim)
        self.gamma_proj = nn.Sequential(
            nn.Linear(conditioning_dim, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, hidden_dim),
        )
        self.beta_proj = nn.Sequential(
            nn.Linear(conditioning_dim, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, hidden_dim),
        )

    def forward(self, tokens: torch.Tensor, theta_xy: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma_proj(theta_xy).unsqueeze(1)
        beta = self.beta_proj(theta_xy).unsqueeze(1)
        return tokens * gamma + beta
