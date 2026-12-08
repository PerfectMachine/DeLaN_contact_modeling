import torch
import torch.nn as nn

class PureMLP(nn.Module):
    def __init__(self, n_dof: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * n_dof, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_dof),
        )

    def forward(self, q: torch.Tensor, dq: torch.Tensor, ddq: torch.Tensor) -> torch.Tensor:
        x = torch.cat([q, dq, ddq], dim=-1)
        return self.net(x)
