import torch
import torch.nn as nn


class AdditiveAttention2D(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int):
        super().__init__()
        self.feature = nn.Linear(feature_dim, hidden_dim, bias=False)
        self.state = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, features, hidden):
        # features [B,H,W,C]; output spatially normalized alpha and context [B,C]
        energy = self.score(torch.tanh(self.feature(features) + self.state(hidden).unsqueeze(1).unsqueeze(1))).squeeze(-1)
        alpha = torch.softmax(energy.flatten(1), dim=-1).view_as(energy)
        context = (features * alpha.unsqueeze(-1)).sum(dim=(1, 2))
        return context, alpha

