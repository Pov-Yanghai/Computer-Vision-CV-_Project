import random

import torch
import torch.nn as nn

from .attention import AdditiveAttention2D


class SARDecoder(nn.Module):
    def __init__(self, vocab_size: int, feature_dim: int, embedding_dim: int, hidden_dim: int,
                 pad_id: int = 0, sos_id: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.attention = AdditiveAttention2D(feature_dim, hidden_dim)
        self.cell = nn.LSTMCell(embedding_dim + feature_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim + feature_dim, vocab_size)
        self.hidden_dim, self.sos_id = hidden_dim, sos_id

    def step(self, features, prev, state):
        context, alpha = self.attention(features, state[0])
        state = self.cell(torch.cat([self.embedding(prev), context], dim=-1), state)
        logits = self.classifier(torch.cat([state[0], context], dim=-1))
        return logits, state, alpha

    def forward(self, feature_map, targets=None, max_length=256, teacher_forcing_ratio=1.0):
        features = feature_map.permute(0, 2, 3, 1)
        b = features.shape[0]
        state = (features.new_zeros((b, self.hidden_dim)), features.new_zeros((b, self.hidden_dim)))
        prev = torch.full((b,), self.sos_id, dtype=torch.long, device=features.device)
        steps = targets.shape[1] - 1 if targets is not None else max_length
        logits_out, maps = [], []
        for t in range(steps):
            logits, state, alpha = self.step(features, prev, state)
            logits_out.append(logits)
            maps.append(alpha)
            if targets is not None and random.random() < teacher_forcing_ratio:
                prev = targets[:, t + 1]
            else:
                prev = logits.argmax(-1)
        return torch.stack(logits_out, dim=1), torch.stack(maps, dim=1)

    @torch.inference_mode()
    def generate(self, feature_map, eos_id: int, max_length: int = 256):
        features = feature_map.permute(0, 2, 3, 1)
        b = features.shape[0]
        state = (features.new_zeros((b, self.hidden_dim)), features.new_zeros((b, self.hidden_dim)))
        prev = torch.full((b,), self.sos_id, dtype=torch.long, device=features.device)
        ids, maps, ended = [], [], torch.zeros(b, dtype=torch.bool, device=features.device)
        for _ in range(max_length):
            logits, state, alpha = self.step(features, prev, state)
            prev = logits.argmax(-1)
            ids.append(prev)
            maps.append(alpha)
            ended |= prev.eq(eos_id)
            if ended.all():
                break
        return torch.stack(ids, 1), torch.stack(maps, 1)

