import torch
import torch.nn as nn


class BayesianSampler(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, mu: torch.Tensor, logvar: torch.Tensor, n_samples: int = 1):
        if not self.training:
            sample = mu
        elif n_samples == 1:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            sample = mu + eps * std
        else:
            B, D = mu.shape
            std = torch.exp(0.5 * logvar).unsqueeze(1).expand(B, n_samples, D)
            eps = torch.randn_like(std)
            sample = (mu.unsqueeze(1) + eps * std).mean(1)
        var = torch.exp(logvar)
        kl = 0.5 * torch.sum(mu * mu + var - logvar - 1.0)
        return sample, kl


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.5):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.fc(x))


class AttentionMILPooling(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, feats: torch.Tensor, mask: torch.Tensor = None):
        attn_scores = self.attention(feats)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(~mask.unsqueeze(-1), -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1)
        if mask is not None:
            attn_weights = attn_weights * mask.unsqueeze(-1)
            attn_weights = attn_weights / (attn_weights.sum(dim=1, keepdim=True) + 1e-8)
        pooled = torch.sum(attn_weights * feats, dim=1)
        return pooled


class MultiHeadGate(nn.Module):
    def __init__(self, head_dim: int, hidden_dim: int, n_heads: int, dropout: float = 0.5):
        super().__init__()
        self.n_heads = n_heads
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(head_dim * 2 + 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2),
                nn.Softmax(dim=-1)
            ) for _ in range(n_heads)
        ])
    def forward(self, eeg_heads: torch.Tensor, aud_heads: torch.Tensor,
                eeg_uncert_heads: torch.Tensor, aud_uncert_heads: torch.Tensor):
        B, H, D = eeg_heads.shape
        outs = []
        for h in range(H):
            gate_in = torch.cat([
                eeg_heads[:, h, :],
                aud_heads[:, h, :],
                eeg_uncert_heads[:, h, :].mean(dim=1, keepdim=True),
                aud_uncert_heads[:, h, :].mean(dim=1, keepdim=True),
            ], dim=1)
            probs = self.gates[h](gate_in)
            gated = probs[:, 0:1] * eeg_heads[:, h, :] + probs[:, 1:2] * aud_heads[:, h, :]
            outs.append(gated.unsqueeze(1))
        outs = torch.cat(outs, dim=1)
        return outs.reshape(B, -1)
