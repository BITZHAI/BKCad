import math
import warnings

import torch
import torch.nn as nn

from .diffusion import LatentDiffusionDenoiser
from .modules import AttentionMILPooling, BayesianSampler, MultiHeadGate, ResidualBlock


class BayesianCoAttentionFusionWithLatentDiffusion(nn.Module):
    def __init__(self,
                 eeg_dim: int = 200,
                 aud_dim: int = 768,
                 d_model: int = 64,
                 hidden_dim: int = 128,
                 n_heads: int = 2,
                 dropout: float = 0.5,
                 fusion_hidden: int = 128,
                 use_kl: bool = True,
                 use_mil: bool = False,
                 eeg_latent_dim: int = 64,
                 aud_latent_dim: int = 128,
                 eeg_diff_hidden: int = 128,
                 aud_diff_hidden: int = 256,
                 diff_steps: int = 50,
                 t_emb_dim: int = 64,
                 diff_aux_loss_weight: float = 1.0):
        
        super().__init__()
        if n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {n_heads}")
        requested_d_model = d_model
        if d_model % n_heads != 0:
            d_model = math.ceil(d_model / n_heads) * n_heads
            warnings.warn(
                f"d_model={requested_d_model} is not divisible by n_heads={n_heads}; "
                f"using internal d_model={d_model} instead.",
                stacklevel=2,
            )
        self.requested_d_model = requested_d_model
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_kl = use_kl
        self.use_mil = use_mil
        self.diff_aux_loss_weight = diff_aux_loss_weight
        if self.use_mil:
            self.mil_pool = AttentionMILPooling(aud_dim, hidden_dim)
        self.eeg_pool = AttentionMILPooling(eeg_dim, hidden_dim)

        self.eeg_denoiser = LatentDiffusionDenoiser(
            in_dim=eeg_dim, latent_dim=eeg_latent_dim, hidden=eeg_diff_hidden,
            n_steps=diff_steps, t_emb_dim=t_emb_dim
        )
        self.aud_denoiser = LatentDiffusionDenoiser(
            in_dim=aud_dim, latent_dim=aud_latent_dim, hidden=aud_diff_hidden,
            n_steps=diff_steps, t_emb_dim=t_emb_dim
        )

        self.eeg_mu = nn.Linear(eeg_dim, d_model)
        self.eeg_logvar = nn.Linear(eeg_dim, d_model)
        self.aud_mu = nn.Linear(aud_dim, d_model)
        self.aud_logvar = nn.Linear(aud_dim, d_model)
        self.sampler = BayesianSampler()

        self.q_eeg = nn.Linear(d_model, d_model)
        self.k_eeg = nn.Linear(d_model, d_model)
        self.v_eeg = nn.Linear(d_model, d_model)
        self.q_aud = nn.Linear(d_model, d_model)
        self.k_aud = nn.Linear(d_model, d_model)
        self.v_aud = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_model, d_model)
        self.eeg_attn_norm = nn.LayerNorm(d_model)
        self.aud_attn_norm = nn.LayerNorm(d_model)

        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model * 2, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, d_model),
            nn.ReLU(),
            nn.LayerNorm(d_model),
        )

        self.multi_gate = MultiHeadGate(self.head_dim, hidden_dim, n_heads, dropout)

        self.classifier = nn.Sequential(
            ResidualBlock(d_model, dropout),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            ResidualBlock(d_model * 2, dropout),
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def _split_heads(self, x: torch.Tensor):
        B = x.size(0)
        return x.view(B, self.n_heads, self.head_dim)

    def _scaled_dot_attn(self, q, k, v):
        dk = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dk)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)
        return out.reshape(q.size(0), -1), attn

    def forward(self,
                eeg_feats: torch.Tensor,
                aud_feats: torch.Tensor,
                eeg_lengths: torch.Tensor = None,
                n_samples: int = 1,
                return_components: bool = False):
        if eeg_feats.dim() == 3:
            if eeg_lengths is not None:
                mask = torch.arange(eeg_feats.size(1), device=eeg_feats.device).unsqueeze(0) < eeg_lengths.unsqueeze(1)
            else:
                mask = torch.ones(eeg_feats.size(0), eeg_feats.size(1), dtype=torch.bool, device=eeg_feats.device)
            eeg_feats = self.eeg_pool(eeg_feats, mask=mask)
        if self.use_mil and aud_feats.dim() == 3:
            aud_feats = self.mil_pool(aud_feats)

        return_loss = self.diff_aux_loss_weight > 0.0
        eeg_clean, eeg_diff_loss = self.eeg_denoiser(eeg_feats, return_loss=return_loss)
        aud_clean, aud_diff_loss = self.aud_denoiser(aud_feats, return_loss=return_loss)
        aux_diff_loss = eeg_feats.new_tensor(0.0)
        if return_loss:
            if eeg_diff_loss is not None: aux_diff_loss += eeg_diff_loss
            if aud_diff_loss is not None: aux_diff_loss += aud_diff_loss
            aux_diff_loss = aux_diff_loss * self.diff_aux_loss_weight

        eeg_mu, eeg_logvar = self.eeg_mu(eeg_clean), self.eeg_logvar(eeg_clean)
        aud_mu, aud_logvar = self.aud_mu(aud_clean), self.aud_logvar(aud_clean)

        eeg_sample, kl_eeg = self.sampler(eeg_mu, eeg_logvar, n_samples)
        aud_sample, kl_aud = self.sampler(aud_mu, aud_logvar, n_samples)
        total_kl = (kl_eeg + kl_aud) if self.use_kl else torch.tensor(0.0, device=eeg_feats.device)

        q_e, k_e, v_e = self.q_eeg(eeg_sample), self.k_eeg(eeg_sample), self.v_eeg(eeg_sample)
        q_a, k_a, v_a = self.q_aud(aud_sample), self.k_aud(aud_sample), self.v_aud(aud_sample)

        q_e_h, k_e_h, v_e_h = self._split_heads(q_e), self._split_heads(k_e), self._split_heads(v_e)
        q_a_h, k_a_h, v_a_h = self._split_heads(q_a), self._split_heads(k_a), self._split_heads(v_a)

        attn_e2a, _ = self._scaled_dot_attn(q_e_h, k_a_h, v_a_h)
        attn_a2e, _ = self._scaled_dot_attn(q_a_h, k_e_h, v_e_h)

        attn_e2a = self.eeg_attn_norm(self.out_proj(attn_e2a) + eeg_sample)
        attn_a2e = self.aud_attn_norm(self.out_proj(attn_a2e) + aud_sample)

        concat = torch.cat([attn_e2a, attn_a2e], dim=1)
        fused_mlp = self.fusion_mlp(concat)

        eeg_heads = self._split_heads(attn_e2a)
        aud_heads = self._split_heads(attn_a2e)
        eeg_uncert = torch.exp(eeg_logvar)
        aud_uncert = torch.exp(aud_logvar)
        eeg_uncert_heads = self._split_heads(eeg_uncert)
        aud_uncert_heads = self._split_heads(aud_uncert)
        gated = self.multi_gate(eeg_heads, aud_heads, eeg_uncert_heads, aud_uncert_heads)

        fused = fused_mlp + gated
        logit = self.classifier(fused)
        if return_components:
            return logit, total_kl, aux_diff_loss
        if return_loss:
            return logit, total_kl + aux_diff_loss
        return logit, total_kl
