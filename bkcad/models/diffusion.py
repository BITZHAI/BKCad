import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.emb_dim = emb_dim
    def forward(self, t: torch.LongTensor):
        device = t.device
        half = self.emb_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=device).float() / float(half))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.emb_dim % 2 == 1:
            emb = F.pad(emb, (0,1))
        return emb


class MLPDenoiser(nn.Module):
    def __init__(self, dim: int, t_emb_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + t_emb_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
    def forward(self, x_t: torch.Tensor, t_emb: torch.Tensor):
        return self.net(torch.cat([x_t, t_emb], dim=-1))


class LatentDiffusionDenoiser(nn.Module):
    def __init__(self,
                 in_dim: int,
                 latent_dim: int = 64,
                 hidden: int = 128,
                 n_steps: int = 50,
                 t_emb_dim: int = 64,
                 beta_start: float = 1e-4,
                 beta_end: float = 2e-2):
        super().__init__()
        assert n_steps >= 2
        self.n_steps = n_steps
        self.t_emb = SinusoidalTimestepEmbedding(t_emb_dim)

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, in_dim),
            nn.LayerNorm(in_dim),
        )

        self.denoise_net = MLPDenoiser(latent_dim, t_emb_dim, hidden)

        betas = torch.linspace(beta_start, beta_end, n_steps).float()
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        alphas_bar_prev = torch.cat([torch.ones(1), alphas_bar[:-1]], dim=0)
        posterior_variance = betas * (1.0 - alphas_bar_prev) / (1.0 - alphas_bar)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_bar", alphas_bar)
        self.register_buffer("alphas_bar_prev", alphas_bar_prev)
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer("sqrt_one_minus_alphas_bar", torch.sqrt(1.0 - alphas_bar))
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))

    def q_sample(self, z0: torch.Tensor, t: torch.LongTensor, noise: torch.Tensor):
        a_bar = self.alphas_bar.index_select(0, t - 1).view(-1, 1)
        z_t = torch.sqrt(a_bar) * z0 + torch.sqrt(1.0 - a_bar) * noise
        return z_t, a_bar

    def predict_noise(self, z_t: torch.Tensor, t: torch.LongTensor):
        t_emb = self.t_emb(t)
        return self.denoise_net(z_t, t_emb)

    def predict_z0(self, z_t: torch.Tensor, t: torch.LongTensor, eps_hat: torch.Tensor):
        a_bar = self.alphas_bar.index_select(0, t - 1).view(-1, 1)
        return (z_t - torch.sqrt(1.0 - a_bar) * eps_hat) / torch.sqrt(a_bar + 1e-8)

    def p_mean_variance(self, z_t: torch.Tensor, t: torch.LongTensor):
        eps_hat = self.predict_noise(z_t, t)
        idx = t - 1
        beta_t = self.betas.index_select(0, idx).view(-1, 1)
        sqrt_recip_alpha_t = self.sqrt_recip_alphas.index_select(0, idx).view(-1, 1)
        sqrt_one_minus_ab_t = self.sqrt_one_minus_alphas_bar.index_select(0, idx).view(-1, 1)
        model_mean = sqrt_recip_alpha_t * (z_t - beta_t * eps_hat / (sqrt_one_minus_ab_t + 1e-8))
        posterior_variance_t = self.posterior_variance.index_select(0, idx).view(-1, 1)
        posterior_log_variance_t = self.posterior_log_variance_clipped.index_select(0, idx).view(-1, 1)
        return model_mean, posterior_variance_t, posterior_log_variance_t

    def p_sample(self, z_t: torch.Tensor, t: torch.LongTensor, stochastic: bool = True):
        model_mean, posterior_variance_t, posterior_log_variance_t = self.p_mean_variance(z_t, t)
        if not stochastic:
            return model_mean
        noise = torch.randn_like(z_t)
        nonzero_mask = (t > 1).float().view(-1, 1)
        return model_mean + nonzero_mask * torch.exp(0.5 * posterior_log_variance_t) * noise

    def reverse_denoise(self, z0: torch.Tensor, stochastic: bool = True):
        B = z0.size(0)
        device = z0.device
        t = torch.full((B,), self.n_steps, dtype=torch.long, device=device)
        noise = torch.randn_like(z0) if stochastic else torch.zeros_like(z0)
        z_t, _ = self.q_sample(z0, t, noise)

        for step in range(self.n_steps, 0, -1):
            t_step = torch.full((B,), step, dtype=torch.long, device=device)
            z_t = self.p_sample(z_t, t_step, stochastic=stochastic)
        return z_t

    def forward(self, x: torch.Tensor, return_loss: bool = False):
        B = x.size(0)
        z0 = self.encoder(x)
        diff_loss = None
        if return_loss:
            t = torch.randint(1, self.n_steps + 1, (B,), device=x.device)
            noise = torch.randn_like(z0)
            z_t, _ = self.q_sample(z0, t, noise)
            eps_hat = self.predict_noise(z_t, t)
            diff_loss = F.mse_loss(eps_hat, noise)
        z_refined = self.reverse_denoise(z0, stochastic=True)
        x_refined = self.decoder(z_refined)
        return x_refined, diff_loss
