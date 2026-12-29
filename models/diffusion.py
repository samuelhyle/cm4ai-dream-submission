"""Gaussian diffusion process: forward noising + DDIM sampling.

Operates on normalized pixel values in [-1, 1] (or [0, 1] mapped by caller).
Supports cosine/linear beta schedules, training noise prediction, and
DDIM sampling with configurable step count and stochasticity (eta).
"""

from __future__ import annotations

import math

import torch


def _extract(a: torch.Tensor, t: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    out = a.to(t.device)[t]
    while out.dim() < len(shape):
        out = out.unsqueeze(-1)
    return out


class GaussianDiffusion:
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        schedule: str = "linear",
        device: str = "cpu",
    ):
        self.timesteps = timesteps
        self.device = device

        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        elif schedule == "cosine":
            s = 0.008
            t = torch.linspace(0, 1, timesteps, device=device)
            alphas_cumprod = torch.cos(
                ((t + s) / (1 + s)) * math.pi / 2
            ) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.cat(
                [betas, torch.tensor([0.999], device=device)]
            ).clamp(0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], device=device), alphas_cumprod[:-1]]
        )

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(
            1.0 / alphas_cumprod - 1.0
        )
        self.posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            self.posterior_variance.clamp(min=1e-20)
        )
        self.posterior_mean_coef1 = (
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev)
            * torch.sqrt(alphas)
            / (1.0 - alphas_cumprod)
        )

    def q_sample_v_target(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """v-prediction target: v = sqrt(alpha_bar)*noise - sqrt(1-alpha_bar)*x0."""
        alpha_bar = _extract(self.alphas_cumprod, t, x_start.shape)
        sqrt_a = torch.sqrt(alpha_bar)
        sqrt_1ma = torch.sqrt(1.0 - alpha_bar)
        return sqrt_a * noise - sqrt_1ma * x_start

    def v_to_x0(
        self, x_t: torch.Tensor, t: torch.Tensor, v_pred: torch.Tensor
    ) -> torch.Tensor:
        """Recover x0 from v-prediction: x0 = sqrt(alpha_bar)*x_t - sqrt(1-alpha_bar)*v."""
        alpha_bar = _extract(self.alphas_cumprod, t, x_t.shape)
        return torch.sqrt(alpha_bar) * x_t - torch.sqrt(1.0 - alpha_bar) * v_pred

    def v_to_eps(
        self, x_t: torch.Tensor, t: torch.Tensor, v_pred: torch.Tensor
    ) -> torch.Tensor:
        """Convert v-prediction to epsilon: eps = sqrt(1-alpha_bar)*x_t + sqrt(alpha_bar)*v."""
        alpha_bar = _extract(self.alphas_cumprod, t, x_t.shape)
        return torch.sqrt(1.0 - alpha_bar) * x_t + torch.sqrt(alpha_bar) * v_pred

    def min_snr_weights(
        self, t: torch.Tensor, gamma: float = 5.0
    ) -> torch.Tensor:
        """Min-SNR-gamma loss weights for epsilon-prediction (shape (b,))."""
        alphas_cumprod = _extract(
            self.alphas_cumprod, t, (t.shape[0],)
        ).reshape(-1)
        snr = alphas_cumprod / (1.0 - alphas_cumprod).clamp(min=1e-8)
        return torch.clamp(snr, max=gamma) / snr.clamp(min=1e-8)

    def q_sample(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        return (
            _extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise
        )

    def predict_start_from_noise(
        self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        return (
            _extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def p_sample_loop(
        self,
        model_fn,
        shape: torch.Size,
        num_steps: int = 50,
        eta: float = 0.0,
        device: str = "cpu",
        generator: torch.Generator | None = None,
        x0_clip=None,
    ) -> torch.Tensor:
        """DDIM sampling. model_fn(x, t_batch) -> predicted epsilon.

        eta=0 gives deterministic DDIM; eta>0 adds stochasticity.
        x0_clip: optional callable applied to predicted x0 each step (e.g.
        clamping in physical [0,1] pixel space so signal is not clipped at +-1).
        """
        x = torch.randn(shape, device=device, generator=generator)
        step = max(1, self.timesteps // num_steps)
        timesteps = list(range(0, self.timesteps, step))[::-1]

        with torch.no_grad():
            for i, t in enumerate(timesteps):
                t_batch = torch.full(
                    (shape[0],), t, device=device, dtype=torch.long
                )
                noise_pred = model_fn(x, t_batch)
                x0_pred = self.predict_start_from_noise(x, t_batch, noise_pred)
                if x0_clip is not None:
                    x0_pred = x0_clip(x0_pred)
                else:
                    x0_pred = x0_pred.clamp(-1.0, 1.0)

                if i == len(timesteps) - 1:
                    x = x0_pred
                else:
                    t_next = timesteps[i + 1]
                    alpha_cumprod_t = self.alphas_cumprod[t].to(device)
                    alpha_cumprod_next = self.alphas_cumprod[t_next].to(device)
                    sigma = (
                        eta
                        * torch.sqrt(
                            (1 - alpha_cumprod_next)
                            / (1 - alpha_cumprod_t).clamp(min=1e-8)
                        )
                        * torch.sqrt(1 - alpha_cumprod_t / alpha_cumprod_next)
                    )
                    dir_xt = torch.sqrt(
                        (1 - alpha_cumprod_next - sigma ** 2).clamp(min=0)
                    ) * noise_pred
                    noise = torch.randn_like(x)
                    if generator is not None:
                        noise = torch.randn(
                            shape, device=device, generator=generator
                        )
                    x = (
                        torch.sqrt(alpha_cumprod_next) * x0_pred
                        + dir_xt
                        + sigma * noise
                    )
        return x
