"""ProteinLocalizationModel: conditional pixel-space diffusion.

Given:
  - 3 reference channels (nucleus, microtubules, ER): (batch, 3, H, W), in [0, 1]
  - Cell mask: (batch, 1, H, W), in {0, 1}
  - Sequence embeddings (ESM-2): (batch, 1280)

Generates the protein-of-interest channel: (batch, 1, H, W) in [0, 1].

Training: add Gaussian noise to normalized target, UNet predicts the noise
given [noisy_target, nucleus, microtubules, ER, mask] (5 channels) and
the ESM-2 sequence embedding.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .diffusion import GaussianDiffusion
from .unet import UNet


class ProteinLocalizationModel(nn.Module):
    def __init__(
        self,
        timesteps: int = 1000,
        beta_schedule: str = "linear",
        time_dim: int = 256,
        seq_dim: int = 1280,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 4, 8),
        image_size: int = 512,
        device: str = "cpu",
        prediction_type: str = "v",
        target_mu: float = 0.06,
        target_sigma: float = 0.10,
    ):
        super().__init__()
        self.timesteps = timesteps
        self.beta_schedule = beta_schedule
        self.time_dim = time_dim
        self.seq_dim = seq_dim
        self.base_channels = base_channels
        self.channel_mults = tuple(channel_mults)
        self.image_size = image_size
        self.device = device
        self.prediction_type = prediction_type
        self.target_mu = float(target_mu)
        self.target_sigma = float(target_sigma)

        self.unet = UNet(
            in_channels=5,  # noisy_target + nucleus + microtubules + er + mask
            out_channels=1,
            time_dim=time_dim,
            seq_dim=seq_dim,
            base_channels=base_channels,
            channel_mults=self.channel_mults,
        )
        # Learnable "null sequence" conditioning vector for classifier-free
        # guidance. During training, some samples replace seq_emb with this;
        # at inference, CFG combines conditional and null-condition outputs.
        self.null_seq = nn.Parameter(torch.zeros(1, seq_dim))
        self.diffusion = GaussianDiffusion(
            timesteps=timesteps,
            schedule=beta_schedule,
            device=device,
        )

    def apply_cfg_dropout(
        self, seq_emb: torch.Tensor, drop_prob: float
    ) -> torch.Tensor:
        """Replace a random fraction of sequence embeddings with null_seq."""
        if drop_prob <= 0.0:
            return seq_emb
        b = seq_emb.shape[0]
        mask = (
            torch.rand(b, 1, device=seq_emb.device) < drop_prob
        ).to(seq_emb.dtype)
        null = self.null_seq.to(seq_emb.device).expand(b, -1)
        return seq_emb * (1.0 - mask) + null * mask

    def to_diff_space(self, target01: torch.Tensor) -> torch.Tensor:
        """Map physical [0, 1] protein intensities into mean~0, std~1 space."""
        return (target01 - self.target_mu) / self.target_sigma

    def from_diff_space(self, x_diff: torch.Tensor) -> torch.Tensor:
        """Inverse of to_diff_space -> physical [0, 1] protein intensities."""
        return x_diff * self.target_sigma + self.target_mu

    def forward(
        self,
        target_std: torch.Tensor,
        refs: torch.Tensor,
        mask: torch.Tensor,
        seq_emb: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Diffusion training step.

        `target_std` is in standardized diffusion space (mean~0, std~1; callers
        map [0, 1] pixels with model.to_diff_space()). Returns (pred, target)
        in v-prediction or epsilon-prediction convention per self.prediction_type.
        """
        noise = torch.randn_like(target_std)
        x_noisy = self.diffusion.q_sample(target_std, t, noise)
        cond = self._condition_inputs(x_noisy, refs, mask)
        pred = self.unet(cond, t, seq_emb)
        if self.prediction_type == "v":
            target_out = self.diffusion.q_sample_v_target(target_std, t, noise)
        else:
            target_out = noise
        return pred, target_out

    @staticmethod
    def _condition_inputs(
        noisy_target: torch.Tensor,
        refs: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Concatenate noisy target + 3 refs + mask -> (b, 5, H, W)."""
        return torch.cat([noisy_target, refs, mask], dim=1)

    @torch.no_grad()
    def generate(
        self,
        refs: torch.Tensor,
        mask: torch.Tensor,
        seq_emb: torch.Tensor,
        num_steps: int = 50,
        eta: float = 0.0,
        cfg_scale: float = 1.0,
        device: str | None = None,
    ) -> torch.Tensor:
        """Generate protein channel via DDIM. Returns values in [0, 1].

        cfg_scale=1.0 uses pure conditional prediction; >1.0 applies
        classifier-free guidance with the learned null sequence vector.
        """
        self.eval()
        dev = device or str(next(self.parameters()).device)
        b = refs.shape[0]
        shape = (b, 1, self.image_size, self.image_size)
        null_expanded = self.null_seq.to(dev).expand(b, -1)

        def _to_eps(pred: torch.Tensor, x: torch.Tensor, t_b: torch.Tensor) -> torch.Tensor:
            if self.prediction_type == "v":
                return self.diffusion.v_to_eps(x, t_b, pred)
            return pred

        def model_fn(x: torch.Tensor, t_batch: torch.Tensor) -> torch.Tensor:
            cond = self._condition_inputs(x, refs, mask)
            if cfg_scale == 1.0:
                return _to_eps(self.unet(cond, t_batch, seq_emb), x, t_batch)
            # One batched forward over [cond, uncond] for speed
            x_in = torch.cat([cond, cond], dim=0)
            t_in = torch.cat([t_batch, t_batch], dim=0)
            s_in = torch.cat([seq_emb, null_expanded], dim=0)
            out = self.unet(x_in, t_in, s_in)
            p_c, p_u = out.chunk(2, dim=0)
            eps_c = _to_eps(p_c, x, t_batch)
            eps_u = _to_eps(p_u, x, t_batch)
            return eps_u + cfg_scale * (eps_c - eps_u)

        # Physical pixel-bounded x0 clamping during sampling: x0 must land in
        # [0, 1] intensity space after mapping out of standardized space.
        def x0_clip(x0_std: torch.Tensor) -> torch.Tensor:
            return self.to_diff_space(self.from_diff_space(x0_std).clamp(0.0, 1.0))

        x_diff = self.diffusion.p_sample_loop(
            model_fn,
            shape,
            num_steps=num_steps,
            eta=eta,
            device=dev,
            x0_clip=x0_clip,
        )
        return self.from_diff_space(x_diff).clamp(0.0, 1.0)

    def config(self) -> dict:
        return {
            "timesteps": self.timesteps,
            "beta_schedule": self.beta_schedule,
            "time_dim": self.time_dim,
            "seq_dim": self.seq_dim,
            "base_channels": self.base_channels,
            "channel_mults": list(self.channel_mults),
            "image_size": self.image_size,
            "prediction_type": self.prediction_type,
            "target_mu": self.target_mu,
            "target_sigma": self.target_sigma,
        }

    @classmethod
    def from_config(cls, config: dict, device: str = "cpu") -> "ProteinLocalizationModel":
        return cls(
            timesteps=config.get("timesteps", 1000),
            beta_schedule=config.get("beta_schedule", "linear"),
            time_dim=config.get("time_dim", 256),
            seq_dim=config.get("seq_dim", 1280),
            base_channels=config.get("base_channels", 64),
            channel_mults=tuple(config.get("channel_mults", [1, 2, 4, 8])),
            image_size=config.get("image_size", 512),
            device=device,
            prediction_type=config.get("prediction_type", "v"),
            target_mu=config.get("target_mu", 0.06),
            target_sigma=config.get("target_sigma", 0.10),
        )
