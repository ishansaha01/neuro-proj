"""Posterior sampling of 3D blood volume from power Doppler images with a diffusion prior
(ROADMAP D-033, D-034).

The prior is the 3D diffusion model of `scripts/train_prior3d.py` (blood volume on the voxel
cube, padded to `pad_to` voxels per side, the cube at index 0). The measurement model is
linear, `y = B (x * cell_volume) + e`, with `B` the operator a method may know: the
CT-predicted operator for CT-guided reconstruction, the true one for the oracle. In the
noise-free control `e` stands for the mismatch between `B` and the true operator. Two ways to
bring in the data (`guidance`):

- ``"gradient"``: diffusion posterior sampling (`recon.dps`: the likelihood's gradient through
  the denoiser, its step rule and trust region), with `e ~ N(0, sigma^2 I)`. Found not to fit
  the data even with the true operator on the noise-floor scale, where `B`'s rows span seven
  decades (ROADMAP change log, D-034); kept for the record.
- ``"projection"``: range-null-space sampling (DDNM, Wang et al. 2023, ICLR): at every step the
  denoised estimate is moved toward the data, `x <- x + K (y - B x)`, and the prior fills what
  the update leaves. With `K` the Tikhonov pseudo-inverse (`recon.volume_inverse.tikhonov_gain`,
  alpha -> 0) this is DDNM's projection onto the data, right when `B` is the true operator.
  When `B` is only a model of it (the CT-predicted operator), exact agreement is the wrong
  target; `K` is then the linear-Gaussian update (`gaussian_gain`) with the mismatch as noise,
  which trusts the data as much as the Gaussian-prior MAP does. Blood volume is kept >= 0.

`shared_noise` gives every image of one posterior sample the same noise draws (common random
numbers, `GaussianDiffusion.sample`): each image's distribution is unchanged, and the detail
the prior invents where the data say nothing cancels in the change from rest.
"""

from __future__ import annotations

import numpy as np
import torch

from neurosim.recon.checkpoint import Prior
from neurosim.recon.config import DpsConfig
from neurosim.recon.dps import likelihood_guidance

GUIDANCES = ("gradient", "projection")


def mismatch_sigma(operator: np.ndarray, images: np.ndarray, estimate: np.ndarray) -> float:
    """Per-pixel rms of `images - operator @ estimate`: the noise level a linear fit with
    the model operator leaves unexplained (all columns pooled)."""
    residual = images - operator @ estimate
    return float(np.sqrt(np.mean(residual**2)))


def posterior_reconstruct(
    prior: Prior,
    operator: np.ndarray,
    images: np.ndarray,
    cell_volume: float,
    shape: tuple[int, int, int],
    pad_to: int,
    cfg: DpsConfig,
    generator: torch.Generator,
    *,
    guidance: str,
    gain: np.ndarray | None = None,
    sigma: float = 0.0,
    shared_noise: bool = False,
    device: str = "cpu",
    batch: int = 40,
) -> np.ndarray:
    """Posterior mean of `cfg.n_samples` samples of the blood volume of every image.

    operator: the model operator B, on blood volume times `cell_volume`, (n_pix, n_voxels);
    images: (n_pix, n_images); shape: the voxel cube; pad_to: the prior's padded side;
    guidance: one of `GUIDANCES`; gain: the update K of the projection, from images to blood
    volume times `cell_volume`, (n_voxels, n_pix); sigma: noise level of the gradient
    guidance, in the units of `images`. Returns blood volume, (n_images, *shape).
    """
    if guidance not in GUIDANCES:
        raise ValueError(f"guidance must be one of {GUIDANCES}, got {guidance!r}")
    if guidance == "projection" and gain is None:
        raise ValueError("the projection needs `gain`")
    nx, ny, nz = shape
    as_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    scale = 1.0 / float(np.abs(images).max())  # numbers of order one on the device
    b = as_tensor(operator * cell_volume * scale)  # scaled images per unit blood volume
    y_all = as_tensor(images.T * scale)
    if gain is not None:
        update = as_tensor(gain / cell_volume / scale)  # blood volume per scaled image unit
    prior.model.to(device)
    out = np.zeros((images.shape[1], *shape))
    for start in range(0, images.shape[1], batch):
        y = y_all[start : start + batch]
        count = y.shape[0]
        targets = y.repeat(cfg.n_samples, 1)  # sample-major: item k*count + j is image j

        def cube(x0: torch.Tensor) -> torch.Tensor:
            return prior.transform.to_physical(x0)[:, 0, :nx, :ny, :nz].reshape(len(x0), -1)

        def log_likelihood(x0: torch.Tensor, targets: torch.Tensor = targets) -> torch.Tensor:
            residual = cube(x0) @ b.T - targets
            return -0.5 * residual.square().sum(dim=1) / (sigma * scale) ** 2

        def project(x0: torch.Tensor, targets: torch.Tensor = targets) -> torch.Tensor:
            cbv = cube(x0)
            cbv = (cbv + (targets - cbv @ b.T) @ update.T).clamp_min(0.0)
            out_x0 = x0.clone()
            out_x0[:, 0, :nx, :ny, :nz] = prior.transform.to_model(cbv.reshape(-1, nx, ny, nz))
            return out_x0.clamp(-1.0, 1.0)

        samples = prior.diffusion.sample(
            prior.model, (count * cfg.n_samples, 1, pad_to, pad_to, pad_to), generator,
            n_steps=cfg.n_steps, eta=cfg.eta,
            guidance=likelihood_guidance(log_likelihood, prior.diffusion, cfg)
            if guidance == "gradient" else None,
            project=project if guidance == "projection" else None,
            x0_clip=(-1.0, 1.0), shared_noise=count if shared_noise else 1,
        )
        cbv = cube(samples).cpu().numpy().reshape(cfg.n_samples, count, *shape)
        out[start : start + count] = cbv.mean(axis=0)
    return out


__all__ = ["GUIDANCES", "mismatch_sigma", "posterior_reconstruct"]
