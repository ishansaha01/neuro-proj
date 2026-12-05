"""The evidence of a set of images under an operator, in torch, differentiable in the
operator and the noise level (D-035).

The torch form of `recon.volume_inverse.log_evidences` with the gain of `operator_gain`
(unit tests check they agree): for images `y` (n_pix, n_images), an operator `B` from
blood volume times `cell_volume` to images, and the Gaussian prior
`x ~ N(m, U U^T + floor I)` of `recon.volume_inverse.GaussianPrior`,

    g = mean(y) / mean(B m)                                   one gain from the data
    S = g^2 (B U)(B U)^T + g^2 floor B B^T + v I              image covariance
    log p(y) = -1/2 [ (y - g B m)^T S^-1 (y - g B m) + log det S + n log 2 pi ],

averaged over images (log marginal likelihood per image). `S` is factorised by Cholesky
(n_pix^3 / 3 operations: 4e10 for the demo's 4913 pixels).
"""

from __future__ import annotations

import math

import torch

from neurosim.recon.volume_inverse import GaussianPrior


def prior_tensors(prior: GaussianPrior, device: str | torch.device,
                  dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The prior's mean (n_voxels,) and scaled components (n_voxels, k) as tensors, and its
    floor variance."""
    return (torch.as_tensor(prior.mean, dtype=dtype, device=device),
            torch.as_tensor(prior.components, dtype=dtype, device=device), float(prior.floor))


def log_evidence(
    operator: torch.Tensor,
    images: torch.Tensor,
    prior: tuple[torch.Tensor, torch.Tensor, float],
    cell_volume: float,
    noise_variance: torch.Tensor,
) -> torch.Tensor:
    """Log marginal likelihood per image (scalar tensor).

    operator: in the images' units per unit source, (n_pix, n_voxels); `cell_volume` [m^3]
        converts the prior's blood volume to its sources.
    images: (n_pix, n_images).
    prior: from `prior_tensors`.
    noise_variance: `v`, in the images' units squared (scalar tensor, may require grad).
    """
    mean, components, floor = prior
    cell = operator.to(images.dtype) * cell_volume
    predicted_mean = cell @ mean
    cell = cell * (images.mean() / predicted_mean.mean())
    predicted_mean = cell @ mean
    projected = cell @ components
    covariance = projected @ projected.T + floor * (cell @ cell.T)
    covariance = covariance + noise_variance * torch.eye(cell.shape[0], dtype=cell.dtype,
                                                         device=cell.device)
    factor = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(factor, images - predicted_mean[:, None], upper=False)
    n = cell.shape[0]
    return -0.5 * (whitened.square().sum(dim=0).mean()
                   + 2.0 * torch.log(torch.diagonal(factor)).sum() + n * math.log(2 * math.pi))


__all__ = ["log_evidence", "prior_tensors"]
