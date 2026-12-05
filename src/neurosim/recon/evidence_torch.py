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


def image_moments(
    operator: torch.Tensor,
    prior: tuple[torch.Tensor, torch.Tensor, float],
    cell_volume: float,
    image_mean: torch.Tensor,
    noise_variance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean `g B m` (n_pix,) and covariance `S` (n_pix, n_pix) of an image under the model
    of the module docstring, with the gain `g` set by `image_mean` (the mean of the images,
    scalar tensor).

    operator: in the images' units per unit source, (n_pix, n_voxels); `cell_volume` [m^3]
        converts the prior's blood volume to its sources.
    prior: from `prior_tensors`.
    noise_variance: `v`, in the images' units squared (scalar tensor, may require grad).
    """
    mean, components, floor = prior
    cell = operator.to(mean.dtype) * cell_volume
    cell = cell * (image_mean / (cell @ mean).mean())
    projected = cell @ components
    covariance = projected @ projected.T + floor * (cell @ cell.T)
    covariance = covariance + noise_variance * torch.eye(cell.shape[0], dtype=cell.dtype,
                                                         device=cell.device)
    return cell @ mean, covariance


def log_evidence(
    operator: torch.Tensor,
    images: torch.Tensor,
    prior: tuple[torch.Tensor, torch.Tensor, float],
    cell_volume: float,
    noise_variance: torch.Tensor,
) -> torch.Tensor:
    """Log marginal likelihood per image (scalar tensor).

    operator, prior, cell_volume, noise_variance: as `image_moments`.
    images: (n_pix, n_images).
    """
    mean, covariance = image_moments(operator.to(images.dtype), prior, cell_volume,
                                     images.mean(), noise_variance)
    factor = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(factor, images - mean[:, None], upper=False)
    n = covariance.shape[0]
    return -0.5 * (whitened.square().sum(dim=0).mean()
                   + 2.0 * torch.log(torch.diagonal(factor)).sum() + n * math.log(2 * math.pi))


__all__ = ["image_moments", "log_evidence", "prior_tensors"]
