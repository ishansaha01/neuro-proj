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

The noise variance `v` is one number, or one per pixel: `signal_noise_variance` is the
speckle form `v_p = a + b ybar_p^2` (D-035 experiment 7: the runs' noise variance grows with
the signal), with `ybar_p` the pixel's mean over the images, from the data alone so that an
operator cannot shape it; `fit_signal_noise` maximises the evidence over `a` and `b`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
    noise_variance: `v`, in the images' units squared: a scalar tensor, or one per pixel
        (n_pix,); may require grad.
    """
    mean, components, floor = prior
    cell = operator.to(mean.dtype) * cell_volume
    cell = cell * (image_mean / (cell @ mean).mean())
    projected = cell @ components
    covariance = projected @ projected.T + floor * (cell @ cell.T)
    covariance = covariance + torch.diag(noise_variance.expand(cell.shape[0]))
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
    return _gaussian_log_likelihood(images, mean, covariance)


def complete_data_log_likelihood(
    operator: torch.Tensor,
    images: torch.Tensor,
    volumes: torch.Tensor,
    cell_volume: float,
    noise_variance: torch.Tensor,
) -> torch.Tensor:
    """Log likelihood per image of images whose blood volumes are known (scalar tensor).

    operator, cell_volume, noise_variance: as `image_moments`; images: (n_pix, n_images);
    volumes: blood volume of each image, (n_voxels, n_images). The gain `g` is the mean of the
    images over the mean of `B x`, as `image_moments` sets it from the prior's mean.
    """
    predicted = (operator.to(images.dtype) * cell_volume) @ volumes
    predicted = predicted * (images.mean() / predicted.mean())
    variance = noise_variance.expand(images.shape[0])
    misfit = (images - predicted).square() / variance[:, None]
    return -0.5 * (misfit.sum(dim=0).mean() + torch.log(variance).sum()
                   + images.shape[0] * math.log(2 * math.pi))


def _gaussian_log_likelihood(images: torch.Tensor, mean: torch.Tensor,
                             covariance: torch.Tensor) -> torch.Tensor:
    """Mean over the images (columns) of `log N(y; mean, covariance)`, by Cholesky."""
    factor = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(factor, images - mean[:, None], upper=False)
    n = covariance.shape[0]
    return -0.5 * (whitened.square().sum(dim=0).mean()
                   + 2.0 * torch.log(torch.diagonal(factor)).sum() + n * math.log(2 * math.pi))


def signal_noise_variance(pixel_mean: torch.Tensor, electronic: torch.Tensor,
                          speckle: torch.Tensor) -> torch.Tensor:
    """Per-pixel noise variance `a + b ybar^2` [images' units squared], (n_pix,).

    pixel_mean: `ybar`, each pixel's mean over the images (n_pix,); electronic: `a`, the
    signal-independent part; speckle: `b`, the squared ratio of the speckle's standard
    deviation to the signal (scalar tensors, may require grad).
    """
    return electronic + speckle * pixel_mean.square()


@dataclass(frozen=True)
class NoiseFit:
    """The evidence at its best signal-dependent noise (`fit_signal_noise`).

    log_evidence: log marginal likelihood per image; electronic, speckle: `a` and `b` of
    `signal_noise_variance`.
    """

    log_evidence: float
    electronic: float
    speckle: float


# Starting points of the fit, (a, b) in noise-floor units: the run's measured noise
# (0.0056 + 0.60 s^2, docs/PLAN-skull-speed.md experiment 7) and an order of magnitude
# either way; the best of the three is kept.
NOISE_STARTS = ((0.0056, 0.6), (0.05, 0.06), (0.0005, 6.0))


def fit_signal_noise(
    operator: torch.Tensor,
    images: torch.Tensor,
    prior: tuple[torch.Tensor, torch.Tensor, float],
    cell_volume: float,
    iterations: int = 50,
) -> NoiseFit:
    """`log_evidence` maximised over `a` and `b` of `signal_noise_variance` (L-BFGS on
    their logarithms from each of `NOISE_STARTS`). Arguments as `log_evidence`.

    The images must be noisy. Noise-free images lie in the span of the signal covariance,
    and when that span is smaller than the number of pixels the evidence grows without
    bound as the noise goes to zero: there is no maximum. The search then drives the
    covariance singular, and that is reported as a ValueError."""
    pixel_mean = images.mean(dim=1)
    zero = torch.zeros((), dtype=images.dtype, device=images.device)
    with torch.no_grad():
        mean, signal_covariance = image_moments(operator.to(images.dtype), prior, cell_volume,
                                                images.mean(), zero)

    def evidence(logs: torch.Tensor) -> torch.Tensor:
        variance = signal_noise_variance(pixel_mean, *logs.exp())
        return _gaussian_log_likelihood(images, mean, signal_covariance + torch.diag(variance))

    best = None
    for electronic, speckle in NOISE_STARTS:
        logs = torch.tensor([math.log(electronic), math.log(speckle)], dtype=images.dtype,
                            device=images.device, requires_grad=True)
        optimizer = torch.optim.LBFGS([logs], max_iter=iterations, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = -evidence(logs)
            loss.backward()
            return loss

        try:
            optimizer.step(closure)
            with torch.no_grad():
                value = float(evidence(logs))
        except torch.linalg.LinAlgError as error:
            raise ValueError(
                "the noise fit drove the image covariance singular: the evidence has no "
                "maximum, as for noise-free images (fit the noise on noisy images only)"
            ) from error
        if best is None or value > best.log_evidence:
            a, b = (float(x) for x in logs.detach().exp())
            best = NoiseFit(value, a, b)
    return best


__all__ = ["NOISE_STARTS", "NoiseFit", "complete_data_log_likelihood", "fit_signal_noise", "image_moments", "log_evidence",
           "prior_tensors", "signal_noise_variance"]
