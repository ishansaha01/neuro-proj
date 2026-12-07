"""Linear inverses of 3D power Doppler images (ROADMAP D-033): undo the imaging operator.

In the noise-free control (D-032) a series' images are `Y = A X`, with `X` the blood volume of
each image (one column per image) and `A` the series' power Doppler operator. A
reconstruction estimates `X` from `Y` and a model `B` of `A`: the CT-predicted operator for
CT-guided methods (`scripts/export_operators3d.py`), the true one for the oracle.

- `tikhonov`: `X = (B^T B + alpha I)^-1 B^T Y`, through one SVD of `B`, for any number of
  regularisation strengths at once. `alpha` is a fraction of the largest squared singular
  value, so it does not depend on the units of `B`.
- `gcv_alpha`: the strength chosen by generalised cross-validation (Golub, Heath and Wahba
  1979), from `B` and `Y` alone: the reconstruction never sees the truth.
- `nonnegative_tikhonov`: the same objective with `X >= 0` (blood volume cannot be
  negative), by FISTA with projection (Beck and Teboulle 2009).
- `gaussian_prior`, `gaussian_map`: a Gaussian prior learned from training volumes (mean and
  leading principal components, plus a small isotropic floor) and the exact posterior mean
  under it (the linear-Gaussian MAP, e.g. Kaipio and Somersalo 2005, ch. 3): the linear
  counterpart of diffusion posterior sampling (`recon.volume_dps`).
- `evidence_variance`: the noise variance (from a grid) that maximises the marginal likelihood
  of the images under that model (type-II maximum likelihood, MacKay 1992): data only.
- `change_image`, `change_estimate`: the task-minus-rest change from the difference of the mean
  task and rest images, with its noise level from the images' spread (data only), and its
  posterior mean under the prior's covariance scaled by evidence: pools every image into one
  reconstruction, for noisy images (docs/PLAN-skull-speed.md experiment 15).
- `operator_gain`: one overall factor of a model operator, from the data: the mean image over
  the mean image the operator predicts for the prior's mean volume. The CT-predicted operator
  of the 3D subject is 135 to 218 times too dim (its skull attenuates too much, ROADMAP
  D-034); this estimate is within 10 % of the best factor.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# Settings of the 3D linear inverses, shared by every script that runs them
# (scripts/recon3d_control.py first; chosen there before looking at results).
# Tikhonov strengths searched by GCV, as fractions of the largest squared singular value.
GCV_ALPHAS = np.logspace(-12, 0, 49)
# Principal components of the Gaussian prior: well under the 4800 training volumes.
GAUSSIAN_PRIOR_COMPONENTS = 100
# Noise levels searched by the evidence, as multiples of the GCV-Tikhonov misfit.
EVIDENCE_SIGMA_GRID = np.logspace(-2, 2, 17)
# The same range, fine enough to compare evidences between operators. Near its maximum
# the log evidence per image falls by about n (d ln sigma)^2 when sigma is off by
# d ln sigma, n the number of pixels: on the coarse grid (steps of x1.78) that is up to
# about 400 nats for the 4913 voxels of the 3D demo, more than the differences between
# operators; steps of x1.029 keep it under 1 nat.
EVIDENCE_COMPARISON_GRID = np.logspace(-2, 2, 321)
# Scales of the change prior searched by `change_estimate`: the change's standard deviation as
# a multiple of the blood-volume prior's, from 1e-4 to 10 in steps of x1.12 (a task response
# is a fraction of a percent to tens of percent of the blood volume).
CHANGE_SCALE_GRID = np.logspace(-4, 1, 101)


@dataclass(frozen=True)
class Svd:
    """Thin SVD of an operator: `B = U diag(s) Vt`."""

    u: np.ndarray
    s: np.ndarray
    vt: np.ndarray


def mismatch_sigma(operator: np.ndarray, images: np.ndarray, estimate: np.ndarray) -> float:
    """Per-pixel rms of `images - operator @ estimate`: the noise level a linear fit with
    the model operator leaves unexplained (all columns pooled)."""
    residual = images - operator @ estimate
    return float(np.sqrt(np.mean(residual**2)))


def svd(operator: np.ndarray) -> Svd:
    """The SVD of a square or tall operator (float64)."""
    u, s, vt = np.linalg.svd(np.asarray(operator, dtype=np.float64), full_matrices=False)
    return Svd(u, s, vt)


def tikhonov(decomposition: Svd, images: np.ndarray, alpha: float) -> np.ndarray:
    """Tikhonov solution for every column of `images` (n_pix, n_images); `alpha` relative
    to the largest squared singular value. Returns (n_src, n_images)."""
    s = decomposition.s
    filters = s / (s**2 + alpha * s[0] ** 2)
    return decomposition.vt.T @ (filters[:, None] * (decomposition.u.T @ images))


def gcv_alpha(decomposition: Svd, images: np.ndarray, alphas: np.ndarray) -> float:
    """The strength (from `alphas`) minimising the generalised cross-validation function
    ||(I - B B_alpha^+) Y||^2 / trace(I - B B_alpha^+)^2, pooled over the images."""
    s, n = decomposition.s, decomposition.u.shape[0]
    coefficients = decomposition.u.T @ images
    outside = float(np.sum(images**2) - np.sum(coefficients**2))  # beyond the range of U
    best, best_value = float(alphas[0]), np.inf
    for alpha in alphas:
        shrink = alpha * s[0] ** 2 / (s**2 + alpha * s[0] ** 2)
        residual = float(np.sum((shrink[:, None] * coefficients) ** 2)) + max(outside, 0.0)
        trace = (n - s.size) + float(np.sum(shrink))
        value = residual / trace**2
        if value < best_value:
            best, best_value = float(alpha), value
    return best


def nonnegative_tikhonov(
    operator: np.ndarray, images: np.ndarray, alpha: float, n_iterations: int = 300
) -> np.ndarray:
    """argmin_X>=0 ||B X - Y||^2 + alpha s_max^2 ||X||^2 for every column, by projected FISTA.
    Returns (n_src, n_images)."""
    b = np.asarray(operator, dtype=np.float64)
    gram = b.T @ b
    lipschitz = 2.0 * (np.linalg.norm(gram, 2) * (1.0 + alpha))
    weight = alpha * np.linalg.norm(gram, 2)
    target = b.T @ images
    x = np.zeros((b.shape[1], images.shape[1]))
    z, t = x.copy(), 1.0
    for _ in range(n_iterations):
        gradient = 2.0 * (gram @ z - target + weight * z)
        x_next = np.maximum(z - gradient / lipschitz, 0.0)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x, t = x_next, t_next
    return x


@dataclass(frozen=True)
class GaussianPrior:
    """`x ~ N(mean, components components^T + floor I)` over voxels.

    mean: (n_voxels,); components: principal directions scaled by their standard deviations,
    (n_voxels, k); floor: variance of the isotropic remainder. Units: those of the volumes.
    """

    mean: np.ndarray
    components: np.ndarray
    floor: float


def gaussian_prior(volumes: np.ndarray, n_components: int) -> GaussianPrior:
    """Fit a `GaussianPrior` to training volumes (n_samples, ...): the sample mean, the
    `n_components` leading principal components, and as floor the mean variance of the rest."""
    x = np.asarray(volumes, dtype=np.float64).reshape(len(volumes), -1)
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    variances = s**2 / (len(x) - 1)
    floor = float(variances[n_components:].sum() / x.shape[1])
    return GaussianPrior(mean, vt[:n_components].T * np.sqrt(variances[:n_components]), floor)


def isotropic_prior(prior: GaussianPrior) -> GaussianPrior:
    """A prior with the same mean and the same total variance per voxel, but no correlation
    between voxels: `N(mean, tau^2 I)`. Its `gaussian_gain` is the Wiener filter
    `tau^2 B^T (tau^2 B B^T + v I)^-1`, which takes each direction of `B`'s singular basis
    from the data in proportion to how well the images determine it, `s^2 tau^2 / (s^2 tau^2
    + v)`, and leaves the rest where it was (a soft range/null-space split, DDNM: Wang et al.
    2023, ICLR)."""
    variance = prior.floor + float(np.sum(prior.components**2)) / len(prior.mean)
    return GaussianPrior(prior.mean, np.zeros((len(prior.mean), 0)), variance)


def _image_covariance(
    operator: np.ndarray, prior: GaussianPrior, noise_variance: float
) -> np.ndarray:
    """Covariance of the images `B x + e` under the prior: (n_pix, n_pix)."""
    bc = operator @ prior.components
    return bc @ bc.T + prior.floor * (operator @ operator.T) + noise_variance * np.eye(
        operator.shape[0]
    )


def _image_spectrum(
    operator: np.ndarray, images: np.ndarray, prior: GaussianPrior
) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues of the signal covariance `C0 = B S B^T` (those that rounding makes negative
    set to zero: C0 is positive semidefinite), and the mean power of the images about
    `B mean` along its eigenvectors, averaged over the columns: (n_pix,) each."""
    b = np.asarray(operator, dtype=np.float64)
    eigenvalues, vectors = np.linalg.eigh(_image_covariance(b, prior, 0.0))
    power = np.mean((vectors.T @ (images - (b @ prior.mean)[:, None])) ** 2, axis=1)
    return np.maximum(eigenvalues, 0.0), power


def log_evidences(
    operator: np.ndarray, images: np.ndarray, prior: GaussianPrior, variances: np.ndarray
) -> np.ndarray:
    """Log marginal likelihood of the images per image, `log N(y; B mean, C0 + v I)` averaged
    over the columns of `images` (n_pix, n_images), for every noise variance `v` of
    `variances`. One eigendecomposition of `C0` serves the whole grid."""
    eigenvalues, power = _image_spectrum(operator, images, prior)
    n = len(eigenvalues)
    return np.array([
        -0.5 * (np.sum(power / (eigenvalues + v)) + np.sum(np.log(eigenvalues + v))
                + n * np.log(2 * np.pi))
        for v in np.asarray(variances, dtype=np.float64)
    ])


def change_image(images: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean task image minus the mean rest image, and the standard deviation of that
    difference in each pixel from the images' own spread: `sqrt(var_task / n_task +
    var_rest / n_rest)` (sample variances). Data only.

    images: (n_pix, n_images); labels: 1 = task, 0 = rest, (n_images,).
    Returns (n_pix,) each, in the images' units."""
    images = np.asarray(images, dtype=np.float64)
    task, rest = images[:, np.asarray(labels) == 1], images[:, np.asarray(labels) == 0]
    spread = task.var(axis=1, ddof=1) / task.shape[1] + rest.var(axis=1, ddof=1) / rest.shape[1]
    return task.mean(axis=1) - rest.mean(axis=1), np.sqrt(spread)


def change_evidences(
    operator: np.ndarray, change: np.ndarray, prior: GaussianPrior, scales: np.ndarray
) -> np.ndarray:
    """Log marginal likelihood of one whitened change image `d = B dx + e`, with
    `dx ~ N(0, s^2 S)` (S the prior's covariance, about zero) and `e ~ N(0, I)`, for every
    scale `s` of `scales`. One eigendecomposition of `B S B^T` serves the grid.

    operator: (n_pix, n_voxels), rows divided by the change's noise standard deviation;
    change: (n_pix,), likewise."""
    zero = replace(prior, mean=np.zeros_like(prior.mean))
    eigenvalues, power = _image_spectrum(operator, np.asarray(change)[:, None], zero)
    n = len(eigenvalues)
    return np.array([
        -0.5 * (np.sum(power / (s**2 * eigenvalues + 1.0))
                + np.sum(np.log(s**2 * eigenvalues + 1.0)) + n * np.log(2 * np.pi))
        for s in np.asarray(scales, dtype=np.float64)
    ])


@dataclass(frozen=True)
class ChangeFit:
    """The pooled estimate of a task-minus-rest change (`change_estimate`)."""

    estimate: np.ndarray  # posterior mean of the change, (n_voxels,), the prior's units
    scale: float  # the prior scale of maximum evidence
    log_evidence: float
    at_grid_edge: bool


def change_estimate(
    operator: np.ndarray, change: np.ndarray, noise_std: np.ndarray, prior: GaussianPrior,
    scales: np.ndarray = CHANGE_SCALE_GRID,
) -> ChangeFit:
    """Posterior mean of the change `dx` behind a change image `d = B dx + e` (`change_image`):
    `e` has the per-pixel standard deviation `noise_std`, `dx ~ N(0, s^2 S)` with `S` the
    covariance of `prior` (a change has no mean; its spatial covariance is taken to be that
    of the blood volumes, an assumption) and `s` of maximum evidence on `scales`.

    operator: model operator in the images' units per unit of the prior's volume
    (n_pix, n_voxels), already calibrated; change, noise_std: (n_pix,)."""
    noise_std = np.asarray(noise_std, dtype=np.float64)
    b = np.asarray(operator, dtype=np.float64) / noise_std[:, None]
    d = np.asarray(change, dtype=np.float64) / noise_std
    evidences = change_evidences(b, d, prior, scales)
    best = int(np.argmax(evidences))
    scale = float(np.asarray(scales)[best])
    zero = replace(prior, mean=np.zeros_like(prior.mean))
    return ChangeFit(gaussian_map(b, d[:, None], zero, 1.0 / scale**2)[:, 0], scale,
                     float(evidences[best]), best in (0, len(scales) - 1))


def evidence_variance(
    operator: np.ndarray, images: np.ndarray, prior: GaussianPrior, variances: np.ndarray
) -> float:
    """The noise variance from `variances` with the largest marginal likelihood."""
    return float(variances[int(np.argmax(log_evidences(operator, images, prior, variances)))])


def operator_gain(operator: np.ndarray, images: np.ndarray, mean_volume: np.ndarray) -> float:
    """The factor that matches a model operator's prediction for `mean_volume` (n_src,) to the
    mean of the images (n_pix, n_images), on average over pixels and images."""
    return float(np.mean(images) / np.mean(np.asarray(operator) @ mean_volume))


def gaussian_gain(
    operator: np.ndarray, prior: GaussianPrior, noise_variance: float
) -> np.ndarray:
    """The linear-Gaussian update `K = S B^T (B S B^T + v I)^-1` (S the prior covariance, v the
    noise variance): `mean + K (y - B mean)` is the posterior mean. Returns (n_voxels, n_pix)."""
    b = np.asarray(operator, dtype=np.float64)
    weighted = (prior.components @ (b @ prior.components).T + prior.floor * b.T).T  # B S
    return np.linalg.solve(_image_covariance(b, prior, noise_variance), weighted).T


def tikhonov_gain(decomposition: Svd, alpha: float) -> np.ndarray:
    """The Tikhonov pseudo-inverse `(B^T B + alpha s_max^2 I)^-1 B^T` as a matrix,
    (n_src, n_pix): `tikhonov(decomposition, y, alpha) == tikhonov_gain(...) @ y`."""
    s = decomposition.s
    denominator = s**2 + alpha * s[0] ** 2
    filters = np.divide(s, denominator, out=np.zeros_like(s), where=denominator > 0)
    return (decomposition.vt.T * filters) @ decomposition.u.T


def gaussian_map(
    operator: np.ndarray, images: np.ndarray, prior: GaussianPrior, noise_variance: float
) -> np.ndarray:
    """Posterior mean of `x` for `y = operator x + e`, `e ~ N(0, noise_variance I)`, for
    every column of `images` (n_pix, n_images). Returns (n_voxels, n_images)."""
    gain = gaussian_gain(operator, prior, noise_variance)
    return prior.mean[:, None] + gain @ (images - (np.asarray(operator) @ prior.mean)[:, None])


@dataclass(frozen=True)
class EvidenceFit:
    """How well a model operator explains a set of images (`operator_evidence`).

    log_evidence: log marginal likelihood per image at the best noise level; sigma: that
    noise level [images' units]; at_grid_edge: True if it is the first or last of the grid
    (the maximum may lie outside it); gain: the factor the operator was scaled by;
    estimate: the Gaussian-prior posterior mean at that noise level, (n_voxels, n_images).
    """

    log_evidence: float
    sigma: float
    at_grid_edge: bool
    gain: float
    estimate: np.ndarray


def operator_evidence(
    operator: np.ndarray,
    images: np.ndarray,
    prior: GaussianPrior,
    cell_volume: float,
    alphas: np.ndarray,
    sigma_grid: np.ndarray,
) -> EvidenceFit:
    """Score a model operator by the marginal likelihood of the images under it.

    The operator is first scaled by `operator_gain` (one overall factor, from the data).
    The noise level is searched on `sigma_grid` times the misfit of the GCV-Tikhonov fit
    with that operator (`gcv_alpha` over `alphas`, `mismatch_sigma`), the rule of
    `scripts/recon3d_control.py`; the evidence is maximised over it (type-II maximum
    likelihood). Data only: the truth is never used.

    operator: model operator in the images' units per unit source, (n_pix, n_voxels);
        `cell_volume` [m^3] converts the prior's blood volume to its sources.
    images: (n_pix, n_images).
    """
    b = np.asarray(operator, dtype=np.float64)
    gain = operator_gain(b * cell_volume, images, prior.mean)
    b = b * gain
    decomposition = svd(b)
    alpha = gcv_alpha(decomposition, images, alphas)
    reference = mismatch_sigma(b, images, tikhonov(decomposition, images, alpha))
    variances = (reference * np.asarray(sigma_grid, dtype=np.float64)) ** 2
    cell_b = b * cell_volume
    evidences = log_evidences(cell_b, images, prior, variances)
    best = int(np.argmax(evidences))
    return EvidenceFit(
        log_evidence=float(evidences[best]),
        sigma=float(np.sqrt(variances[best])),
        at_grid_edge=best in (0, len(variances) - 1),
        gain=float(gain),
        estimate=gaussian_map(cell_b, images, prior, float(variances[best])),
    )


__all__ = [
    "CHANGE_SCALE_GRID", "ChangeFit", "change_estimate", "change_evidences", "change_image",
    "EvidenceFit", "GaussianPrior", "Svd", "evidence_variance", "gaussian_gain", "gaussian_map",
    "gaussian_prior", "gcv_alpha", "isotropic_prior", "log_evidences", "mismatch_sigma", "nonnegative_tikhonov",
    "operator_evidence", "operator_gain", "svd", "tikhonov", "tikhonov_gain",
]
