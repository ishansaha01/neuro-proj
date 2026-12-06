"""The skull's hidden sound speed as an unknown of the 3D reconstruction (D-035).

The medium is the CT-visible one plus an unknown field inside the skull,

    c = c_visible + mask * hidden,

and the data score a field through the chain

    hidden -> slowness 1 / c -> travel times along frozen rays (`fus.backends.frozen_ray3d`)
           -> delay residual -> power Doppler operator (`recon.forward3d`)
           -> evidence of the images (`recon.evidence_torch`).

Every link is differentiable: the travel times through `FrozenTravelTimes`, whose backward
pass is the adjoint of the frozen-ray integral, the rest through torch.

Gaussian prior (`GaussianHiddenSpeed`): the simulator draws `hidden_c` as a Gaussian random
field with a squared-exponential covariance of correlation length `l`, scaled inside the
skull (`head.microstructure.hidden_sound_speed`, `head.fields.grid_random_field`). The
prior writes the field as the same filter applied to white noise `z` on the medium grid,
`hidden = std * F z`, `F` the amplitude filter `exp(-k^2 l^2 / 4)` normalised to unit
variance, so the prior on `z` is `N(0, I)`. `std` follows from the CT-visible skull alone, as
the simulator sets it: porosity explains the fraction `r2` of the skull's speed variance,
`std^2 = var(c_visible in the skull) (1 - r2) / r2` (without the simulator's clip, which
touches under 1 % of the skull). This is an oracle on the field's statistics, not on the
field: it knows `l` and `r2`, which a real skull does not give.

Fisher information (`HiddenSpeedFisher`): how many combinations of the hidden speed the
images determine. Each image is Gaussian under the evidence's model, `y ~ N(mu, S)` (`recon.
evidence_torch.image_moments`), so the Fisher information of `n` images in `z` is

    F = n [ J_mu^T S^-1 J_mu + 1/2 (d S)^T (S^-1 (x) S^-1) (d S) ],
    F_ij = n [ d_i mu^T S^-1 d_j mu + 1/2 tr(S^-1 d_i S S^-1 d_j S) ],

with the rays frozen at the linearisation medium and the noise variance fixed (one value,
or one per pixel as in `recon.evidence_torch.signal_noise_variance`, which depends on the
data and not on the speed). In `z` the
prior is `N(0, I)`, so the eigenvalues of `F` compare with 1: a direction with eigenvalue
above 1 is set more by the images than by the prior. `F` is never formed: a product `F v`
is the directional derivative of `(mu, S)` along `v` (forward mode, `recon.forward3d.
pd_operator_jvp_3d`), whitened by `S`, then pulled back by the adjoint (reverse mode), and
`lanczos` finds its largest eigenvalues from such products.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from neurosim.fus.backends.frozen_ray3d import FrozenRays, travel_time_gradient, travel_times
from neurosim.recon.evidence_torch import image_moments
from neurosim.recon.forward3d import DelayModel3D, pd_operator_3d, pd_operator_jvp_3d


class FrozenTravelTimes(torch.autograd.Function):
    """Travel times along frozen rays as a function of the slowness, with its adjoint."""

    @staticmethod
    def forward(ctx, slowness: torch.Tensor, rays: FrozenRays) -> torch.Tensor:  # noqa: D102
        ctx.rays = rays
        times = travel_times(rays, slowness.detach().cpu().numpy().astype(np.float64))
        return torch.from_numpy(times).to(slowness.device, slowness.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # noqa: D102
        gradient = travel_time_gradient(ctx.rays, grad.detach().cpu().numpy().astype(np.float64))
        return torch.from_numpy(gradient).to(grad.device, grad.dtype), None


def frozen_operator(speed: torch.Tensor, rays: FrozenRays, straight: torch.Tensor,
                    model: DelayModel3D) -> torch.Tensor:
    """Power Doppler operator of a sound speed map, along rays frozen in another medium.

    speed: sound speed on the medium grid [m/s], float64 CPU tensor, differentiable;
    straight: straight path length over `c_ref` of every ray [s], (n_elements, n_points);
    model: `recon.forward3d.delay_model_3d` of the frozen rays' bank. Returns `H`
    (n_pix, n_src) on the model's device, differentiable in `speed`.
    """
    times = FrozenTravelTimes.apply(1.0 / speed, rays)
    residual = (times - straight).to(model.greens.device, torch.float32)
    return pd_operator_3d(model, residual)


def proximal_lbfgs(
    data_loss: Callable[[torch.Tensor], torch.Tensor],
    anchor: torch.Tensor,
    variance: float,
    evaluations: int,
    extra: Sequence[torch.Tensor] = (),
    record: Callable[[float, float], None] | None = None,
    basis: tuple[Callable[[torch.Tensor], torch.Tensor], tuple[int, ...]] | None = None,
) -> torch.Tensor:
    """The proximal data step of plug-and-play diffusion sampling (DiffPIR: Zhu et al. 2023,
    CVPR workshops, eq. 13), by L-BFGS with a strong-Wolfe line search:

        argmin_x  data_loss(x) + |x - anchor|^2 / (2 variance),   x = anchor + move(z),

    over `z` from zero, at most `evaluations` evaluations of `data_loss`. `basis = (move,
    shape)` restricts and preconditions the step: `move` maps `z` (of `shape`) to `x - anchor`,
    for example through `GaussianHiddenSpeed.field`, whose `z` is white under its prior.
    Without it `z` is the step itself. The tensors in `extra` (e.g. noise parameters) are
    optimised along and updated in place. `record(data, total)` is called after every
    evaluation. Returns `x`, detached, like `anchor`.
    """
    anchor = anchor.detach()
    move, shape = basis if basis is not None else (lambda z: z, tuple(anchor.shape))
    z = torch.zeros(shape, dtype=anchor.dtype, device=anchor.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([z, *extra], max_iter=evaluations, max_eval=evaluations,
                                  history_size=10, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        step = move(z)
        data = data_loss(anchor + step)
        total = data + step.square().sum() / (2.0 * variance)
        total.backward()
        if record is not None:
            record(float(data), float(total))
        return total

    optimizer.step(closure)
    with torch.no_grad():
        return anchor + move(z)


@dataclass(frozen=True)
class GaussianHiddenSpeed:
    """Gaussian prior of the hidden speed on the medium grid, as filtered white noise.

    Attributes:
        mask: skull voxels of the medium, bool tensor, shape (nx, ny, nz).
        filter: amplitude filter of `torch.fft.rfftn` of the grid, normalised so that white
            noise of unit variance gives a field of unit variance; real tensor.
        std: standard deviation of the field [m/s].
    """

    mask: torch.Tensor
    filter: torch.Tensor
    std: float

    def field(self, z: torch.Tensor) -> torch.Tensor:
        """The hidden speed [m/s] of white noise `z` (shape of the grid), zero outside the
        skull."""
        smooth = torch.fft.irfftn(torch.fft.rfftn(z) * self.filter, s=z.shape)
        return self.std * smooth * self.mask


def gaussian_hidden_speed(
    visible_speed: np.ndarray,
    mask: np.ndarray,
    spacing: float,
    correlation_length: float,
    porosity_r2: float,
    device: str | torch.device = "cpu",
) -> GaussianHiddenSpeed:
    """The prior of the module docstring.

    visible_speed: CT-visible sound speed on the medium grid [m/s]; mask: skull voxels;
    spacing: grid spacing [m]; correlation_length: `l` [m]; porosity_r2: `r2`.
    """
    shape = visible_speed.shape

    def axis_gain(n: int, one_sided: bool) -> np.ndarray:
        frequencies = np.fft.rfftfreq(n) if one_sided else np.fft.fftfreq(n)
        return np.exp(-0.25 * (2.0 * np.pi * frequencies / spacing * correlation_length) ** 2)

    gain = (axis_gain(shape[0], False)[:, None, None] * axis_gain(shape[1], False)[None, :, None]
            * axis_gain(shape[2], True)[None, None, :])
    # Variance of the filtered field per unit white-noise variance: the mean of gain^2 over
    # the full two-sided spectrum, a product over the axes.
    unit_variance = float(np.prod([np.mean(axis_gain(n, False) ** 2) for n in shape]))
    variance = float(np.var(visible_speed[mask].astype(np.float64)))
    std = math.sqrt(variance * (1.0 - porosity_r2) / porosity_r2)
    return GaussianHiddenSpeed(
        mask=torch.as_tensor(mask, device=device),
        filter=torch.as_tensor(gain / math.sqrt(unit_variance), dtype=torch.float64,
                               device=device),
        std=std,
    )


class HiddenSpeedFisher:
    """Products with the Fisher information of `n_images` images in the white noise `z` of
    `prior` (module docstring), at the medium of sound speed `speed`.

    rays: frozen in that medium; model: `recon.forward3d.delay_model_3d` of its bank;
    speed: its sound speed [m/s], shape of the grid; straight: straight path length over
    `c_ref` of every ray [s], (n_elements, n_points); scale: factor of each operator row
    into the images' units, (n_pix,) (one over the noise floor); evidence_prior: from
    `recon.evidence_torch.prior_tensors`; cell_volume [m^3]; image_mean: mean of the
    images; noise_variance: `v` [images' units squared], one value or one per pixel (n_pix,).
    """

    def __init__(self, rays: FrozenRays, model: DelayModel3D, prior: GaussianHiddenSpeed,
                 speed: np.ndarray, straight: np.ndarray, scale: torch.Tensor,
                 evidence_prior: tuple[torch.Tensor, torch.Tensor, float], cell_volume: float,
                 image_mean: float, noise_variance: float | np.ndarray, n_images: int) -> None:
        device, real = model.greens.device, model.node_weights.dtype
        self.rays, self.model, self.prior, self.n_images = rays, model, prior, n_images
        self.shape = speed.shape
        self.slowness_slope = -1.0 / torch.from_numpy(speed.astype(np.float64)) ** 2
        times = travel_times(rays, 1.0 / speed.astype(np.float64))
        self.residual = torch.from_numpy(times - straight).to(device, real).requires_grad_(True)
        scale = scale.to(device, torch.float64)
        image_mean_t = torch.tensor(image_mean, dtype=torch.float64, device=device)
        variance = torch.as_tensor(noise_variance, dtype=torch.float64, device=device)

        def moments(operator: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return image_moments(operator.double() * scale[:, None], evidence_prior, cell_volume,
                                 image_mean_t, variance)

        self.moments = moments
        self.mean, self.covariance = moments(pd_operator_3d(model, self.residual))
        self.factor = torch.linalg.cholesky(self.covariance.detach())

    def _slowness(self, z: torch.Tensor) -> torch.Tensor:
        """Slowness change [s/m] of a change `z` of the white noise (linear)."""
        return self.slowness_slope * self.prior.field(z)

    def __call__(self, vector: np.ndarray) -> np.ndarray:
        """`F @ vector`, for a flat vector of `z` values."""
        z = torch.from_numpy(np.asarray(vector, dtype=np.float64).reshape(self.shape))
        d_times = travel_times(self.rays, self._slowness(z).numpy())
        tangent = torch.from_numpy(d_times).to(self.residual.device, self.residual.dtype)
        operator, d_operator = pd_operator_jvp_3d(self.model, self.residual, tangent)
        _, (d_mean, d_covariance) = torch.func.jvp(self.moments, (operator,), (d_operator,))
        mean_weight = torch.cholesky_solve(d_mean[:, None], self.factor)[:, 0]
        whitened = torch.cholesky_solve(d_covariance, self.factor)
        covariance_weight = 0.5 * torch.cholesky_solve(whitened.T.contiguous(), self.factor)
        (residual_weight,) = torch.autograd.grad(
            (self.mean, self.covariance), self.residual, (mean_weight, covariance_weight),
            retain_graph=True)
        slowness_weight = travel_time_gradient(self.rays,
                                               residual_weight.double().cpu().numpy())
        noise = torch.zeros(self.shape, dtype=torch.float64, requires_grad=True)
        (pulled,) = torch.autograd.grad(self._slowness(noise), noise,
                                        torch.from_numpy(slowness_weight))
        return self.n_images * pulled.numpy().ravel()


def lanczos(product: Callable[[np.ndarray], np.ndarray], start: np.ndarray, steps: int,
            progress: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Largest eigenpairs of a symmetric positive semidefinite operator from `steps`
    products (Lanczos with full reorthogonalisation; Golub and Van Loan, Matrix
    Computations, 4th ed., section 10.1).

    product: `v -> A v` on flat vectors; start: the first direction (any nonzero vector);
    progress: called after each step with the step count and the current Ritz values and
    residual bounds.

    Returns the Ritz values (descending), the Ritz vectors (steps, n) and the residual
    bounds `|A x - theta x|` of each pair, all from the last step.
    """
    basis = np.zeros((steps, start.size))
    alphas, betas = np.zeros(steps), np.zeros(steps)
    vector = start / np.linalg.norm(start)
    for step in range(steps):
        basis[step] = vector
        image = product(vector)
        alphas[step] = vector @ image
        image -= basis[:step + 1].T @ (basis[:step + 1] @ image)
        image -= basis[:step + 1].T @ (basis[:step + 1] @ image)
        betas[step] = np.linalg.norm(image)
        values, vectors = np.linalg.eigh(np.diag(alphas[:step + 1]) + np.diag(betas[:step], 1)
                                         + np.diag(betas[:step], -1))
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        bounds = betas[step] * np.abs(vectors[-1])
        if progress is not None:
            progress(step + 1, values, bounds)
        if betas[step] == 0.0 or step + 1 == steps:
            return values, vectors.T @ basis[:step + 1], bounds
        vector = image / betas[step]
    raise ValueError("steps must be positive")
