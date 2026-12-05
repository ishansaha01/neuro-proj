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
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from neurosim.fus.backends.frozen_ray3d import FrozenRays, travel_time_gradient, travel_times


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
