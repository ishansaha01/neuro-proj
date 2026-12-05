"""recon.skull_speed3d: frozen travel times in autograd, and the Gaussian hidden-speed prior."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neurosim.common.grid import Grid3D
from neurosim.common.seeding import SeedTree
from neurosim.fus.backends.frozen_ray3d import freeze_rays, travel_times
from neurosim.fus.backends.phantoms import slab_volume
from neurosim.head.fields import grid_random_field
from neurosim.recon.skull_speed3d import FrozenTravelTimes, gaussian_hidden_speed

from tests.unit.fus.backends.test_bent_ray3d import ARRAY, BONE, CFG, GRID, ROI, SOFT


def test_frozen_travel_times_backpropagate_their_adjoint():
    medium = slab_volume(GRID, SOFT, BONE, 9.3 * GRID.spacing, 7 * GRID.spacing, alpha_power=1.1)
    rays, _ = freeze_rays(medium, ARRAY, ROI, CFG)
    rng = np.random.default_rng(0)
    slowness = torch.from_numpy(rng.uniform(2e-4, 8e-4, GRID.shape)).requires_grad_(True)
    weights = torch.from_numpy(rng.normal(size=rays.grid_time.shape))
    times = FrozenTravelTimes.apply(slowness, rays)
    np.testing.assert_array_equal(times.detach().numpy(), travel_times(rays, slowness.detach().numpy()))
    (gradient,) = torch.autograd.grad((weights * times).sum(), slowness)
    direction = torch.from_numpy(rng.normal(size=GRID.shape))
    change = (weights * FrozenTravelTimes.apply(slowness.detach() + direction, rays)).sum() - (
        weights * times.detach()).sum()
    assert float((gradient * direction).sum()) == pytest.approx(float(change), rel=1e-10)


def test_the_prior_filter_is_the_simulator_filter_with_its_normalisation():
    grid = Grid3D((24, 20, 28), 0.5e-3, (0.0, 0.0, 0.0))
    speed = np.random.default_rng(1).normal(2400.0, 200.0, grid.shape)
    mask = np.ones(grid.shape, dtype=bool)
    prior = gaussian_hidden_speed(speed, mask, grid.spacing, 3.0e-3, 0.5)
    z = SeedTree(7).rng("hidden_soundspeed").standard_normal(grid.shape, dtype=np.float32)
    field = prior.field(torch.from_numpy(z.astype(np.float64))).numpy() / prior.std
    simulator = grid_random_field(SeedTree(7).rng("hidden_soundspeed"), grid, 3.0e-3)
    standardised = (field - field.mean()) / field.std()
    np.testing.assert_allclose(standardised, simulator, atol=1e-4)
    assert prior.std == pytest.approx(np.std(speed), rel=1e-9)  # r2 = 0.5: std^2 = var


def test_the_prior_field_has_unit_variance_per_unit_noise_and_is_zero_outside_the_mask():
    grid = Grid3D((40, 40, 40), 0.5e-3, (0.0, 0.0, 0.0))
    mask = np.zeros(grid.shape, dtype=bool)
    mask[:, :, 10:30] = True
    prior = gaussian_hidden_speed(np.full(grid.shape, 2400.0) + mask * 100.0 * np.indices(grid.shape)[0] % 3,
                                  mask, grid.spacing, 2.0e-3, 0.5)
    fields = [prior.field(torch.from_numpy(np.random.default_rng(s).standard_normal(grid.shape))).numpy()
              for s in range(8)]
    values = np.concatenate([f[mask] for f in fields])
    assert np.std(values) / prior.std == pytest.approx(1.0, abs=0.08)
    assert all(np.all(f[~mask] == 0.0) for f in fields)
