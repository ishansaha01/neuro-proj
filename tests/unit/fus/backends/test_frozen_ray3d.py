"""fus.backends.frozen_ray3d: travel times along frozen rays and their adjoint (D-035)."""

from __future__ import annotations

import numba
import numpy as np
import pytest

from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.backends.frozen_ray3d import (
    freeze_rays,
    frozen_bank,
    travel_time_gradient,
    travel_times,
)
from neurosim.fus.backends.phantoms import slab_volume

from .test_bent_ray3d import ARRAY, BONE, CFG, GRID, ROI, SOFT


@pytest.fixture(scope="module")
def frozen():
    medium = slab_volume(GRID, SOFT, BONE, 9.3 * GRID.spacing, 7 * GRID.spacing, alpha_power=1.1)
    rays, bank = freeze_rays(medium, ARRAY, ROI, CFG)
    return medium, rays, bank


def test_freezing_returns_the_bent_ray_bank(frozen):
    medium, _, bank = frozen
    reference = bent_ray3d_bank(medium, ARRAY, ROI, CFG)
    for name in ("delay_residual", "amplitude", "alpha0_path"):
        np.testing.assert_array_equal(getattr(bank, name), getattr(reference, name))


def test_the_freezing_medium_gives_back_its_own_delays(frozen):
    medium, rays, bank = frozen
    again = frozen_bank(rays, bank, 1.0 / medium.sound_speed.astype(np.float64))
    assert again.backend == "frozen_ray"
    np.testing.assert_allclose(again.delay_residual, bank.delay_residual, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(again.amplitude, bank.amplitude)


def test_travel_time_is_linear_and_the_gradient_is_its_adjoint(frozen):
    _, rays, _ = frozen
    rng = np.random.default_rng(0)
    first, second = (rng.uniform(2e-4, 8e-4, GRID.shape) for _ in range(2))
    np.testing.assert_allclose(travel_times(rays, first + 2.0 * second),
                               travel_times(rays, first) + 2.0 * travel_times(rays, second),
                               rtol=1e-12)
    weights = rng.normal(size=rays.grid_time.shape)
    gradient = travel_time_gradient(rays, weights)
    assert np.sum(weights * travel_times(rays, first)) == pytest.approx(
        np.sum(gradient * first), rel=1e-11)


def test_the_gradient_of_a_ray_sums_to_its_length_along_the_path(frozen):
    """A uniform slowness gives travel time = path length * s, so the gradient of one ray
    sums to the length of its path, at least the straight distance."""
    medium, rays, _ = frozen
    weights = np.zeros(rays.grid_time.shape)
    weights[0, 5] = 1.0
    path = travel_time_gradient(rays, weights).sum()
    assert path == pytest.approx(travel_times(rays, np.ones(GRID.shape))[0, 5], rel=1e-12)
    assert path >= rays.path_length[0, 5] * (1.0 - 1e-9)


def test_the_gradient_does_not_depend_on_the_thread_count(frozen):
    _, rays, _ = frozen
    weights = np.random.default_rng(1).normal(size=rays.grid_time.shape)
    default = travel_time_gradient(rays, weights)
    threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        single = travel_time_gradient(rays, weights)
    finally:
        numba.set_num_threads(threads)
    np.testing.assert_array_equal(single, default)


def test_wrong_shapes_are_refused(frozen):
    _, rays, _ = frozen
    with pytest.raises(ValueError, match="slowness"):
        travel_times(rays, np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="weights"):
        travel_time_gradient(rays, np.ones((1, 1)))
