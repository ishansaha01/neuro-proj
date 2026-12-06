"""recon.skull_speed3d: frozen travel times in autograd, and the Gaussian hidden-speed prior."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neurosim.common.constants import C_REF
from neurosim.common.grid import Grid3D
from neurosim.common.seeding import SeedTree
from neurosim.fus.backends.frozen_ray3d import freeze_rays, travel_times
from neurosim.fus.backends.phantoms import slab_volume
from neurosim.fus.config import BeamformingConfig
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import PlaneWaveSequence, RayBank
from neurosim.head.fields import grid_random_field
from neurosim.recon.evidence_torch import image_moments, prior_tensors
from neurosim.recon.forward3d import delay_model_3d, pd_operator_3d
from neurosim.recon.skull_speed3d import (
    FrozenTravelTimes,
    HiddenSpeedFisher,
    frozen_operator,
    gaussian_hidden_speed,
    lanczos,
    proximal_lbfgs,
)
from neurosim.recon.volume_inverse import gaussian_prior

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


def test_frozen_operator_is_the_operator_of_the_frozen_travel_times():
    medium = slab_volume(GRID, SOFT, BONE, 9.3 * GRID.spacing, 7 * GRID.spacing, alpha_power=1.1)
    rays, bank = freeze_rays(medium, ARRAY, ROI, CFG)
    voxels = Grid3D((3, 2, 3), 0.75e-3, (-0.75e-3, -0.5e-3, 10.0e-3))
    model = delay_model_3d(bank, RayBank.homogeneous(ARRAY, ROI, C_REF),
                           band_frequencies(ARRAY, 24, 20.0), voxels,
                           PlaneWaveSequence((-6.0, 0.0, 6.0), 500.0, 20, (4.0, 0.0, -4.0)),
                           BeamformingConfig())
    speed = medium.sound_speed.astype(np.float64) * np.random.default_rng(2).uniform(
        0.97, 1.03, GRID.shape)
    straight = rays.path_length / C_REF
    speed_t = torch.from_numpy(speed).requires_grad_(True)
    operator = frozen_operator(speed_t, rays, torch.from_numpy(straight), model)
    residual = torch.from_numpy(travel_times(rays, 1.0 / speed) - straight).to(torch.float32)
    with torch.no_grad():
        expected = pd_operator_3d(model, residual)
    torch.testing.assert_close(operator.detach(), expected)
    (gradient,) = torch.autograd.grad(operator.sum(), speed_t)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0


def test_the_proximal_step_solves_a_quadratic_proximal_problem():
    rng = np.random.default_rng(3)
    a = torch.from_numpy(rng.normal(size=(6, 4)))
    b = torch.from_numpy(rng.normal(size=6))
    anchor = torch.from_numpy(rng.normal(size=4))
    variance = 0.3
    records = []
    x = proximal_lbfgs(lambda x: 0.5 * (a @ x - b).square().sum(), anchor, variance, 50,
                       record=lambda data, total: records.append((data, total)))
    expected = torch.linalg.solve(a.T @ a + torch.eye(4, dtype=a.dtype) / variance,
                                  a.T @ b + anchor / variance)
    torch.testing.assert_close(x, expected, rtol=1e-4, atol=1e-6)  # L-BFGS gradient tolerance
    assert 0 < len(records) <= 50 and not x.requires_grad


def test_the_proximal_step_in_a_basis_solves_the_restricted_proximal_problem():
    rng = np.random.default_rng(4)
    a = torch.from_numpy(rng.normal(size=(6, 4)))
    b = torch.from_numpy(rng.normal(size=6))
    basis = torch.from_numpy(rng.normal(size=(4, 3)))
    anchor = torch.from_numpy(rng.normal(size=4))
    variance = 0.3
    x = proximal_lbfgs(lambda x: 0.5 * (a @ x - b).square().sum(), anchor, variance, 50,
                       basis=(lambda z: basis @ z, (3,)))
    ab = a @ basis
    z = torch.linalg.solve(ab.T @ ab + basis.T @ basis / variance, ab.T @ (b - a @ anchor))
    torch.testing.assert_close(x, anchor + basis @ z, rtol=1e-4, atol=1e-6)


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


@pytest.mark.parametrize("per_pixel", [False, True])
def test_fisher_products_equal_the_fisher_information_of_finite_differences(per_pixel):
    """In the span of three directions, `V^T F V` from products equals the Fisher matrix of
    the Gaussian image model built from central differences of its mean and covariance, with
    one noise variance or one per pixel."""
    medium = slab_volume(GRID, SOFT, BONE, 9.3 * GRID.spacing, 7 * GRID.spacing, alpha_power=1.1)
    rays, bank = freeze_rays(medium, ARRAY, ROI, CFG)
    voxels = Grid3D((3, 2, 3), 0.75e-3, (-0.75e-3, -0.5e-3, 10.0e-3))
    model = delay_model_3d(bank, RayBank.homogeneous(ARRAY, ROI, C_REF),
                           band_frequencies(ARRAY, 24, 20.0), voxels,
                           PlaneWaveSequence((-6.0, 0.0, 6.0), 500.0, 20, (4.0, 0.0, -4.0)),
                           BeamformingConfig(), dtype=torch.complex128)
    rng = np.random.default_rng(5)
    speed = medium.sound_speed.astype(np.float64)
    mask = speed > 2000.0
    varied = speed + mask * rng.normal(scale=150.0, size=speed.shape)  # sets the prior's std
    prior = gaussian_hidden_speed(varied, mask, GRID.spacing, 1.5e-3, 0.5)
    evidence_prior = prior_tensors(gaussian_prior(rng.gamma(2.0, 1.0, (40, voxels.n_voxels)), 4), "cpu")
    straight = rays.path_length / C_REF
    scale = torch.from_numpy(rng.uniform(0.5, 2.0, voxels.n_voxels))
    with torch.no_grad():
        base = pd_operator_3d(model, torch.from_numpy(travel_times(rays, 1.0 / speed) - straight))
    image_mean, variance, n_images = 0.3, 1e-3 * float((base * scale[:, None]).mean()) ** 2, 7
    if per_pixel:
        variance = variance * rng.uniform(0.2, 5.0, voxels.n_voxels)
    fisher = HiddenSpeedFisher(rays, model, prior, speed, straight, scale, evidence_prior,
                               1e-3, image_mean, variance, n_images)
    directions = rng.normal(size=(3, speed.size))

    def moments(theta: np.ndarray):
        changed = speed + prior.field(torch.from_numpy((theta @ directions).reshape(speed.shape))).numpy()
        residual = torch.from_numpy(travel_times(rays, 1.0 / changed) - straight)
        with torch.no_grad():
            return image_moments(pd_operator_3d(model, residual) * scale[:, None], evidence_prior,
                                 1e-3, torch.tensor(image_mean, dtype=torch.float64),
                                 torch.as_tensor(variance, dtype=torch.float64))

    step = 1e-4
    derivatives = []
    for i in range(3):
        ahead, behind = moments(step * np.eye(3)[i]), moments(-step * np.eye(3)[i])
        derivatives.append([(a - b) / (2 * step) for a, b in zip(ahead, behind)])
    mean, covariance = moments(np.zeros(3))
    inverse = torch.linalg.inv(covariance)
    explicit = np.array([[float(n_images * (dm_i @ inverse @ dm_j
                                            + 0.5 * torch.trace(inverse @ ds_i @ inverse @ ds_j)))
                          for dm_j, ds_j in derivatives] for dm_i, ds_i in derivatives])
    from_products = directions @ np.stack([fisher(d) for d in directions]).T
    np.testing.assert_allclose(from_products, explicit, rtol=2e-5, atol=2e-5 * np.abs(explicit).max())
    assert np.abs(explicit).max() > 0.0


def test_lanczos_finds_the_largest_eigenvalues_of_a_low_rank_matrix():
    rng = np.random.default_rng(6)
    factor = rng.normal(size=(200, 12)) * np.logspace(2, -1, 12)
    matrix = factor @ factor.T
    values, vectors, bounds = lanczos(lambda v: matrix @ v, rng.normal(size=200), 20)
    expected = np.sort(np.linalg.eigvalsh(matrix))[::-1]
    np.testing.assert_allclose(values[:12], expected[:12], rtol=1e-8)
    np.testing.assert_allclose(vectors[0] @ matrix @ vectors[0], expected[0], rtol=1e-8)
    assert bounds[0] < 1e-6 * expected[0]
