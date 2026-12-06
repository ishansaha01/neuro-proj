"""recon.volume_inverse: linear inverses of 3D images."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from neurosim.recon.volume_inverse import (
    GaussianPrior,
    change_estimate,
    change_evidences,
    change_image,
    evidence_variance,
    gaussian_gain,
    gaussian_map,
    gaussian_prior,
    gcv_alpha,
    isotropic_prior,
    log_evidences,
    mismatch_sigma,
    nonnegative_tikhonov,
    operator_evidence,
    operator_gain,
    svd,
    tikhonov,
    tikhonov_gain,
)


def _problem(seed: int = 0, n: int = 30, conditioning: float = 1e3):
    """A square operator with singular values from 1 down to 1/conditioning, and 8 images."""
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.standard_normal((n, n)))
    v, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0, -np.log10(conditioning), n)
    operator = (u * s) @ v.T
    x = rng.uniform(0.5, 1.5, (n, 8))
    return operator, x


def test_tikhonov_tends_to_the_exact_inverse_as_alpha_vanishes():
    operator, x = _problem()
    estimate = tikhonov(svd(operator), operator @ x, 1e-14)
    np.testing.assert_allclose(estimate, x, rtol=1e-6)


def test_tikhonov_matches_the_normal_equations():
    operator, x = _problem(1)
    y = operator @ x
    alpha = 1e-3
    s_max = np.linalg.norm(operator, 2)
    expected = np.linalg.solve(operator.T @ operator + alpha * s_max**2 * np.eye(30), operator.T @ y)
    np.testing.assert_allclose(tikhonov(svd(operator), y, alpha), expected, rtol=1e-8)


def test_tikhonov_is_invariant_to_the_operator_scale():
    operator, x = _problem(2)
    y = operator @ x
    a = tikhonov(svd(operator), y, 1e-4)
    b = tikhonov(svd(1e6 * operator), 1e6 * y, 1e-4)
    np.testing.assert_allclose(a, b, rtol=1e-8)


def test_gcv_picks_more_regularisation_for_noisier_images():
    operator, x = _problem(3)
    rng = np.random.default_rng(4)
    clean = operator @ x
    alphas = np.logspace(-10, 0, 41)
    decomposition = svd(operator)
    quiet = gcv_alpha(decomposition, clean + 1e-6 * rng.standard_normal(clean.shape), alphas)
    loud = gcv_alpha(decomposition, clean + 1e-2 * rng.standard_normal(clean.shape), alphas)
    assert loud > quiet
    assert quiet in alphas and loud in alphas


def test_nonnegative_tikhonov_is_nonnegative_and_agrees_when_the_constraint_is_inactive():
    operator, x = _problem(5, conditioning=10.0)
    y = operator @ x
    alpha = 1e-6
    estimate = nonnegative_tikhonov(operator, y, alpha, n_iterations=3000)
    assert estimate.min() >= 0.0
    np.testing.assert_allclose(estimate, tikhonov(svd(operator), y, alpha), atol=1e-4)


def test_nonnegative_tikhonov_clips_what_the_unconstrained_solution_makes_negative():
    operator, _ = _problem(6, conditioning=10.0)
    x = np.zeros((30, 1))
    x[0] = -1.0
    estimate = nonnegative_tikhonov(operator, operator @ x, 1e-6)
    assert estimate.min() >= 0.0
    assert estimate[0, 0] == 0.0


def test_mismatch_sigma_is_the_rms_residual():
    operator = np.eye(4)
    images = np.ones((4, 2))
    estimate = np.zeros((4, 2))
    assert mismatch_sigma(operator, images, estimate) == 1.0
    assert mismatch_sigma(operator, images, images) == 0.0


def test_gaussian_prior_recovers_the_mean_and_leading_variance():
    rng = np.random.default_rng(7)
    direction = np.zeros(20)
    direction[3] = 1.0
    volumes = 2.0 + 3.0 * rng.standard_normal((4000, 1)) * direction + 0.1 * rng.standard_normal(
        (4000, 20)
    )
    prior = gaussian_prior(volumes.reshape(4000, 4, 5), 1)
    np.testing.assert_allclose(prior.mean, 2.0, atol=0.2)
    assert abs(abs(prior.components[3, 0]) - 3.0) < 0.15
    assert abs(prior.floor - 0.01) < 0.002


def test_gaussian_map_matches_the_closed_form_posterior_mean():
    rng = np.random.default_rng(8)
    n = 12
    operator = rng.standard_normal((n, n))
    components = rng.standard_normal((n, 3))
    prior = GaussianPrior(rng.standard_normal(n), components, 0.05)
    covariance = components @ components.T + 0.05 * np.eye(n)
    y = rng.standard_normal((n, 2))
    noise = 0.3
    precision = operator.T @ operator / noise + np.linalg.inv(covariance)
    expected = np.linalg.solve(
        precision, operator.T @ y / noise + (np.linalg.inv(covariance) @ prior.mean)[:, None]
    )
    np.testing.assert_allclose(gaussian_map(operator, y, prior, noise), expected, rtol=1e-8)


def test_log_evidence_matches_the_gaussian_density():
    rng = np.random.default_rng(9)
    n = 6
    operator = rng.standard_normal((n, n))
    prior = GaussianPrior(rng.standard_normal(n), rng.standard_normal((n, 2)), 0.1)
    y = rng.standard_normal((n, 1))
    covariance = operator @ (prior.components @ prior.components.T + 0.1 * np.eye(n)) @ operator.T
    covariance += 0.5 * np.eye(n)
    r = y[:, 0] - operator @ prior.mean
    expected = -0.5 * (
        r @ np.linalg.solve(covariance, r) + np.linalg.slogdet(covariance)[1] + n * np.log(2 * np.pi)
    )
    assert abs(log_evidences(operator, y, prior, np.array([0.5]))[0] - expected) < 1e-9


def test_evidence_variance_finds_the_noise_level_of_the_data():
    rng = np.random.default_rng(10)
    n, k = 40, 3
    operator = rng.standard_normal((n, n)) / np.sqrt(n)
    prior = GaussianPrior(np.zeros(n), rng.standard_normal((n, k)), 1e-4)
    x = prior.components @ rng.standard_normal((k, 400))
    y = operator @ x + 0.3 * rng.standard_normal((n, 400))
    grid = np.array([0.01, 0.03, 0.09, 0.27, 0.81])
    assert evidence_variance(operator, y, prior, grid) == 0.09


def test_tikhonov_gain_is_the_tikhonov_solution_as_a_matrix():
    operator, x = _problem(11)
    y = operator @ x
    np.testing.assert_allclose(
        tikhonov_gain(svd(operator), 1e-4) @ y, tikhonov(svd(operator), y, 1e-4), rtol=1e-9
    )


def test_gaussian_map_is_the_prior_mean_plus_the_gain_times_the_innovation():
    rng = np.random.default_rng(12)
    operator = rng.standard_normal((10, 10))
    prior = GaussianPrior(rng.standard_normal(10), rng.standard_normal((10, 2)), 0.1)
    y = rng.standard_normal((10, 3))
    gain = gaussian_gain(operator, prior, 0.2)
    expected = prior.mean[:, None] + gain @ (y - (operator @ prior.mean)[:, None])
    np.testing.assert_allclose(gaussian_map(operator, y, prior, 0.2), expected, rtol=1e-10)


def test_operator_gain_recovers_a_global_factor():
    rng = np.random.default_rng(13)
    operator = rng.uniform(0.0, 1.0, (20, 20))
    volumes = 1.0 + 0.1 * rng.standard_normal((20, 50))
    images = 150.0 * operator @ volumes
    assert operator_gain(operator, images, np.ones(20)) == pytest.approx(150.0, rel=0.05)


def _evidence_problem(seed: int = 14):
    """A blurring operator, a low-rank Gaussian prior with positive mean, noisy images."""
    rng = np.random.default_rng(seed)
    n, k = 30, 4
    index = np.arange(n)
    operator = np.exp(-0.5 * ((index[:, None] - index[None, :]) / 1.5) ** 2)
    prior = GaussianPrior(np.full(n, 2.0), 0.3 * rng.standard_normal((n, k)), 1e-4)
    x = prior.mean[:, None] + prior.components @ rng.standard_normal((k, 200))
    images = operator @ x + 0.05 * rng.standard_normal((n, 200))
    return operator, prior, images


def test_operator_evidence_prefers_the_true_operator_and_ignores_its_scale():
    operator, prior, images = _evidence_problem()
    alphas, grid = np.logspace(-8, 0, 17), np.logspace(-2, 2, 17)
    true = operator_evidence(operator, images, prior, 1.0, alphas, grid)
    shifted = operator_evidence(np.roll(operator, 3, axis=1), images, prior, 1.0, alphas, grid)
    assert true.log_evidence > shifted.log_evidence + 1.0
    assert true.gain == pytest.approx(1.0, rel=0.05)
    scaled = operator_evidence(4.0 * operator, images, prior, 1.0, alphas, grid)
    assert scaled.gain == pytest.approx(true.gain / 4.0, rel=1e-9)
    assert scaled.log_evidence == pytest.approx(true.log_evidence, rel=1e-9)
    assert true.estimate.shape == (30, 200) and not true.at_grid_edge


def test_isotropic_prior_keeps_the_total_variance_and_gives_the_wiener_gain():
    operator, x = _problem(seed=3, n=12)
    prior = gaussian_prior(x.T + np.random.default_rng(4).normal(size=(8, 12)), 3)
    flat = isotropic_prior(prior)
    trace = np.trace(prior.components @ prior.components.T) + prior.floor * 12
    assert flat.floor * 12 == pytest.approx(trace)
    np.testing.assert_array_equal(flat.mean, prior.mean)
    tau2, v = flat.floor, 0.05
    expected = tau2 * operator.T @ np.linalg.inv(tau2 * operator @ operator.T + v * np.eye(12))
    np.testing.assert_allclose(gaussian_gain(operator, flat, v), expected, rtol=1e-8, atol=1e-12)


def test_change_image_is_the_difference_of_means_with_its_standard_error():
    rng = np.random.default_rng(30)
    labels = np.array([1, 0] * 6)
    images = rng.normal(size=(5, 12))
    change, noise = change_image(images, labels)
    task, rest = images[:, labels == 1], images[:, labels == 0]
    np.testing.assert_allclose(change, task.mean(1) - rest.mean(1))
    np.testing.assert_allclose(noise**2, task.var(1, ddof=1) / 6 + rest.var(1, ddof=1) / 6)


def test_change_evidences_equal_the_gaussian_density():
    rng = np.random.default_rng(31)
    prior = gaussian_prior(rng.gamma(2.0, 1.0, (40, 12)), 3)
    operator = rng.normal(size=(9, 12))
    change = rng.normal(size=9)
    covariance = prior.components @ prior.components.T + prior.floor * np.eye(12)
    scales = np.array([0.3, 2.0])
    for scale, value in zip(scales, change_evidences(operator, change, prior, scales)):
        expected = multivariate_normal(np.zeros(9), scale**2 * operator @ covariance @ operator.T
                                       + np.eye(9)).logpdf(change)
        assert value == pytest.approx(expected, rel=1e-10)


def test_change_estimate_finds_the_scale_and_is_the_posterior_mean():
    """A change drawn with scale 0.05 under per-pixel noise: the evidence's scale is within a
    factor of two, and the estimate is the explicit posterior mean at that scale."""
    rng = np.random.default_rng(32)
    prior = gaussian_prior(rng.gamma(2.0, 1.0, (300, 60)), 5)
    covariance = prior.components @ prior.components.T + prior.floor * np.eye(60)
    operator = rng.uniform(0.0, 1.0, (200, 60))
    true_change = 0.05 * rng.multivariate_normal(np.zeros(60), covariance)
    noise_std = rng.uniform(0.01, 0.05, 200)
    change = operator @ true_change + noise_std * rng.normal(size=200)
    fit = change_estimate(operator, change, noise_std, prior)
    assert 0.025 < fit.scale < 0.1 and not fit.at_grid_edge
    noise = np.diag(noise_std**2)
    explicit = fit.scale**2 * covariance @ operator.T @ np.linalg.solve(
        fit.scale**2 * operator @ covariance @ operator.T + noise, change)
    np.testing.assert_allclose(fit.estimate, explicit, rtol=1e-8, atol=1e-12)
