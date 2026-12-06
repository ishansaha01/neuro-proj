"""recon.evidence_torch: the evidence in torch equals recon.volume_inverse's, and has gradients."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neurosim.recon.evidence_torch import (
    complete_data_log_likelihood,
    fit_signal_noise,
    log_evidence,
    prior_tensors,
    signal_noise_variance,
)
from neurosim.recon.volume_inverse import (
    GaussianPrior,
    gaussian_prior,
    log_evidences,
    operator_gain,
)


def _problem(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_pix, n_vox, n_img = 30, 25, 12
    prior = gaussian_prior(rng.gamma(2.0, 1.0, size=(60, n_vox)), 5)
    operator = rng.uniform(0.0, 1.0, size=(n_pix, n_vox)) ** 3
    x = rng.gamma(2.0, 1.0, size=(n_vox, n_img))
    images = 3.0 * operator @ x * 1e-3 + rng.normal(scale=0.05, size=(n_pix, n_img))
    return operator, images, prior


def test_it_equals_the_numpy_evidence_with_the_data_gain():
    operator, images, prior = _problem()
    cell_volume = 1e-3
    gain = operator_gain(operator * cell_volume, images, prior.mean)
    variance = 0.003
    expected = log_evidences(operator * gain * cell_volume, images, prior, np.array([variance]))[0]
    got = log_evidence(torch.from_numpy(operator), torch.from_numpy(images),
                       prior_tensors(prior, "cpu"), cell_volume, torch.tensor(variance,
                                                                             dtype=torch.float64))
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_it_does_not_depend_on_the_operator_scale():
    operator, images, prior = _problem(1)
    tensors = prior_tensors(prior, "cpu")
    variance = torch.tensor(0.002, dtype=torch.float64)
    first = log_evidence(torch.from_numpy(operator), torch.from_numpy(images), tensors, 1e-3, variance)
    scaled = log_evidence(torch.from_numpy(operator * 37.0), torch.from_numpy(images), tensors, 1e-3,
                          variance)
    assert float(scaled) == pytest.approx(float(first), rel=1e-12)


def test_the_gradient_matches_a_central_difference():
    operator, images, prior = _problem(2)
    tensors = prior_tensors(prior, "cpu")
    b = torch.from_numpy(operator).requires_grad_(True)
    log_variance = torch.tensor(np.log(0.003), dtype=torch.float64, requires_grad=True)
    value = log_evidence(b, torch.from_numpy(images), tensors, 1e-3, log_variance.exp())
    grad_b, grad_v = torch.autograd.grad(value, (b, log_variance))
    direction = torch.from_numpy(np.random.default_rng(3).normal(size=operator.shape))
    step = 1e-6
    with torch.no_grad():
        def at(shift, dv=0.0):
            return float(log_evidence(b + shift * direction, torch.from_numpy(images), tensors,
                                      1e-3, (log_variance + dv).exp()))
        numeric_b = (at(step) - at(-step)) / (2 * step)
        numeric_v = (at(0.0, step) - at(0.0, -step)) / (2 * step)
    assert float((grad_b * direction).sum()) == pytest.approx(numeric_b, rel=1e-5)
    assert float(grad_v) == pytest.approx(numeric_v, rel=1e-5)


def test_one_variance_per_pixel_equal_to_a_constant_is_the_constant():
    operator, images, prior = _problem(4)
    tensors = prior_tensors(prior, "cpu")
    variance = torch.tensor(0.003, dtype=torch.float64)
    args = (torch.from_numpy(operator), torch.from_numpy(images), tensors, 1e-3)
    assert float(log_evidence(*args, variance.expand(operator.shape[0]).clone())) == pytest.approx(
        float(log_evidence(*args, variance)), rel=1e-12)


def test_known_volumes_equal_the_evidence_of_a_prior_without_spread():
    """With every image of one volume `x` and a prior of mean `x` and no variance, integrating
    the volume out changes nothing: the evidence is the complete-data likelihood."""
    operator, _, _ = _problem(5)
    rng = np.random.default_rng(6)
    x = rng.gamma(2.0, 1.0, size=operator.shape[1])
    images = torch.from_numpy(1e-3 * (operator @ x)[:, None] + rng.normal(scale=0.05, size=(30, 8)))
    point = GaussianPrior(x, np.zeros((x.size, 1)), 0.0)
    variance = torch.from_numpy(rng.uniform(0.001, 0.01, size=operator.shape[0]))
    evidence = log_evidence(torch.from_numpy(operator), images, prior_tensors(point, "cpu"), 1e-3,
                            variance)
    known = complete_data_log_likelihood(torch.from_numpy(operator), images,
                                         torch.from_numpy(np.repeat(x[:, None], 8, axis=1)), 1e-3,
                                         variance)
    assert float(known) == pytest.approx(float(evidence), rel=1e-10)


def test_known_volumes_equal_the_scipy_density_and_ignore_the_operator_scale():
    from scipy.stats import norm

    operator, images, _ = _problem(7)
    volumes = np.random.default_rng(8).gamma(2.0, 1.0, size=(operator.shape[1], images.shape[1]))
    variance = 0.004
    predicted = operator @ volumes
    predicted *= images.mean() / predicted.mean()
    expected = norm.logpdf(images, predicted, np.sqrt(variance)).sum(axis=0).mean()
    args = (torch.from_numpy(images), torch.from_numpy(volumes), 1e-3,
            torch.tensor(variance, dtype=torch.float64))
    assert float(complete_data_log_likelihood(torch.from_numpy(operator), *args)) == pytest.approx(
        expected, rel=1e-10)
    assert float(complete_data_log_likelihood(torch.from_numpy(operator * 9.0), *args)) == (
        pytest.approx(expected, rel=1e-10))


def test_the_signal_noise_fit_recovers_signal_dependent_noise():
    """Images whose noise variance is a + b mean^2: the fit beats every single variance and
    finds a and b within a factor of two."""
    rng = np.random.default_rng(5)
    n_pix, n_vox, n_img = 60, 40, 400
    prior = gaussian_prior(rng.gamma(2.0, 1.0, size=(200, n_vox)), 6)
    operator = rng.uniform(0.0, 1.0, size=(n_pix, n_vox)) ** 4
    x = rng.multivariate_normal(prior.mean, prior.components @ prior.components.T
                                + prior.floor * np.eye(n_vox), size=n_img).T
    clean = operator @ x * 1e-3
    variance = 1e-4 + 0.3 * clean.mean(axis=1, keepdims=True) ** 2
    images = clean + rng.normal(size=clean.shape) * np.sqrt(variance)
    tensors = prior_tensors(prior, "cpu")
    fit = fit_signal_noise(torch.from_numpy(operator), torch.from_numpy(images), tensors, 1e-3)
    constant = max(float(log_evidence(torch.from_numpy(operator), torch.from_numpy(images), tensors,
                                      1e-3, torch.tensor(v, dtype=torch.float64)))
                   for v in np.logspace(-5, 0, 101) * float(images.var()))
    assert fit.log_evidence > constant
    assert 0.15 < fit.speckle < 0.6
    assert 0.5e-4 < fit.electronic < 2e-4
    pixel_mean = torch.from_numpy(images).mean(dim=1)
    np.testing.assert_allclose(
        signal_noise_variance(pixel_mean, torch.tensor(1e-4), torch.tensor(0.3)).numpy(),
        1e-4 + 0.3 * pixel_mean.numpy() ** 2)


def test_the_signal_noise_fit_refuses_noise_free_images():
    """Noise-free images of 30 voxels on 40 pixels lie in a 30-dimensional span: the evidence
    has no maximum as the noise goes to zero, and the fit says so."""
    rng = np.random.default_rng(6)
    prior = gaussian_prior(rng.gamma(2.0, 1.0, (50, 30)), 4)
    operator = rng.uniform(0.0, 1.0, (40, 30))
    volumes = prior.mean[:, None] + prior.components @ rng.normal(size=(4, 60))
    with pytest.raises(ValueError, match="no maximum"):
        fit_signal_noise(torch.from_numpy(operator), torch.from_numpy(operator @ volumes * 1e-3),
                         prior_tensors(prior, "cpu"), 1e-3)
