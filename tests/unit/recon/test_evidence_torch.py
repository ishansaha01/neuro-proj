"""recon.evidence_torch: the evidence in torch equals recon.volume_inverse's, and has gradients."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neurosim.recon.evidence_torch import log_evidence, prior_tensors
from neurosim.recon.volume_inverse import gaussian_prior, log_evidences, operator_gain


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
