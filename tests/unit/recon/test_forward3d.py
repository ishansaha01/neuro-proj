"""recon.forward3d: the 3D power Doppler operator in torch, differentiable in the delays (D-035)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neurosim.common.constants import C_REF
from neurosim.common.grid import Grid3D
from neurosim.data.volume import dense_pd_operator
from neurosim.fus.config import BeamformingConfig
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import MatrixTransducer, PlaneWaveSequence, RayBank
from neurosim.recon.forward3d import delay_model_3d, pd_operator_3d, pd_operator_jvp_3d

ARRAY = MatrixTransducer(n_x=6, n_y=5, pitch=1.0e-3, element_size=0.9e-3,
                         center_frequency=2.0e6, fractional_bandwidth=0.6)
SEQUENCE = PlaneWaveSequence((-6.0, 0.0, 6.0), 500.0, 20, (4.0, 0.0, -4.0))
ROI = Grid3D((7, 7, 7), 1.0e-3, (-3.0e-3, -3.0e-3, 12.0e-3))
VOXELS = Grid3D((4, 3, 4), 0.5e-3, (-0.75e-3, -0.5e-3, 14.0e-3))
FREQS = band_frequencies(ARRAY, 40, 20.0)
BEAMFORMING = BeamformingConfig()


def _bank(seed: int) -> RayBank:
    """Smooth random delays of a few hundred ns and smooth amplitudes (an aberrating skull)."""
    rng = np.random.default_rng(seed)
    points = ROI.coords()
    tilt = rng.normal(size=(ARRAY.n_elements, 3))
    residual = 2e-7 * np.einsum("ec,xyzc->exyz", tilt, points / 3e-3) + rng.normal(
        scale=5e-8, size=(ARRAY.n_elements, 1, 1, 1))
    amplitude = 0.6 + 0.1 * np.einsum("ec,xyzc->exyz", tilt, points / 1e-2) ** 2
    return RayBank(roi=ROI, delay_residual=residual.astype(np.float32),
                   amplitude=amplitude.astype(np.float32),
                   alpha0_path=np.full(residual.shape, 2e-3, dtype=np.float32),
                   alpha_power=1.1, c_ref=C_REF, transducer=ARRAY, backend="test")


@pytest.fixture(scope="module")
def setup():
    bank = _bank(0)
    homogeneous = RayBank.homogeneous(ARRAY, ROI, C_REF)
    return bank, homogeneous


def _residual(bank: RayBank, dtype=torch.float32) -> torch.Tensor:
    return torch.from_numpy(bank.delay_residual.reshape(ARRAY.n_elements, -1).astype(np.float64)).to(dtype)


def test_the_torch_operator_equals_the_numpy_dense_operator(setup):
    bank, homogeneous = setup
    model = delay_model_3d(bank, homogeneous, FREQS, VOXELS, SEQUENCE, BEAMFORMING)
    expected = dense_pd_operator(bank, homogeneous, FREQS, VOXELS, SEQUENCE, BEAMFORMING)
    got = pd_operator_3d(model, _residual(bank)).numpy()
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-4 * float(np.abs(expected).max()))


def test_other_delays_give_the_operator_of_the_bank_with_those_delays(setup):
    bank, homogeneous = setup
    model = delay_model_3d(bank, homogeneous, FREQS, VOXELS, SEQUENCE, BEAMFORMING)
    other = _bank(1)
    moved = RayBank(roi=ROI, delay_residual=other.delay_residual, amplitude=bank.amplitude,
                    alpha0_path=bank.alpha0_path, alpha_power=1.1, c_ref=C_REF,
                    transducer=ARRAY, backend="test")
    expected = dense_pd_operator(moved, homogeneous, FREQS, VOXELS, SEQUENCE, BEAMFORMING)
    got = pd_operator_3d(model, _residual(other)).numpy()
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-4 * float(np.abs(expected).max()))
    assert np.abs(got - pd_operator_3d(model, _residual(bank)).numpy()).max() > 0.1 * np.abs(expected).max()


def test_the_gradient_matches_a_central_difference(setup):
    bank, homogeneous = setup
    model = delay_model_3d(bank, homogeneous, FREQS, VOXELS, SEQUENCE, BEAMFORMING,
                           dtype=torch.complex128)
    rng = np.random.default_rng(2)
    weights = torch.from_numpy(rng.normal(size=(VOXELS.n_voxels, VOXELS.n_voxels)))
    direction = torch.from_numpy(rng.normal(scale=1e-8, size=(ARRAY.n_elements, ROI.n_voxels)))
    residual = _residual(bank, torch.float64).requires_grad_(True)
    loss = (weights * pd_operator_3d(model, residual)).sum()
    (gradient,) = torch.autograd.grad(loss, residual)
    with torch.no_grad():
        step = 1e-3
        ahead = (weights * pd_operator_3d(model, residual + step * direction)).sum()
        behind = (weights * pd_operator_3d(model, residual - step * direction)).sum()
    numeric = float((ahead - behind) / (2 * step))
    assert float((gradient * direction).sum()) == pytest.approx(numeric, rel=1e-6)


def test_the_directional_derivative_matches_a_central_difference(setup):
    bank, homogeneous = setup
    model = delay_model_3d(bank, homogeneous, FREQS, VOXELS, SEQUENCE, BEAMFORMING,
                           dtype=torch.complex128)
    residual = _residual(bank, torch.float64)
    direction = torch.from_numpy(np.random.default_rng(4).normal(
        scale=1e-8, size=(ARRAY.n_elements, ROI.n_voxels)))
    operator, derivative = pd_operator_jvp_3d(model, residual, direction)
    np.testing.assert_allclose(operator.numpy(), pd_operator_3d(model, residual).numpy(), rtol=1e-12)
    step = 1e-3
    numeric = (pd_operator_3d(model, residual + step * direction)
               - pd_operator_3d(model, residual - step * direction)) / (2 * step)
    np.testing.assert_allclose(derivative.numpy(), numeric.numpy(), rtol=0,
                               atol=1e-6 * float(numeric.abs().max()))
    assert float(numeric.abs().max()) > 1e-3 * float(operator.abs().max())


def test_a_wrong_number_of_elements_is_refused(setup):
    bank, homogeneous = setup
    model = delay_model_3d(bank, homogeneous, FREQS, VOXELS, SEQUENCE, BEAMFORMING)
    with pytest.raises(ValueError, match="elements"):
        pd_operator_3d(model, torch.zeros((3, ROI.n_voxels)))
