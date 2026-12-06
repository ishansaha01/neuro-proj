"""The 3D power Doppler operator in torch, differentiable in the bank's delays (D-035).

The skull-speed refinement changes the travel times of a bank and needs the operator's
response. Only the medium's Green's function depends on the delays,

    G[f, e, s] = G0[f, e, s] * exp(+i 2 pi f r[e, s]),   r = sum_c w_c[s] delay_residual[e, n_c],

with `G0` the bank's Green's function without its delays (reference Green's function,
amplitude and absorption: `fus.greens3d.medium_greens_3d` of the bank with zero delays) and
`r` the delay residual interpolated trilinearly from the bank's ROI nodes `n_c` to the
sources, as `fus.greens3d.ray_parameters` does. The beamformer (here the conventional one
of a fixed model bank) does not change. There is no second physics implementation:
`fus.operators3d.operator_factors_3d` exports `G0` and the weights, and this module only
contracts them,

    A[p, s] = sum_f pulse[f] (tx_weights[f]^T tx_phasors[f] G[f])[p, s] (rx_weights[f]^T G[f])[p, s]
    H = |A|^2,

the dense operator of `data.volume.dense_pd_operator` (unit tests check the two agree).
`pd_operator_jvp_3d` also gives its directional derivative in the delays,
`dH = 2 Re(conj(A) dA)`, by forward-mode differentiation of each chunk (for the Fisher
information of `recon.skull_speed3d`).

Memory: the factors (8 GB for the demo in complex64), plus per chunk of frequencies three
(n_pix, n_src) complex arrays per frequency; chunks are recomputed in the backward pass, so
a gradient keeps one chunk's intermediates at a time. On a GPU the chunk is sized to a
quarter of the free memory (`_chunk_frequencies`), so the demo also fits a 20 GB GPU; the
chunking changes only the rounding. Cost of one assembly: about
`nf * n_pix * n_src * (n_elements + n_transmits)` complex multiply-adds, twice that more
for the gradient.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from neurosim.common.grid import Grid3D
from neurosim.fus.beamform3d import Beamformer3D
from neurosim.fus.config import BeamformingConfig
from neurosim.fus.greens3d import trilinear_weights
from neurosim.fus.operators3d import operator_factors_3d
from neurosim.fus.types import PlaneWaveSequence, RayBank

# Complex values of the (n_pix, n_src) intermediates kept at once (three per frequency) on
# the CPU; 3e8 complex64 values are 2.4 GB.
_CHUNK_VALUES = 300_000_000
# Fraction of a GPU's free memory one chunk's intermediates may use; the backward pass of a
# chunk holds a few times its forward intermediates.
_GPU_MEMORY_FRACTION = 0.25


@dataclass(frozen=True)
class DelayModel3D:
    """Fixed tensors of the operator; the delays are the input.

    Attributes:
        freqs: frequencies [Hz], real tensor, shape (nf,).
        pulse: two-way pulse spectrum, real tensor, shape (nf,).
        tx_weights: complex tensor, shape (nf, n_transmits, n_pix).
        tx_phasors: complex tensor, shape (nf, n_transmits, n_elements).
        rx_weights: complex tensor, shape (nf, n_elements, n_pix).
        greens: the bank's Green's function without its delays [1/m], complex tensor,
            shape (nf, n_elements, n_src).
        nodes: ROI nodes of each source's trilinear cell (flat C order), long tensor,
            shape (8, n_src).
        node_weights: their trilinear weights, real tensor, shape (8, n_src).
    """

    freqs: torch.Tensor
    pulse: torch.Tensor
    tx_weights: torch.Tensor
    tx_phasors: torch.Tensor
    rx_weights: torch.Tensor
    greens: torch.Tensor
    nodes: torch.Tensor
    node_weights: torch.Tensor

    def to(self, device: str | torch.device) -> DelayModel3D:
        """The same model on another device."""
        return DelayModel3D(**{f.name: getattr(self, f.name).to(device)
                               for f in dataclasses.fields(self)})


def delay_model_3d(
    bank: RayBank,
    model_bank: RayBank,
    freqs: np.ndarray,
    voxels: Grid3D,
    sequence: PlaneWaveSequence,
    beamforming: BeamformingConfig,
    dtype: torch.dtype = torch.complex64,
    beamformer: Beamformer3D | None = None,
) -> DelayModel3D:
    """The fixed tensors of the dense operator from the voxels (as sources) to the voxels
    (as pixels), data through `bank` with its delays replaced by the input, beamformed with
    `model_bank` (as `data.volume.dense_pd_operator`).

    bank: amplitudes and absorption of the medium (its delays are not used).
    dtype: `torch.complex64`, or `torch.complex128` for gradient checks.
    beamformer: `fus.beamform3d.make_beamformer_3d` of `voxels`, `model_bank`, `freqs`,
        `sequence` and `beamforming`, to reuse its weights across banks; None = compute it.
    """
    sources = voxels.coords().reshape(-1, 3)
    undelayed = dataclasses.replace(bank, delay_residual=np.zeros_like(bank.delay_residual))
    factors = operator_factors_3d(undelayed, model_bank, freqs, voxels, sources, sequence,
                                  beamforming, beamformer)
    nodes, weights = trilinear_weights(bank.roi, sources)
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    return DelayModel3D(
        freqs=torch.from_numpy(factors.freqs).to(real),
        pulse=torch.from_numpy(factors.pulse).to(real),
        tx_weights=torch.from_numpy(factors.tx_weights).to(dtype),
        tx_phasors=torch.from_numpy(factors.tx_phasors).to(dtype),
        rx_weights=torch.from_numpy(factors.rx_weights).to(dtype),
        greens=torch.from_numpy(factors.greens).to(dtype),
        nodes=torch.from_numpy(np.asarray(nodes, dtype=np.int64)),
        node_weights=torch.from_numpy(np.asarray(weights)).to(real),
    )


def _chunk_psf(model: DelayModel3D, residual: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Sum over frequencies `start:stop` of the point-spread operator's terms."""
    freqs = model.freqs[start:stop, None, None]
    greens = model.greens[start:stop] * torch.polar(torch.ones_like(residual),
                                                    2.0 * math.pi * freqs * residual)
    transmit = model.tx_weights[start:stop].transpose(1, 2) @ (model.tx_phasors[start:stop] @ greens)
    receive = model.rx_weights[start:stop].transpose(1, 2) @ greens
    return torch.einsum("f,fps,fps->ps", model.pulse[start:stop].to(greens.dtype),
                        transmit, receive)


def _chunk_frequencies(greens: torch.Tensor, n_pix: int, n_src: int) -> int:
    """Frequencies per chunk: `_CHUNK_VALUES` on the CPU, a share of the free memory on a GPU."""
    values = _CHUNK_VALUES
    if greens.device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(greens.device)
        values = int(_GPU_MEMORY_FRACTION * free) // greens.element_size()
    return max(1, values // (3 * n_pix * n_src))


def _frequency_chunks(model: DelayModel3D, share: int = 1) -> list[tuple[int, int]]:
    """Frequency ranges of the chunks; `share`: how many copies of a chunk's intermediates
    are kept at once (2 for forward-mode derivatives)."""
    nf, _, n_src = model.greens.shape
    per_chunk = max(1, _chunk_frequencies(model.greens, model.rx_weights.shape[2], n_src) // share)
    return [(start, min(start + per_chunk, nf)) for start in range(0, nf, per_chunk)]


def _source_residual(model: DelayModel3D, delay_residual: torch.Tensor) -> torch.Tensor:
    """Delays at the sources, (n_elements, n_src), from those at the ROI nodes."""
    if delay_residual.shape[0] != model.greens.shape[1]:
        raise ValueError(f"{delay_residual.shape[0]} elements, the model has {model.greens.shape[1]}")
    return (delay_residual[:, model.nodes] * model.node_weights).sum(dim=1)


def pd_operator_3d(model: DelayModel3D, delay_residual: torch.Tensor) -> torch.Tensor:
    """Dense power Doppler operator `H = |A|^2` for the given delays.

    delay_residual: travel time minus straight distance over `c_ref` at every element and
        ROI node [s], real tensor, shape (n_elements, n_roi_nodes) (the bank's
        `delay_residual` flattened per element), on the model's device.

    Returns a real tensor, shape (n_pix, n_src), differentiable in `delay_residual`.
    """
    residual = _source_residual(model, delay_residual)
    psf = torch.zeros(model.rx_weights.shape[2], model.greens.shape[2], dtype=model.greens.dtype,
                      device=model.greens.device)
    for start, stop in _frequency_chunks(model):
        if residual.requires_grad:
            psf = psf + checkpoint(_chunk_psf, model, residual, start, stop, use_reentrant=False)
        else:
            psf = psf + _chunk_psf(model, residual, start, stop)
    return psf.real.square() + psf.imag.square()


def pd_operator_jvp_3d(
    model: DelayModel3D, delay_residual: torch.Tensor, tangent: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`pd_operator_3d(model, delay_residual)` and its derivative along `tangent` [s] (same
    shape as `delay_residual`): `(H, dH)`, real tensors of shape (n_pix, n_src)."""
    residual = _source_residual(model, delay_residual.detach())
    direction = _source_residual(model, tangent)
    psf = torch.zeros(model.rx_weights.shape[2], model.greens.shape[2], dtype=model.greens.dtype,
                      device=model.greens.device)
    d_psf = torch.zeros_like(psf)
    for start, stop in _frequency_chunks(model, share=2):
        value, derivative = torch.func.jvp(
            lambda r, start=start, stop=stop: _chunk_psf(model, r, start, stop),
            (residual,), (direction,))
        psf, d_psf = psf + value, d_psf + derivative
    return psf.real.square() + psf.imag.square(), 2.0 * (psf.conj() * d_psf).real


__all__ = ["DelayModel3D", "delay_model_3d", "pd_operator_3d", "pd_operator_jvp_3d"]
