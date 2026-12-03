"""Green's function of the homogeneous reference medium in 3D (docs/ARCHITECTURE.md 5.1, D-024).

The 3D counterpart of `fus.reference`: every 3D bank is defined relative to the outgoing
free-space Green's function of a point source,

    G(r) = exp(i k r) / (4 pi r)

under the exp(-i w t) convention (Morse & Ingard, Theoretical Acoustics, 1968, eq. 7.1.10).
A square element is the mean of `n_sub x n_sub` point sources spread uniformly over it,
which gives the element directivity.

For uniformly spaced frequencies the phase is advanced from one frequency to the next by a
multiplication (`exp(i k_j r) = exp(i k_0 r) exp(i dk r)^j`), so each (source, point) pair
costs two complex exponentials however many frequencies there are. This route is a numba
kernel, parallel over field points, that sums the sub-sources of an element before writing
(it is the inner loop of every 3D bank, beamformer and operator). The two routes agree to
round-off (`tests/unit/fus/test_reference3d.py`).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from neurosim.fus.types import MatrixTransducer

# Largest relative deviation from uniform spacing for a frequency grid to count as uniform.
_UNIFORM_TOLERANCE = 1e-9
# Field points per block: bounds the work arrays at nf * n_elements * block complex values.
_BLOCK_VALUES = 8_000_000


def _sub_sources(transducer: MatrixTransducer, n_sub: int) -> np.ndarray:
    """Point sources of every element [m], shape (n_sub * n_sub, n_elements, 3); z = 0."""
    offsets = (np.arange(n_sub) - (n_sub - 1) / 2.0) / n_sub * transducer.element_size
    dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
    shift = np.stack((dx.ravel(), dy.ravel(), np.zeros(n_sub * n_sub)), axis=-1)
    return transducer.element_positions()[None, :, :] + shift[:, None, :]


def _is_uniform(k: np.ndarray) -> bool:
    """True if the wavenumbers are ascending and uniformly spaced (at least two)."""
    if k.shape[0] < 2:
        return False
    steps = np.diff(k)
    return bool(steps[0] > 0.0 and np.all(np.abs(steps - steps[0]) <= _UNIFORM_TOLERANCE * steps[0]))


@njit(parallel=True, cache=True)
def _uniform_kernel(
    sources: np.ndarray, points: np.ndarray, k0: float, dk: float, out: np.ndarray
) -> None:  # pragma: no cover - compiled
    """Sum over sub-sources of exp(i k_j r) / r for uniform k_j = k0 + j dk, into `out`
    of shape (nf, n_el, n_points); `sources` is (n_sub^2, n_el, 3). Parallel over
    elements, so that successive points write neighbouring memory."""
    n_freq = out.shape[0]
    n_sub, n_el = sources.shape[0], sources.shape[1]
    for e in prange(n_el):
        total = np.empty(n_freq, dtype=np.complex128)
        for p in range(points.shape[0]):
            total[:] = 0.0
            for s in range(n_sub):
                dx = points[p, 0] - sources[s, e, 0]
                dy = points[p, 1] - sources[s, e, 1]
                dz = points[p, 2] - sources[s, e, 2]
                r = np.sqrt(dx * dx + dy * dy + dz * dz)
                phase = np.exp(1j * k0 * r) / r
                step = np.exp(1j * dk * r)
                for j in range(n_freq):
                    total[j] += phase
                    phase *= step
            for j in range(n_freq):
                out[j, e, p] = total[j]


def reference_greens_3d(
    transducer: MatrixTransducer,
    xyz: np.ndarray,
    freqs: np.ndarray,
    c_ref: float,
    n_sub: int = 3,
) -> np.ndarray:
    """One-way 3D free-space transfer function from each array element to each point.

    Args:
        transducer: the matrix array (elements at z = 0).
        xyz: field points [m], shape (..., 3), columns (x, y, z); z > 0.
        freqs: frequencies [Hz], shape (nf,).
        c_ref: sound speed of the reference medium [m/s].
        n_sub: point sources per element along each axis (odd, so one sits at the centre).

    Returns:
        complex128 array, shape (nf, n_elements, ...) [1/m, 3D Green's function].
    """
    if n_sub < 1 or n_sub % 2 == 0:
        raise ValueError(f"n_sub must be a positive odd number, got {n_sub}")
    xyz = np.asarray(xyz, dtype=np.float64)
    field_shape = xyz.shape[:-1]
    points = xyz.reshape(-1, 3)
    if points.shape[0] and points[:, 2].min() <= 0.0:
        raise ValueError("field points must lie in front of the array (z > 0)")
    k = 2.0 * np.pi * np.asarray(freqs, dtype=np.float64) / c_ref  # [rad/m], (nf,)
    sources = _sub_sources(transducer, n_sub)  # (n_sub^2, n_el, 3)
    n_el = transducer.n_elements
    out = np.zeros((k.shape[0], n_el, points.shape[0]), dtype=np.complex128)
    if _is_uniform(k):
        _uniform_kernel(np.ascontiguousarray(sources), points, k[0], k[1] - k[0], out)
    else:
        block = max(1, _BLOCK_VALUES // max(1, k.shape[0] * n_el))
        for start in range(0, points.shape[0], block):
            chunk = points[start : start + block]
            for source in sources:  # one sub-source position per element at a time
                r = np.linalg.norm(chunk[None, :, :] - source[:, None, :], axis=-1)  # (n_el, n)
                out[:, :, start : start + chunk.shape[0]] += (
                    np.exp(1j * k[:, None, None] * r) / r
                )
    out /= 4.0 * np.pi * sources.shape[0]
    return out.reshape(k.shape[0], n_el, *field_shape)
