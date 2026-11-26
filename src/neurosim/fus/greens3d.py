"""One-way transfer function of a 3D medium, `G = B * G_ref`, at arbitrary points (D-024).

The 3D counterpart of `fus.greens`. `G_ref` is the point-source Green's function of the
reference medium averaged over each element (`fus.reference3d`); `B` is rebuilt from the
ray parameters of a `RayBank` (delay residual, amplitude, alpha0 path integral), which
are interpolated trilinearly from the bank's ROI nodes to the points.

Interpolating the parameters rather than the complex values of `B` (as `fus.greens`
does in 2D) keeps the phase right between the nodes at every frequency: the residual
delay varies smoothly across a 1 mm ROI cell, while `exp(i w tau)` of a skull-corrected
bank can turn by a sizeable fraction of a cycle across it.

This module is the only place where the two factors are multiplied, so the 3D synthesis,
beamforming and operators all see the same medium.
"""

from __future__ import annotations

import numpy as np

from neurosim.common.grid import Grid3D
from neurosim.common.units import db_cm_mhz_to_np_m
from neurosim.fus.reference3d import reference_greens_3d
from neurosim.fus.types import RayBank

# How far beyond the outermost ROI nodes a point may lie [ROI spacings], as in `fus.greens`.
_EXTENSION_SPACINGS = 1.0
# Point sources per element along each axis in `reference_greens_3d` (odd; one at the
# centre). 3 x 3 resolves the directivity of an element of one wavelength or less.
N_SUB = 3


def check_same_array(bank: RayBank, model_bank: RayBank) -> None:
    """Raise if two banks are not for the same array and reference sound speed."""
    if bank.transducer != model_bank.transducer:
        raise ValueError(
            f"the banks are for different arrays: {bank.transducer} and {model_bank.transducer}"
        )
    if bank.c_ref != model_bank.c_ref:
        raise ValueError(f"reference sound speeds differ: {bank.c_ref} and {model_bank.c_ref}")


def trilinear_weights(grid: Grid3D, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Corner nodes and weights for trilinear interpolation on a volume grid.

    Outside the hull of the node centres the value of the nearest edge node is used, up to
    one spacing beyond the outermost nodes (the rule of `fus.greens.bilinear_weights`).

    Args:
        grid: the grid the values live on (at least 2 nodes per axis).
        xyz: points [m], shape (n, 3).

    Returns:
        (nodes, weights): flat C-order node indices into an (nx * ny * nz) array, int64,
        shape (8, n); weights, float64, shape (8, n), summing to 1 for every point.

    Raises:
        ValueError: if a point lies more than one spacing outside the outermost nodes.
    """
    index = grid.world_to_index(np.asarray(xyz, dtype=np.float64).reshape(-1, 3))
    upper = np.asarray(grid.shape, dtype=np.float64) - 1.0
    excess = max(float((index - upper).max(initial=0.0)), float(-index.min(initial=0.0)))
    if excess > _EXTENSION_SPACINGS:
        raise ValueError(
            f"points lie up to {excess:.2f} grid spacings outside the bank ROI "
            f"(allowed: {_EXTENSION_SPACINGS}); the ROI must cover every scatterer and pixel"
        )
    index = np.clip(index, 0.0, upper)
    lower = np.minimum(np.floor(index).astype(np.int64), np.maximum(upper.astype(np.int64) - 1, 0))
    fraction = index - lower
    nx, ny, nz = grid.shape
    nodes = np.empty((8, index.shape[0]), dtype=np.int64)
    weights = np.empty((8, index.shape[0]))
    corner = 0
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                i = np.minimum(lower[:, 0] + di, nx - 1)
                j = np.minimum(lower[:, 1] + dj, ny - 1)
                k = np.minimum(lower[:, 2] + dk, nz - 1)
                nodes[corner] = (i * ny + j) * nz + k
                weights[corner] = (
                    (fraction[:, 0] if di else 1.0 - fraction[:, 0])
                    * (fraction[:, 1] if dj else 1.0 - fraction[:, 1])
                    * (fraction[:, 2] if dk else 1.0 - fraction[:, 2])
                )
                corner += 1
    return nodes, weights


def ray_parameters(
    bank: RayBank, xyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The bank's ray parameters at arbitrary points, by trilinear interpolation.

    Args:
        bank: the medium.
        xyz: points [m], shape (n, 3), inside the bank ROI (one spacing of margin).

    Returns:
        (delay_residual [s], amplitude [dimensionless], alpha0_path [dB/(cm MHz^y) m]),
        float64, each of shape (n_elements, n).
    """
    nodes, weights = trilinear_weights(bank.roi, xyz)
    n_elements = bank.transducer.n_elements
    out = []
    for values in (bank.delay_residual, bank.amplitude, bank.alpha0_path):
        flat = values.reshape(n_elements, -1)
        interpolated = np.zeros((n_elements, nodes.shape[1]))
        for corner_nodes, corner_weights in zip(nodes, weights):
            interpolated += np.take(flat, corner_nodes, axis=1) * corner_weights
        out.append(interpolated)
    return out[0], out[1], out[2]


def medium_greens_3d(bank: RayBank, xyz: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """One-way transfer function from every element to every point in the bank's medium.

    `G(r, e, f) = G_ref(r, e, f) * a(r, e) exp(-A(f) alpha0_path(r, e) + i 2 pi f tau(r, e))`,
    the parameters interpolated trilinearly (module docstring). By reciprocity it serves
    both transmit and receive.

    Args:
        bank: the medium.
        xyz: points [m], shape (n, 3), z > 0, inside the bank ROI.
        freqs: frequencies [Hz], shape (nf,); uniformly spaced for the fast route of
            `reference_greens_3d`.

    Returns:
        complex128 array, shape (nf, n_elements, n) [1/m, 3D Green's function].
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    freqs = np.asarray(freqs, dtype=np.float64)
    greens = reference_greens_3d(bank.transducer, xyz, freqs, bank.c_ref, N_SUB)
    residual, amplitude, alpha0_path = ray_parameters(bank, xyz)
    nepers = np.atleast_1d(db_cm_mhz_to_np_m(1.0, freqs, bank.alpha_power))
    for j, (frequency, loss) in enumerate(zip(freqs, nepers)):
        greens[j] *= amplitude * np.exp(2j * np.pi * frequency * residual - loss * alpha0_path)
    return greens
