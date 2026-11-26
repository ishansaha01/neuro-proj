"""Unambiguous time window of a sampled-frequency simulation.

Channel data are synthesised at `nf` uniformly spaced frequencies with spacing
`df`. A signal known only at those frequencies is periodic in time with period
`1 / df`: an echo arriving at time `t` cannot be told from one at `t + 1/df`.
In the beamformer this means that a scatterer whose round-trip time on some
(angle, element) channel differs from a pixel's by a multiple of `1/df` adds
coherently at that pixel (range aliasing, `c / (2 df)` in range).

The imaging chain never leaves the frequency domain, so no explicit time
origin is needed: each channel's window is implicitly the `1/df`-long interval
that holds the echoes of the ROI. The requirement is therefore that, on every
channel, the spread of round-trip times over the ROI plus the pulse length
fits in `1/df`. `check_time_window` enforces it; `ImagingConfig` and
`acquire_frames` both call it.

What is *not* covered: echoes from outside the ROI. Blood and tissue
scatterers only exist inside the ROI, so none arise from them. The static
echoes in `GreensBank.static_fmc` (skull surface, reverberation) do arrive
outside the window and are folded into it; see `synthesis.static_clutter_spectra`.
"""

from __future__ import annotations

import numpy as np

from neurosim.common.grid import Grid2D, Grid3D
from neurosim.fus.pulse import pulse_duration
from neurosim.fus.types import MatrixTransducer, PlaneWaveSequence, Transducer

# Level at which the pulse envelope is taken to have ended, below its peak [dB].
# assumed, to verify: -40 dB keeps aliased pulse tails 40 dB below the main echo.
_PULSE_END_DB = 40.0
# Points per side of the lattice on which the ROI's round-trip times are sampled.
_SPAN_SAMPLES = 9


def unambiguous_window(freqs: np.ndarray) -> float:
    """Period in time of a signal sampled at uniformly spaced frequencies, `1 / df` [s]."""
    freqs = np.asarray(freqs, dtype=np.float64)
    if freqs.shape[0] < 2:
        raise ValueError("at least two frequencies are needed to define a time window")
    return float((freqs.shape[0] - 1) / (freqs[-1] - freqs[0]))


def _extent_lattice(grid: Grid2D | Grid3D) -> np.ndarray:
    """Points (x, y, z) [m] of a lattice over the grid's full extent, outer cell faces
    included; a plane grid lies at y = 0. Shape (n, 3)."""
    if isinstance(grid, Grid2D):
        (z0, x0), (nz, nx) = grid.origin, grid.shape
        origins, counts = (x0, 0.0, z0), (nx, 0, nz)
    else:
        origins, counts = grid.origin, grid.shape
    axes = [
        np.linspace(o - 0.5 * grid.spacing, o + (n - 0.5) * grid.spacing, _SPAN_SAMPLES)
        if n
        else np.zeros(1)
        for o, n in zip(origins, counts)
    ]
    return np.stack([axis.reshape(-1) for axis in np.meshgrid(*axes, indexing="ij")], axis=-1)


def round_trip_span(
    transducer: Transducer | MatrixTransducer,
    sequence: PlaneWaveSequence,
    grid: Grid2D | Grid3D,
    c_ref: float,
) -> float:
    """Largest spread of round-trip times over a grid on any (transmit, element) channel [s].

    The round-trip time of point `r` for the transmit direction `u_a` and receive element
    at `r_j` is `(r . u_a + |r - r_j|) / c` (plane wave out, direct path back, in the
    reference medium); for a linear array and a plane grid, `(x sin a + z cos a) / c +
    hypot(x - x_j, z) / c`. The spread is sampled on a lattice over the grid's full
    extent, outer cell faces included.

    Args:
        transducer: the array (linear or matrix).
        sequence: gives the transmit directions.
        grid: region holding every scatterer and pixel (plane or volume).
        c_ref: reference sound speed [m/s].
    """
    points = _extent_lattice(grid)
    transmit = np.einsum("ac,nc->an", sequence.directions(), points)
    receive = np.linalg.norm(
        points[None, :, :] - transducer.element_positions()[:, None, :], axis=-1
    )
    round_trip = (transmit[:, None, :] + receive[None, :, :]) / c_ref  # (n_tx, n_elements, n)
    return float(np.ptp(round_trip, axis=2).max())


def check_time_window(
    freqs: np.ndarray,
    transducer: Transducer | MatrixTransducer,
    sequence: PlaneWaveSequence,
    grid: Grid2D | Grid3D,
    c_ref: float,
) -> None:
    """Raise if echoes from different parts of the ROI would alias onto each other.

    Args:
        freqs: frequency grid [Hz], uniformly spaced.
        transducer: the array (linear or matrix).
        sequence: gives the transmit directions.
        grid: region holding every scatterer and pixel (plane or volume).
        c_ref: reference sound speed [m/s].

    Raises:
        ValueError: if round-trip span + pulse length exceeds `1 / df`.
    """
    window = unambiguous_window(freqs)
    needed = round_trip_span(transducer, sequence, grid, c_ref) + pulse_duration(
        transducer, _PULSE_END_DB
    )
    if needed > window:
        n_needed = int(np.ceil(needed * (freqs[-1] - freqs[0]))) + 1
        raise ValueError(
            f"range aliasing: the ROI's round-trip span plus pulse length is {needed * 1e6:.1f} us "
            f"but the frequency spacing only gives an unambiguous window of {window * 1e6:.1f} us; "
            f"use at least {n_needed} frequencies or a smaller ROI"
        )
