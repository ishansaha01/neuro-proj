"""Channel-data synthesis in 3D, in the frequency domain (D-024; 2D: `fus.synthesis`).

For weak point scatterers `k` (Born approximation) with amplitude `s_k` at `r_k`,
transmit `a` and receive element `j` of a matrix array:

    RF(f, a, j) = P(f) * sum_k s_k * G_tx(r_k, a, f) * G(r_k, j, f)
    G_tx(r, a, f) = sum_e exp(+i w d_e(a)) * G(r, e, f)

with `G` the medium's one-way transfer function (`fus.greens3d`), `P` the two-way pulse
spectrum and `d_e(a)` the firing delays of the two-tilt plane wave
(`synthesis.transmit_delays`). Conventions as in 2D: exp(-i w t), time origin at the
firing of the earliest element, spectra periodic in time with period `1 / df`.
"""

from __future__ import annotations

import numpy as np

from neurosim.fus.greens3d import TabulatedGreens3D, medium_greens_3d
from neurosim.fus.pulse import pulse_spectrum
from neurosim.fus.synthesis import firing_phasors
from neurosim.fus.types import PlaneWaveSequence, RayBank, VolumeScatterers

# Scatterers handled per pass, as a count of complex Green's-function values
# (nf * n_elements * scatterers); 2e6 values are 32 MB.
_CHUNK_VALUES = 2_000_000


def unit_scatterer_factors_3d(
    bank: RayBank | TabulatedGreens3D,
    freqs: np.ndarray,
    sequence: PlaneWaveSequence,
    xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The two factors of the channel spectrum of a unit point scatterer at each point.

    A unit scatterer at `r_k` gives `RF(f, a, j) = P(f) * transmit[f, a, k] * receive[f, j, k]`.

    Args:
        bank: the medium.
        freqs: frequencies [Hz], shape (nf,).
        sequence: gives the transmit directions.
        xyz: scatterer positions [m], shape (n, 3).

    Returns:
        (transmit, receive): complex128, shapes (nf, n_transmits, n) and (nf, n_elements, n).
    """
    receive = medium_greens_3d(bank, xyz, freqs)
    phasors = firing_phasors(bank.transducer, sequence, freqs, bank.c_ref)
    return np.matmul(phasors, receive), receive


def channel_spectra_3d(
    bank: RayBank,
    freqs: np.ndarray,
    scatterers: VolumeScatterers,
    sequence: PlaneWaveSequence,
) -> np.ndarray:
    """Frequency-domain channel data of a set of point scatterers (single scattering).

    Args:
        bank: the medium; its ROI must cover every scatterer.
        freqs: frequencies [Hz], shape (nf,), uniformly spaced.
        scatterers: positions [m] and amplitudes.
        sequence: gives the transmit directions.

    Returns:
        complex128 array, shape (nf, n_transmits, n_elements) [scatterer amplitude units / m^2].
    """
    xyz = np.asarray(scatterers.xyz, dtype=np.float64).reshape(-1, 3)
    amplitude = np.asarray(scatterers.amplitude).reshape(-1)
    if amplitude.shape[0] != xyz.shape[0]:
        raise ValueError(f"{xyz.shape[0]} scatterer positions but {amplitude.shape[0]} amplitudes")
    freqs = np.asarray(freqs, dtype=np.float64)
    n_elements = bank.transducer.n_elements
    n_transmits = sequence.directions().shape[0]
    spectra = np.zeros((freqs.size, n_elements, n_transmits), dtype=np.complex128)
    chunk = max(1, _CHUNK_VALUES // (freqs.size * n_elements))
    for start in range(0, xyz.shape[0], chunk):
        stop = start + chunk
        transmit, receive = unit_scatterer_factors_3d(bank, freqs, sequence, xyz[start:stop])
        transmit *= amplitude[start:stop]
        spectra += np.matmul(receive, np.ascontiguousarray(transmit.transpose(0, 2, 1)))
    spectra *= pulse_spectrum(bank.transducer, freqs)[:, None, None]
    return np.ascontiguousarray(spectra.transpose(0, 2, 1))
