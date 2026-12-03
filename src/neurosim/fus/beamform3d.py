"""Delay-and-sum beamforming in 3D with a 2D receive aperture (D-024; 2D: `fus.beamform`).

The method of `fus.beamform`: every (frequency, transmit, element) sample is multiplied by
the conjugate phase of what a model medium predicts for a unit scatterer at the pixel,
weighted by the receive apodisation, summed, and normalised so that a unit scatterer at the
pixel in the model medium gives 1:

    IQ(p) = sum_{f,a,j} w_j(p) RF(f, a, j) conj(M / |M|) / sum_{f,a,j} w_j(p) |M|

With `RayBank.homogeneous` as the model this is conventional DAS at `c_ref`; with a bank of
the true or a CT-derived skull it is aberration-corrected beamforming.

Memory. For a 1024-element matrix the weights of every frequency would not fit (about 7 GB
at 48 frequencies and 17 000 pixels), so a `Beamformer3D` keeps only the normalisation and
rebuilds the weights a few frequencies at a time (`weight_chunks`), in the order and with
the arithmetic of the pass that computed the normalisation. To beamform many frames, pass
them together: the weights are then built once per call.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from neurosim.common.grid import Grid3D
from neurosim.fus.config import BeamformingConfig
from neurosim.fus.pulse import pulse_spectrum
from neurosim.fus.synthesis3d import unit_scatterer_factors_3d
from neurosim.fus.types import MatrixTransducer, PlaneWaveSequence, RayBank
from neurosim.fus.window import check_time_window

# Frequencies per chunk are chosen so that one chunk holds at most this many complex
# Green's-function values (nf_chunk * n_elements * n_pix); 32e6 values are 512 MB in
# complex128. Fewer, larger chunks repeat the interpolation of the ray parameters less often.
_CHUNK_VALUES = 32_000_000


def _window(position: np.ndarray, window: str) -> np.ndarray:
    """Window over [-1, 1] (0 outside): boxcar or Hann."""
    inside = np.abs(position) <= 1.0
    if window == "hann":
        return np.where(inside, 0.5 * (1.0 + np.cos(np.pi * position)), 0.0)
    return inside.astype(np.float64)


def receive_apodization_3d(
    transducer: MatrixTransducer, points: np.ndarray, beamforming: BeamformingConfig
) -> np.ndarray:
    """Receive weight of every element for every pixel, separable in x and y.

    With `f_number > 0` the active aperture of a pixel at `(x, y, z)` is the square of
    elements with `|x_e - x| <= z / (2 f_number)` and `|y_e - y| <= z / (2 f_number)`;
    with 0 it is the whole array. The window spans the active aperture along each axis
    and the weight is the product of the two.

    Args:
        transducer: the matrix array.
        points: pixel positions [m], shape (n_pix, 3), z > 0.
        beamforming: receive aperture options.

    Returns:
        float64 array, shape (n_elements, n_pix), values in [0, 1].
    """
    elements = transducer.element_positions()
    weight = np.ones((elements.shape[0], points.shape[0]))
    half_array = (0.5 * transducer.aperture, 0.5 * transducer.aperture_elevation)
    for axis in (0, 1):
        if beamforming.f_number > 0.0:
            centre = points[None, :, axis]
            half_width = points[None, :, 2] / (2.0 * beamforming.f_number)
        else:
            centre = np.zeros((1, points.shape[0]))
            half_width = np.full((1, points.shape[0]), half_array[axis])
        weight *= _window((elements[:, axis, None] - centre) / half_width, beamforming.window)
    return weight


def _conjugate_phase(values: np.ndarray) -> np.ndarray:
    """`conj(v) / |v|`, 0 where `v` is 0, complex128."""
    magnitude = np.abs(values)
    phase = np.zeros(values.shape, dtype=np.complex128)
    np.divide(np.conj(values), magnitude, out=phase, where=magnitude > 0.0)
    return phase


@dataclass(frozen=True)
class Beamformer3D:
    """Normalisation of a 3D delay-and-sum beamformer; its weights are rebuilt on demand.

    Attributes:
        pixel_grid: the image grid.
        model_bank: the medium the beamformer assumes.
        freqs: frequencies [Hz], float64, shape (nf,).
        sequence: the transmits.
        apodization: receive weight per element and pixel, float64, shape (n_elements, n_pix).
        inverse_response: 1 / (response of the un-normalised sum to a unit scatterer at the
            pixel in the model medium), 0 where it is 0; float64, shape (n_pix,).
        noise_gain: image noise power per unit channel noise variance, float64, shape
            `pixel_grid.shape`: the sum over (f, transmit, element) of the squared weights.
        freq_chunk: frequencies per chunk of `weight_chunks`.
    """

    pixel_grid: Grid3D
    model_bank: RayBank
    freqs: np.ndarray
    sequence: PlaneWaveSequence
    apodization: np.ndarray
    inverse_response: np.ndarray
    noise_gain: np.ndarray
    freq_chunk: int

    def _phases(
        self, freq_slice: slice, pixel_index: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Model transmit and receive at the pixels, and their apodised conjugate phases."""
        points = self.pixel_grid.coords().reshape(-1, 3)
        apodization = self.apodization
        if pixel_index is not None:
            points, apodization = points[pixel_index], apodization[:, pixel_index]
        transmit, receive = unit_scatterer_factors_3d(
            self.model_bank, self.freqs[freq_slice], self.sequence, points
        )
        return (
            transmit,
            receive,
            _conjugate_phase(transmit),
            _conjugate_phase(receive) * apodization[None],
        )

    def chunks(self) -> list[slice]:
        """The frequency slices of `weight_chunks`, in order."""
        return [
            slice(start, min(start + self.freq_chunk, self.freqs.size))
            for start in range(0, self.freqs.size, self.freq_chunk)
        ]

    def weight_chunks(
        self, pixel_index: np.ndarray | None = None
    ) -> Iterator[tuple[slice, np.ndarray, np.ndarray]]:
        """Yield `(freq_slice, tx_weights, rx_weights)` over the frequency grid.

        `tx_weights`: conjugate unit phasors of the model transmit field, complex64, shape
        (nf_chunk, n_transmits, n). `rx_weights`: apodisation times the conjugate unit
        phasors of the model receive Green's function, divided by the pixel's unit
        response, complex64, shape (nf_chunk, n_elements, n). `n` counts the pixels of
        `pixel_index` (flat C-order indices), or all pixels if it is None.
        """
        response = self.inverse_response if pixel_index is None else self.inverse_response[pixel_index]
        scale = response[None, None, :]
        for freq_slice in self.chunks():
            _, _, tx_phase, rx_phase = self._phases(freq_slice, pixel_index)
            yield (
                freq_slice,
                tx_phase.astype(np.complex64),
                (rx_phase * scale).astype(np.complex64),
            )


def make_beamformer_3d(
    pixel_grid: Grid3D,
    model_bank: RayBank,
    freqs: np.ndarray,
    sequence: PlaneWaveSequence,
    beamforming: BeamformingConfig = BeamformingConfig(),
) -> Beamformer3D:
    """Compute the normalisation of a 3D beamformer for a model medium.

    Args:
        pixel_grid: image grid; must lie inside the model bank's ROI.
        model_bank: the medium the beamformer assumes (homogeneous: conventional DAS).
        freqs: frequencies [Hz], shape (nf,), uniformly spaced.
        sequence: the transmits.
        beamforming: receive aperture options.

    Raises:
        ValueError: if echoes from different parts of the bank's ROI would alias in time
            (`fus.window.check_time_window`).
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    transducer = model_bank.transducer
    check_time_window(freqs, transducer, sequence, model_bank.roi, model_bank.c_ref)
    points = pixel_grid.coords().reshape(-1, 3)
    n_pix = points.shape[0]
    freq_chunk = max(1, _CHUNK_VALUES // (transducer.n_elements * n_pix))
    partial = Beamformer3D(
        pixel_grid=pixel_grid,
        model_bank=model_bank,
        freqs=freqs,
        sequence=sequence,
        apodization=receive_apodization_3d(transducer, points, beamforming),
        inverse_response=np.zeros(n_pix),
        noise_gain=np.zeros(pixel_grid.shape),
        freq_chunk=freq_chunk,
    )
    pulse = pulse_spectrum(transducer, freqs)
    unit_response = np.zeros(n_pix)
    squared_weights = np.zeros(n_pix)
    for freq_slice in partial.chunks():
        transmit, receive, tx_phase, rx_phase = partial._phases(freq_slice)
        unit_response += np.einsum(
            "f,fp,fp->p",
            pulse[freq_slice],
            np.abs(transmit).sum(axis=1),
            (np.abs(receive) * partial.apodization[None]).sum(axis=1),
        )
        squared_weights += np.einsum(
            "fp,fp->p", (np.abs(tx_phase) ** 2).sum(axis=1), (np.abs(rx_phase) ** 2).sum(axis=1)
        )
    inverse_response = np.zeros(n_pix)
    np.divide(1.0, unit_response, out=inverse_response, where=unit_response > 0.0)
    return Beamformer3D(
        pixel_grid=pixel_grid,
        model_bank=model_bank,
        freqs=freqs,
        sequence=sequence,
        apodization=partial.apodization,
        inverse_response=inverse_response,
        noise_gain=(squared_weights * inverse_response**2).reshape(pixel_grid.shape),
        freq_chunk=freq_chunk,
    )


def beamform_3d(beamformer: Beamformer3D, spectra: np.ndarray) -> np.ndarray:
    """Beamform channel spectra of one or many frames.

    Args:
        beamformer: from `make_beamformer_3d`.
        spectra: channel spectra, complex, shape (..., nf, n_transmits, n_elements).

    Returns:
        complex128 IQ volumes, shape (..., nx, ny, nz) [scatterer amplitude units].
    """
    spectra = np.asarray(spectra)
    n_transmits = beamformer.sequence.directions().shape[0]
    expected = (beamformer.freqs.size, n_transmits, beamformer.model_bank.transducer.n_elements)
    if spectra.shape[-3:] != expected:
        raise ValueError(f"spectra end in shape {spectra.shape[-3:]}, expected {expected}")
    leading = spectra.shape[:-3]
    image = np.zeros((*leading, beamformer.apodization.shape[1]), dtype=np.complex128)
    for freq_slice, tx_weights, rx_weights in beamformer.weight_chunks():
        # (..., nf, n_tx, n_el) @ (nf, n_el, n_pix) -> (..., nf, n_tx, n_pix)
        partial = np.matmul(spectra[..., freq_slice, :, :].astype(np.complex64), rx_weights)
        partial *= tx_weights
        image += partial.sum(axis=(-3, -2), dtype=np.complex128)
    return image.reshape(*leading, *beamformer.pixel_grid.shape)
