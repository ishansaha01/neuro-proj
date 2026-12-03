"""E-FUS-033: the 3D point-spread function in water has the widths diffraction theory predicts.

The 3D counterpart of E-FUS-010, for the 32 x 32 matrix of ROADMAP D-024 (0.77 mm pitch,
one wavelength at 2 MHz; square elements of 0.9 pitch, as the 2D elements; 60 % bandwidth).

Theory. For a scatterer on the array axis at depth z and a pixel displaced by x along the
array (same y and depth), each receive element's phase differs by `k x x_j / z` (Fresnel),
so the receive sum over a square aperture of side D is `sinc(D x f / (c z))` (Goodman,
Introduction to Fourier Optics, 3rd ed., 2005, sec. 4.4.1: Fraunhofer pattern of a
rectangular aperture), and likewise along y. A plane wave tilted by (ax, ay) adds the phase
`k (x sin ax + y sin ay)`, so compounding multiplies by the mean of that phasor over the
transmits (Montaldo et al. 2009, IEEE TUFFC 56(3):489-506). For a pixel displaced by dz in
depth the two-way phase is `2 k dz`, so the axial profile is the Fourier transform of the
pulse-echo spectrum.

Each frequency contributes with weight `P(f) f^-1`: `P` is the two-way pulse spectrum, a
point-source Green's function `1 / (4 pi r)` does not depend on `k`, and the plane wave
radiated by a planar array of point sources is proportional to `1/k` (the Rayleigh integral
of `exp(i k r) / (4 pi r)` over the plane is `i exp(i k z) / (2 k)`).

Set-up: homogeneous reference medium (`RayBank.homogeneous`), scatterer at (0, 0, 30) mm,
48 frequencies over the band to 20 dB down; one plane wave at (0, 0) and the 3 x 3 grid of
tilts over +-10 degrees in both axes; profiles of 97 samples, 1/16 wavelength apart, along
x, y and z through the scatterer.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from neurosim.common.constants import C_REF
from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.common.units import wavelength
from neurosim.fus.beamform3d import beamform_3d, make_beamformer_3d
from neurosim.fus.pulse import band_frequencies, pulse_spectrum
from neurosim.fus.synthesis3d import channel_spectra_3d
from neurosim.fus.types import MatrixTransducer, PlaneWaveSequence, RayBank, VolumeScatterers

EVAL_ID = "E-FUS-033"
TRANSDUCER = MatrixTransducer(
    n_x=32, n_y=32, pitch=0.77e-3, element_size=0.9 * 0.77e-3, center_frequency=2.0e6,
    fractional_bandwidth=0.6,
)
DEPTH = 30.0e-3  # [m]
N_FREQUENCIES = 48
TILTS = (-10.0, 0.0, 10.0)  # [degrees]
COMPOUNDED = PlaneWaveSequence(
    angles_deg=tuple(a for a in TILTS for _ in TILTS),
    frame_rate=500.0,
    n_frames=1,
    elevation_angles_deg=tuple(b for _ in TILTS for b in TILTS),
)
SINGLE = replace(COMPOUNDED, angles_deg=(0.0,), elevation_angles_deg=(0.0,))
ROI = Grid3D((5, 5, 5), 1.0e-3, (-2.0e-3, -2.0e-3, DEPTH - 2.0e-3))
SAMPLES_PER_WAVELENGTH = 16
HALF_LENGTH_SAMPLES = 48  # 3 wavelengths either side
TOLERANCE = 0.10


def _fwhm(coordinate: np.ndarray, profile: np.ndarray) -> float:
    """Full width at half maximum of the main lobe of |profile| (linear interpolation) [m]."""
    magnitude = np.abs(profile)
    peak = int(np.argmax(magnitude))
    half = 0.5 * magnitude[peak]

    def crossing(step: int) -> float:
        index = peak
        while magnitude[index + step] >= half:
            index += step
        inside, outside = magnitude[index], magnitude[index + step]
        fraction = (inside - half) / (inside - outside)
        return coordinate[index] + fraction * (coordinate[index + step] - coordinate[index])

    return crossing(+1) - crossing(-1)


def _line(axis: int, offsets: np.ndarray) -> Grid3D:
    """A line of pixels through the scatterer along `axis` (0: x, 1: y, 2: z)."""
    shape = [1, 1, 1]
    shape[axis] = offsets.size
    origin = [0.0, 0.0, DEPTH]
    origin[axis] += offsets[0]
    return Grid3D(tuple(shape), float(offsets[1] - offsets[0]), tuple(origin))


@eval_case(
    id=EVAL_ID,
    claim=(
        "the 3D image of a single scatterer in water, through the 32 x 32 matrix at 2 MHz, has "
        "the lateral, elevation and axial full widths at half maximum that diffraction theory "
        "gives for the square aperture, depth, transmits and pulse used"
    ),
    reference=(
        "Transverse: FWHM of |sum_f P(f) f^-1 sinc(D u f/(c z)) mean_a exp(2 pi i f u sin(a_u)/c)| "
        "along u = x and y (Fraunhofer pattern of a rectangular aperture, Goodman 2005 sec. "
        "4.4.1; plane-wave compounding, Montaldo et al. 2009); axial: FWHM of "
        "|sum_f P(f) f^-1 exp(4 pi i f dz/c)| (Fourier transform of the pulse-echo spectrum)"
    ),
    metric=(
        "simulated / theoretical FWHM minus 1, along x and y with one plane wave and with the "
        "3 x 3 compounded transmits, and along z"
    ),
    threshold=(
        "each |ratio - 1| < 0.10 (fixed in advance, as E-FUS-010: the theory is paraxial, and "
        "at f-number z/D = 1.2 the neglected terms, the 1/r amplitude taper across the aperture "
        "and the element directivity, are each a few percent)"
    ),
)
def test_e_fus_033_psf_water_3d() -> None:
    freqs = band_frequencies(TRANSDUCER, N_FREQUENCIES, 20.0)
    bank = RayBank.homogeneous(TRANSDUCER, ROI, C_REF)
    scatterer = VolumeScatterers(xyz=np.array([[0.0, 0.0, DEPTH]]), amplitude=np.ones(1))
    step = float(wavelength(C_REF, TRANSDUCER.center_frequency)) / SAMPLES_PER_WAVELENGTH
    offsets = step * (np.arange(2 * HALF_LENGTH_SAMPLES + 1) - HALF_LENGTH_SAMPLES)

    weights = pulse_spectrum(TRANSDUCER, freqs) / freqs
    fine = np.linspace(offsets[0], offsets[-1], 4001)
    delay = freqs[:, None] * fine[None, :] / C_REF  # f * offset / c, (nf, n_fine)
    aperture_pattern = np.sinc(TRANSDUCER.aperture * delay / DEPTH)  # square: same along y

    errors = {}
    for name, sequence in (("single", SINGLE), ("compounded", COMPOUNDED)):
        spectra = channel_spectra_3d(bank, freqs, scatterer, sequence)
        directions = sequence.directions()
        for axis, axis_name in ((0, "lateral"), (1, "elevation")):
            steering = np.exp(
                2j * np.pi * freqs[:, None, None] * fine[None, None, :]
                * directions[None, :, axis, None] / C_REF
            ).mean(axis=1)
            theory = _fwhm(fine, weights @ (aperture_pattern * steering))
            line = _line(axis, offsets)
            image = beamform_3d(make_beamformer_3d(line, bank, freqs, sequence), spectra)
            errors[f"{axis_name}_{name}"] = _fwhm(offsets, image.reshape(-1)) / theory - 1.0
    axial_line = _line(2, offsets)
    axial = beamform_3d(
        make_beamformer_3d(axial_line, bank, freqs, COMPOUNDED),
        channel_spectra_3d(bank, freqs, scatterer, COMPOUNDED),
    )
    axial_theory = _fwhm(fine, weights @ np.exp(4j * np.pi * delay))
    errors["axial"] = _fwhm(offsets, axial.reshape(-1)) / axial_theory - 1.0
    report(EVAL_ID, errors, passed=all(abs(error) < TOLERANCE for error in errors.values()))
