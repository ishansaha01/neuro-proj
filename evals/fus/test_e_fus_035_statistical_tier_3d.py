"""E-FUS-035: in 3D the statistical tier (H @ cbv with gamma speckle) matches the scatterer tier.

The 3D counterpart of E-FUS-014. Blood only, no noise, no motion: many independent draws of
blood scatterers in a volume, one frame each, synthesised and beamformed explicitly
(`synthesis3d`, `beamform3d`). The ensemble mean of |IQ|^2 is compared with
`H @ (cbv * cell_volume)`, `H` the power Doppler operator of `fus.operators3d`, and the
spread of |IQ|^2 with the gamma model of `acquire.statistical_power_doppler` (shape 1 for
one frame: variance = mean^2).

Blood scatterers are drawn here, independently of the package, from the normalisation that
`fus.config` states: the number density follows the CBV, every scatterer has the same
magnitude with a random sign, and `sum_k |s_k|^2 = sum(cbv * cell_volume)`.

Set-up (sized for run time; the claim is statistical, not about the default probe): an 8 x 8
matrix at one-wavelength pitch (0.77 mm), 2 MHz, 60 % bandwidth, one plane wave at normal
incidence, 48 frequencies; blood in a 5 x 5 x 4 mm box centred at 15 mm depth on 0.25 mm
cells, CBV 2 % with a 6 % Gaussian blob off centre; 0.5 mm pixels in the box's interior. The
operator is assembled with a support that covers the whole box, so that the sparsity
(E-FUS-034's claim) does not enter.
"""

from __future__ import annotations

import numpy as np

from neurosim.common.constants import C_REF
from neurosim.common.evalkit import REGISTRY, eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.common.seeding import SeedTree
from neurosim.fus.beamform3d import beamform_3d, make_beamformer_3d
from neurosim.fus.config import OperatorSupportConfig
from neurosim.fus.operators import pd_operator
from neurosim.fus.operators3d import psf_operator_3d
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.synthesis3d import channel_spectra_3d
from neurosim.fus.types import MatrixTransducer, PlaneWaveSequence, RayBank, VolumeScatterers

EVAL_ID = "E-FUS-035"
TRANSDUCER = MatrixTransducer(
    n_x=8, n_y=8, pitch=0.77e-3, element_size=0.9 * 0.77e-3, center_frequency=2.0e6,
    fractional_bandwidth=0.6,
)
SEQUENCE = PlaneWaveSequence(angles_deg=(0.0,), frame_rate=500.0, n_frames=1)
N_FREQUENCIES = 48
SOURCE_SPACING = 0.25e-3  # [m]: a third of a wavelength, well below the PSF width
SOURCES = Grid3D((20, 20, 16), SOURCE_SPACING, (-2.375e-3, -2.375e-3, 13.125e-3))
PIXELS = Grid3D((7, 7, 5), 0.5e-3, (-1.5e-3, -1.5e-3, 14.0e-3))
ROI = Grid3D((7, 7, 7), 1.0e-3, (-3.0e-3, -3.0e-3, 12.0e-3))
WHOLE_BOX = OperatorSupportConfig(half_lateral=10.0e-3, half_elevation=10.0e-3, half_axial=10.0e-3)
# About 30 per resolution cell: the cell of this aperture at 15 mm is about 2.2 x 2.2 x 0.6
# mm (lateral FWHM 1.2 lambda z / D), so the 100 mm^3 box holds about 34 cells.
N_SCATTERERS = 1000
N_REALISATIONS = 300
MAX_MEAN_ERROR = 0.03
MAX_VARIANCE_ERROR = 0.10


def _cbv(points: np.ndarray) -> np.ndarray:
    """A smooth CBV map: 2 % background with a 6 % Gaussian blob off centre."""
    distance2 = np.sum((points - np.array([0.6e-3, -0.4e-3, 15.3e-3])) ** 2, axis=-1)
    return 0.02 + 0.04 * np.exp(-0.5 * distance2 / 1.0e-3**2)


def _blood(cbv: np.ndarray, centres: np.ndarray, rng: np.random.Generator) -> VolumeScatterers:
    """Blood scatterers with the normalisation of `fus.config` (module docstring)."""
    cell_volume = SOURCE_SPACING**3
    cell = rng.choice(cbv.size, size=N_SCATTERERS, p=cbv / cbv.sum())
    jitter = rng.uniform(-0.5, 0.5, size=(N_SCATTERERS, 3)) * SOURCE_SPACING
    magnitude = np.sqrt(cbv.sum() * cell_volume / N_SCATTERERS)
    return VolumeScatterers(
        xyz=centres[cell] + jitter,
        amplitude=magnitude * rng.choice((-1.0, 1.0), size=N_SCATTERERS),
    )


@eval_case(
    id=EVAL_ID,
    claim=(
        "in 3D, for blood with random positions, the ensemble mean of the scatterer-tier power "
        "equals H @ (cbv * cell_volume) with H from the 3D operator, and its fluctuations follow "
        "the gamma speckle model"
    ),
    reference=(
        "Statistics of fully developed speckle: one frame's power is exponentially distributed "
        "(variance = mean^2) (Goodman, Statistical Optics, 1985); the expected power of "
        "independent scatterers is the sum of their individual powers"
    ),
    metric=(
        "mean_error: sum over pixels of the ensemble-mean power / sum of H @ (cbv * volume), "
        "minus 1; variance_error: pixel average of var(power) / mean(power)^2, minus 1; "
        "pixel_rms: rms over pixels of ensemble mean / (H @ cbv) - 1, in units of 1/sqrt(R)"
    ),
    threshold=(
        "|mean_error| < 0.03, |variance_error| < 0.10, pixel_rms < 2 (fixed in advance, as "
        "E-FUS-014: R = 300 realisations and about 30 scatterers per resolution cell; the mean "
        "has a standard error of about 1 %, the normalised variance about 3 % plus a bias of "
        "about 1/30 from the finite number of scatterers per cell; a pixel mean that scatters "
        "only from the finite R has pixel_rms = 1)"
    ),
    seeds=(0,),
)
def test_e_fus_035_statistical_tier_3d() -> None:
    tree = SeedTree(REGISTRY[EVAL_ID].seeds[0])
    freqs = band_frequencies(TRANSDUCER, N_FREQUENCIES, 20.0)
    bank = RayBank.homogeneous(TRANSDUCER, ROI, C_REF)
    centres = SOURCES.coords().reshape(-1, 3)
    cbv = _cbv(centres)
    beamformer = make_beamformer_3d(PIXELS, bank, freqs, SEQUENCE)
    operator = pd_operator(
        psf_operator_3d(
            bank, bank, freqs, PIXELS, centres, SEQUENCE, support=WHOLE_BOX, beamformer=beamformer
        )
    )
    expected = operator.astype(np.float64) @ (cbv * SOURCE_SPACING**3)

    spectra = np.stack(
        [
            channel_spectra_3d(
                bank, freqs, _blood(cbv, centres, tree.rng("blood_scatterers", r)), SEQUENCE
            )
            for r in range(N_REALISATIONS)
        ]
    )
    power = np.abs(beamform_3d(beamformer, spectra).reshape(N_REALISATIONS, -1)) ** 2
    mean = power.mean(axis=0)
    variance = power.var(axis=0)
    values = {
        "mean_error": float(mean.sum() / expected.sum() - 1.0),
        "variance_error": float(np.mean(variance / mean**2) - 1.0),
        "pixel_rms": float(np.sqrt(np.mean((mean / expected - 1.0) ** 2) * N_REALISATIONS)),
    }
    report(
        EVAL_ID,
        values,
        passed=abs(values["mean_error"]) < MAX_MEAN_ERROR
        and abs(values["variance_error"]) < MAX_VARIANCE_ERROR
        and values["pixel_rms"] < 2.0,
    )
