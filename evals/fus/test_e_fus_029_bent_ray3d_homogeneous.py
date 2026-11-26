"""E-FUS-029: in a homogeneous medium the 3D bent-ray bank is the point-source Green's ratio.

In a homogeneous medium of sound speed c and absorption alpha(f) the Green's function of a
point source is `exp(i k r) exp(-alpha r) / (4 pi r)` with `k = w / c`, whatever the density
(mass source, package docstring of `fus.backends`). Relative to the reference medium the
bank must therefore be

    B = exp(i 2 pi f (r / c - r / c_ref)) exp(-alpha(f) r),

with unit amplitude at every distance: the 1/r spreading of a point source, the phase of the
sound-speed contrast and the absorption along the straight path. The claim covers what the
`RayBank` stores and rebuilds (`RayBank.spectra`), so it also checks the rebuild across
frequencies (the claim planned as E-FUS-032, merged here: an eval of the rebuild against the
float64 formula would compare the code with itself, which is a unit test).

Set-up: water (1482.3 m/s, nearly lossless) and an absorbing tissue-like medium (1560 m/s,
0.6 dB/(cm MHz^1.1), y = 1.1) on a 0.25 mm grid; a 5 x 5 matrix at 4 mm pitch (16 mm between
its outer element centres, two thirds of the default 32 x 32 aperture); a 1 mm ROI 20 mm wide
from 4 to 30 mm deep, so rays leave the elements at up to 81 degrees; 1 to 3 MHz.
"""

from __future__ import annotations

import numpy as np

from neurosim.common.constants import C_REF
from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.backends.config import BentRayConfig
from neurosim.fus.backends.phantoms import Material, slab_volume
from neurosim.fus.types import MatrixTransducer

EVAL_ID = "E-FUS-029"
SPACING = 0.25e-3  # [m]
HALF_WIDTH = 13.0e-3  # [m]
DEPTH = 31.0e-3  # [m]
ALPHA_POWER = 1.1
MEDIA = {
    "water": Material(1482.3, 998.2, attenuation=0.0022),
    "absorbing": Material(1560.0, 1040.0, attenuation=0.6),
}
TRANSDUCER = MatrixTransducer(
    n_x=5, n_y=5, pitch=4.0e-3, element_size=3.0e-3, center_frequency=2.0e6,
    fractional_bandwidth=0.6,
)
ROI = Grid3D((21, 21, 27), 1.0e-3, (-10.0e-3, -10.0e-3, 4.0e-3))
FREQUENCIES = np.linspace(1.0e6, 3.0e6, 9)  # [Hz]
DB_PER_NEPER = 20.0 / np.log(10.0)
MAX_ERROR = 1.0e-3


def _reference(material: Material, distance: np.ndarray) -> np.ndarray:
    """Analytic B, shape (nf, *distance.shape); absorption alpha0 (f / 1 MHz)^y dB/cm."""
    alpha = material.attenuation * (FREQUENCIES / 1.0e6) ** ALPHA_POWER * 100.0 / DB_PER_NEPER
    phase = 2.0 * np.pi * FREQUENCIES * (1.0 / material.sound_speed - 1.0 / C_REF)
    shape = (-1,) + (1,) * distance.ndim
    return np.exp((1j * phase.reshape(shape) - alpha.reshape(shape)) * distance[None])


@eval_case(
    id=EVAL_ID,
    claim=(
        "in homogeneous media (water, and a 1560 m/s medium absorbing 0.6 dB/(cm MHz^1.1)) the "
        "3D bent-ray bank rebuilt from its ray parameters equals exp(i 2 pi f (r/c - r/c_ref)) "
        "exp(-alpha(f) r), the ratio of the point-source Green's functions, with unit amplitude "
        "(1/r spreading), for a 5 x 5 matrix at 4 mm pitch, every node of a 1 mm "
        "ROI from 4 to 30 mm and 1 to 3 MHz"
    ),
    reference=(
        "Analytic: the 3D free-space Green's function exp(i k r) exp(-alpha r) / (4 pi r) of a "
        "homogeneous absorbing medium (Morse & Ingard 1968, eq. 7.1.10) divided by that of the "
        "reference medium; alpha from the power law written out in the eval"
    ),
    metric=(
        "max over media, frequencies, elements and ROI nodes of |B - B_analytic| "
        "[dimensionless]"
    ),
    threshold=(
        "< 1e-3 (fixed in advance: the factored eikonal is exact in a homogeneous medium, so the "
        "rays are straight and only round-off and the float32 storage remain, about 1e-6; 1e-3 "
        "is 0.009 dB or 1/6000 period, far below the lambda/14 budget)"
    ),
)
def test_e_fus_029_bent_ray3d_homogeneous() -> None:
    n_lateral = int(round(2 * HALF_WIDTH / SPACING)) + 1
    grid = Grid3D(
        (n_lateral, n_lateral, int(round(DEPTH / SPACING)) + 1),
        SPACING,
        (-HALF_WIDTH, -HALF_WIDTH, 0.0),
    )
    distance = np.linalg.norm(
        ROI.coords()[None] - TRANSDUCER.element_positions()[:, None, None, None], axis=-1
    )
    values: dict[str, float] = {}
    worst = 0.0
    for name, material in MEDIA.items():
        medium = slab_volume(grid, material, material, 0.0, 0.0, ALPHA_POWER)
        bank = bent_ray3d_bank(medium, TRANSDUCER, ROI, BentRayConfig())
        rebuilt = bank.spectra(FREQUENCIES)
        error = np.abs(rebuilt - _reference(material, distance))
        values[f"max_abs_error_{name}"] = float(error.max())
        values[f"max_amplitude_error_db_{name}"] = float(
            np.max(np.abs(20.0 * np.log10(bank.amplitude)))
        )
        values[f"forced_closure_fraction_{name}"] = bank.meta["fraction_forced_closure"]
        worst = max(worst, float(error.max()))
    values["max_abs_error"] = worst
    report(EVAL_ID, values, passed=worst < MAX_ERROR)
