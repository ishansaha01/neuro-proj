"""E-FUS-039: with the k-space reference speed at the soft-tissue speed, k-Wave keeps the phase
of a head-like medium at CFL 0.3 and 3 points per wavelength; with k-Wave's default it does not.

Why (D-038). The full-wave truth of experiment 16 simulates a head whose skull reaches about
3 440 m/s, on a grid of 3.1 points per wavelength at the top frequency, at CFL 0.3 (of the
fastest speed) to keep the cost near 36 GPU-hours. k-Wave's k-space correction is exact at its
reference speed, by default the fastest speed of the grid; in the slow coupling water and soft
tissue its phase speed is then about 1 % off at the top frequency, several radians over the
path (`fullwave_plan.phase_error_bound`). `KWaveConfig.kspace_reference_speed` moves the
reference to C_REF, so the error falls on the thin skull instead, where it is small.

Medium (2D, the 3D plan's spacing and band): coupling water (`C_WATER`, the slowest speed of
the head) with a 7 mm slab at the head's fastest bone speed, impedance-matched so that it does
not reflect, starting 5 mm below the array; lossless, to isolate the phase. One point-like
element at x = 0 (one grid cell wide); bank points on its normal at 15, 20 and 25 mm.

Reference: along the normal the bank phase is the plane-layer delay,
`arg B = w [(z - d) / c_water + d / c_slab - z / C_REF]` (the ratio of two outgoing waves of the
same geometry; the far-field corrections of the 2D Green's function are O(1/kr) < 0.01 rad
here).

Metric: the largest |arg(B_kwave / B_analytic)| over the band and the points [rad].
Threshold, fixed in advance: < 2 pi / 14 = 0.449 rad, the Marechal budget of E-FUS-005 and
E-FUS-024. Expected from the bound of `phase_error_bound`: about 0.1 rad with the reference at
C_REF, about 4 rad with k-Wave's default; the second is asserted too (the setting must matter
for the eval to show anything).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from neurosim.common.constants import C_REF, C_WATER, RHO_WATER
from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid2D
from neurosim.fus.backends import BackendConfig, KWaveConfig, compute_bank
from neurosim.fus.backends.fullwave_plan import build_plan, phase_error_bound
from neurosim.fus.backends.phantoms import Material, slab_medium
from neurosim.fus.types import Transducer

EVAL_ID = "E-FUS-039"
SPACING = 0.154e-3  # [m], the 3D plan's grid: one fifth of the matrix probe's pitch
FREQS = np.linspace(0.906e6, 3.094e6, 23)  # [Hz], the demo's band (D-038 plan)
SLAB_SPEED = 3443.6  # [m/s], the fastest speed of subject 0's head (D-038 plan)
SLAB_TOP, SLAB_THICKNESS = 5.0e-3, 7.0e-3  # [m], on grid faces: rows 32.5 and 45.5 cells
CFL = 0.3
MAX_PHASE_ERROR = 2.0 * np.pi / 14.0  # [rad]


@eval_case(
    id=EVAL_ID,
    claim="with the k-space reference speed set to C_REF, a k-Wave bank at CFL 0.3 and 3.1 points "
    "per wavelength keeps the phase of a medium of coupling water and a 3444 m/s slab within "
    "the Marechal budget over the 0.9-3.1 MHz band; with k-Wave's default reference (the "
    "fastest speed) the same run does not",
    reference="Analytic plane-layer phase on the element normal: arg B = w [(z - d)/c_water + "
    "d/c_slab - z/C_REF]",
    metric="max over frequencies and the three normal points of |arg(B_kwave / B_analytic)| "
    "[rad], with the reference at C_REF; the same with k-Wave's default reported and required "
    "to exceed the threshold",
    threshold="< 2 pi / 14 = 0.449 rad (fixed in advance: the Marechal budget of E-FUS-005 and "
    "E-FUS-024; phase_error_bound predicts about 0.1 rad with the reference at C_REF and about "
    "4 rad with the default)",
)
def test_e_fus_039_kspace_reference_speed():
    grid = Grid2D.from_extent((-62 * SPACING, 62 * SPACING), (0.0, 27.0e-3), SPACING)
    background = Material(C_WATER, RHO_WATER)
    slab = background.impedance_matched(SLAB_SPEED)
    top = (round(SLAB_TOP / SPACING) - 0.5) * SPACING
    thickness = round(SLAB_THICKNESS / SPACING) * SPACING
    medium = slab_medium(grid, background, slab, top, thickness, alpha_power=1.5)
    transducer = Transducer(
        n_elements=1, pitch=4 * SPACING, element_width=SPACING, center_frequency=2.0e6,
        fractional_bandwidth=0.6,
    )
    roi = Grid2D.from_extent((0.0, 0.0), (15.0e-3, 25.0e-3), 5.0e-3)
    z = roi.axes()[0]
    delay = (z - thickness) / C_WATER + thickness / SLAB_SPEED - z / C_REF  # [s], (nz,)
    analytic = np.exp(2j * np.pi * FREQS[:, None] * delay[None, :])

    def worst_phase(settings: KWaveConfig) -> float:
        bank = compute_bank(medium, transducer, roi, FREQS,
                            BackendConfig(backend="kwave", kwave=settings))
        return float(np.abs(np.angle(bank.B[:, 0, :, 0] / analytic)).max())

    default = KWaveConfig(cfl=CFL, reverberation_tail=5.0e-6)
    fixed = dataclasses.replace(default, kspace_reference_speed=C_REF)
    error, error_default = worst_phase(fixed), worst_phase(default)
    plan = build_plan(medium, transducer, roi, FREQS, default)
    report(
        EVAL_ID,
        {
            "max_phase_error_rad": error,
            "max_phase_error_default_reference_rad": error_default,
            "bound_rad": phase_error_bound(plan, FREQS[-1], C_REF),
            "bound_default_reference_rad": phase_error_bound(plan, FREQS[-1]),
            "points_per_wavelength": plan.points_per_wavelength,
        },
        passed=error < MAX_PHASE_ERROR and error_default > MAX_PHASE_ERROR,
    )
