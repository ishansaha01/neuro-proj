"""E-FUS-038: the 3D full-wave bank of a homogeneous medium equals the ratio of the 3D free-space
Green's functions (the 3D counterpart of E-FUS-001, for `fus.backends.fullwave3d`).

What it checks: everything `fullwave3d` adds to the solver. That is the element footprints on
the z = 0 plane and their drive normalisation (`c(node) / C_REF`), the recording order of the
sensors, the reference simulation and the shifts and mirror images in x and y that serve
every element from it, and the ratio `P_medium / P_ref`. Any error of sign, axis, mirror or
scaling is of order 1.

Medium: homogeneous and lossless, c1 = 1.05 C_REF, water density. Array: 2 x 2 elements at a
pitch of 6 cells, 0.9 pitch wide, so each drives 5 x 5 nodes centred on a node. Points: a
3 x 3 x 3 lattice on nodes, 3 mm either side of the axis (on both sides of every element) at
6, 8 and 10 mm.

Reference: in a homogeneous medium the field of the discretised element is the sum of 3D
point-source Green's functions over its driven nodes (Morse & Ingard 1968, eq. 7.1.10;
`fus.reference3d` with a 5-node element is exactly that sum), so B = G(c1) / G(C_REF) for that
element.

Metric: the largest |B_kwave / B_analytic - 1| over frequencies, elements and points.
Threshold, fixed in advance: < 0.01, the bar of E-FUS-001. The pseudospectral solver is exact in
time for a homogeneous medium at its own reference speed, so only the absorbing layer, the
finite record and the DFT remain.

Cost: 5 runs (1 reference, 4 elements) of 49^3 points plus a 20-point layer, about 500 steps;
minutes on a GPU, about 20 minutes on a CPU.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from neurosim.common.constants import C_REF, RHO_WATER
from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.fus.backends.config import KWaveConfig
from neurosim.fus.backends.fullwave3d import (
    build_plan_3d,
    element_spectra_3d,
    fullwave_greens_3d,
    reference_spectra_3d,
)
from neurosim.fus.backends.phantoms import Material, slab_volume
from neurosim.fus.greens3d import N_SUB
from neurosim.fus.reference3d import reference_greens_3d
from neurosim.fus.types import MatrixTransducer

EVAL_ID = "E-FUS-038"
SPACING = 0.25e-3  # [m]
FREQS = np.linspace(0.3e6, 0.7e6, 9)  # [Hz]
C1 = 1.05 * C_REF  # [m/s]
PITCH_CELLS = 6
MAX_RELATIVE_ERROR = 0.01


def _device() -> str:
    """'gpu' when CuPy and a CUDA device are available, else 'cpu'."""
    try:
        import cupy  # noqa: PLC0415 - optional, only on GPU machines

        return "gpu" if cupy.cuda.runtime.getDeviceCount() > 0 else "cpu"
    except Exception:  # noqa: BLE001 - any CuPy or driver failure means no usable GPU
        return "cpu"


@eval_case(
    id=EVAL_ID,
    claim="The 3D full-wave bank (fullwave3d: element footprints, drive normalisation, sensor "
    "order, shifted and mirrored reference) of a homogeneous lossless medium with c1 != c_ref "
    "equals the ratio of the 3D free-space Green's functions of the discretised element",
    reference="Analytic: B = G(c1) / G(c_ref), G the sum over the element's driven nodes of "
    "exp(i k r) / (4 pi r) (Morse & Ingard 1968, eq. 7.1.10), exp(-i w t) convention",
    metric="max |B_kwave / B_analytic - 1| over frequencies, elements and points [dimensionless]",
    threshold="< 0.01 (fixed in advance: the bar of E-FUS-001 for the 2D bank; the solver is "
    "exact in time for a homogeneous medium at its own reference speed, so only the absorbing "
    "layer, the finite record and the DFT remain, while any error of axis, mirror, sign or "
    "source scaling is of order 1)",
)
def test_e_fus_038_fullwave3d_homogeneous():
    pitch = PITCH_CELLS * SPACING
    array = MatrixTransducer(n_x=2, n_y=2, pitch=pitch, element_size=0.9 * pitch,
                             center_frequency=0.5e6, fractional_bandwidth=0.8)
    half = 24
    grid = Grid3D((2 * half + 1, 2 * half + 1, 49), SPACING, (-half * SPACING,) * 2 + (0.0,))
    medium = slab_volume(grid, Material(C1, RHO_WATER), Material(C1, RHO_WATER), 1.0e-3, 0.0,
                         alpha_power=1.5)
    lateral = np.array([-12, 0, 12]) * SPACING
    x, y, z = np.meshgrid(lateral, lateral, np.array([24, 32, 40]) * SPACING, indexing="ij")
    points = np.stack((x.ravel(), y.ravel(), z.ravel()), axis=-1)
    kwave = KWaveConfig(cfl=0.3, reverberation_tail=5.0e-6, device=_device())
    plan = build_plan_3d(medium, array, points, FREQS, kwave)
    reference = reference_spectra_3d(plan, FREQS, medium.alpha_power, kwave)
    spectra = np.stack([element_spectra_3d(medium, plan, element, FREQS, kwave)[0]
                        for element in range(array.n_elements)], axis=1)
    greens = fullwave_greens_3d(plan, array, points, FREQS, spectra, reference, kwave)
    bank = greens / reference_greens_3d(array, points, FREQS, C_REF, N_SUB)

    n_footprint = plan.footprints_x.shape[1]
    grid_element = dataclasses.replace(array, element_size=n_footprint * SPACING)
    analytic = (reference_greens_3d(grid_element, points, FREQS, C1, n_footprint)
                / reference_greens_3d(grid_element, points, FREQS, C_REF, n_footprint))
    error = np.abs(bank / analytic - 1.0)
    report(
        EVAL_ID,
        {
            "max_relative_error": float(error.max()),
            "median_relative_error": float(np.median(error)),
            "max_phase_error_rad": float(np.abs(np.angle(bank / analytic)).max()),
            "footprint_nodes": n_footprint,
            "gpu": float(kwave.device == "gpu"),
        },
        passed=float(error.max()) < MAX_RELATIVE_ERROR,
    )
