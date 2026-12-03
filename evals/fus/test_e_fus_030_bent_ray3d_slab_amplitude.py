"""E-FUS-030: 3D bent-ray amplitude through a flat slab, against layered-medium ray theory.

The first 3D amplitude check that involves refraction: the amplitude |B| of the traced rays
(spreading, interface transmission, grazing window) for element positions of the 32 x 32
matrix, most of them offset in elevation, to targets below a flat bone-like slab.

Set-up, as in E-FUS-028: soft tissue (`MaterialParams.grey`, 1560 m/s, 1040 kg/m^3), a flat
slab of the vault thickness (6.5 mm) with its top face 7 mm below the array, at 2500 m/s and
at 2800 m/s with the density of pore-free cortical bone (`SkullMixing.rho_bone`), lossless;
faces on cell faces; the 0.25 mm acoustic grid (and 0.5 mm, reported for the convergence).
Sources: the 13 element positions of E-FUS-028. Targets: (0, 0, 30), (5, -4, 30) and
(-6, 3, 22) mm.

Reference. Ray theory of a point source in plane-parallel fluid layers, computed without the
backend's formulas: the ray parameter p of each pair from the horizontal offset
`X(p) = sum d_i tan(theta_i)`, `sin(theta_i) = p c_i` (root-finding); the cross-section of
the ray tube per unit solid angle at the source, `dS / dOmega = X cos(theta_r) (dX /
dtheta_e) / sin(theta_e)` (the tube's in-plane width `cos(theta_r) dX` times its azimuthal
width `X dphi`, over `dOmega = sin(theta_e) dtheta_e dphi`; Aki & Richards 2002,
Quantitative Seismology, sec. 4.5), with `dX / dtheta_e` by central differences and its
`X / sin(theta_e) -> dX / dtheta_e` limit at normal incidence; the energy transmission
`1 - R^2` of each fluid-fluid interface with the plane-wave reflection coefficient
`R = (Z2 cos1 - Z1 cos2) / (Z2 cos1 + Z1 cos2)` (Brekhovskikh 1980, Waves in Layered Media,
sec. 2.2); and conservation of the energy flux along the tube from `|G| = 1 / (4 pi r)` near
the source, so `|B|^2 = (1 - R1^2)(1 - R2^2) L^2 / (dS / dOmega)` with source and target in
the same medium.

Counted pairs: those whose analytic ray crosses the slab at least 20 degrees from grazing
(twice the grazing taper), where the window W is 1 and the transmission is not dominated by
its steep fall towards the critical angle.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.fus.backends.bent_ray3d import trace_bent_rays3d, volume_maps
from neurosim.fus.backends.config import BentRayConfig
from neurosim.fus.backends.phantoms import Material, slab_volume
from neurosim.head.config import AnatomyConfig
from neurosim.head.materials import MaterialParams

EVAL_ID = "E-FUS-030"
SPACING = 0.25e-3  # [m]
COARSE_FACTOR = 2
HALF_WIDTH = 16.0e-3  # [m]
DEPTH = 32.0e-3  # [m]
SLAB_TOP = 7.0e-3  # nominal [m]
TARGETS = np.array([[0.0, 0.0, 30.0e-3], [5.0e-3, -4.0e-3, 30.0e-3], [-6.0e-3, 3.0e-3, 22.0e-3]])
PITCH = 0.77e-3  # [m], the default matrix (ROADMAP D-024)
EDGE = 15.5 * PITCH  # element centre at the matrix edge [m]
SOURCES = np.array(
    [
        [0.0, 0.0], [EDGE, EDGE], [-EDGE, EDGE], [EDGE, -EDGE], [-EDGE, -EDGE],
        [EDGE, 0.0], [0.0, EDGE], [-EDGE, 0.0], [0.0, -EDGE],
        [6.5 * PITCH, 6.5 * PITCH], [-10.5 * PITCH, 4.5 * PITCH],
        [3.5 * PITCH, -12.5 * PITCH], [-7.5 * PITCH, -7.5 * PITCH],
    ]
)
SOURCES = np.concatenate((SOURCES, np.zeros((SOURCES.shape[0], 1))), axis=1)
SLAB_SPEEDS = (2500.0, 2800.0)  # [m/s]
MIN_FROM_GRAZING_DEG = 20.0
MAX_ERROR_DB = 0.5
ANGLE_STEP = 1.0e-6  # [rad], central difference of X(theta_e)


def _offset(theta_e: float, depths, speeds) -> float:
    """Horizontal offset X [m] of the ray leaving the source at angle theta_e [rad]."""
    p = np.sin(theta_e) / speeds[0]
    return float(sum(d * p * c / np.sqrt(1.0 - (p * c) ** 2) for d, c in zip(depths, speeds)))


def _energy_transmission(z1, c1, z2, c2, p) -> float:
    """1 - R^2 of a fluid-fluid interface for ray parameter p [s/m]."""
    cosine1 = np.sqrt(1.0 - (p * c1) ** 2)
    cosine2 = np.sqrt(1.0 - (p * c2) ** 2)
    reflection = (z2 * cosine1 - z1 * cosine2) / (z2 * cosine1 + z1 * cosine2)
    return 1.0 - reflection**2


def _layered_amplitude(source, target, depths, speeds, densities) -> tuple[float, float]:
    """(|B| of layered ray theory, angle of the ray in the slab from grazing [deg])."""
    offset = float(np.linalg.norm(target[:2] - source[:2]))
    if offset == 0.0:
        theta_e = 0.0
        derivative = _offset(ANGLE_STEP, depths, speeds) / ANGLE_STEP
        azimuthal = derivative  # the limit of X / sin(theta_e)
    else:
        upper = np.arcsin(speeds[0] / max(speeds)) * (1.0 - 1e-12)
        theta_e = brentq(
            lambda angle: _offset(angle, depths, speeds) - offset, 0.0, upper, xtol=1e-15
        )
        derivative = (
            _offset(theta_e + ANGLE_STEP, depths, speeds)
            - _offset(theta_e - ANGLE_STEP, depths, speeds)
        ) / (2.0 * ANGLE_STEP)
        azimuthal = offset / np.sin(theta_e)
    p = np.sin(theta_e) / speeds[0]
    cosine_r = np.sqrt(1.0 - (p * speeds[-1]) ** 2)
    tube = azimuthal * cosine_r * derivative
    impedance = [c * rho for c, rho in zip(speeds, densities)]
    transmission = _energy_transmission(
        impedance[0], speeds[0], impedance[1], speeds[1], p
    ) * _energy_transmission(impedance[1], speeds[1], impedance[2], speeds[2], p)
    path_length = float(np.linalg.norm(target - source))
    from_grazing = 90.0 - np.rad2deg(np.arcsin(p * speeds[1]))
    return float(np.sqrt(transmission * path_length**2 / tube)), float(from_grazing)


def _grid(spacing: float) -> Grid3D:
    n_lateral = int(round(2 * HALF_WIDTH / spacing)) + 1
    return Grid3D(
        (n_lateral, n_lateral, int(round(DEPTH / spacing)) + 1),
        spacing,
        (-HALF_WIDTH, -HALF_WIDTH, 0.0),
    )


@eval_case(
    id=EVAL_ID,
    claim=(
        "for a flat bone-like slab (6.5 mm, 7 mm below the array, at 2500 and at 2800 m/s with "
        "cortical-bone density, in 1560 m/s tissue) the amplitude |B| of the 3D bent-ray model "
        "from 13 element positions of the 32 x 32 matrix, most of them offset in elevation, to "
        "three targets at 22 and 30 mm depth equals the amplitude of a point source in plane "
        "layers from ray theory to within 0.5 dB, for every pair whose ray crosses the slab at "
        "least 20 degrees from grazing, on the 0.25 mm acoustic grid"
    ),
    reference=(
        "Ray theory of a point source in plane-parallel fluid layers: exact ray parameter by "
        "root-finding, ray-tube cross-section X cos(theta_r) (dX/dtheta_e) / sin(theta_e) "
        "(Aki & Richards 2002, sec. 4.5) with dX/dtheta_e by central differences, fluid-fluid "
        "energy transmission 1 - R^2 (Brekhovskikh 1980, sec. 2.2), energy flux conserved "
        "along the tube"
    ),
    metric=(
        "max over slabs and counted pairs of |20 log10(|B_bent_ray| / |B_layered|)| [dB]"
    ),
    threshold=(
        "< 0.5 dB (fixed in advance: a quarter of the 2 dB that E-FUS-025 allows the 2D model "
        "against k-Wave, since here the reference makes the same approximations as the model "
        "and only the numerics remain: ray directions from a first-order grid near the "
        "interfaces, structure-tensor normals, the median filter and the step)"
    ),
)
def test_e_fus_030_bent_ray3d_slab_amplitude() -> None:
    materials = MaterialParams()
    soft = materials.grey
    rho_bone = materials.skull.rho_bone
    thickness_nominal = AnatomyConfig().skull_thickness_vault
    cfg = BentRayConfig()
    values: dict[str, float] = {}
    worst = 0.0
    for slab_speed in SLAB_SPEEDS:
        name = f"{slab_speed:.0f}"
        errors = {}
        for spacing in (SPACING, COARSE_FACTOR * SPACING):
            grid = _grid(spacing)
            top = (round(SLAB_TOP / spacing) - 0.5) * spacing
            thickness = round(thickness_nominal / spacing) * spacing
            medium = slab_volume(
                grid,
                Material(soft.sound_speed, soft.density),
                Material(slab_speed, rho_bone),
                top,
                thickness,
                alpha_power=1.1,
            )
            rays = trace_bent_rays3d(
                medium, volume_maps(medium, cfg.layer_normal_scale), SOURCES, TARGETS, cfg
            )
            speeds = (soft.sound_speed, slab_speed, soft.sound_speed)
            densities = (soft.density, rho_bone, soft.density)
            error = np.empty((SOURCES.shape[0], TARGETS.shape[0]))
            counted = np.empty(error.shape, dtype=bool)
            for s, source in enumerate(SOURCES):
                for t, target in enumerate(TARGETS):
                    depths = (top, thickness, target[2] - top - thickness)
                    reference, from_grazing = _layered_amplitude(
                        source, target, depths, speeds, densities
                    )
                    error[s, t] = 20.0 * np.log10(rays.amplitude[s, t] / reference)
                    counted[s, t] = from_grazing >= MIN_FROM_GRAZING_DEG
            errors[spacing] = (error, counted)
        fine, counted = errors[SPACING]
        coarse, _ = errors[COARSE_FACTOR * SPACING]
        case_worst = float(np.max(np.abs(fine[counted])))
        worst = max(worst, case_worst)
        values[f"max_abs_error_db_{name}"] = case_worst
        values[f"rms_error_db_{name}"] = float(np.sqrt(np.mean(fine[counted] ** 2)))
        values[f"max_abs_error_db_coarse_grid_{name}"] = float(np.max(np.abs(coarse[counted])))
        values[f"pairs_counted_{name}"] = int(counted.sum())
    values["max_error_db"] = worst
    report(EVAL_ID, values, passed=worst < MAX_ERROR_DB)
