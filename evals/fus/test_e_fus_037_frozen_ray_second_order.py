"""E-FUS-037: travel times along frozen rays are exact to first order in the slowness change.

The skull-speed refinement (D-035) integrates a changed slowness along rays traced in the
medium before the change (`fus.backends.frozen_ray3d`), and updates the rays only now and
then. Fermat's principle says the travel time is stationary with respect to the path, so the
error this makes is second order in the change, and positive: the rays of the changed medium
are its fastest paths, so any other path, the frozen one included, is slower.

Set-up: soft tissue (`MaterialParams.grey`, 1560 m/s) and a 6.5 mm slab at 2500 m/s tilted
by 15 degrees about the y axis (the slab of E-FUS-036), on a 0.5 mm grid; a 4 x 4 array at
2 mm pitch and 16 targets 20 to 24 mm deep. The change is a speed pattern inside the slab
like the skull's hidden speed (`hidden_c`: RMS 260 m/s, correlation length 3 mm),
`eps * 368 m/s * sin(2 pi x / 6 mm + 0.7) * cos(2 pi y / 6 mm)` (RMS 184 eps m/s), for eps =
0.1, 0.2 and 0.4. Rays are frozen in the slab without the change; the reference is the
production travel time of the changed medium, traced through its own eikonal field.
Counted: pairs whose straight line meets the slab within 30 degrees of its normal (the
critical angle is 38.6 degrees).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.fus.backends.config import BentRayConfig
from neurosim.fus.backends.frozen_ray3d import freeze_rays, travel_times
from neurosim.fus.backends.phantoms import Material, slab_volume
from neurosim.fus.types import MatrixTransducer
from neurosim.head.materials import MaterialParams

EVAL_ID = "E-FUS-037"
GRID = Grid3D((33, 33, 57), 0.5e-3, (-8.0e-3, -8.0e-3, 0.0))
ARRAY = MatrixTransducer(n_x=4, n_y=4, pitch=2.0e-3, element_size=1.5e-3,
                         center_frequency=2.0e6, fractional_bandwidth=0.6)
ROI = Grid3D((4, 4, 3), 2.0e-3, (-3.0e-3, -3.0e-3, 20.0e-3))
SLAB_TOP = 6.0e-3  # [m], along the normal
SLAB_THICKNESS = 6.5e-3  # [m]
SLAB_SPEED = 2500.0  # [m/s]
TILT_DEG = 15.0
NORMAL = (-float(np.sin(np.radians(TILT_DEG))), 0.0, float(np.cos(np.radians(TILT_DEG))))
PATTERN_PEAK = 368.0  # [m/s]; RMS of the pattern = peak / 2 = 184 m/s
PATTERN_PERIOD = 6.0e-3  # [m]
AMPLITUDES = (0.1, 0.2, 0.4)
MAX_ANGLE_DEG = 30.0
EXPONENT_RANGE = (1.6, 2.4)


def _media(eps: float):
    soft = MaterialParams().grey
    base = slab_volume(GRID, Material(soft.sound_speed, soft.density),
                       Material(SLAB_SPEED, soft.density), SLAB_TOP, SLAB_THICKNESS,
                       alpha_power=1.1, normal=NORMAL)
    x, y, _ = np.moveaxis(GRID.coords(), -1, 0)
    pattern = (PATTERN_PEAK * np.sin(2 * np.pi * x / PATTERN_PERIOD + 0.7)
               * np.cos(2 * np.pi * y / PATTERN_PERIOD))
    in_slab = base.sound_speed == np.float32(SLAB_SPEED)
    speed = base.sound_speed + eps * np.where(in_slab, pattern, 0.0)
    return base, dataclasses.replace(base, sound_speed=speed.astype(np.float32))


@eval_case(
    id=EVAL_ID,
    claim=(
        "the travel time of the 3D bent-ray model along rays frozen in one medium differs from "
        "the travel time re-traced in a changed medium by a positive amount of second order in "
        "the change (a hidden-speed-like pattern inside a tilted bone-like slab)"
    ),
    reference=(
        "Fermat's principle: the travel time is stationary with respect to the path, so the "
        "first-order change of travel time is the slowness change integrated along the "
        "unperturbed ray, and the true ray is the fastest path"
    ),
    metric=(
        "exponent p of the least-squares fit RMS(frozen - re-traced) ~ eps^p over eps = 0.1, "
        "0.2, 0.4 (counted pairs), and the smallest mean of (frozen - re-traced) over eps [s]"
    ),
    threshold=(
        "1.6 <= p <= 2.4 and every mean > 0 (fixed in advance: p = 2 for exact rays; the "
        "traced rays are not exact least-time paths (E-FUS-036 allows lambda/14), which adds a "
        "first-order part, and at eps = 0.4 the third-order terms are not negligible (between "
        "half and full hidden_c the measured exponent was 1.3, docs/PLAN-skull-speed.md); "
        "0.4 either way separates second order from first (p = 1) and third (p = 3))"
    ),
)
def test_e_fus_037_frozen_ray_second_order() -> None:
    cfg = BentRayConfig()
    base, _ = _media(0.0)
    rays, _ = freeze_rays(base, ARRAY, ROI, cfg)
    chord = rays.points[None, :, :] - rays.sources[:, None, :]
    cosine = chord @ np.asarray(NORMAL) / np.linalg.norm(chord, axis=-1)
    counted = cosine > np.cos(np.radians(MAX_ANGLE_DEG))
    rms, means = [], []
    for eps in AMPLITUDES:
        _, changed = _media(eps)
        slowness = 1.0 / changed.sound_speed.astype(np.float64)
        own_rays, _ = freeze_rays(changed, ARRAY, ROI, cfg)
        difference = (travel_times(rays, slowness) - travel_times(own_rays, slowness))[counted]
        rms.append(float(np.sqrt(np.mean(difference**2))))
        means.append(float(np.mean(difference)))
    exponent = float(np.polyfit(np.log(AMPLITUDES), np.log(rms), 1)[0])
    values = {"exponent": exponent, "min_mean_s": min(means), "pairs": int(counted.sum())}
    values.update({f"rms_s_eps{eps}": r for eps, r in zip(AMPLITUDES, rms)})
    values.update({f"mean_s_eps{eps}": m for eps, m in zip(AMPLITUDES, means)})
    passed = EXPONENT_RANGE[0] <= exponent <= EXPONENT_RANGE[1] and min(means) > 0.0
    report(EVAL_ID, values, passed=passed)
