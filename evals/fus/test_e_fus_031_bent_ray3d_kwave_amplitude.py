"""E-FUS-031: 3D bent-ray amplitude against the first arrival of a 3D full-wave solution.

The only check of the 3D ray amplitudes (`fus.backends.bent_ray3d`: point-source spreading in
locally plane layers, D-026; interface transmission with the angle of incidence; the grazing
window) that does not share the ray model's approximations: E-FUS-030 checks the same
amplitudes against layered-medium ray theory, which makes the same high-frequency and
plane-layer assumptions. This is the 3D counterpart of E-FUS-025.

Media, on one 0.3 mm grid, lossless: water (`C_REF`, `RHO_WATER`) with a bone-like slab
(2500 m/s, 1900 kg/m^3, 12 mm thick, as E-FUS-025), flat with its top face 10 mm below the
array plane, and tilted by 10 degrees about the y axis (normal in the x-z plane, top face 10
mm from the origin along the normal), so that the refraction is not symmetric about the
probe axis and depends on the azimuth. 10 degrees keeps the tilted slab clear of the array
plane across the grid (at x = +39 mm its top face is 3.3 mm deep).

Geometry. One target at (0, 0, 30) mm; "elements" are points on the array plane (z = 0) at
lateral offsets 0 to 36 mm in steps of 3 mm, along the azimuths 0 and 45 degrees for the flat
slab (the flat slab's amplitudes should not depend on the azimuth) and 0, 90, 180 and 270
degrees for the tilted slab. Straight-line angles from the axis reach 50 degrees.

Full-wave reference, by reciprocity: k-Wave (`fus.backends.fullwave_solver.simulate`) with an
additive pressure source at the target, driven by the backend's Gaussian pulse
(`spectra.gaussian_pulse`) and recorded at every element point; one run per slab and one in
water with the same grid, source and sensors. `B_kwave(f) = P_slab(f) / P_water(f)` (spectra
by `spectra.spectra_at`) cancels the pulse, the source scaling and the solver's dispersion,
and is the bank value of a point element. Its first-arrival amplitude is taken from the pulse
compressed over 0.25 to 0.75 MHz with Hann weights, as in E-FUS-025: the largest
`|sum_f w B(f) exp(-i 2 pi f tau)| / sum_f w` within 1.5 us of the bent-ray delay residual.

Bent-ray value: `|B| = W S T` of `trace_bent_rays3d` on the same voxelised medium, from each
element point to the target (lossless, so frequency-independent).

Counted pairs: those the backend does not taper as grazing (W >= 1/2), as for the curved slab
of E-FUS-025; the count and the largest straight-line angle are reported.

Cost: three 3D runs of about 1.4e7 padded grid points and about 1 400 steps at CFL 0.3. On
one GPU (k-Wave's Python solver with CuPy) minutes; on a CPU about an hour (ROADMAP next steps
item 2, measured 0.2 s per step on 2e6 points). The device is chosen automatically and
reported; it does not change the result beyond round-off.
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np

from neurosim.common.constants import C_REF, RHO_WATER
from neurosim.common.evalkit import eval_case, report
from neurosim.common.grid import Grid3D
from neurosim.common.units import np_to_db
from neurosim.fus.backends.bent_ray3d import trace_bent_rays3d, volume_maps
from neurosim.fus.backends.config import BentRayConfig, KWaveConfig
from neurosim.fus.backends.fullwave_solver import pml_sizes, simulate
from neurosim.fus.backends.phantoms import Material, slab_volume
from neurosim.fus.backends.spectra import gaussian_pulse, spectra_at
from neurosim.head.types import VolumeMedium

EVAL_ID = "E-FUS-031"
SPACING = 0.3e-3  # medium grid spacing [m]
FREQS = np.linspace(0.25e6, 0.75e6, 21)  # [Hz]; 25 kHz steps give a 40 us unambiguous range
WATER = Material(sound_speed=C_REF, density=RHO_WATER)
BONE = Material(sound_speed=2500.0, density=1900.0)  # bone-like, lossless (as E-FUS-025)
SLAB_TOP = 10.0e-3  # distance of the top face along the slab normal [m]
SLAB_THICKNESS = 12.0e-3  # [m]
TILT_DEG = 10.0  # tilt of the second slab about the y axis [degrees]
TARGET = np.array([0.0, 0.0, 30.0e-3])  # [m], on a grid node
OFFSET_STEP = 3.0e-3  # radial step of the element points [m], 10 grid cells
MAX_OFFSET = 36.0e-3  # [m]
AZIMUTHS_DEG = {"flat": (0.0, 45.0), "tilted": (0.0, 90.0, 180.0, 270.0)}
GRID_MARGIN = 3.0e-3  # medium kept beyond the outermost element and below the target [m]
DELAY_SEARCH = 1.5e-6  # half-width of the window searched for the k-Wave first arrival [s]
DELAY_STEP = 5.0e-9  # resolution of that search [s]
TAIL = 8.0e-6  # recording kept after the latest straight-line arrival plus the pulse [s]
MAX_AMPLITUDE_ERROR_DB = 2.0
KWAVE = KWaveConfig(cfl=0.3, dtype="float32")


def _device() -> str:
    """'gpu' when CuPy and a CUDA device are available, else 'cpu'."""
    try:
        import cupy  # noqa: PLC0415 - optional, only on GPU machines

        return "gpu" if cupy.cuda.runtime.getDeviceCount() > 0 else "cpu"
    except Exception:  # noqa: BLE001 - any CuPy or driver failure means no usable GPU
        return "cpu"


def _grid() -> Grid3D:
    """The 0.3 mm grid: x and y symmetric, z from the array plane to below the target."""
    half = round((MAX_OFFSET + GRID_MARGIN) / SPACING)
    n_depth = round((TARGET[2] + GRID_MARGIN) / SPACING) + 1
    return Grid3D((2 * half + 1, 2 * half + 1, n_depth), SPACING, (-half * SPACING,) * 2 + (0.0,))


def _elements(azimuths_deg: tuple[float, ...]) -> np.ndarray:
    """Element points on the array plane, snapped to grid nodes [m], shape (n, 3)."""
    radii = np.arange(0.0, MAX_OFFSET + 0.5 * OFFSET_STEP, OFFSET_STEP)
    points = {(0.0, 0.0)}
    for azimuth in np.deg2rad(azimuths_deg):
        for radius in radii[1:]:
            x = round(radius * math.cos(azimuth) / SPACING) * SPACING
            y = round(radius * math.sin(azimuth) / SPACING) * SPACING
            points.add((x, y))
    xy = np.array(sorted(points))
    return np.column_stack((xy, np.zeros(len(xy))))


def _medium(grid: Grid3D, tilt_deg: float) -> VolumeMedium:
    tilt = math.radians(tilt_deg)
    normal = (math.sin(tilt), 0.0, math.cos(tilt))
    return slab_volume(grid, WATER, BONE, SLAB_TOP, SLAB_THICKNESS, alpha_power=1.5, normal=normal)


def _water(grid: Grid3D) -> VolumeMedium:
    """The reference medium: water everywhere (a slab of zero thickness)."""
    return slab_volume(grid, WATER, WATER, SLAB_TOP, 0.0, alpha_power=1.5)


def _index(grid: Grid3D, points: np.ndarray) -> np.ndarray:
    """Grid indices of points that lie on nodes, shape (n, 3)."""
    index = np.rint((points - np.asarray(grid.origin)) / grid.spacing).astype(int)
    if not np.allclose(np.asarray(grid.origin) + index * grid.spacing, points, atol=1e-9):
        raise ValueError("every element and the target must lie on a grid node")
    return index


def _kwave_spectra(medium: VolumeMedium, elements: np.ndarray, device: str) -> np.ndarray:
    """Spectra at the element points of a pulse sent from the target, (nf, n_elements)."""
    grid = medium.grid
    fastest = float(medium.sound_speed.max())
    dt = KWAVE.cfl * SPACING / fastest
    pulse = gaussian_pulse(FREQS, dt, KWAVE.pulse_edge_level_db, KWAVE.pulse_max_cycles)
    longest = float(np.linalg.norm(elements - TARGET, axis=1).max()) / C_REF
    n_steps = math.ceil((longest + pulse.size * dt + TAIL) / dt)
    source = np.zeros(grid.shape, dtype=bool)
    source[tuple(_index(grid, TARGET[None])[0])] = True
    sensor = np.zeros(grid.shape, dtype=bool)
    sensor_index = _index(grid, elements)
    sensor[tuple(sensor_index.T)] = True
    recording = simulate(
        sound_speed=medium.sound_speed,
        density=medium.density,
        attenuation=np.zeros(grid.shape, dtype=np.float32),
        alpha_power=medium.alpha_power,
        spacing=SPACING,
        dt=dt,
        n_steps=n_steps,
        source_mask=source,
        source_signals=pulse[None, :],
        sensor_mask=sensor,
        pml=pml_sizes(grid.shape, KWAVE),
        cfg=dataclasses.replace(KWAVE, device=device),
    )
    # Rows come in C order of the mask; put them back in the order of `elements`.
    order = np.argsort(np.ravel_multi_index(tuple(sensor_index.T), grid.shape))
    spectra = np.empty((FREQS.size, len(elements)), dtype=np.complex128)
    spectra[:, order] = spectra_at(np.asarray(recording, dtype=np.float64), dt, FREQS)
    return spectra


def _first_arrival_amplitude(bank: np.ndarray, expected_delay: np.ndarray) -> np.ndarray:
    """Amplitude of the first arrival of bank values B (nf, n) near the given delays [s]."""
    weights = np.hanning(FREQS.size + 2)[1:-1]
    weights /= weights.sum()
    offsets = np.arange(-DELAY_SEARCH, DELAY_SEARCH + 0.5 * DELAY_STEP, DELAY_STEP)
    searched = expected_delay[None, :] + offsets[:, None]
    shifted = bank[:, None, :] * np.exp(-2.0j * np.pi * FREQS[:, None, None] * searched[None])
    return np.abs(np.tensordot(weights, shifted, axes=(0, 0))).max(axis=0)


def _case(tilt_deg: float, water: np.ndarray, elements: np.ndarray, device: str) -> dict:
    """First-arrival amplitudes of k-Wave and bent-ray for one slab, per element."""
    medium = _medium(_grid(), tilt_deg)
    started = time.time()
    bank = _kwave_spectra(medium, elements, device) / water
    seconds = time.time() - started
    cfg = BentRayConfig()
    rays = trace_bent_rays3d(
        medium, volume_maps(medium, cfg.layer_normal_scale), elements, TARGET[None], cfg
    )
    residual = (rays.travel_time - rays.path_length / C_REF)[:, 0]
    offset = np.linalg.norm(elements[:, :2], axis=1)
    return {
        "kwave": _first_arrival_amplitude(bank, residual),
        "bent_ray": rays.amplitude[:, 0],
        "window": rays.window[:, 0],
        "angle_deg": np.rad2deg(np.arctan2(offset, TARGET[2])),
        "kwave_seconds": seconds,
    }


def _decibels(ratio: np.ndarray) -> np.ndarray:
    return np_to_db(np.log(ratio))


@eval_case(
    id=EVAL_ID,
    claim=(
        "through a bone-like slab (2500 m/s, 1900 kg/m^3, 12 mm; flat, and tilted by 10 "
        "degrees) the amplitude of the 3D bent-ray model equals the amplitude of the first "
        "arrival of a 3D full-wave solution for every element-target pair the model does "
        "not taper as grazing, at element-to-target angles from 0 to 50 degrees and over "
        "several azimuths"
    ),
    reference=(
        "3D full-wave solution (k-Wave, reciprocal: source at the target, sensors at the "
        "element points) of the same voxelised medium on the same 0.3 mm grid, 0.25 to "
        "0.75 MHz, divided by the same run in water; first-arrival amplitude from the pulse "
        "compressed over the band (as E-FUS-025)"
    ),
    metric=(
        "max over the counted pairs of both slabs of "
        "|20 log10(|B_bent_ray| / first-arrival amplitude of B_kwave)| [dB]"
    ),
    threshold=(
        "< 2 dB (fixed in advance, as E-FUS-025 for the same slab material, band and grid: "
        "ray theory at 0.5 MHz (wavelength 3 mm), where the first Fresnel zone smooths the fall "
        "of the transmission towards the critical angle; locally plane layers; the 5 % that "
        "E-FUS-004 allows the k-Wave amplitude; leakage of the slab's internal echo into the "
        "compressed first arrival. The 3D point-source spreading of D-026 adds no allowance: "
        "against layered-medium ray theory E-FUS-030 bounds it well below 1 dB)"
    ),
)
def test_e_fus_031_bent_ray3d_kwave_amplitude() -> None:
    device = _device()
    grid = _grid()
    elements = {name: _elements(azimuths) for name, azimuths in AZIMUTHS_DEG.items()}
    every = np.unique(np.concatenate(list(elements.values())), axis=0)
    started = time.time()
    water_every = _kwave_spectra(_water(grid), every, device)
    water_seconds = time.time() - started
    lookup = {tuple(np.round(p, 9)): i for i, p in enumerate(every)}

    values: dict[str, float] = {"water_kwave_seconds": water_seconds}
    worst = 0.0
    for name, tilt in (("flat", 0.0), ("tilted", TILT_DEG)):
        rows = [lookup[tuple(np.round(p, 9))] for p in elements[name]]
        result = _case(tilt, water_every[:, rows], elements[name], device)
        counted = result["window"] >= 0.5
        error_db = _decibels(result["bent_ray"][counted] / result["kwave"][counted])
        worst = max(worst, float(np.abs(error_db).max()))
        values.update(
            {
                f"{name}_pairs": float(counted.size),
                f"{name}_pairs_counted": float(counted.sum()),
                f"{name}_max_straight_angle_deg": float(result["angle_deg"][counted].max()),
                f"{name}_max_abs_error_db": float(np.abs(error_db).max()),
                f"{name}_rms_error_db": float(np.sqrt(np.mean(error_db**2))),
                f"{name}_mean_error_db": float(np.mean(error_db)),
                f"{name}_kwave_seconds": result["kwave_seconds"],
            }
        )
    values.update(
        {
            "max_abs_error_db": worst,
            "grid_points": float(np.prod(grid.shape)),
            "gpu": float(device == "gpu"),
        }
    )
    report(
        EVAL_ID,
        values,
        passed=worst < MAX_AMPLITUDE_ERROR_DB,
        note=f"k-Wave ran on the {device}; seconds are wall time per run",
    )
