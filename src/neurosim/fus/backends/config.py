"""Typed settings of the Green's-bank backends (docs/ARCHITECTURE.md, section 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from neurosim.common.config import field

_MEBIBYTE = 1024**2


@dataclass(frozen=True)
class RayConfig:
    """Settings of the straight-ray backend."""

    step_fraction: float = field(
        1.0,
        gt=0.0,
        le=1.0,
        doc="Upper bound on the ray sampling step, as a fraction of the medium grid spacing dx "
        "[dimensionless]. Per interface crossed, the travel-time error of the midpoint rule on "
        "the bilinear slowness map is at most step^2 / (8 dx) times the slowness jump, i.e. "
        "dx / 8 of path at 1.0 (about 3 ns for bone in soft tissue at dx = 0.08 mm). Modelling "
        "choice: 1.0 keeps a 128-element bank at tens of seconds.",
    )
    max_chunk_bytes: int = field(
        128 * _MEBIBYTE,
        gt=0,
        doc="Memory budget for the ray sample coordinates of one chunk of rays [bytes]. "
        "Numerical setting, no effect on the result.",
    )
    seconds_per_sample: float = field(
        2.5e-7,
        gt=0.0,
        doc="Run-time model: seconds per ray sample (three medium lookups) on one core. "
        "Measured on the 2-core development machine.",
    )
    seconds_per_bank_value: float = field(
        1.0e-7,
        gt=0.0,
        doc="Run-time model: seconds per bank value (one complex exponential) on one core. "
        "Measured on the 2-core development machine.",
    )


@dataclass(frozen=True)
class BentRayConfig:
    """Settings of the bent-ray (eikonal) backend."""

    step_fraction: float = field(
        1.0,
        gt=0.0,
        le=1.0,
        doc="Step of the traced rays, as a fraction of the medium grid spacing dx "
        "[dimensionless]. The integrals use the midpoint rule on the same bilinear maps as "
        "the `ray` backend, with the same error bound per interface (dx / 8 of path times the "
        "slowness jump at 1.0). Modelling choice, as `RayConfig.step_fraction`.",
    )
    sweep_tolerance: float = field(
        1.0e-6,
        gt=0.0,
        lt=1.0,
        doc="Smallest decrease of a node's travel time that the eikonal sweeps count as an "
        "update, as a fraction of the time to cross one grid cell at the highest sound speed "
        "[dimensionless]. The sweeps stop when four in a row make no update. Over a path of N "
        "cells the result is within N times this of the scheme's fixed point: 3e-11 s over "
        "1000 cells of 0.1 mm at 3500 m/s. Numerical setting.",
    )
    max_sweeps: int = field(
        120,
        ge=4,
        doc="Upper bound on the eikonal line sweeps of one batch of elements; reaching it "
        "raises an error. A plane through the default head needs 21 (measured, seed 0) and a "
        "flat slab 13; each sweep settles the rays within 45 degrees of its direction, so "
        "media with strongly winding first-arrival paths need more. The 3D solver "
        "(`eikonal3d.py`) counts plane sweeps per element against the same bound; a flat slab "
        "takes 19 (E-FUS-028). Numerical setting.",
    )
    layer_normal_scale: float = field(
        1.0e-3,
        gt=0.0,
        doc="Scale over which the orientation of the slowness gradients is averaged to give "
        "the local normal of the layering, against which the angles of incidence are measured "
        "(the integration scale of a structure tensor) [m]. Assumed, to verify: 1 mm is well "
        "below the thickness and the radius of curvature of the skull, and ten cells of the "
        "0.1 mm production grid, so the pixel staircase and the texture inside the bone "
        "average out against the scalp-bone and bone-brain surfaces.",
    )
    interface_contrast: float = field(
        0.1,
        gt=0.0,
        doc="Relative sound-speed step between two successive ray samples at and above which "
        "the step is a refracting interface whose transmission coefficient takes the angle of "
        "refraction from Snell's law in full; below it the angle enters with a weight that "
        "falls smoothly to 0, leaving the normal-incidence coefficient [dimensionless]. "
        "Assumed, to verify: 0.1 keeps the water-scalp (0.09), scalp-bone (0.7) and bone-brain "
        "(0.9) surfaces of the head model and excludes the gradual variation inside the bone "
        "(at most about 0.03 per 0.1 mm sample), which does not follow the layering.",
    )
    grazing_taper_deg: float = field(
        10.0,
        gt=0.0,
        le=90.0,
        doc="Width of the taper that takes the amplitude to zero as the refracted ray "
        "approaches grazing along the layers, i.e. towards and beyond the critical angle "
        "[degrees of the angle between ray and layering]: the amplitude is untouched while "
        "the ray stays further than this from grazing everywhere, and zero at grazing. "
        "Assumed, to verify: 10 degrees covers the scatter of the numerical ray directions "
        "(a 1 to 2 % error of the slowness component along the layers is 8 to 11 degrees at "
        "grazing), and through a 6.5 mm slab at 2500 m/s the ray amplitude 10 degrees from "
        "grazing is already below a tenth of its normal-incidence value.",
    )
    max_batch_bytes: int = field(
        256 * _MEBIBYTE,
        gt=0,
        doc="Memory budget for the fields and rays of the elements solved together [bytes]. "
        "In 3D (`bent_ray3d.py`) it covers the eikonal fields of a batch, 16 bytes per grid "
        "node and element, and the 3D eikonal runs one element per thread, so a batch smaller "
        "than the thread count leaves cores idle. Numerical setting, no effect on the result.",
    )
    seconds_per_node_solve: float = field(
        6.5e-7,
        gt=0.0,
        doc="Run-time model: seconds per grid node and element for the eikonal solve (about 20 "
        "line sweeps) on one core. Measured on the 2-core development machine for a 0.1 mm "
        "plane through the default head (seed 0), 21 elements per batch.",
    )
    seconds_per_sample: float = field(
        3.5e-7,
        gt=0.0,
        doc="Run-time model: seconds per ray sample (direction, integrands and interface "
        "coefficient) on one core. Measured on the 2-core development machine.",
    )
    seconds_per_bank_value: float = field(
        1.0e-7,
        gt=0.0,
        doc="Run-time model: seconds per bank value (one complex exponential) on one core. "
        "Measured on the 2-core development machine.",
    )


@dataclass(frozen=True)
class KWaveConfig:
    """Settings of the full-wave backend (k-wave-python, pure-Python k-space solver)."""

    min_points_per_wavelength: float = field(
        3.0,
        ge=2.0,
        doc="Smallest allowed number of grid points per wavelength at the top frequency and the "
        "slowest sound speed; a coarser medium grid is refused. 3 gives < 1 % error in the "
        "transmission coefficient of a sound-speed step (Treeby, Jaros, Rendell & Cox 2012, "
        "J. Acoust. Soc. Am. 131(6):4324-4336, sec. V B); 2 is the Nyquist limit.",
    )
    cfl: float = field(
        0.1,
        gt=0.0,
        lt=0.45,
        doc="Courant number c_max dt / dx [dimensionless]. Upper bound: the 2D pseudospectral "
        "stability limit 2 / (pi sqrt(2)) = 0.45 used by k-Wave's own check. Default 0.1 is "
        "assumed, to verify: k-Wave's default is 0.3, but the phase error of the k-space "
        "scheme in soft tissue next to bone grows with cfl^2 (see `phase_error_estimate`).",
    )
    pml_size: int = field(
        20,
        ge=4,
        doc="Smallest thickness of the perfectly matched layer [grid points]; the layer is "
        "placed outside the medium grid and may be thickened by up to `pml_search` points "
        "per axis to give FFT-friendly sizes. Every grid axis must be longer than twice this. "
        "20 is k-Wave's default.",
    )
    pml_search: int = field(
        12,
        ge=1,
        doc="Extra layer thickness that may be added to make the grid sizes FFT-friendly "
        "[grid points]. Numerical setting.",
    )
    pml_alpha: float = field(
        2.0,
        gt=0.0,
        doc="Absorption of the perfectly matched layer [Np per grid point]. k-Wave's default.",
    )
    device: Literal["cpu", "gpu"] = field(
        "cpu",
        doc="Where the k-Wave solver runs: 'cpu' (numpy) or 'gpu' (CuPy, which must be "
        "installed; e.g. on the Adroit GPU nodes). Numerical setting: the two agree to the "
        "round-off of `dtype`.",
    )
    dtype: Literal["float32", "float64"] = field(
        "float64",
        doc="Precision of the solver fields. float32 halves the memory; float64 is the "
        "accuracy reference.",
    )
    reverberation_tail: float = field(
        20.0e-6,
        ge=0.0,
        doc="Simulated time after the direct arrival at the farthest ROI point [s], so that "
        "reverberation inside the skull has decayed. 20 us is 4 to 5 round trips of a 6 mm "
        "bone layer at 2800 m/s (4.3 us each), each of which leaves about 0.3 of the amplitude "
        "for a bone-like impedance step; assumed, to verify against `meta['tail_level_db']`.",
    )
    pulse_edge_level_db: float = field(
        6.0,
        gt=0.0,
        doc="Level of the drive-pulse amplitude spectrum at the lowest and highest requested "
        "frequency, below its peak [dB]. The pulse cancels in the bank; modelling choice.",
    )
    pulse_max_cycles: float = field(
        2.0,
        gt=0.0,
        doc="Upper bound on the Gaussian envelope standard deviation of the drive pulse "
        "[carrier periods], which keeps the pulse short for a narrow frequency list. "
        "Modelling choice.",
    )
    min_reference_level_db: float = field(
        -40.0,
        lt=0.0,
        doc="Lowest allowed reference pressure spectrum at any used point, relative to the "
        "strongest point at the same frequency [dB]; below it the ratio G_medium / G_ref is "
        "refused. Assumed, to verify: set near the level of boundary-layer reflections.",
    )
    max_tail_level_db: float = field(
        -40.0,
        lt=0.0,
        doc="A warning is logged when the pressure in the last 5 % of a recording exceeds this "
        "level relative to the recording's peak [dB] (reverberation tail too short). Assumed.",
    )
    reference_margin: int = field(
        16,
        ge=0,
        doc="Grid points between the outermost source or sensor column and the absorbing "
        "layer in the reference simulation [grid points]. Numerical setting.",
    )
    max_recording_bytes: int = field(
        1024 * _MEBIBYTE,
        gt=0,
        doc="Memory budget for the recorded time series of one simulation [bytes]. The "
        "reference recording is split over several simulations to respect it.",
    )
    model_dispersion: bool = field(
        False,
        doc="Include the dispersion term of k-Wave's power-law absorption. Default False: the "
        "sound_speed map is the phase speed in the imaging band, whereas the dispersion term "
        "takes it as the low-frequency limit and adds 2 alpha0 c0^y tan(pi y / 2) k^(y-1) on "
        "top. For a bone-like slab (2800 m/s, 8 dB/(cm MHz^y)) simulated at 0.5 MHz the phase "
        "speed then comes out 21 % above the map for y = 1.1 (E-FUS-008), and the loss 2 to "
        "6 % below alpha0 f^y for y = 1.5 (E-FUS-003). Without the term the phase speed stays "
        "on the map and the loss follows the power law to about 1 %, at the price of a "
        "non-causal medium. True is refused when alpha_power is within 0.05 of 1, where the "
        "term is singular.",
    )
    kspace_reference_speed: Optional[float] = field(
        None,
        doc="Sound speed of the k-space correction [m/s]; None = k-Wave's default, the "
        "largest speed of the grid. The scheme is exact at this speed and its phase error "
        "grows with the ratio of it to the local speed, so in a head whose skull reaches "
        "3400 m/s the default makes the soft tissue the worst-modelled part (at CFL 0.3 and "
        "3 points per wavelength, about 1 % of phase speed at the top frequency; "
        "`fullwave_plan.phase_error_bound`). Set to the soft-tissue speed it moves the error "
        "to the thin skull. Below the largest speed the scheme is stable only for small "
        "enough time steps; `fullwave_solver.simulate` refuses a step beyond k-Wave's own "
        "limit (`kwave.utils.checks.check_stability`). E-FUS-039 checks it.",
    )
    n_workers: int = field(
        1,
        ge=1,
        doc="Number of worker processes; one simulation per array element is distributed "
        "over them.",
    )
    seconds_per_point_step: float = field(
        1.6e-8,
        gt=0.0,
        doc="Run-time model: seconds per grid point per time step per log2(grid points) on one "
        "core, float64, lossless medium. Measured on the 2-core development machine: 0.17 s per "
        "step at 547 000 points (1.6e-8); smaller grids are faster per point (1.0e-8 at 80 000).",
    )


@dataclass(frozen=True)
class BackendConfig:
    """Which backend computes the Green's bank, and its settings."""

    backend: Literal["analytic", "ray", "bent_ray", "kwave"] = field(
        "ray", doc="Backend name (docs/ARCHITECTURE.md, section 5)."
    )
    ray: RayConfig = field(default_factory=RayConfig, doc="Settings of the `ray` backend.")
    bent_ray: BentRayConfig = field(
        default_factory=BentRayConfig, doc="Settings of the `bent_ray` backend."
    )
    kwave: KWaveConfig = field(
        default_factory=KWaveConfig, doc="Settings of the `kwave` backend."
    )
