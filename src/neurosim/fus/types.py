"""Contract types for the fUS model (see docs/ARCHITECTURE.md, section 5).

`GreensBank` (2D) and `RayBank` (3D, ROADMAP D-024) are the only interfaces between
the solver backends and the imaging chain. Change these types only together with
docs/ARCHITECTURE.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

from neurosim.common.grid import Grid2D, Grid3D, sample_plane_map
from neurosim.common.units import db_cm_mhz_to_np_m


@dataclass(frozen=True)
class Transducer:
    """Linear array at depth z = 0, centred on x = 0, elements along +x.

    Attributes:
        n_elements: number of elements.
        pitch: centre-to-centre element spacing [m].
        element_width: active width of one element [m].
        center_frequency: pulse centre frequency [Hz].
        fractional_bandwidth: -6 dB two-way bandwidth as a fraction of the centre frequency.
    """

    n_elements: int
    pitch: float
    element_width: float
    center_frequency: float
    fractional_bandwidth: float

    def element_x(self) -> np.ndarray:
        """Lateral positions of the element centres [m], shape (n_elements,)."""
        return _centred_positions(self.n_elements, self.pitch)

    def element_positions(self) -> np.ndarray:
        """Element centres (x, y, z) [m], float64, shape (n_elements, 3); y = z = 0."""
        positions = np.zeros((self.n_elements, 3))
        positions[:, 0] = self.element_x()
        return positions

    @property
    def aperture(self) -> float:
        """Total aperture width [m]."""
        return self.n_elements * self.pitch


def _centred_positions(n: int, pitch: float) -> np.ndarray:
    """Centres of `n` elements at `pitch` [m], symmetric about 0, float64, shape (n,)."""
    return (np.arange(n) - (n - 1) / 2.0) * pitch


@dataclass(frozen=True)
class MatrixTransducer:
    """Square-element matrix array in the plane z = 0, centred on the origin (ROADMAP D-024).

    Elements are numbered with x fastest: element ``e = iy * n_x + ix``.

    Attributes:
        n_x: elements along x (lateral).
        n_y: elements along y (elevation).
        pitch: centre-to-centre element spacing along both axes [m].
        element_size: active side length of one square element [m].
        center_frequency: pulse centre frequency [Hz].
        fractional_bandwidth: -6 dB two-way bandwidth as a fraction of the centre frequency.
    """

    n_x: int
    n_y: int
    pitch: float
    element_size: float
    center_frequency: float
    fractional_bandwidth: float

    def __post_init__(self) -> None:
        if self.n_x < 1 or self.n_y < 1:
            raise ValueError(f"need at least one element per axis, got {self.n_x} x {self.n_y}")
        if not 0.0 < self.element_size <= self.pitch:
            raise ValueError(
                f"element_size must be in (0, pitch = {self.pitch}], got {self.element_size}"
            )

    @property
    def n_elements(self) -> int:
        """Total number of elements."""
        return self.n_x * self.n_y

    @property
    def aperture(self) -> float:
        """Aperture width along x [m]."""
        return self.n_x * self.pitch

    @property
    def aperture_elevation(self) -> float:
        """Aperture width along y [m]."""
        return self.n_y * self.pitch

    def element_positions(self) -> np.ndarray:
        """Element centres (x, y, z) [m], float64, shape (n_elements, 3); z = 0."""
        y, x = np.meshgrid(
            _centred_positions(self.n_y, self.pitch),
            _centred_positions(self.n_x, self.pitch),
            indexing="ij",
        )
        return np.stack((x.ravel(), y.ravel(), np.zeros(self.n_elements)), axis=-1)


@dataclass(frozen=True)
class PlaneWaveSequence:
    """Plane-wave compounding sequence for one Doppler ensemble.

    A transmit is steered by a lateral tilt and, for a matrix array, an elevation tilt
    (ROADMAP D-024). Its unit direction is `(sin ax, sin ay, sqrt(1 - sin^2 ax - sin^2 ay))`;
    with no elevation tilts this is the 2D sequence.

    Attributes:
        angles_deg: lateral steering angles [degrees], one transmit per entry per frame.
        frame_rate: compounded frame rate [Hz].
        n_frames: compounded frames per power Doppler image (ensemble length).
        elevation_angles_deg: elevation steering angles [degrees], one per transmit, or
            empty for none (all 0).
    """

    angles_deg: tuple[float, ...]
    frame_rate: float
    n_frames: int
    elevation_angles_deg: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        n_elevation = len(self.elevation_angles_deg)
        if n_elevation not in (0, len(self.angles_deg)):
            raise ValueError(
                f"elevation_angles_deg has {n_elevation} entries; give none or one per "
                f"transmit ({len(self.angles_deg)})"
            )

    def directions(self) -> np.ndarray:
        """Unit propagation direction of every transmit, float64, shape (n_transmits, 3)."""
        lateral = np.sin(np.radians(np.asarray(self.angles_deg, dtype=np.float64)))
        elevation = (
            np.sin(np.radians(np.asarray(self.elevation_angles_deg, dtype=np.float64)))
            if self.elevation_angles_deg
            else np.zeros_like(lateral)
        )
        axial_squared = 1.0 - lateral**2 - elevation**2
        if np.any(axial_squared <= 0.0):
            raise ValueError("a transmit is steered to or beyond grazing")
        return np.stack((lateral, elevation, np.sqrt(axial_squared)), axis=-1)


@dataclass(frozen=True)
class Scatterers:
    """Point scatterers in the imaging plane.

    Attributes:
        xz: positions [m], float64, shape (n, 2), columns (x, z).
        amplitude: scattering amplitude (arbitrary linear units), shape (n,), real or complex.
    """

    xz: np.ndarray
    amplitude: np.ndarray


@dataclass(frozen=True)
class VolumeScatterers:
    """Point scatterers in a 3D probe frame (ROADMAP D-024).

    Attributes:
        xyz: positions [m], float64, shape (n, 3), columns (x, y, z).
        amplitude: scattering amplitude (arbitrary linear units), shape (n,), real or complex.
    """

    xyz: np.ndarray
    amplitude: np.ndarray


@dataclass(frozen=True)
class PhaseScreen:
    """Low-dimensional skull model: one delay and one amplitude per array element.

    Applied to a bank as `B * amplitude_e * exp(+i 2 pi f delay_e)`
    (`neurosim.fus.screen.apply_phase_screen`).

    Attributes:
        delays: extra one-way delay per element [s], float64, shape (n_elements,).
        amplitudes: one-way amplitude factor per element (dimensionless, > 0), shape (n_elements,).
    """

    delays: np.ndarray
    amplitudes: np.ndarray


@dataclass(frozen=True)
class GreensBank:
    """Everything one medium does to the sound field, relative to a homogeneous reference.

    `B[f, e, iz, ix] = G_medium(r, e, f) / G_ref(r, e, f)`: the one-way transfer
    function from array element `e` to ROI point `r = roi.points()[iz, ix]`,
    divided by that of the homogeneous lossless reference medium with sound speed
    `c_ref`. With the exp(-i w t) convention, an extra one-way delay `tau` and an
    amplitude factor `a` give `B = a * exp(+i w tau)`. By reciprocity the same `B`
    serves transmit and receive.

    Attributes:
        freqs: frequencies [Hz], float64, shape (nf,), ascending and uniformly spaced.
        roi: coarse grid the bank is stored on; it must cover every scatterer and pixel.
        B: complex64, shape (nf, n_elements, nz_roi, nx_roi).
        c_ref: sound speed of the reference medium [m/s].
        transducer: the array the bank was computed for.
        backend: name of the backend that produced it ("analytic", "ray", "bent_ray", "kwave").
        static_fmc: optional full-matrix response of the static medium (skull echoes) at
            the array, complex64, shape (nf, n_elements_tx, n_elements_rx), in units of
            pressure spectrum per unit source spectrum (same normalisation as G_medium).
        meta: free-form provenance (backend settings, grid size, run time).
    """

    freqs: np.ndarray
    roi: Grid2D
    B: np.ndarray
    c_ref: float
    transducer: Transducer
    backend: str
    static_fmc: Optional[np.ndarray] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected = (self.freqs.shape[0], self.transducer.n_elements, *self.roi.shape)
        if self.B.shape != expected:
            raise ValueError(f"B has shape {self.B.shape}, expected {expected}")

    @classmethod
    def homogeneous(
        cls, transducer: Transducer, roi: Grid2D, freqs: np.ndarray, c_ref: float
    ) -> "GreensBank":
        """Bank of the reference medium itself: B = 1 everywhere (the analytic backend)."""
        shape = (freqs.shape[0], transducer.n_elements, *roi.shape)
        return cls(
            freqs=np.asarray(freqs, dtype=np.float64),
            roi=roi,
            B=np.ones(shape, dtype=np.complex64),
            c_ref=c_ref,
            transducer=transducer,
            backend="analytic",
        )

    def interp(self, xz: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of B at arbitrary plane points.

        Args:
            xz: points [m], shape (..., 2), columns (x, z); must lie inside `roi`.

        Returns:
            complex64 array of shape (nf, n_elements, ...).
        """
        nf, ne = self.B.shape[:2]
        flat = self.B.reshape(nf * ne, *self.roi.shape)
        out = sample_plane_map(flat, self.roi, xz, order=1, fill=0.0)
        return out.reshape(nf, ne, *np.shape(xz)[:-1]).astype(np.complex64)


@dataclass(frozen=True)
class RayBank:
    """A 3D medium relative to the homogeneous reference, as ray parameters (ROADMAP D-024).

    Per element and ROI node it holds three frequency-independent values, from which the
    bank of transfer functions relative to the 3D reference Green's function
    (`fus.reference3d`) is rebuilt exactly at any frequency (`spectra`):

        B(f) = amplitude * exp(-a(f) * alpha0_path) * exp(+i 2 pi f delay_residual),

    with `a(f)` the absorption in Np/m per unit power-law prefactor at f (`common.units`).
    By reciprocity the same B serves transmit and receive.

    Attributes:
        roi: grid the parameters are stored on (probe frame), z > 0.
        delay_residual: travel time minus straight-line distance over `c_ref` [s], float32,
            shape (n_elements, nx, ny, nz).
        amplitude: frequency-independent amplitude [dimensionless], float32, same shape.
        alpha0_path: path integral of the absorption prefactor [dB/(cm MHz^y) * m], float32,
            same shape.
        alpha_power: power-law exponent y of the absorption [dimensionless].
        c_ref: sound speed of the reference medium [m/s].
        transducer: the matrix array the bank was computed for.
        backend: name of the backend that produced it ("analytic", "bent_ray").
        meta: free-form provenance (backend settings, grid size, diagnostics).
    """

    roi: Grid3D
    delay_residual: np.ndarray
    amplitude: np.ndarray
    alpha0_path: np.ndarray
    alpha_power: float
    c_ref: float
    transducer: MatrixTransducer
    backend: str
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected = (self.transducer.n_elements, *self.roi.shape)
        for name in ("delay_residual", "amplitude", "alpha0_path"):
            values = getattr(self, name)
            if values.shape != expected or values.dtype != np.float32:
                raise ValueError(
                    f"{name} must be float32 of shape {expected}, got {values.dtype} "
                    f"{values.shape}"
                )

    @classmethod
    def homogeneous(cls, transducer: MatrixTransducer, roi: Grid3D, c_ref: float) -> "RayBank":
        """Bank of the reference medium itself: zero residual, unit amplitude, no
        absorption, so B = 1 at every frequency (the analytic backend)."""
        shape = (transducer.n_elements, *roi.shape)
        zeros = np.zeros(shape, dtype=np.float32)
        return cls(
            roi=roi,
            delay_residual=zeros,
            amplitude=np.ones(shape, dtype=np.float32),
            alpha0_path=zeros.copy(),
            alpha_power=1.0,
            c_ref=c_ref,
            transducer=transducer,
            backend="analytic",
        )

    def delay_only(self) -> "RayBank":
        """The bank with its travel times and without its amplitudes: unit amplitude wherever
        the bank has any, 0 where it has none (pairs the model does not reach, such as rays
        beyond grazing), and no absorption, so `B(f)` is a unit phasor or 0. The 3D
        counterpart of `recon.skull_model.delay_only` (ROADMAP D-023, D-036)."""
        return replace(
            self,
            amplitude=(self.amplitude > 0.0).astype(np.float32),
            alpha0_path=np.zeros_like(self.alpha0_path),
            backend=f"{self.backend}_delay_only",
        )

    def spectra(self, freqs: np.ndarray, elements: np.ndarray | None = None) -> np.ndarray:
        """Rebuild B at the given frequencies (class docstring).

        Args:
            freqs: frequencies [Hz], shape (nf,).
            elements: indices of the elements to rebuild, shape (n,); None for all. The
                full bank of a 3D run does not fit in memory at once, so callers work in
                chunks of elements and frequencies.

        Returns:
            complex64 array of shape (nf, n, nx, ny, nz).
        """
        freqs = np.asarray(freqs, dtype=np.float64)
        chosen = slice(None) if elements is None else np.asarray(elements)
        residual = self.delay_residual[chosen].astype(np.float64)
        amplitude = self.amplitude[chosen].astype(np.float64)
        alpha0_path = self.alpha0_path[chosen].astype(np.float64)
        nepers_per_alpha0 = db_cm_mhz_to_np_m(1.0, freqs, self.alpha_power)
        out = np.empty((freqs.size, *residual.shape), dtype=np.complex64)
        for j, (frequency, nepers) in enumerate(zip(freqs, np.atleast_1d(nepers_per_alpha0))):
            out[j] = amplitude * np.exp(2j * np.pi * frequency * residual - nepers * alpha0_path)
        return out
