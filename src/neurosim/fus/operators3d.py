"""Sparse point-spread and power Doppler operators in 3D (ROADMAP D-024; 2D: `fus.operators`).

`A[p, s]` is the IQ value at pixel `p` produced by a unit scatterer at source point `s`,

    A[p, s] = sum_f P(f) * (sum_a tx_w[f, a, p] T[f, a, s]) * (sum_j rx_w[f, j, p] G[f, j, s])

with the factors of `synthesis3d.unit_scatterer_factors_3d` (`T`, `G`) and the weights of
`beamform3d.Beamformer3D` (`tx_w`, `rx_w`): the same arithmetic as synthesising the
scatterer's channel data and beamforming it, in another order (unit tests check the two
agree).

Sparsity. Only the entries with `s` inside a box around `p` (`OperatorSupportConfig`) are
computed and stored; E-FUS-034 checks how much energy the box keeps.

Assembly. Chunk by chunk of the beamformer's frequencies, the medium's factors are evaluated
once at every source (complex64, `n_elements * n_src` values per frequency) and the weights
at every pixel. The pixels are split into tiles (cubes of `_TILE` per side); each tile's
entries come from two dense matrix products over the elements against the sources of the
union of its pixels' boxes, of which the entries inside each pixel's own box are kept. The
pattern of kept entries does not depend on the frequency. When the support box reaches every
source from every pixel, the operator is dense and the whole grid is one tile, so each
frequency costs two large matrix products.

Cost: about `nf * n_pix * n_elements * n_box * (1 + 1/n_tile)` complex multiply-adds, with
`n_box` the sources in a tile's box; the products are matrix products, so they run at BLAS
speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from neurosim.common.grid import Grid3D
from neurosim.fus.beamform3d import Beamformer3D, make_beamformer_3d
from neurosim.fus.config import BeamformingConfig, OperatorSupportConfig
from neurosim.fus.greens3d import TabulatedGreens3D, check_same_array, medium_greens_3d
from neurosim.fus.operators import OperatorFactors
from neurosim.fus.pulse import pulse_spectrum
from neurosim.fus.synthesis import firing_phasors
from neurosim.fus.synthesis3d import unit_scatterer_factors_3d
from neurosim.fus.types import PlaneWaveSequence, RayBank

# Pixels per side of a tile (one pair of matrix products). Numerical setting: it changes
# the cost, not the result.
_TILE = 4
# Sources whose medium factors are evaluated in one call (bounds the complex128 work
# arrays of `medium_greens_3d` at about nf_chunk * n_elements * this many values).
_SOURCE_CHUNK = 2048


@dataclass(frozen=True)
class _Tile:
    """Kept entries of one tile: its pixels and the sources its boxes reach (flat indices),
    which (pixel, source) pairs of the block are kept, and where they go in the data."""

    pixels: np.ndarray
    sources: np.ndarray
    mask: np.ndarray
    offset: int

    @property
    def all_kept(self) -> bool:
        """True when every (pixel, source) pair of the block is kept."""
        return bool(self.mask.all())


def _within(points: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Indices of the points inside the box [lower, upper] (closed)."""
    return np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))


def _tiles(
    pixel_grid: Grid3D, sources: np.ndarray, support: OperatorSupportConfig
) -> list[_Tile]:
    """The tiles of the pixel grid with the sources their pixels' boxes reach; the offsets
    number the kept entries consecutively. One tile when the operator is dense."""
    half = np.array([support.half_lateral, support.half_elevation, support.half_axial])
    flat = np.arange(pixel_grid.n_voxels).reshape(pixel_grid.shape)
    points = pixel_grid.coords().reshape(-1, 3)
    both = np.concatenate((points, sources))
    dense = bool(np.all(both.max(axis=0) - both.min(axis=0) <= half))
    side = max(pixel_grid.shape) if dense else _TILE
    nx, ny, nz = pixel_grid.shape
    tiles = []
    offset = 0
    for i in range(0, nx, side):
        for j in range(0, ny, side):
            for k in range(0, nz, side):
                pixels = flat[i : i + side, j : j + side, k : k + side].reshape(-1)
                tile_points = points[pixels]
                reach = _within(
                    sources, tile_points.min(axis=0) - half, tile_points.max(axis=0) + half
                )
                offsets = np.abs(tile_points[:, None, :] - sources[reach][None, :, :])
                mask = np.all(offsets <= half, axis=-1)
                tiles.append(_Tile(pixels, reach, mask, offset))
                offset += int(mask.sum())
    return tiles


def _medium_factors(
    bank: RayBank | TabulatedGreens3D,
    freqs: np.ndarray,
    sequence: PlaneWaveSequence,
    sources: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """`unit_scatterer_factors_3d` at a chunk of (uniformly spaced) frequencies for every
    source, as complex64: transmit (nf, n_transmits, n_src) and receive
    (nf, n_elements, n_src)."""
    n_transmits = sequence.directions().shape[0]
    transmit = np.empty((freqs.size, n_transmits, sources.shape[0]), dtype=np.complex64)
    receive = np.empty(
        (freqs.size, bank.transducer.n_elements, sources.shape[0]), dtype=np.complex64
    )
    for start in range(0, sources.shape[0], _SOURCE_CHUNK):
        stop = start + _SOURCE_CHUNK
        transmit[:, :, start:stop], receive[:, :, start:stop] = unit_scatterer_factors_3d(
            bank, freqs, sequence, sources[start:stop]
        )
    return transmit, receive


def psf_operator_3d(
    bank: RayBank | TabulatedGreens3D,
    model_bank: RayBank,
    freqs: np.ndarray,
    pixel_grid: Grid3D,
    sources: np.ndarray,
    sequence: PlaneWaveSequence,
    beamforming: BeamformingConfig = BeamformingConfig(),
    support: OperatorSupportConfig = OperatorSupportConfig(),
    beamformer: Beamformer3D | None = None,
) -> sparse.csr_matrix:
    """Sparse point-spread operator: IQ image of a unit scatterer at every source point.

    Args:
        bank: the true medium (a `TabulatedGreens3D` for a full-wave one, D-038).
        model_bank: the medium the beamformer assumes.
        freqs: frequencies [Hz], shape (nf,), uniformly spaced.
        pixel_grid: image grid.
        sources: source positions [m], shape (n_src, 3), inside the bank ROI (for a
            `TabulatedGreens3D`, at its points).
        sequence: the transmits.
        beamforming: receive aperture options.
        support: the box of kept entries around each pixel.
        beamformer: from `make_beamformer_3d` with the same pixel grid, model bank,
            frequencies, sequence and beamforming; None = compute it.

    Returns:
        complex64 CSR matrix, shape (n_pix, n_src), pixels in C order of the grid.
    """
    check_same_array(bank, model_bank)
    freqs = np.asarray(freqs, dtype=np.float64)
    sources = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    if beamformer is None:
        beamformer = make_beamformer_3d(pixel_grid, model_bank, freqs, sequence, beamforming)
    pulse = pulse_spectrum(bank.transducer, freqs).astype(np.float32)
    tiles = _tiles(pixel_grid, sources, support)
    n_entries = tiles[-1].offset + int(tiles[-1].mask.sum()) if tiles else 0
    data = np.zeros(n_entries, dtype=np.complex64)
    rows = np.empty(n_entries, dtype=np.int64)
    columns = np.empty(n_entries, dtype=np.int64)
    for tile in tiles:
        pixel, source = np.nonzero(tile.mask)
        rows[tile.offset : tile.offset + pixel.size] = tile.pixels[pixel]
        columns[tile.offset : tile.offset + pixel.size] = tile.sources[source]
    for freq_slice, tx_weights, rx_weights in beamformer.weight_chunks():
        transmits, receives = _medium_factors(bank, freqs[freq_slice], sequence, sources)
        for offset, f in enumerate(range(freq_slice.start, freq_slice.stop)):
            transmit, receive = transmits[offset], receives[offset]
            tx_w, rx_w = tx_weights[offset], rx_weights[offset]
            for tile in tiles:
                if not tile.sources.size:
                    continue
                tx_part = tx_w[:, tile.pixels].T @ transmit[:, tile.sources]
                rx_part = rx_w[:, tile.pixels].T @ receive[:, tile.sources]
                tx_part *= rx_part
                kept = tx_part.reshape(-1) if tile.all_kept else tx_part[tile.mask]
                data[tile.offset : tile.offset + kept.size] += pulse[f] * kept
    n_pix = beamformer.apodization.shape[1]
    return sparse.csr_matrix((data, (rows, columns)), shape=(n_pix, sources.shape[0]))


def operator_factors_3d(
    bank: RayBank,
    model_bank: RayBank,
    freqs: np.ndarray,
    pixel_grid: Grid3D,
    sources: np.ndarray,
    sequence: PlaneWaveSequence,
    beamforming: BeamformingConfig = BeamformingConfig(),
    beamformer: Beamformer3D | None = None,
) -> OperatorFactors:
    """The arrays `psf_operator_3d` multiplies together, for assembly outside this package
    (`recon.forward3d`), in the layout of `fus.operators.OperatorFactors` (its `n_angles`
    is the number of transmits). With them the dense operator is

        A[p, s] = sum_f pulse[f] * (tx_weights[f].T @ tx_phasors[f] @ greens[f])[p, s]
                                 * (rx_weights[f].T @ greens[f])[p, s].

    Memory: `nf * (n_elements * (n_src + n_pix) + n_transmits * (n_pix + n_elements))`
    complex64 values (8 GB for the demo's 100 frequencies, 1024 elements and 4913 voxels).

    Args: as `psf_operator_3d`; the whole pixel grid is exported (a dense operator).
    """
    check_same_array(bank, model_bank)
    freqs = np.asarray(freqs, dtype=np.float64)
    sources = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    if beamformer is None:
        beamformer = make_beamformer_3d(pixel_grid, model_bank, freqs, sequence, beamforming)
    n_transmits = sequence.directions().shape[0]
    n_elements = bank.transducer.n_elements
    n_pix = beamformer.apodization.shape[1]
    tx_weights = np.empty((freqs.size, n_transmits, n_pix), dtype=np.complex64)
    rx_weights = np.empty((freqs.size, n_elements, n_pix), dtype=np.complex64)
    greens = np.empty((freqs.size, n_elements, sources.shape[0]), dtype=np.complex64)
    for freq_slice, tx_chunk, rx_chunk in beamformer.weight_chunks():
        tx_weights[freq_slice] = tx_chunk
        rx_weights[freq_slice] = rx_chunk
        for start in range(0, sources.shape[0], _SOURCE_CHUNK):
            stop = start + _SOURCE_CHUNK
            greens[freq_slice, :, start:stop] = medium_greens_3d(
                bank, sources[start:stop], freqs[freq_slice])
    return OperatorFactors(
        freqs=freqs,
        pulse=pulse_spectrum(bank.transducer, freqs),
        tx_weights=tx_weights,
        tx_phasors=firing_phasors(bank.transducer, sequence, freqs, bank.c_ref).astype(
            np.complex64),
        rx_weights=rx_weights,
        greens=greens,
    )
