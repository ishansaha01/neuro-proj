"""The noise-free reconstruction benchmark of one 3D subject (ROADMAP D-032, D-033).

Reads the files of `scripts/export_operators3d.py` and gives every reconstruction method the
same three things: the subject's truth, the noise-free images of a series (`Y = A X`, A the
series' true operator), and the score of an estimate (`recon.metrics.reconstruction_r2` on the
run's folds).

Methods work on images in units of each voxel's electronic-noise floor (`Subject.problem`):
the floor is fixed by the beamformer, so a method knows it, and dividing by it is the
`data.volume.blood_to_noise` scale of the runs. Without it the CT-corrected series spans
seven decades of beamformer gain from voxel to voxel, and one voxel's error swamps the rest. Methods: `recon.volume_inverse` (linear inverses) and `recon.volume_dps`
(diffusion posterior sampling).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from neurosim.common.grid import Grid3D
from neurosim.ct.types import CtVolume
from neurosim.recon.metrics import reconstruction_panel, reconstruction_r2
from neurosim.recon.volume_metrics import run_folds


@dataclass(frozen=True)
class Subject:
    """One exported subject.

    truth: blood volume of every image, (n_images, nx, ny, nz); x_true: the same as columns
    times the cell volume (the operators' input), (n_voxels, n_images); mask: brain voxels;
    labels, folds: per image; spacing: voxel side [m]; directory: where the operators are.
    """

    truth: np.ndarray
    x_true: np.ndarray
    mask: np.ndarray
    labels: np.ndarray
    folds: np.ndarray
    cell_volume: float
    spacing: float
    directory: Path

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.truth.shape[1:])

    def operator(self, name: str) -> np.ndarray:
        """`op_<series>` (true) or `pred_<series>` (CT-predicted), float64."""
        return np.load(self.directory / f"{name}.npy").astype(np.float64)

    def images(self, series: str) -> np.ndarray:
        """The series' noise-free images `A X`, (n_voxels, n_images)."""
        return self.operator(f"op_{series}") @ self.x_true

    def noise_floor(self, series: str) -> np.ndarray:
        """Electronic-noise power of every voxel of the series' beamformer, (n_voxels,)."""
        return np.load(self.directory / f"noise_floor_{series}.npy").astype(np.float64)

    def problem(self, series: str, operator: str) -> tuple[np.ndarray, np.ndarray]:
        """`(B, Y)` in units of the series' noise floor: the operator `operator`
        (`op_<series>` or `pred_<series>`, which share the series' beamformer and so its
        floor) and the noise-free images, each row divided by the voxel's floor."""
        floor = self.noise_floor(series)[:, None]
        return self.operator(operator) / floor, self.images(series) / floor

    def volumes(self, estimate: np.ndarray) -> np.ndarray:
        """An estimate as volumes (n_images, nx, ny, nz), from columns (n_voxels, n_images)
        or already as volumes."""
        return estimate.T.reshape(-1, *self.shape) if estimate.ndim == 2 else estimate

    def score(self, estimate: np.ndarray) -> float:
        """Reconstruction R^2 of an estimate (columns or volumes, see `volumes`)."""
        return reconstruction_r2(
            self.volumes(estimate), self.truth, self.labels, self.mask, self.folds
        )

    def panel(self, estimate: np.ndarray) -> dict[str, float]:
        """Every reconstruction score of an estimate (`recon.metrics.reconstruction_panel`)."""
        return reconstruction_panel(
            self.volumes(estimate), self.truth, self.labels, self.mask, self.folds, self.spacing
        )


def load_subject(directory: str | Path) -> Subject:
    """Read an exported subject (`scripts/export_operators3d.py`)."""
    d = Path(directory)
    meta = json.loads((d / "meta.json").read_text())
    baseline, activation = np.load(d / "cbv_baseline.npy"), np.load(d / "activation.npy")
    response = np.load(d / "response.npy")
    labels = np.load(d / "label.npy").astype(np.int64)
    truth = baseline[None] * (1.0 + response[:, None, None, None] * activation[None])
    return Subject(
        truth=truth,
        x_true=truth.reshape(len(response), -1).T * meta["cell_volume"],
        mask=np.load(d / "brain_mask.npy").astype(bool),
        labels=labels,
        folds=run_folds(labels, int(meta["seed"]), 5),
        cell_volume=float(meta["cell_volume"]),
        spacing=float(meta["spacing"]),
        directory=d,
    )


def noisy_images(subject: Subject, run_path: str | Path, series: str) -> np.ndarray:
    """The run's simulated power Doppler images of a series (speckle and electronic noise,
    `data.trials.statistical_images`), in the units of `Subject.problem`: divided by each
    voxel's noise floor, minus the floor's own expected power (1 in these units), so their
    expectation is the noise-free `Y = A X`. (n_voxels, n_images).

    run_path: the `scripts/run_sim3d.py` output of the same config and seed.
    """
    meta = json.loads((subject.directory / "meta.json").read_text())
    with h5py.File(run_path, "r") as run:
        if (run.attrs["config_hash"] != meta["config_hash"]
                or int(run.attrs["root_seed"]) != int(meta["seed"])):
            raise ValueError("the run comes from another config or seed than the subject")
        power = run["power_doppler"][series][()].astype(np.float64)
    columns = power.reshape(power.shape[0], -1).T
    if columns.shape != subject.x_true.shape:
        raise ValueError(f"run images {columns.shape}, subject {subject.x_true.shape}")
    return columns / subject.noise_floor(series)[:, None] - 1.0


def run_ct(run_path: str | Path, seed: int, head_grid: Grid3D) -> CtVolume:
    """The CT of a `scripts/run_sim3d.py` output (its `ct_hu` [HU] on the head's grid), after
    checking the run's seed."""
    with h5py.File(run_path, "r") as run:
        if int(run.attrs["root_seed"]) != seed:
            raise ValueError("the CT run comes from another seed")
        return CtVolume(hu=run["ct_hu"][()], grid=head_grid)


__all__ = ["Subject", "load_subject", "noisy_images", "run_ct"]
