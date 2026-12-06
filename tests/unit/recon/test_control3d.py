"""recon.control3d.noisy_images: the run's noisy images in the units of the noise-free control."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from neurosim.recon.control3d import Subject, noisy_images


def _subject(directory, n_images: int = 3, shape=(2, 2, 2)) -> Subject:
    n_voxels = int(np.prod(shape))
    (directory / "meta.json").write_text(json.dumps({"seed": 4, "config_hash": "abc"}))
    np.save(directory / "noise_floor_skull_das.npy", np.arange(1.0, n_voxels + 1.0))
    return Subject(
        truth=np.ones((n_images, *shape)), x_true=np.ones((n_voxels, n_images)),
        mask=np.ones(shape, dtype=bool), labels=np.zeros(n_images, dtype=np.int64),
        folds=np.zeros(n_images, dtype=np.int64), cell_volume=1.0, spacing=1e-3,
        directory=directory,
    )


def _run(path, power: np.ndarray, config_hash: str = "abc", seed: int = 4) -> None:
    with h5py.File(path, "w") as run:
        run.attrs["config_hash"] = config_hash
        run.attrs["root_seed"] = seed
        run.create_group("power_doppler").create_dataset("skull_das", data=power)


def test_noisy_images_are_in_floor_units_without_the_floor(tmp_path):
    subject = _subject(tmp_path)
    rng = np.random.default_rng(0)
    power = rng.uniform(1.0, 5.0, (3, 2, 2, 2))
    _run(tmp_path / "run.h5", power)
    images = noisy_images(subject, tmp_path / "run.h5", "skull_das")
    floor = np.arange(1.0, 9.0)
    np.testing.assert_allclose(images, power.reshape(3, -1).T / floor[:, None] - 1.0)


def test_noisy_images_refuse_another_run(tmp_path):
    subject = _subject(tmp_path)
    _run(tmp_path / "other_seed.h5", np.ones((3, 2, 2, 2)), seed=5)
    with pytest.raises(ValueError, match="another config or seed"):
        noisy_images(subject, tmp_path / "other_seed.h5", "skull_das")
    _run(tmp_path / "short.h5", np.ones((2, 2, 2, 2)))
    with pytest.raises(ValueError, match="run images"):
        noisy_images(subject, tmp_path / "short.h5", "skull_das")
