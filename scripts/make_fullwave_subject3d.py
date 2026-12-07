"""Make the full-wave copy of a 3D subject (D-038, docs/PLAN-skull-speed.md experiment 16): the
same head, blood and noise, with the skull_das data coming through the full-wave (k-Wave)
skull instead of the bent-ray one.

Usage: ``python scripts/make_fullwave_subject3d.py --config configs/sim3d_demo.yaml --seed 0
--subject outputs/recon3d/seed0 --run outputs/sim3d/run3d.h5
--greens outputs/fullwave/seed0/greens.npy --out outputs/fullwave/seed0``.

Writes ``<out>/subject/`` (a copy of the exported subject whose ``op_skull_das.npy`` is the
full-wave operator, the ray one kept as ``op_skull_das_ray.npy``) and ``<out>/run3d.h5`` (a
copy of the run whose ``power_doppler/skull_das`` images come from the full-wave operator).
Everything downstream (`scripts/refine_skull_speed3d.py`, `score_structure3d.py`,
`score_noisy_change3d.py`) then runs unchanged on the full-wave truth.

The operator is `data.volume.dense_pd_operator` with the full-wave Green's functions
(`fus.greens3d.TabulatedGreens3D`) and the run's DAS beamformer. The images use the run's recipe
(`data.trials.statistical_images`: same blood volumes, noise floor, effective frames and seed
streams), so they differ from the run's own only through the operator; the recipe is checked
first by regenerating the run's ray images exactly. The effective frames are the run's, which
the ray operator set (`fus.speckle.pixel_independent_frames`); recorded as an approximation in
the plan.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.constants import C_REF
from neurosim.common.io import provenance
from neurosim.common.seeding import SeedTree
from neurosim.data.types import BEAMFORMERS, SKULL_DAS
from neurosim.data.volume import (
    VolumeRunConfig,
    dense_pd_operator,
    matrix_transducer,
    roi_grid,
    sequence_3d,
)
from neurosim.fus.acquire import statistical_power_doppler
from neurosim.fus.greens3d import TabulatedGreens3D
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import RayBank


def _images(operator: np.ndarray, cbv: np.ndarray, cell: float, run: h5py.File,
            tree: SeedTree) -> np.ndarray:
    """The skull_das series of `operator` by the run's recipe, float32 (n_images, *shape)."""
    key_number = BEAMFORMERS.index(SKULL_DAS)
    floor = run[f"noise_floor/{SKULL_DAS}"][()]
    frames = run[f"effective_frames/{SKULL_DAS}"][()]
    noise_frames = float(run["lab/noise_frames"][()])
    return np.stack([
        statistical_power_doppler(operator, image.reshape(-1) * cell, floor, frames,
                                  noise_frames, tree.rng("speckle_statistical", index, key_number)
                                  ).reshape(image.shape)
        for index, image in enumerate(cbv)
    ]).astype(np.float32)


def main(argv: list[str]) -> int:
    """Build the full-wave operator, check the image recipe, write the subject and the run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--run", required=True, help="run_sim3d.py output of the subject")
    parser.add_argument("--greens", required=True, help="fullwave_greens3d.py assemble output")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    start = time.time()
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    prov = provenance(cfg, args.seed)
    greens_meta = json.loads(Path(args.greens).with_suffix(".json").read_text())
    subject_meta = json.loads((Path(args.subject) / "meta.json").read_text())
    for name, meta in (("greens", greens_meta), ("subject", subject_meta)):
        seed = meta.get("root_seed", meta.get("seed"))
        if (meta["config_hash"], int(seed)) != (prov["config_hash"], args.seed):
            raise ValueError(f"the {name} comes from another config or seed")

    transducer = matrix_transducer(cfg)
    freqs = band_frequencies(transducer, cfg.frequencies.n_frequencies,
                             cfg.frequencies.truncation_db)
    voxels, sequence = cfg.voxels.grid(), sequence_3d(cfg)
    table = TabulatedGreens3D(transducer, C_REF, freqs, voxels.coords().reshape(-1, 3),
                              np.load(args.greens, mmap_mode="r"))
    homogeneous = RayBank.homogeneous(transducer, roi_grid(cfg), C_REF)
    operator = dense_pd_operator(table, homogeneous, freqs, voxels, sequence, cfg.beamforming)
    print(f"full-wave operator built ({time.time() - start:.0f} s)", flush=True)

    out = Path(args.out)
    subject_out = out / "subject"
    if subject_out.exists():
        shutil.rmtree(subject_out)
    shutil.copytree(args.subject, subject_out)
    ray_operator = np.load(subject_out / f"op_{SKULL_DAS}.npy")
    np.save(subject_out / f"op_{SKULL_DAS}_ray.npy", ray_operator)
    np.save(subject_out / f"op_{SKULL_DAS}.npy", operator)

    tree = SeedTree(args.seed)
    run_out = out / "run3d.h5"
    shutil.copyfile(args.run, run_out)
    with h5py.File(run_out, "r+") as run:
        if (run.attrs["config_hash"], int(run.attrs["root_seed"])) != (prov["config_hash"],
                                                                       args.seed):
            raise ValueError("the run comes from another config or seed")
        cbv = run["cbv"][()].astype(np.float64)
        cell = float(subject_meta["cell_volume"])
        stored = run[f"power_doppler/{SKULL_DAS}"][()]
        recipe_error = float(np.abs(
            _images(ray_operator.astype(np.float64), cbv, cell, run, tree) - stored).max()
            / np.abs(stored).max())
        if recipe_error > 1e-5:
            raise ValueError(f"the image recipe does not reproduce the run's images "
                             f"(relative difference {recipe_error:.3g})")
        run[f"power_doppler/{SKULL_DAS}"][...] = _images(operator.astype(np.float64), cbv, cell,
                                                        run, tree)
        run.attrs["fullwave_greens"] = str(Path(args.greens).resolve())
        run.attrs["fullwave_git_commit"] = prov["git_commit"]

    record = {"git_commit": prov["git_commit"], "config_hash": prov["config_hash"],
              "seed": args.seed, "args": vars(args), "greens": greens_meta,
              "ray_recipe_relative_difference": recipe_error,
              "seconds": time.time() - start}
    (out / "fullwave_subject.json").write_text(json.dumps(record, indent=1))
    print(f"wrote {subject_out} and {run_out}; image recipe reproduces the run to "
          f"{recipe_error:.2g}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
