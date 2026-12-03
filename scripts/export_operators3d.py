"""Export the operators of one 3D subject for reconstruction experiments (ROADMAP D-033).

Usage: ``python scripts/export_operators3d.py --config configs/sim3d_demo.yaml --seed 0
--out outputs/recon3d/seed0``. Builds the subject's scene (`data.volume.build_volume_scene`)
and saves, as .npy files:

- ``op_<key>.npy``: the true power Doppler operator of each series (sources = voxels), and
  ``noise_floor_<key>.npy`` its beamformer's electronic-noise power per voxel;
- ``pred_skull_das.npy``, ``pred_skull_ct.npy``: the operators the CT predicts for the two
  through-the-skull series a scanner can produce: the data through the CT-derived bank,
  beamformed as that series is (with the homogeneous model, or with the CT model). This is
  what a CT-guided method may know about its blur; the true operators are the oracle;
- ``cbv_baseline.npy``, ``activation.npy``, ``brain_mask.npy`` (the truth, for scoring),
  ``ct_hu.npy`` (the CT on the voxels, what a method may use), ``response.npy`` (the task
  response a(t)), ``label.npy``, ``meta.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.grid import frame_points, sample_volume
from neurosim.common.io import provenance
from neurosim.common.seeding import SeedTree
from neurosim.data.trials import image_times, task_amplitude
from neurosim.data.volume import VolumeRunConfig, build_volume_scene, dense_pd_operator
from neurosim.head.cbv import task_labels


def main(argv: list[str]) -> int:
    """Build the scene and save the operators; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1, help="processes for the CT scan")
    args = parser.parse_args(argv)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    tree = SeedTree(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    scene, extras = build_volume_scene(cfg, tree, n_workers=args.workers)
    for key, operator in scene.operators.items():
        np.save(out / f"op_{key}.npy", operator)
        np.save(out / f"noise_floor_{key}.npy", scene.noise_floor[key])
    banks, voxels = extras.banks, scene.pixel_grid
    for name, model in (("pred_skull_das", banks["homogeneous"]), ("pred_skull_ct", banks["ct"])):
        operator = dense_pd_operator(
            banks["ct"], model, extras.freqs, voxels, extras.sequence, cfg.beamforming
        )
        np.save(out / f"{name}.npy", operator)
    hu = sample_volume(extras.ct.hu, extras.ct.grid, frame_points(scene.frame, voxels), order=1)
    times = image_times(cfg)
    np.save(out / "cbv_baseline.npy", scene.cbv_baseline)
    np.save(out / "activation.npy", scene.activation)
    np.save(out / "brain_mask.npy", scene.brain_mask)
    np.save(out / "ct_hu.npy", hu.astype(np.float32))
    np.save(out / "response.npy", task_amplitude(cfg, tree, times))
    np.save(out / "label.npy", task_labels(cfg.head.task, times))
    attrs = provenance(cfg, args.seed)
    meta = {"seed": args.seed, "shape": list(voxels.shape), "spacing": voxels.spacing,
            "cell_volume": scene.cell_volume, "config_hash": attrs["config_hash"],
            "git_commit": attrs["git_commit"], "seconds": time.time() - start}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"saved {out} in {meta['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
