"""Training volumes for the 3D diffusion prior: blood volume in the voxel cube of many heads.

Usage: ``python scripts/make_prior3d_dataset.py --config configs/sim3d_demo.yaml --heads 1200
--heldout 100 --out outputs/prior3d/dataset.npz --workers 32``. No acoustics: each sample is
a fresh head (seeds from 10000, never the evaluation subjects 0 to 7) cut by the run's voxel
cube under the probe (`data.volume.probe_frame`, `head.plane.sample_frame`), its blood volume
`cbv_baseline * (1 + a * activation)` at several response strengths a.

Variation per head, so the prior learns a family and not one subject (each from the head's
own seed, through numpy's generator seeded by it): the activated patch's direction (within
25 degrees of the config's), its radius (3 to 7 mm), the probe's position (up to 3 mm
laterally and in elevation), and 4 response strengths in [0, 0.4]. The head grid is 1 mm in
an 80 mm box (faster than the whole head; same generator, same resolution as the demo).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import ProbePose3DConfig, VolumeRunConfig, probe_frame
from neurosim.head.config import GridConfig
from neurosim.head.generate import generate_head
from neurosim.head.plane import sample_frame

FIRST_SEED = 10000
RESPONSES_PER_HEAD = 4
MAX_RESPONSE = 0.4
MAX_TILT_DEG = 25.0
RADIUS_RANGE = (3.0e-3, 7.0e-3)
MAX_SHIFT = 3.0e-3


def _tilted(direction: tuple[float, ...], rng: np.random.Generator) -> tuple[float, ...]:
    """A unit vector within `MAX_TILT_DEG` of `direction`, uniform in angle and azimuth."""
    d = np.asarray(direction, dtype=np.float64)
    d /= np.linalg.norm(d)
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    tilt = math.radians(MAX_TILT_DEG) * rng.uniform()
    turn = 2 * math.pi * rng.uniform()
    out = math.cos(tilt) * d + math.sin(tilt) * (math.cos(turn) * u + math.sin(turn) * v)
    return tuple(float(c) for c in out)


def head_samples(seed: int, cfg: VolumeRunConfig) -> np.ndarray:
    """The blood-volume samples of one head, float32, (RESPONSES_PER_HEAD, *voxel shape)."""
    rng = np.random.default_rng(seed)
    cbv_cfg = dataclasses.replace(
        cfg.head.cbv,
        target_direction=_tilted(cfg.head.cbv.target_direction, rng),
        activation_radius=float(rng.uniform(*RADIUS_RANGE)),
    )
    grid = GridConfig(spacing=1.0e-3, region="box", box_size=(0.08, 0.08, 0.08))
    head_cfg = dataclasses.replace(cfg.head, grid=grid, cbv=cbv_cfg)
    pose = ProbePose3DConfig(
        lateral_shift=float(rng.uniform(-MAX_SHIFT, MAX_SHIFT)),
        elevation_shift=float(rng.uniform(-MAX_SHIFT, MAX_SHIFT)),
    )
    run_cfg = dataclasses.replace(cfg, head=head_cfg, probe=pose)
    head = generate_head(head_cfg, SeedTree(seed))
    voxels = sample_frame(head, probe_frame(head, run_cfg), cfg.voxels.grid(), head.materials)
    responses = rng.uniform(0.0, MAX_RESPONSE, RESPONSES_PER_HEAD)
    return np.stack(
        [voxels.cbv_baseline * (1.0 + a * voxels.activation) for a in responses]
    ).astype(np.float32)


def main(argv: list[str]) -> int:
    """Generate the training and held-out volumes; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--heads", type=int, required=True, help="training heads")
    parser.add_argument("--heldout", type=int, required=True, help="held-out heads")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    seeds = list(range(FIRST_SEED, FIRST_SEED + args.heads + args.heldout))
    work = partial(head_samples, cfg=cfg)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        volumes = list(pool.map(work, seeds, chunksize=4))
    train = np.concatenate(volumes[: args.heads])
    heldout = np.concatenate(volumes[args.heads :])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, train=train, heldout=heldout, seeds=np.array(seeds))
    print(f"saved {out}: {train.shape[0]} training and {heldout.shape[0]} held-out volumes "
          f"of shape {train.shape[1:]}, CBV {train.min():.3f} to {train.max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
