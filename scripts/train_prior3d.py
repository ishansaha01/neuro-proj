"""Train the 3D diffusion prior on blood-volume volumes (ROADMAP D-033).

Usage: ``python scripts/train_prior3d.py --data outputs/prior3d/dataset.npz
--out outputs/prior3d/prior3d.pt --device cuda``. The volumes of
`scripts/make_prior3d_dataset.py` (17^3 voxels) are padded to `PADDED` voxels per side by
repeating the edge voxels, so the U-Net's halvings divide them; posterior sampling crops them
back. The network is the project's U-Net with `dims=3` (`recon.unet`), trained by
`recon.train.train_prior` with the project's CBV transform and noise schedule; the 2D data
settings of `PriorConfig.data` are not used here.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from neurosim.common.seeding import SeedTree
from neurosim.recon.checkpoint import save_prior
from neurosim.recon.train import PriorConfig, TrainConfig, train_prior
from neurosim.recon.unet import UNetConfig

PADDED = 20


def pad(volumes: np.ndarray) -> np.ndarray:
    """Pad (N, n, n, n) volumes to (N, PADDED, PADDED, PADDED) by repeating edge voxels;
    the original volume sits at index 0 of each padded axis."""
    extra = PADDED - volumes.shape[1]
    return np.pad(volumes, ((0, 0), (0, extra), (0, extra), (0, extra)), mode="edge")


def prior3d_config(n_steps: int) -> PriorConfig:
    """The 3D prior's configuration: a three-level 3D U-Net (20 -> 10 -> 5 voxels)."""
    return PriorConfig(
        unet=UNetConfig(base_channels=32, channel_multipliers=(1, 2, 4), dims=3),
        training=TrainConfig(
            n_steps=n_steps, batch_size=32, learning_rate=5e-4, warmup_steps=200,
            eval_every=1000, num_threads=4,
        ),
    )


def main(argv: list[str]) -> int:
    """Train and save the prior; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    data = np.load(args.data)
    cfg = prior3d_config(args.steps)
    result = train_prior(
        cfg, pad(data["train"]), pad(data["heldout"]), SeedTree(args.seed),
        on_eval=lambda record: print(record, flush=True), device=args.device,
    )
    save_prior(args.out, result, cfg, args.seed,
               {"dataset": args.data, "n_train": int(data["train"].shape[0])})
    print(f"saved {args.out}: {result.steps_completed} steps in {result.wall_seconds:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
