"""Train the conditional speed prior (`recon.speed_prior`) on the pairs of
`scripts/make_speed_prior_dataset.py`.

Usage: ``python scripts/train_speed_prior.py --heads outputs/speed_prior/heads --heldout 4
--out outputs/speed_prior/speed_prior.pt --device cuda``. The heads with the highest seeds
are held out (for the logged loss and for evaluation), so no pose of a held-out head is
trained on.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

from neurosim.common.config import to_dict
from neurosim.common.io import git_commit
from neurosim.common.seeding import SeedTree
from neurosim.recon.speed_prior import SpeedPriorConfig, model_inputs, to_model, train_speed_prior


def load_heads(directory: Path, seeds: list[int], cfg: SpeedPriorConfig):
    """(x0, conditions) of every pose of the given heads."""
    xs, cs = [], []
    for seed in seeds:
        data = np.load(directory / f"head{seed}.npz")
        xs.append(to_model(data["c_true"], data["c_ct"], cfg))
        cs.append(model_inputs(data["hu"], data["c_ct"], cfg))
    return np.concatenate(xs), np.concatenate(cs)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heads", required=True)
    parser.add_argument("--heldout", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--max-minutes", type=float)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    cfg = SpeedPriorConfig()
    training = cfg.training
    if args.steps:
        training = dataclasses.replace(training, n_steps=args.steps)
    if args.max_minutes:
        training = dataclasses.replace(training, max_wall_minutes=args.max_minutes)
    cfg = dataclasses.replace(cfg, training=training)
    directory = Path(args.heads)
    seeds = sorted(int(p.stem[4:]) for p in directory.glob("head*.npz"))
    if len(seeds) <= args.heldout:
        raise ValueError(f"{len(seeds)} heads, cannot hold out {args.heldout}")
    train_seeds, heldout_seeds = seeds[: -args.heldout], seeds[-args.heldout :]
    train, heldout = load_heads(directory, train_seeds, cfg), load_heads(
        directory, heldout_seeds, cfg)
    print(f"{len(train_seeds)} training heads ({train[0].shape[0]} boxes), "
          f"{len(heldout_seeds)} held out ({heldout[0].shape[0]} boxes)", flush=True)
    result = train_speed_prior(
        cfg, train, heldout, SeedTree(args.seed), device=args.device,
        on_eval=lambda record: print(json.dumps(record), flush=True),
    )
    torch.save({
        "ema_state": {k: v.cpu() for k, v in result.ema_model.state_dict().items()},
        "config": to_dict(cfg),
        "history": result.history,
        "steps_completed": result.steps_completed,
        "best_step": result.best_step,
        "wall_seconds": result.wall_seconds,
        "train_seeds": train_seeds,
        "heldout_seeds": heldout_seeds,
        "seed": args.seed,
        "git_commit": git_commit(),
    }, args.out)
    print(f"saved {args.out}: {result.steps_completed} steps in {result.wall_seconds:.0f} s, "
          f"weights of step {result.best_step} (lowest held-out loss)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
