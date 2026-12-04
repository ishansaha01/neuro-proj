"""Draw speed maps of a subject from the trained speed prior and score them against the truth.

Usage: ``python scripts/sample_speed_prior.py --checkpoint outputs/speed_prior/speed_prior.pt
--config configs/sim3d_demo.yaml --seed 0 --ct-run outputs/sim3d/run3d.h5 --samples 32
--out outputs/speed_prior/seed0 [--heads outputs/speed_prior/heads]``.

For the subject (default pose) it saves ``samples.npz`` (the draws and the subject's maps,
read by `scripts/hidden_prior_ensemble3d.py --speed-samples`) and ``metrics.json``:
- rms speed error [m/s] over the box and in the true skull of the posterior mean, of single
  draws, of the CT formula and of the CT-visible map (true minus hidden_c);
- whether the draws' hidden part (draw minus CT-visible speed) carries the true hidden_c
  (its correlation; near 0 if the CT has no information about it, as the simulator says);
- calibration: the fraction of skull nodes whose true speed lies within 1.96 standard
  deviations of the draws (0.95 for a calibrated Gaussian posterior).
With ``--heads`` it adds the held-out heads of the checkpoint (first pose of each): rms
error of the posterior mean against that of the CT formula.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.seeding import SeedTree
from neurosim.ct.types import CtVolume
from neurosim.data.volume import (
    VolumeRunConfig,
    ct_volume_medium,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
)
from neurosim.head.ablations import apply_skull_effects, remove_hidden_sound_speed
from neurosim.head.generate import generate_head
from neurosim.head.materials import skull_mask
from neurosim.head.plane import sample_frame
from neurosim.recon.seeding import SAMPLING_STREAM, torch_generator
from neurosim.recon.speed_prior import (
    ConditionedDenoiser,
    SpeedPriorConfig,
    sample_speed_maps,
)
from neurosim.recon.unet import UNet


def load_speed_prior(path: str, device: str) -> tuple[ConditionedDenoiser, SpeedPriorConfig]:
    """The averaged weights of a `scripts/train_speed_prior.py` checkpoint, in eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = from_dict(SpeedPriorConfig, checkpoint["config"])
    model = ConditionedDenoiser(UNet(cfg.unet))
    model.load_state_dict(checkpoint["ema_state"])
    return model.to(device).eval().requires_grad_(False), cfg


def rms(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(d[mask] ** 2 if mask is not None else d**2)))


def score_draws(draws: np.ndarray, c_true: np.ndarray, c_ct: np.ndarray,
                skull: np.ndarray) -> dict:
    """Errors of the posterior mean and single draws, against the CT formula's."""
    mean = draws.mean(axis=0)
    std = draws.std(axis=0, ddof=1)
    return {
        "rms_box": {"posterior_mean": rms(mean, c_true), "ct_formula": rms(c_ct, c_true),
                    "single_draw_median": float(np.median([rms(d, c_true) for d in draws]))},
        "rms_skull": {"posterior_mean": rms(mean, c_true, skull),
                      "ct_formula": rms(c_ct, c_true, skull),
                      "single_draw_median": float(np.median(
                          [rms(d, c_true, skull) for d in draws]))},
        "mean_skull": {"true": float(c_true[skull].mean()),
                       "posterior_mean": float(mean[skull].mean()),
                       "ct_formula": float(c_ct[skull].mean())},
        "posterior_std_skull_median": float(np.median(std[skull])),
        "coverage_95_skull": float(np.mean(np.abs(c_true - mean)[skull] <= 1.96 * std[skull])),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ct-run", required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--steps", type=int, default=250, help="denoiser calls per draw")
    parser.add_argument("--heads", help="make_speed_prior_dataset.py --out, for held-out heads")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    model, prior_cfg = load_speed_prior(args.checkpoint, args.device)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    tree = SeedTree(args.seed)
    head = generate_head(cfg.head, tree)
    frame = probe_frame(head, cfg)
    grid = medium_grid_3d(cfg, matrix_transducer(cfg))
    true = apply_skull_effects(sample_frame(head, frame, grid, head.materials), cfg.effects)
    visible = remove_hidden_sound_speed(true)
    with h5py.File(args.ct_run, "r") as run:
        if int(run.attrs["root_seed"]) != args.seed:
            raise ValueError("the CT run comes from another seed")
        ct = CtVolume(hu=run["ct_hu"][()], grid=head.grid)
    medium_ct, hu, _ = ct_volume_medium(ct, frame, grid, cfg, tree)
    generator = torch_generator(tree, SAMPLING_STREAM, 0)
    draws = sample_speed_maps(model, prior_cfg, hu, medium_ct.sound_speed, args.samples,
                              generator, args.steps)
    skull = skull_mask(true.labels)
    hidden_draws = draws - visible.sound_speed[None]
    metrics = {
        "subject": {
            **score_draws(draws, true.sound_speed, medium_ct.sound_speed, skull),
            "rms_skull_ct_visible": rms(visible.sound_speed, true.sound_speed, skull),
            "hidden_correlation_with_truth": [
                float(np.corrcoef(h[skull], true.hidden_c[skull])[0, 1]) for h in hidden_draws],
            "hidden_mean_skull": {"true": float(true.hidden_c[skull].mean()),
                                  "draws": [float(h[skull].mean()) for h in hidden_draws]},
            "hidden_rms_skull": {"true": float(np.sqrt(np.mean(true.hidden_c[skull] ** 2))),
                                 "draws_median": float(np.median(
                                     [np.sqrt(np.mean(h[skull] ** 2)) for h in hidden_draws]))},
        },
        "samples": args.samples, "steps": args.steps, "checkpoint": args.checkpoint,
    }
    if args.heads:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        held = {}
        for i, seed in enumerate(checkpoint["heldout_seeds"]):
            data = np.load(Path(args.heads) / f"head{seed}.npz")
            sub = torch_generator(tree, SAMPLING_STREAM, 1 + i)
            box_draws = sample_speed_maps(model, prior_cfg, data["hu"][0], data["c_ct"][0],
                                          8, sub, args.steps)
            held[str(seed)] = score_draws(box_draws, data["c_true"][0], data["c_ct"][0],
                                          skull_mask(data["labels"][0]))
        metrics["heldout_heads"] = held
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "samples.npz", draws=draws, c_ct=medium_ct.sound_speed,
                        c_true=true.sound_speed, c_visible=visible.sound_speed,
                        hidden_c=true.hidden_c, labels=true.labels, hu=hu)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(json.dumps(metrics, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
