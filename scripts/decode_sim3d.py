"""Task-decoding baseline over saved 3D runs: one table of every metric per series.

Usage: ``python scripts/decode_sim3d.py --runs outputs/sim3d_seeds/*/run3d.h5
--out outputs/sim3d_seeds/decoding.json``. Each run is scored by
`neurosim.recon.volume_metrics.volume_run_metrics` (the 2D experiment's metrics and the
reconstruction panel, on volumes); the JSON holds every run's values and their mean and
standard deviation over runs, with the provenance of each run.

``--lab configs/lab_averaged.yaml`` scores the same runs under other measurement settings
(`neurosim.data.noise_lab.LabParams`: acquisition time per image, frame rate, a trailing
average over images, ...): every series is drawn again from the run's basis images, with
noise from the run's seed stream ``("noise_lab", 0)``, and no sound is simulated again
(ROADMAP D-031, D-036). ``--control`` switches the measurement noise off (the positive
control of ROADMAP D-032), alone or on top of ``--lab``.

``--fold-scheme blocks --n-folds 3`` scores with folds that keep time together instead of
folds dealt at random (ROADMAP D-039): the check that a score does not come from images a
second apart sitting on both sides of the split.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from neurosim.common.config import from_dict, load_yaml, parse_yaml, to_dict
from neurosim.common.io import git_commit, load_bundle
from neurosim.common.seeding import SeedTree
from neurosim.data.noise_lab import LabParams
from neurosim.data.volume import VolumeRunConfig
from neurosim.recon.config import MetricsConfig
from neurosim.recon.volume_metrics import (
    FOLD_SCHEMES,
    SERIES,
    lab_series,
    summarise,
    volume_run_metrics,
)

_METRICS = ("response_r2", "response_r2_filtered", "reconstruction_r2", "map_correlation", "rank_correlation",
            "half_max_dice", "peak_error_mm", "decoding_accuracy", "cbv_correlation")


def main(argv: list[str]) -> int:
    """Score the runs and write the table; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="run3d.h5 bundles")
    parser.add_argument("--out", required=True, help="output JSON")
    parser.add_argument(
        "--lab",
        help="YAML of noise-lab settings (LabParams fields): score every series drawn again "
        "under them (needs runs saved with the lab bases)",
    )
    parser.add_argument(
        "--control", action="store_true",
        help="score the positive control: every series without measurement noise "
        "(needs runs saved with the lab bases)",
    )
    parser.add_argument(
        "--fold-scheme", choices=FOLD_SCHEMES, default="random",
        help="cross-validation folds: images dealt at random (default), or the run cut into "
        "contiguous blocks of time with the neighbours of a held-out block purged from "
        "training (ROADMAP D-039)",
    )
    parser.add_argument("--n-folds", type=int, help="number of folds (default: MetricsConfig)")
    args = parser.parse_args(argv)

    cfg = MetricsConfig()
    if args.n_folds is not None:
        cfg = replace(cfg, n_folds=args.n_folds)
    params = None
    if args.lab or args.control:
        params = from_dict(LabParams, load_yaml(args.lab)) if args.lab else LabParams()
        if args.control:
            params = replace(params, measurement_noise=False)
    per_run, provenance = [], []
    for path in args.runs:
        arrays, attrs = load_bundle(path)
        seed = int(attrs["root_seed"])
        run_cfg = from_dict(VolumeRunConfig, parse_yaml(attrs["config_yaml"], path))
        series, response = None, None
        if params is not None:
            series, response = lab_series(
                arrays, run_cfg, params, SeedTree(seed).rng("noise_lab", 0)
            )
        per_run.append(
            volume_run_metrics(
                arrays, seed, cfg, run_cfg.voxels.spacing, series, response, args.fold_scheme
            )
        )
        provenance.append({"run": str(path), "seed": seed, "config_hash": attrs["config_hash"],
                           "git_commit": attrs["git_commit"]})
        print(f"scored {path} (seed {seed})")
    summary = summarise(per_run)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"runs": provenance, "per_run": per_run, "summary": summary,
             "metrics_config": cfg.__dict__, "fold_scheme": args.fold_scheme,
             "lab": to_dict(params) if params is not None else None,
             "code_commit": git_commit()},
            indent=1,
        ),
        encoding="utf-8",
    )
    width = max(len(name) for name in SERIES)
    print(f"\n{'series':<{width}}  " + "  ".join(f"{m:>23}" for m in _METRICS))
    for name in SERIES:
        cells = [f"{summary[name][m]['mean']:>+11.3f} ± {summary[name][m]['sd']:<9.3f}"
                 for m in _METRICS]
        print(f"{name:<{width}}  " + "  ".join(cells))
    print(f"\n{len(per_run)} runs; saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
