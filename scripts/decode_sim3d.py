"""Task-decoding baseline over saved 3D runs: one table of every metric per series.

Usage: ``python scripts/decode_sim3d.py --runs outputs/sim3d_seeds/*/run3d.h5
--out outputs/sim3d_seeds/decoding.json``. Each run is scored by
`neurosim.recon.volume_metrics.volume_run_metrics` (the 2D experiment's metrics, on volumes);
the JSON holds every run's values and their mean and standard deviation over runs, with the
provenance of each run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from neurosim.common.config import from_dict, parse_yaml
from neurosim.common.io import git_commit, load_bundle
from neurosim.data.volume import VolumeRunConfig
from neurosim.recon.config import MetricsConfig
from neurosim.recon.volume_metrics import (
    SERIES,
    control_series,
    summarise,
    volume_run_metrics,
)

_METRICS = ("response_r2", "reconstruction_r2", "decoding_accuracy",
            "matched_filter_accuracy", "activation_cnr", "cbv_correlation")


def main(argv: list[str]) -> int:
    """Score the runs and write the table; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="run3d.h5 bundles")
    parser.add_argument("--out", required=True, help="output JSON")
    parser.add_argument(
        "--control", action="store_true",
        help="score the positive control instead: every series without measurement noise "
        "(needs runs saved with the lab bases)",
    )
    args = parser.parse_args(argv)

    cfg = MetricsConfig()
    per_run, provenance = [], []
    for path in args.runs:
        arrays, attrs = load_bundle(path)
        seed = int(attrs["root_seed"])
        series = None
        if args.control:
            run_cfg = from_dict(VolumeRunConfig, parse_yaml(attrs["config_yaml"], path))
            series = control_series(
                arrays, run_cfg.head.task.onsets, run_cfg.head.task.peak_fractional_change,
                run_cfg.n_frames / run_cfg.frame_rate, run_cfg.voxels.spacing * 1e3,
            )
        per_run.append(volume_run_metrics(arrays, seed, cfg, series))
        provenance.append({"run": str(path), "seed": seed, "config_hash": attrs["config_hash"],
                           "git_commit": attrs["git_commit"]})
        print(f"scored {path} (seed {seed})")
    summary = summarise(per_run)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"runs": provenance, "per_run": per_run, "summary": summary,
                               "metrics_config": cfg.__dict__, "code_commit": git_commit()},
                              indent=1), encoding="utf-8")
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
