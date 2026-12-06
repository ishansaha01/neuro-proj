"""Exploration (scratch, not package code): the two response decoders under folds dealt at
random and under contiguous blocks of time with purging (ROADMAP D-039), on reduced 3D runs.
Usage: python fold_schemes.py <out.json> <run3d.h5> [...]   (project environment, repo root)
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, load_yaml, parse_yaml
from neurosim.common.io import load_bundle
from neurosim.common.seeding import SeedTree
from neurosim.data.noise_lab import LabParams
from neurosim.data.types import BEAMFORMERS
from neurosim.data.volume import VolumeRunConfig
from neurosim.recon.config import MetricsConfig
from neurosim.recon.metrics import filtered_response_r2, response_r2
from neurosim.recon.volume_metrics import lab_series, run_folds

N_DRAWS = 6
CFG = MetricsConfig()
AVERAGED = from_dict(LabParams, load_yaml("configs/lab_averaged.yaml"))
LONG = from_dict(LabParams, load_yaml("configs/lab_long_acquisition.yaml"))
SETTINGS = {
    "as run": LabParams(),
    "long acquisition": LONG,
    "averaged preset": AVERAGED,
    "no noise": LabParams(measurement_noise=False),
    "averaged, no noise": replace(AVERAGED, measurement_noise=False),
}
SCHEMES = {"random, 5 folds": ("random", 5), "random, 3 folds": ("random", 3),
           "blocks, 3 folds, purged": ("blocks", 3)}

scores = {s: {k: {d: {b: [] for b in BEAMFORMERS} for d in ("single", "filtered")}
              for k in SCHEMES} for s in SETTINGS}
for path in sys.argv[2:]:
    arrays, attrs = load_bundle(path)
    seed = int(attrs["root_seed"])
    run_cfg = from_dict(VolumeRunConfig, parse_yaml(attrs["config_yaml"], path))
    labels = np.asarray(arrays["label"]).astype(np.int64)
    for setting, params in SETTINGS.items():
        for draw in range(N_DRAWS if params.measurement_noise else 1):
            series, response = lab_series(arrays, run_cfg, params, SeedTree(seed).rng("noise_lab", draw))
            for name, (scheme, n_folds) in SCHEMES.items():
                folds = run_folds(labels, seed, n_folds, scheme)
                purge = CFG.n_taps - 1 if scheme == "blocks" else 0
                for key in BEAMFORMERS:
                    scores[setting][name]["single"][key].append(
                        response_r2(series[key], response, folds, CFG.n_components, purge))
                    scores[setting][name]["filtered"][key].append(
                        filtered_response_r2(series[key], response, folds, CFG.n_components, CFG.n_taps, purge))
summary = {s: {k: {d: {b: float(np.mean(v)) for b, v in per.items()} for d, per in dec.items()}
               for k, dec in sch.items()} for s, sch in scores.items()}
Path(sys.argv[1]).write_text(json.dumps({"runs": sys.argv[2:], "draws": N_DRAWS, "mean": summary}, indent=1))
for setting, schemes in summary.items():
    print(f"\n{setting}   (mean over {len(sys.argv) - 2} runs and their noise draws; "
          + " / ".join(BEAMFORMERS) + ")")
    for name, decoders in schemes.items():
        cells = "   ".join(f"{d}: " + " / ".join(f"{decoders[d][b]:+.2f}" for b in BEAMFORMERS)
                           for d in ("single", "filtered"))
        print(f"  {name:26s} {cells}")
