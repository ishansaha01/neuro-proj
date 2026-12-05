"""Score the 2D frequency-test runs (not part of the repo).
Usage: python score.py <out.json> <run.h5> [...]"""
import json
import sys
from pathlib import Path

import numpy as np

from neurosim.common.io import load_bundle
from neurosim.data.io import load_run
from neurosim.data.types import BEAMFORMERS
from neurosim.recon.metrics import (
    filtered_response_r2, map_correlation, response_r2, travel_time_error,
)
from neurosim.recon.volume_metrics import run_folds

results = {}
for path in sys.argv[2:]:
    scene, trials = load_run(path)
    _, attrs = load_bundle(path)
    seed = int(attrs["root_seed"])
    mask = np.asarray(scene.brain_mask, dtype=bool)
    labels = np.asarray(trials.label).astype(np.int64)
    folds = run_folds(labels, seed, 5)
    response = np.asarray(trials.amplitude, dtype=np.float64)
    frequency = float(scene.bank_skull.transducer.center_frequency)
    backscatter = np.asarray(scene.cbv_baseline, dtype=np.float64).reshape(-1) * scene.cell_area
    blood = {k: np.asarray(scene.operators[k], dtype=np.float64) @ backscatter for k in BEAMFORMERS}
    error = travel_time_error(scene.bank_ct, scene.bank_skull, "common")
    focus_error = travel_time_error(scene.bank_ct, scene.bank_skull, "node")
    row = {
        "frequency_mhz": frequency / 1e6,
        "ct_error_ns": 1e9 * error, "ct_error_periods": error * frequency,
        "ct_focus_error_ns": 1e9 * focus_error, "ct_focus_error_periods": focus_error * frequency,
        "uncorrected_loss_db": 10 * np.log10(blood["skull_das"][mask.reshape(-1)].mean()
                                            / blood["clean_das"][mask.reshape(-1)].mean()),
        "series": {},
    }
    for key in BEAMFORMERS:
        floor = np.asarray(scene.noise_floor[key], dtype=np.float64).reshape(mask.shape)
        images = (np.asarray(trials.power_doppler[key], dtype=np.float64) - floor) / floor
        rest = images[labels == 0].mean(axis=0)
        row["series"][key] = {
            "blood_to_noise_median": float(np.median((blood[key].reshape(mask.shape) / floor)[mask])),
            "rest_map_correlation": map_correlation(rest * floor, scene.cbv_baseline, mask),
            "response_r2": response_r2(images, response, folds, 10),
            "response_r2_filtered": filtered_response_r2(images, response, folds, 10, 5),
        }
    results[Path(path).name] = row
    print(f"{Path(path).name}: {row['frequency_mhz']:.0f} MHz; CT timing error {row['ct_error_ns']:.0f} ns = "
          f"{row['ct_error_periods']:.2f} periods (focusing {row['ct_focus_error_ns']:.0f} ns = "
          f"{row['ct_focus_error_periods']:.2f}); uncorrected loss {row['uncorrected_loss_db']:.1f} dB")
    for key, r in row["series"].items():
        print(f"    {key:11s} blood/noise {r['blood_to_noise_median']:8.3f}  rest-map corr {r['rest_map_correlation']:+.3f}  "
              f"decoding R2 single {r['response_r2']:+.3f}  filtered {r['response_r2_filtered']:+.3f}", flush=True)
Path(sys.argv[1]).write_text(json.dumps(results, indent=1))
