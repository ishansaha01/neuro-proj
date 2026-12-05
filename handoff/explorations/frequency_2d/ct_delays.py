"""Expected resting image beamformed with delays only (CT-derived or true), against the true
CBV map, for the 2D frequency-test scenes (not part of the repo).
Usage: python ct_delays.py <out.json> <run.h5> [...]"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from neurosim.data.io import load_run
from neurosim.data.scene import power_doppler_operator
from neurosim.fus.config import imaging_setup
from neurosim.recon.metrics import map_correlation
from neurosim.recon.skull_model import delay_only

results = {}
for path in sys.argv[2:]:
    start = time.time()
    scene, trials = load_run(path)
    mask = np.asarray(scene.brain_mask, dtype=bool)
    setup = imaging_setup(scene.imaging)
    backscatter = np.asarray(scene.cbv_baseline, dtype=np.float64).reshape(-1) * scene.cell_area
    row = {}
    for label, bank in (("ct_delays", scene.bank_ct), ("true_delays", scene.bank_skull)):
        operator = power_doppler_operator(scene.bank_skull, delay_only(bank), setup,
                                          scene.imaging.beamforming, 2)
        image = operator.astype(np.float64) @ backscatter
        row[label] = map_correlation(image.reshape(mask.shape), scene.cbv_baseline, mask)
    results[Path(path).name] = row
    print(f"{Path(path).name}: rest-map correlation, CT delays only {row['ct_delays']:+.3f}, "
          f"true delays only {row['true_delays']:+.3f}  ({time.time() - start:.0f} s)", flush=True)
Path(sys.argv[1]).write_text(json.dumps(results, indent=1))
