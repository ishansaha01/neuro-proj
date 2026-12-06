"""Exploration 6 (not part of the repo): decoders of the current response a(t) that take the
last L images as separate inputs, against the trailing average of the preset (ROADMAP D-036).
Runs: reduced 3D runs of this workspace; acquisition of the preset (2.5 x, 5 x frame rate).
Usage: python lag_decoders.py <repo> <out.json> <run3d.h5> [...]
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, parse_yaml
from neurosim.common.io import load_bundle
from neurosim.common.seeding import SeedTree
from neurosim.data.noise_lab import LabParams
from neurosim.data.types import BEAMFORMERS
from neurosim.data.volume import VolumeRunConfig
from neurosim.recon.metrics import _pca_scores, _r_squared, response_r2
from neurosim.recon.volume_metrics import lab_series, run_folds

L = 5
ACQ = LabParams(ensemble_duration_scale=2.5, frame_rate_scale=5.0)
N_DRAWS = 6


def lagged(values: np.ndarray, n_lags: int) -> np.ndarray:
    """[v(t), v(t-1), ..., v(t-n_lags+1)] per row; before the first image, the first image."""
    n = values.shape[0]
    index = np.maximum(np.arange(n)[:, None] - np.arange(n_lags)[None, :], 0)
    return values[index].reshape(n, -1)


def trailing_mean(values: np.ndarray, n: int) -> np.ndarray:
    index = np.maximum(np.arange(values.shape[0])[:, None] - np.arange(n)[None, :], 0)
    return values[index].mean(axis=1)


def lagged_pca(images, response, folds, k, basis_from_average):
    """PCA(k) on training images (single, or their trailing means for the basis), lagged
    scores of single images, least squares."""
    features = images.reshape(len(images), -1)
    averaged = trailing_mean(features, L)
    predicted = np.empty_like(response)
    for fold in np.unique(folds):
        held = folds == fold
        if basis_from_average:
            mean = averaged[~held].mean(axis=0)
            _, _, vt = np.linalg.svd(averaged[~held] - mean, full_matrices=False)
            scores = (features - mean) @ vt[:k].T
        else:
            train_scores, _ = _pca_scores(features[~held], features[held], k)
            mean = features[~held].mean(axis=0)
            _, _, vt = np.linalg.svd(features[~held] - mean, full_matrices=False)
            scores = (features - mean) @ vt[:k].T
        design = np.column_stack((lagged(scores, L), np.ones(len(scores))))
        coefficients, *_ = np.linalg.lstsq(design[~held], response[~held], rcond=None)
        predicted[held] = design[held] @ coefficients
    return _r_squared(response, predicted)


def two_stage(images, response, folds, k):
    """Spatial readout trained on trailing-mean images (PCA(k) + least squares), applied to
    single images; then a least-squares filter over the last L readouts."""
    features = images.reshape(len(images), -1)
    averaged = trailing_mean(features, L)
    predicted = np.empty_like(response)
    for fold in np.unique(folds):
        held = folds == fold
        mean = averaged[~held].mean(axis=0)
        _, _, vt = np.linalg.svd(averaged[~held] - mean, full_matrices=False)
        basis = vt[:k].T
        design = np.column_stack(((averaged[~held] - mean) @ basis, np.ones(int((~held).sum()))))
        w, *_ = np.linalg.lstsq(design, response[~held], rcond=None)
        readout = (features - mean) @ basis @ w[:-1] + w[-1]
        taps = np.column_stack((lagged(readout[:, None], L), np.ones(len(readout))))
        h, *_ = np.linalg.lstsq(taps[~held], response[~held], rcond=None)
        predicted[held] = taps[held] @ h
    return _r_squared(response, predicted)


def decoders(series, response, folds):
    out = {}
    for key in BEAMFORMERS:
        single = series[key]
        averaged = trailing_mean(single.reshape(len(single), -1), L)
        row = {
            "single image, PCA10": response_r2(single, response, folds, 10),
            "trailing mean, PCA10 (preset)": response_r2(averaged, response, folds, 10),
            "two-stage, PCA10 + 5 taps": two_stage(single, response, folds, 10),
        }
        for k in (2, 3, 5):
            row[f"lagged PCA{k} of singles"] = lagged_pca(single, response, folds, k, False)
            row[f"lagged PCA{k}, basis of means"] = lagged_pca(single, response, folds, k, True)
        out[key] = row
    return out


results = {}
for path in sys.argv[3:]:
    arrays, attrs = load_bundle(path)
    seed = int(attrs["root_seed"])
    run_cfg = from_dict(VolumeRunConfig, parse_yaml(attrs["config_yaml"], path))
    folds = run_folds(np.asarray(arrays["label"]).astype(np.int64), seed, 5)
    clean, response = lab_series(arrays, run_cfg, replace(ACQ, measurement_noise=False),
                                 SeedTree(seed).rng("noise_lab", 0))
    response = np.asarray(response, dtype=np.float64)
    entry = {"noise_free": decoders(clean, response, folds), "noisy": []}
    for draw in range(N_DRAWS):
        series, _ = lab_series(arrays, run_cfg, ACQ, SeedTree(seed).rng("noise_lab", draw))
        entry["noisy"].append(decoders(series, response, folds))
    results[path] = entry
    names = list(entry["noise_free"][BEAMFORMERS[0]])
    print(f"\n{path}")
    print(f"  {'decoder':32s} " + " ".join(f"{key:>22s}" for key in BEAMFORMERS) + "   (noisy mean ± sd over draws | noise-free)")
    for name in names:
        cells = []
        for key in BEAMFORMERS:
            values = np.array([d[key][name] for d in entry["noisy"]])
            cells.append(f"{values.mean():+.3f} ± {values.std(ddof=1):.3f} | {entry['noise_free'][key][name]:+.3f}")
        print(f"  {name:32s} " + " ".join(f"{c:>22s}" for c in cells), flush=True)
Path(sys.argv[2]).write_text(json.dumps(results, indent=1))
