"""Can the ultrasound data pick the skull's hidden sound speed out of prior samples?

The ceiling of "conditional generative model of the speed map, then weight by the data"
(docs/PLAN-skull-speed.md, step 5, later version). In the simulator the conditional law of
`hidden_c` given the skull's porosity is known exactly: `head.microstructure.
hidden_sound_speed` with a fresh texture. Sample k draws that texture from the stream
``("hidden_soundspeed", k)`` (k >= 1; the true head uses the stream without a sub-index), so
every sample is an exact prior draw with the true CT-visible part. No learned model can do
better than these samples, so this bounds any learned one.

Usage (one task per operator, then one aggregate):
    python scripts/hidden_prior_ensemble3d.py build --task <i> ...
    python scripts/hidden_prior_ensemble3d.py aggregate ...
Tasks: 0 true operator (op_skull_das), 1 the exported CT-predicted one, 2 CT-visible (no
hidden_c), 3.. prior samples k = task - 2. With ``--speed-samples`` (the ``samples.npz`` of
`scripts/sample_speed_prior.py`, a learned prior) task 2 is the draws' mean and task 3 + i
the draw i; the true density and absorption are kept, so only the speed differs.

Each task scores its operator, for the skull_das series of the subject, against
- the truth: `recon.metrics.operator_agreement` with op_skull_das;
- the data: the images `Y = A X` (noise-free, units of the noise floor), the operator
  calibrated by one gain (`operator_gain`), the Gaussian prior of `--prior-data`; the log
  marginal likelihood per image (`log_evidences`), maximised over the noise grid of
  `scripts/recon3d_control.py` (multiples of the Tikhonov misfit); and the Gaussian-prior
  MAP at that noise level, scored by `Subject.panel`.
It saves the operator and the MAP estimate for the aggregate step, which adds the mean
operator of the samples and the evidence-weighted average of the samples' MAP estimates.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

from neurosim.common.config import from_dict, load_yaml
from neurosim.common.constants import C_REF
from neurosim.common.seeding import SeedTree
from neurosim.data.volume import (
    VolumeRunConfig,
    dense_pd_operator,
    matrix_transducer,
    medium_grid_3d,
    probe_frame,
    roi_grid,
    sequence_3d,
)
from neurosim.fus.backends.bent_ray3d import bent_ray3d_bank
from neurosim.fus.pulse import band_frequencies
from neurosim.fus.types import RayBank
from neurosim.head.ablations import apply_skull_effects, remove_hidden_sound_speed
from neurosim.head.fields import grid_random_field
from neurosim.head.generate import generate_head
from neurosim.head.materials import skull_mask
from neurosim.head.microstructure import hidden_sound_speed
from neurosim.head.plane import sample_frame
from neurosim.recon.control3d import Subject, load_subject
from neurosim.recon.metrics import operator_agreement
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    GaussianPrior,
    gaussian_prior,
    operator_evidence,
)

SERIES = "skull_das"


def build_operator(
    cfg: VolumeRunConfig, seed: int, task: int, speed_samples: str | None = None
) -> tuple[np.ndarray, dict]:
    """The skull_das operator of a CT-visible (task 2) or prior-sample (task >= 3) medium,
    with the speed statistics of its hidden part in the true skull [m/s]."""
    tree = SeedTree(seed)
    head = generate_head(cfg.head, tree)
    micro = cfg.head.microstructure
    if task >= 3 and speed_samples is None:
        texture = grid_random_field(
            tree.rng("hidden_soundspeed", task - 2), head.grid, micro.hidden_correlation
        )
        hidden = hidden_sound_speed(
            head.porosity, head.labels, texture, micro, cfg.head.materials.skull
        )
        sample_head = dataclasses.replace(head, hidden_c=hidden)
    transducer = matrix_transducer(cfg)
    frame = probe_frame(head, cfg)
    grid = medium_grid_3d(cfg, transducer)
    true = apply_skull_effects(sample_frame(head, frame, grid, head.materials), cfg.effects)
    if speed_samples is not None:
        draws = np.load(speed_samples)["draws"]
        speed = draws.mean(axis=0) if task == 2 else draws[task - 3]
        hidden = speed - remove_hidden_sound_speed(true).sound_speed
        medium = dataclasses.replace(true, sound_speed=speed.astype(np.float32),
                                     hidden_c=hidden.astype(np.float32))
    elif task == 2:
        medium = remove_hidden_sound_speed(true)
    else:
        medium = apply_skull_effects(
            sample_frame(sample_head, frame, grid, head.materials), cfg.effects
        )
    in_skull = skull_mask(true.labels)
    learned = speed_samples is not None
    estimate = medium.hidden_c[in_skull] * (task != 2 or learned)
    truth = true.hidden_c[in_skull]
    stats = {
        "hidden_mean_true": float(truth.mean()),
        "hidden_mean_model": float(estimate.mean()),
        "hidden_rms_error": float(np.sqrt(np.mean((estimate - truth) ** 2))),
        "hidden_correlation": (float(np.corrcoef(estimate, truth)[0, 1])
                               if task >= 3 or learned else 0.0),
    }
    roi = roi_grid(cfg)
    freqs = band_frequencies(
        transducer, cfg.frequencies.n_frequencies, cfg.frequencies.truncation_db
    )
    bank = bent_ray3d_bank(medium, transducer, roi, cfg.bent_ray)
    operator = dense_pd_operator(
        bank, RayBank.homogeneous(transducer, roi, C_REF), freqs, cfg.voxels.grid(),
        sequence_3d(cfg), cfg.beamforming,
    )
    return operator, stats


def data_score(
    subject: Subject, prior: GaussianPrior, operator: np.ndarray
) -> tuple[dict, np.ndarray]:
    """Evidence and Gaussian-prior MAP of the skull_das images under a model operator
    (raw units, as exported); returns the scores and the MAP estimate (n_voxels, n_images)."""
    floor = subject.noise_floor(SERIES)[:, None]
    _, y = subject.problem(SERIES, f"op_{SERIES}")
    fit = operator_evidence(np.asarray(operator, dtype=np.float64) / floor, y, prior,
                            subject.cell_volume, GCV_ALPHAS, EVIDENCE_COMPARISON_GRID)
    estimate = fit.estimate
    scores = {
        "log_evidence_per_image": fit.log_evidence,
        "evidence_sigma": fit.sigma,
        "evidence_at_grid_edge": fit.at_grid_edge,
        "map_panel": subject.panel(estimate),
    }
    return scores, estimate


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("build", "aggregate"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--task", type=int)
    parser.add_argument("--speed-samples", help="sample_speed_prior.py samples.npz")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    cfg = from_dict(VolumeRunConfig, load_yaml(args.config))
    subject = load_subject(args.subject)
    if json.loads((subject.directory / "meta.json").read_text())["seed"] != args.seed:
        raise ValueError("the subject comes from another seed")
    prior = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    truth = subject.operator(f"op_{SERIES}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    if args.mode == "build":
        task = args.task
        stats: dict = {}
        if task == 0:
            operator = truth
        elif task == 1:
            operator = subject.operator(f"pred_{SERIES}")
        else:
            operator, stats = build_operator(cfg, args.seed, task, args.speed_samples)
            np.save(out / f"op_task{task}.npy", operator.astype(np.float32))
        scores, estimate = data_score(subject, prior, operator)
        np.save(out / f"map_task{task}.npy", estimate.astype(np.float32))
        result = {"task": task, "operator": operator_agreement(truth, operator), **scores,
                  **stats, "seconds": time.time() - start}
        (out / f"task{task}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))
        return 0

    results = {int(p.stem[4:]): json.loads(p.read_text()) for p in out.glob("task*.json")}
    samples = sorted(t for t in results if t >= 3)
    if not samples:
        raise ValueError("no sample tasks found")
    evidence = np.array([results[t]["log_evidence_per_image"] for t in samples])
    n_images = subject.x_true.shape[1]
    weights = np.exp(n_images * (evidence - evidence.max()))
    weights /= weights.sum()
    mean_operator = np.mean([np.load(out / f"op_task{t}.npy") for t in samples], axis=0)
    mean_scores, _ = data_score(subject, prior, mean_operator)
    weighted = sum(w * np.load(out / f"map_task{t}.npy") for w, t in zip(weights, samples))
    best = samples[int(np.argmax(evidence))]
    psf = np.array([results[t]["operator"]["psf_correlation"] for t in samples])
    r2 = np.array([results[t]["map_panel"]["r2"] for t in samples])
    summary = {
        "n_samples": len(samples),
        "references": {name: results[t] for t, name in
                       ((0, "true"), (1, "exported_ct"), (2, "ct_visible")) if t in results},
        "samples_psf_correlation": {"min": psf.min(), "median": float(np.median(psf)),
                                    "max": psf.max()},
        "samples_map_r2": {"min": r2.min(), "median": float(np.median(r2)), "max": r2.max()},
        "spearman_evidence_vs_psf": float(np.corrcoef(
            np.argsort(np.argsort(evidence)), np.argsort(np.argsort(psf)))[0, 1]),
        "evidence_best_sample": {"task": best, **results[best]},
        "psf_best_sample_task": samples[int(np.argmax(psf))],
        "effective_sample_size": float(1.0 / np.sum(weights**2)),
        "mean_operator": {"operator": operator_agreement(truth, mean_operator), **mean_scores},
        "evidence_weighted_map_panel": subject.panel(weighted),
        "seconds": time.time() - start,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float),
                                      encoding="utf-8")
    print(json.dumps(summary, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
