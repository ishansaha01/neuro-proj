"""Estimate the skull's hidden sound speed of one subject from its images (D-035, first test).

Usage: ``python scripts/refine_skull_speed3d.py --config configs/sim3d_demo.yaml --seed 0
--subject outputs/recon3d/seed0 --run outputs/sim3d/run3d.h5 --prior-data
outputs/prior3d/dataset.npz --out outputs/refine_speed/seed0 --device cuda``.

Starts from the CT-visible medium (true speed minus `hidden_c`; true density, absorption and
skull outline: an idealised CT) and maximises, over the hidden speed inside the skull,

    n_images * (log evidence per image of the run's noisy skull_das images) - |z|^2 / 2,

with `hidden = recon.skull_speed3d.GaussianHiddenSpeed.field(z)` (the Gaussian prior with
the simulator's correlation length and r2) and the noise variance of the evidence fitted
along. Rays are frozen in the current medium and re-traced `--ray-updates` times; between
updates L-BFGS runs at most `--evaluations` objective evaluations. The truth is used only to
score the result: the final medium is re-traced (`bent_ray3d_bank`), its operator compared
with `op_skull_das` (`recon.metrics.operator_agreement`) and the evidences of the final, the
starting and the true operators computed on the fine grid (`recon.volume_inverse.
operator_evidence`). Writes `result.json` (history, scores, provenance) and `hidden.npy`.

Two diagnostics of why the evidence can prefer a wrong skull (docs/PLAN-skull-speed.md,
experiment 5): `--images clean` fits the noise-free images `A X` instead of the run's noisy
ones; `--hold-out` fits the even-numbered images only and scores every ray update's frozen
operator, and the final scores, on the odd-numbered ones too (held-out evidence).
`--noise signal` (experiment 8) uses the noise variance `a + b ybar^2` that grows with each
voxel's mean image (`recon.evidence_torch.signal_noise_variance`), `a` and `b` fitted along,
and adds that model's evidence (`fit_signal_noise`) to every score.
`--hidden-correlation` and `--porosity-r2` replace the simulator's values in the hidden-speed
prior, which are otherwise an oracle (experiment 14).
`--blood` sets the blood-volume model of the fit (experiment 10, oracle bounds): `prior`, the
Gaussian of the training heads; `subject`, a Gaussian fitted to this subject's own true
volumes; `known`, the true volumes themselves (`complete_data_log_likelihood`). The scores
always use the training heads' prior.

Scale (demo): the frozen rays hold 1.65 GB, the operator's factors 8 GB on the device; one
evaluation is two frozen-ray passes on the CPU (about 7 s each on 16 cores) and one operator
assembly with its gradient on the GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from neurosim.recon.evidence_torch import (
    NOISE_STARTS,
    complete_data_log_likelihood,
    fit_signal_noise,
    log_evidence,
    prior_tensors,
    signal_noise_variance,
)
from neurosim.recon.metrics import operator_agreement
from neurosim.recon.skull_fit3d import skull_fit_subject
from neurosim.recon.skull_speed3d import frozen_operator, gaussian_hidden_speed
from neurosim.recon.volume_inverse import (
    EVIDENCE_COMPARISON_GRID,
    GAUSSIAN_PRIOR_COMPONENTS,
    GCV_ALPHAS,
    gaussian_prior,
    operator_evidence,
)


def main(argv: list[str]) -> int:
    """Run the refinement and write its result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--run", required=True, help="run_sim3d.py output of the subject")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--out", required=True)
    parser.add_argument("--ray-updates", type=int, default=3)
    parser.add_argument("--evaluations", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--images", choices=("noisy", "clean"), default="noisy")
    parser.add_argument("--hold-out", action="store_true",
                        help="fit the even-numbered images, score on the odd-numbered ones too")
    parser.add_argument("--noise", choices=("constant", "signal"), default="constant",
                        help="one noise variance, or one growing with the signal")
    parser.add_argument("--hidden-correlation", type=float,
                        help="correlation length of the hidden-speed prior [m] (default: the "
                        "simulator's, an oracle)")
    parser.add_argument("--porosity-r2", type=float,
                        help="r2 that sets the hidden-speed prior's std (default: the "
                        "simulator's, an oracle)")
    parser.add_argument("--blood", choices=("prior", "subject", "known"), default="prior",
                        help="blood-volume model of the fit; subject and known are oracles")
    args = parser.parse_args(argv)
    if args.images == "clean" and args.noise == "signal":
        parser.error("--noise signal fits the noise of the images: use the noisy ones "
                     "(recon.evidence_torch.fit_signal_noise)")
    start = time.time()
    fit = skull_fit_subject(args.config, args.seed, args.subject)
    subject, true, visible, mask = fit.subject, fit.true, fit.visible, fit.skull
    run_provenance, floor, truth = fit.provenance, fit.floor, fit.truth
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    micro = fit.cfg.head.microstructure
    correlation = (micro.hidden_correlation if args.hidden_correlation is None
                   else args.hidden_correlation)
    r2 = micro.porosity_r2 if args.porosity_r2 is None else args.porosity_r2
    if correlation <= 0.0 or not 0.0 < r2 < 1.0:
        parser.error(f"need a positive correlation length and 0 < r2 < 1, got {correlation}, {r2}")
    prior_hidden = gaussian_hidden_speed(visible.sound_speed, mask, fit.grid.spacing,
                                         correlation, r2)
    all_images = fit.images(args.run, args.images)
    images_np = all_images[:, ::2] if args.hold_out else all_images
    held_out_np = all_images[:, 1::2] if args.hold_out else None
    prior_np = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    prior_t = prior_tensors(prior_np, device)
    fit_prior_t = (prior_tensors(gaussian_prior(subject.truth, GAUSSIAN_PRIOR_COMPONENTS), device)
                   if args.blood == "subject" else prior_t)
    true_volumes = subject.truth.reshape(len(subject.truth), -1).T
    true_volumes_t = torch.from_numpy(true_volumes[:, ::2] if args.hold_out
                                      else true_volumes).to(device)

    def evidence_of(operator: np.ndarray, images: np.ndarray) -> dict:
        """Log evidence per image on the fine noise grid (`operator_evidence`)."""
        fit = operator_evidence(operator.astype(np.float64) / floor[:, None], images, prior_np,
                                subject.cell_volume, GCV_ALPHAS, EVIDENCE_COMPARISON_GRID)
        score = {"log_evidence_per_image": fit.log_evidence,
                 "evidence_at_grid_edge": fit.at_grid_edge}
        if args.noise == "signal":
            signal = fit_signal_noise(torch.from_numpy(operator.astype(np.float64) / floor[:, None])
                                      .to(device), torch.from_numpy(images).to(device), prior_t,
                                      subject.cell_volume)
            score["signal_noise"] = dataclasses.asdict(signal)
        return score

    images = torch.from_numpy(images_np).to(device)
    floor_t = torch.from_numpy(floor.astype(np.float64)).to(device)
    n_images = images_np.shape[1]
    visible_speed = torch.from_numpy(visible.sound_speed.astype(np.float64))

    z = torch.zeros(fit.grid.shape, dtype=torch.float64, requires_grad=True)
    pixel_mean = images.mean(dim=1)
    start_noise = NOISE_STARTS[0] if args.noise == "signal" else (float(np.var(images_np)),)
    # On the CPU with `z`: L-BFGS gathers its parameters' gradients into one vector.
    noise_logs = torch.tensor(np.log(start_noise), dtype=torch.float64, requires_grad=True)

    def noise_variance() -> torch.Tensor:
        noise = noise_logs.exp().to(device)
        if args.noise == "signal":
            return signal_noise_variance(pixel_mean, *noise)
        return noise[0]

    history: list[dict] = []
    updates: list[dict] = []

    def medium_of(z_now: torch.Tensor):
        return fit.with_speed((visible_speed + prior_hidden.field(z_now.detach())).numpy())

    for update in range(args.ray_updates):
        rays, model, straight, setup_seconds = fit.frozen(medium_of(z), device)
        print(json.dumps({"update": update, "setup_seconds": setup_seconds}), flush=True)

        def objective() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            operator = frozen_operator(visible_speed + prior_hidden.field(z), rays, straight,
                                       model)
            scaled = operator.double() / floor_t[:, None]
            if args.blood == "known":
                evidence = complete_data_log_likelihood(scaled, images, true_volumes_t,
                                                        subject.cell_volume, noise_variance())
            else:
                evidence = log_evidence(scaled, images, fit_prior_t, subject.cell_volume,
                                        noise_variance())
            return -(n_images * evidence) + 0.5 * z.square().sum(), evidence, operator

        optimizer = torch.optim.LBFGS([z, noise_logs], max_iter=args.evaluations,
                                      max_eval=args.evaluations, history_size=10,
                                      line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            t = time.time()
            loss, evidence, _ = objective()
            loss.backward()
            history.append({"update": update, "loss": float(loss), "evidence": float(evidence),
                            "z_norm": float(z.detach().norm()),
                            "noise_parameters": noise_logs.detach().exp().tolist(),
                            "seconds": time.time() - t})
            print(json.dumps(history[-1]), flush=True)
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            _, evidence, operator = objective()
        hidden_now = prior_hidden.field(z.detach()).numpy()
        updates.append({
            "update": update, "setup_seconds": setup_seconds,
            "frozen_operator": operator_agreement(truth, operator.cpu().numpy()),
            "evidence_frozen": float(evidence),
            "hidden_correlation": float(np.corrcoef(hidden_now[mask], true.hidden_c[mask])[0, 1]),
            "hidden_rms_error": float(np.sqrt(np.mean((hidden_now[mask] - true.hidden_c[mask]) ** 2))),
        })
        if held_out_np is not None:
            updates[-1]["held_out"] = evidence_of(operator.cpu().numpy(), held_out_np)
        print(json.dumps(updates[-1]), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final = medium_of(z)
    scores: dict[str, dict] = {}
    operators = {"true": truth}
    for name, medium in (("start", visible), ("final", final)):
        operator = fit.operator(medium, device)
        scores[name] = {"operator": operator_agreement(truth, operator)}
        operators[name] = operator
        np.save(out / f"op_{name}.npy", operator.astype(np.float32))
    for name, operator in operators.items():
        scores.setdefault(name, {}).update(evidence_of(operator, images_np))
        if held_out_np is not None:
            scores[name]["held_out"] = evidence_of(operator, held_out_np)
    hidden = prior_hidden.field(z.detach()).numpy()
    np.save(out / "hidden.npy", hidden.astype(np.float32))
    result = {
        "scores": scores, "updates": updates, "history": history,
        "hidden_correlation": float(np.corrcoef(hidden[mask], true.hidden_c[mask])[0, 1]),
        "hidden_rms_error": float(np.sqrt(np.mean((hidden[mask] - true.hidden_c[mask]) ** 2))),
        "hidden_rms_true": float(np.sqrt(np.mean(true.hidden_c[mask] ** 2))),
        "prior_std": prior_hidden.std, "prior_correlation": correlation, "prior_r2": r2,
        "args": vars(args), "seconds": time.time() - start,
        **{k: run_provenance[k] for k in ("config_hash", "root_seed", "git_commit")},
    }
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(scores, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
