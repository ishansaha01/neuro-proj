"""Estimate a subject's skull sound speed with the learned speed prior, guided by its images
(D-035, second stage; docs/PLAN-skull-speed.md experiment 11).

Usage: ``python scripts/guide_skull_speed3d.py --config configs/sim3d_demo.yaml --seed 0
--subject outputs/recon3d/seed0 --run outputs/sim3d/run3d.h5 --prior-data
outputs/prior3d/dataset.npz --checkpoint outputs/speed_prior/speed_prior.pt
--out outputs/guide_speed/seed0 --device cuda``.

The speed map is `c = c_ct + speed_scale * x` (`recon.speed_prior`): the CT formula's map of
the subject's CT plus a residual `x` drawn from the conditional diffusion prior given the CT.
Sampling is plug-and-play (DiffPIR: Zhu et al. 2023, CVPR workshops): at every one of
`--steps` reverse steps, the denoiser's estimate `x0_hat` is replaced by the proximal data step
(`recon.skull_speed3d.proximal_lbfgs`, at most `--evaluations` evaluations)

    argmax_x  n_images * (log evidence per image of the images under the operator of c(x))
              - |x - x0_hat|^2 / (2 (1 - alpha_bar_t)),

and the next iterate is the ancestral step from it (`recon.diffusion.GaussianDiffusion.sample`,
`eta = 1`). `1 - alpha_bar_t` is the variance of `x0` given `x_t` for a unit-variance prior,
the Gaussian approximation of `p(x0 | x_t)` that decoupled annealing also uses (DAPS: Zhang et
al. 2025, CVPR); assumed, to verify. The evidence is 8a's: the blood volume integrated out
under the Gaussian prior of the training heads, the speckle noise `a + b ybar^2` fitted along
(`recon.evidence_torch`). Rays are frozen in the medium of the current `x0_hat` at the first
step and every `--refreeze-every` steps after (`recon.skull_fit3d`); density, absorption and
the skull's outline are the true ones, as in experiment 8a (an idealised CT for everything but
the speed).

`--step-basis` sets the variable of the proximal step (experiment 11b): `voxels`, the residual
`x` itself; `skull`, the white noise `z` of experiment 8a's Gaussian hidden-speed prior
(`recon.skull_speed3d.GaussianHiddenSpeed`), the step being its field over `speed_scale`. The
skull basis restricts the step to the skull and to fields of the simulator's correlation
length (the oracle statistics of 8a), and preconditions it as in 8a; the proximal penalty
stays `|x - x0_hat|^2 / (2 (1 - alpha_bar_t))`, with no Gaussian prior term.

The truth scores the result only. The CT formula's map (`start`), the denoiser's first
estimate (`prior_mean`: E[x0 | x_T], the prior's mean given the CT) and the final map are
re-traced, their operators compared with `op_skull_das` and saved as `op_<name>.npy`, and their
speed compared with the true one in the skull (hidden part: the map minus the CT-visible speed,
against `hidden_c`). Writes `result.json` and `speeds.npz`.

Scale (demo): as `refine_skull_speed3d.py` per evaluation (about 55 s on an A100), plus a
freeze (about 5 min) every `--refreeze-every` steps and a re-trace per scored map; with 12 steps
of 8 evaluations about 2.5 h; with 6 steps of 30 evaluations (experiment 11b) about 3.5 h.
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

from neurosim.common.seeding import SeedTree
from neurosim.data.volume import ct_volume_medium, probe_frame
from neurosim.recon.control3d import run_ct
from neurosim.recon.diffusion import GaussianDiffusion
from neurosim.recon.evidence_torch import (
    NOISE_STARTS,
    fit_signal_noise,
    log_evidence,
    prior_tensors,
    signal_noise_variance,
)
from neurosim.recon.metrics import operator_agreement
from neurosim.recon.seeding import SAMPLING_STREAM, torch_generator
from neurosim.recon.skull_fit3d import skull_fit_subject
from neurosim.recon.skull_speed3d import frozen_operator, gaussian_hidden_speed, proximal_lbfgs
from neurosim.recon.speed_prior import load_speed_prior, model_inputs, speed_tensor
from neurosim.recon.volume_inverse import GAUSSIAN_PRIOR_COMPONENTS, gaussian_prior

# Sub-indices of the `recon_sampling` stream for guided draws: 100 + draw. Below 100 are
# `scripts/sample_speed_prior.py`'s unguided draws (0, and 1 + held-out head).
GUIDED_DRAWS = 100


def main(argv: list[str]) -> int:
    """Run the guided sampling and write its result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--subject", required=True, help="export_operators3d.py --out")
    parser.add_argument("--run", required=True, help="run_sim3d.py output (images and CT)")
    parser.add_argument("--prior-data", required=True, help="make_prior3d_dataset.py --out")
    parser.add_argument("--checkpoint", required=True, help="train_speed_prior.py --out")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=12, help="reverse diffusion steps")
    parser.add_argument("--evaluations", type=int, default=8, help="per proximal step")
    parser.add_argument("--refreeze-every", type=int, default=3)
    parser.add_argument("--draw", type=int, default=0, help="which guided draw")
    parser.add_argument("--step-basis", choices=("voxels", "skull"), default="voxels",
                        help="variable of the proximal step")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    start = time.time()
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fit = skull_fit_subject(args.config, args.seed, args.subject)
    tree = SeedTree(args.seed)
    frame = probe_frame(fit.head, fit.cfg)
    medium_ct, hu, _ = ct_volume_medium(run_ct(args.run, args.seed, fit.head.grid), frame,
                                        fit.grid, fit.cfg, tree)
    c_ct = medium_ct.sound_speed.astype(np.float64)
    c_ct_t = torch.from_numpy(c_ct)
    model, prior_cfg = load_speed_prior(args.checkpoint, device)
    model.condition(torch.from_numpy(model_inputs(hu[None], c_ct[None], prior_cfg)).to(device))
    diffusion = GaussianDiffusion(prior_cfg.diffusion)

    images_np = fit.images(args.run, "noisy")
    images = torch.from_numpy(images_np).to(device)
    n_images = images_np.shape[1]
    floor_t = torch.from_numpy(fit.floor.astype(np.float64)).to(device)
    prior_np = gaussian_prior(np.load(args.prior_data)["train"], GAUSSIAN_PRIOR_COMPONENTS)
    prior_t = prior_tensors(prior_np, device)
    cell_volume = fit.subject.cell_volume
    pixel_mean = images.mean(dim=1)
    # On the CPU with `x`: L-BFGS gathers its parameters' gradients into one vector.
    noise_logs = torch.tensor(np.log(NOISE_STARTS[0]), dtype=torch.float64, requires_grad=True)

    def evidence_of(operator: torch.Tensor) -> torch.Tensor:
        variance = signal_noise_variance(pixel_mean, *noise_logs.exp().to(device))
        return log_evidence(operator.double() / floor_t[:, None], images, prior_t, cell_volume,
                            variance)

    def speed_of(x: torch.Tensor) -> torch.Tensor:
        return speed_tensor(x, c_ct_t, prior_cfg)[0]

    basis = None
    if args.step_basis == "skull":
        micro = fit.cfg.head.microstructure
        hidden_prior = gaussian_hidden_speed(fit.visible.sound_speed, fit.skull, fit.grid.spacing,
                                             micro.hidden_correlation, micro.porosity_r2)
        padding = [p for n, size in zip(reversed(fit.grid.shape), reversed(prior_cfg.padded))
                   for p in (0, size - n)]

        def skull_step(z: torch.Tensor) -> torch.Tensor:
            step = hidden_prior.field(z) / prior_cfg.speed_scale
            return torch.nn.functional.pad(step, padding)[None, None]

        basis = (skull_step, fit.grid.shape)

    def hidden_scores(speed: np.ndarray) -> dict[str, float]:
        """The map's hidden part (minus the CT-visible speed) against `hidden_c`, and its
        speed error, in the skull."""
        hidden = (speed - fit.visible.sound_speed)[fit.skull]
        error = (speed - fit.true.sound_speed)[fit.skull]
        return {"hidden_correlation": float(np.corrcoef(hidden, fit.true.hidden_c[fit.skull])[0, 1]),
                "speed_rms_error_skull": float(np.sqrt(np.mean(error**2)))}

    history: list[dict] = []
    steps: list[dict] = []
    frozen: dict = {}
    anchors: dict[str, np.ndarray] = {}

    def project(x0_hat: torch.Tensor, t: int) -> torch.Tensor:
        step = len(steps)
        anchor = x0_hat.detach().double().cpu()
        anchor_speed = speed_of(anchor).numpy()
        if step == 0:
            anchors["prior_mean"] = anchor_speed
        setup_seconds = None
        if step % args.refreeze_every == 0:
            frozen.clear()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            rays, delay_model, straight, setup_seconds = fit.frozen(fit.with_speed(anchor_speed),
                                                                     device)
            frozen.update(rays=rays, model=delay_model, straight=straight)
        variance = 1.0 - float(diffusion.alpha_bar[t])

        def data_loss(x: torch.Tensor) -> torch.Tensor:
            operator = frozen_operator(speed_of(x), frozen["rays"], frozen["straight"],
                                       frozen["model"])
            return -n_images * evidence_of(operator)

        def record(data: float, total: float) -> None:
            history.append({"step": step, "evidence": -data / n_images, "objective": -total,
                            "noise_parameters": noise_logs.detach().exp().tolist()})
            print(json.dumps(history[-1]), flush=True)

        x = proximal_lbfgs(data_loss, anchor, variance, args.evaluations, extra=[noise_logs],
                           record=record, basis=basis)
        speed = speed_of(x).numpy()
        steps.append({"step": step, "timestep": t, "variance": variance,
                      "setup_seconds": setup_seconds,
                      "anchor": hidden_scores(anchor_speed), "estimate": hidden_scores(speed),
                      "move_rms": float((x - anchor).square().mean().sqrt())})
        print(json.dumps(steps[-1]), flush=True)
        return x.to(x0_hat.device, x0_hat.dtype)

    generator = torch_generator(tree, SAMPLING_STREAM, GUIDED_DRAWS + args.draw)
    sample = diffusion.sample(model, (1, 1, *prior_cfg.padded), generator, n_steps=args.steps,
                              eta=1.0, project=project)
    frozen.clear()
    model.conditions = None
    final_speed = speed_of(sample.double().cpu()).numpy()

    speeds = {"start": c_ct, "prior_mean": anchors["prior_mean"], "final": final_speed}
    scores: dict[str, dict] = {}
    operators = {"true": fit.truth}
    for name, speed in speeds.items():
        operator = fit.operator(fit.with_speed(speed), device)
        operators[name] = operator
        scores[name] = {"operator": operator_agreement(fit.truth, operator), **hidden_scores(speed)}
        np.save(out / f"op_{name}.npy", operator.astype(np.float32))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for name, operator in operators.items():
        noise = fit_signal_noise(torch.from_numpy(operator / fit.floor[:, None]).to(device),
                                 images, prior_t, cell_volume)
        scores.setdefault(name, {})["signal_noise"] = dataclasses.asdict(noise)
    np.savez_compressed(out / "speeds.npz", c_true=fit.true.sound_speed,
                        c_visible=fit.visible.sound_speed, hidden_c=fit.true.hidden_c,
                        skull=fit.skull, **speeds)
    result = {
        "scores": scores, "steps": steps, "history": history, "args": vars(args),
        "seconds": time.time() - start,
        **{k: fit.provenance[k] for k in ("config_hash", "root_seed", "git_commit")},
    }
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(scores, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
