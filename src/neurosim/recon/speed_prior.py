"""Conditional diffusion prior of the skull sound speed given the CT (docs/PLAN-skull-speed.md,
step 5, later version).

The model learns p(c_true | CT) on the run's acoustic box. Model space is the residual of
the CT prior's published speed map (`ct.acoustics.hu_to_acoustic`, `c_ct`):

    x0 = (c_true - c_ct) / speed_scale

which holds both what a better CT map would fix (blur, calibration, soft tissue) and what no
CT can see (`hidden_c`), so the posterior mean is a learned CT map and the spread is the
uncertainty left. The network sees the noisy residual and two conditioning channels, the CT
numbers (HU / hu_scale) and a mask of the real box; the box (57 x 57 x 62 nodes in the demo)
is zero-padded at the far end of each axis to `padded`, and the loss covers the real box
only. Training reuses the project's schedule, U-Net, EMA and seed streams (`recon.diffusion`,
`recon.unet`, `recon.train`, `recon.seeding`).
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from neurosim.common.config import field, from_dict
from neurosim.common.seeding import SeedTree
from neurosim.recon.diffusion import DiffusionConfig, GaussianDiffusion
from neurosim.recon.seeding import TRAINING_STREAM, TrainingDraw, configure_torch, torch_generator
from neurosim.recon.train import TrainConfig, _update_ema
from neurosim.recon.unet import UNet, UNetConfig, build_unet

N_CONDITIONS = 2  # CT numbers and the box mask


@dataclass(frozen=True)
class SpeedPriorConfig:
    """Model space, network, schedule and optimisation of the speed prior."""

    speed_scale: float = field(
        300.0, gt=0.0,
        doc="residual scale [m/s]; about the rms of hidden_c in the skull (260 m/s, seed 0), "
        "so the residual is of order 1 where it matters",
    )
    hu_scale: float = field(1000.0, gt=0.0, doc="CT numbers are divided by this [HU]")
    padded: tuple[int, int, int] = field((64, 64, 64), ge=1, doc="box padded to this shape")
    unet: UNetConfig = field(
        default_factory=lambda: UNetConfig(
            base_channels=32, channel_multipliers=(1, 2, 4, 8), dims=3,
            in_channels=1 + N_CONDITIONS,
        ),
        doc="denoiser; 64 -> 8 nodes at the lowest level, about 3 mm per node there",
    )
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig, doc="noise schedule")
    training: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            n_steps=20000, batch_size=4, learning_rate=2e-4, warmup_steps=500,
            ema_decay=0.999, eval_every=1000, eval_images=32, num_threads=4,
        ),
        doc="optimisation",
    )

    def __post_init__(self) -> None:
        if self.unet.in_channels != 1 + N_CONDITIONS:
            raise ValueError(f"unet.in_channels must be {1 + N_CONDITIONS}")
        if any(n % self.unet.downsampling for n in self.padded):
            raise ValueError("padded sides must be divisible by the U-Net downsampling")


def _pad(arrays: np.ndarray, padded: tuple[int, int, int]) -> np.ndarray:
    """Zero-pad (N, nx, ny, nz) at the far end of each spatial axis to (N, *padded)."""
    extra = [(0, 0)] + [(0, p - n) for p, n in zip(padded, arrays.shape[1:])]
    if any(e[1] < 0 for e in extra):
        raise ValueError(f"box {arrays.shape[1:]} is larger than padded {padded}")
    return np.pad(arrays, extra)


def model_inputs(
    hu: np.ndarray, c_ct: np.ndarray, cfg: SpeedPriorConfig
) -> np.ndarray:
    """Conditioning channels, float32, (N, N_CONDITIONS, *padded).

    hu: CT numbers on the box [HU], (N, nx, ny, nz); c_ct: the CT prior's speed [m/s], same
    shape (only its shape is used: the mask marks the real box).
    """
    hu = np.asarray(hu, dtype=np.float32)
    if hu.shape != np.shape(c_ct):
        raise ValueError("hu and c_ct differ in shape")
    mask = np.ones(hu.shape, dtype=np.float32)
    return np.stack(
        [_pad(hu / cfg.hu_scale, cfg.padded), _pad(mask, cfg.padded)], axis=1
    ).astype(np.float32)


def to_model(c_true: np.ndarray, c_ct: np.ndarray, cfg: SpeedPriorConfig) -> np.ndarray:
    """Residual in model space, float32, (N, 1, *padded); speeds [m/s], (N, nx, ny, nz)."""
    residual = (np.asarray(c_true, np.float64) - np.asarray(c_ct, np.float64)) / cfg.speed_scale
    return _pad(residual.astype(np.float32), cfg.padded)[:, None]


def speed_tensor(x: torch.Tensor, c_ct: torch.Tensor, cfg: SpeedPriorConfig) -> torch.Tensor:
    """Speed maps [m/s], (N, nx, ny, nz), from model-space residuals (N, 1, *padded) and the
    CT prior's speed of the box, (nx, ny, nz) or (N, nx, ny, nz); differentiable in `x`, in
    the dtype of `c_ct`."""
    nx, ny, nz = c_ct.shape[-3:]
    return c_ct + cfg.speed_scale * x[:, 0, :nx, :ny, :nz].to(c_ct.dtype)


def to_speed(
    x: np.ndarray, c_ct: np.ndarray, cfg: SpeedPriorConfig
) -> np.ndarray:
    """`speed_tensor` on arrays, in float64 and returned as float32."""
    speed = speed_tensor(torch.from_numpy(np.asarray(x)),
                         torch.from_numpy(np.asarray(c_ct, np.float64)), cfg)
    return speed.numpy().astype(np.float32)


class ConditionedDenoiser(nn.Module):
    """``(x_t, t) -> v`` with the conditioning channels of the batch fixed by `condition`, so
    `recon.diffusion` can use it as an unconditional model."""

    def __init__(self, unet: UNet):
        super().__init__()
        self.unet = unet
        self.conditions: torch.Tensor | None = None

    def condition(self, conditions: torch.Tensor) -> "ConditionedDenoiser":
        """Set the conditioning channels, (batch, N_CONDITIONS, *padded) or (1, ...)."""
        self.conditions = conditions
        return self

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.conditions is None:
            raise ValueError("call condition() first")
        conditions = self.conditions.expand(x.shape[0], *self.conditions.shape[1:])
        return self.unet(torch.cat((x, conditions), dim=1), t)


def masked_v_loss(
    diffusion: GaussianDiffusion,
    model: ConditionedDenoiser,
    x0: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Mean squared v error over the real box (the mask channel), per sample, (batch,)."""
    mask = model.conditions[:, 1:2]
    error = (model(diffusion.q_sample(x0, t, noise), t) - diffusion.v_target(x0, t, noise))
    return (error.square() * mask).flatten(1).sum(1) / mask.flatten(1).sum(1)


@dataclass(frozen=True)
class SpeedPriorResult:
    """Outcome of `train_speed_prior`: the averaged weights of the evaluation with the lowest
    held-out loss (eval mode, the ones to use) and its step, the loss history, steps done and
    wall time [s]."""

    ema_model: ConditionedDenoiser
    history: list[dict[str, Any]]
    steps_completed: int
    wall_seconds: float
    best_step: int


def train_speed_prior(
    cfg: SpeedPriorConfig,
    train: tuple[np.ndarray, np.ndarray],
    heldout: tuple[np.ndarray, np.ndarray],
    tree: SeedTree,
    device: str = "cpu",
    on_eval: Callable[[dict[str, Any]], None] | None = None,
) -> SpeedPriorResult:
    """Train the conditional denoiser.

    train, heldout: (x0, conditions) of `to_model` and `model_inputs`; the held-out pair is
        for logging and for choosing the weights: the masked v loss at the noise levels
        `eval_alpha_bars` with fixed noise. The averaged weights of the evaluation with the
        lowest mean of those losses are returned, not the last ones (the held-out loss at the
        lowest noise level rose after step 11 000 of the D-035 training: overfitting).
    tree: seed tree; stream `diffusion_training` with the sub-indices of `TrainingDraw`.
    """
    train_cfg = cfg.training
    configure_torch(train_cfg.num_threads)
    diffusion = GaussianDiffusion(cfg.diffusion)
    x_train, c_train = (torch.from_numpy(a).to(device) for a in train)
    x_held, c_held = (torch.from_numpy(a[: train_cfg.eval_images]).to(device) for a in heldout)
    held_noise = torch.randn(
        x_held.shape, generator=torch_generator(tree, TRAINING_STREAM, TrainingDraw.HELDOUT_NOISE)
    ).to(device)
    unet = build_unet(cfg.unet, torch_generator(tree, TRAINING_STREAM, TrainingDraw.WEIGHT_INIT))
    model = ConditionedDenoiser(unet).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )
    batches = torch_generator(tree, TRAINING_STREAM, TrainingDraw.BATCHES)
    wall_limit = (float("inf") if train_cfg.max_wall_minutes is None
                  else 60.0 * train_cfg.max_wall_minutes)
    history: list[dict[str, Any]] = []
    recent: list[float] = []
    best_loss, best_step, best_state = float("inf"), 0, None
    start = time.perf_counter()
    step = 0
    for step in range(1, train_cfg.n_steps + 1):
        for group in optimiser.param_groups:
            group["lr"] = train_cfg.learning_rate * min(1.0, step / (train_cfg.warmup_steps + 1))
        index = torch.randint(0, x_train.shape[0], (train_cfg.batch_size,), generator=batches)
        t = torch.randint(0, diffusion.n_timesteps, (train_cfg.batch_size,), generator=batches)
        x0 = x_train[index.to(device)]
        noise = torch.randn(x0.shape, generator=batches).to(device)
        model.condition(c_train[index.to(device)])
        optimiser.zero_grad(set_to_none=True)
        loss = masked_v_loss(diffusion, model, x0, t.to(device), noise).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
        optimiser.step()
        recent.append(float(loss.detach()))
        _update_ema(ema, model, train_cfg.ema_decay, step)
        out_of_time = time.perf_counter() - start > wall_limit
        if step % train_cfg.eval_every == 0 or step == train_cfg.n_steps or out_of_time:
            held = {}
            with torch.no_grad():
                ema.condition(c_held)
                for alpha_bar in train_cfg.eval_alpha_bars:
                    timestep = diffusion.timestep_for_alpha_bar(alpha_bar)
                    t_held = torch.full((x_held.shape[0],), timestep, device=device)
                    held[f"{alpha_bar:g}"] = float(
                        masked_v_loss(diffusion, ema, x_held, t_held, held_noise).mean()
                    )
            record = {"step": step, "train_loss": float(np.mean(recent)), "heldout_v": held,
                      "seconds": time.perf_counter() - start}
            history.append(record)
            recent = []
            if float(np.mean(list(held.values()))) < best_loss:
                best_loss, best_step = float(np.mean(list(held.values()))), step
                best_state = {k: v.detach().clone() for k, v in ema.state_dict().items()}
            if on_eval is not None:
                on_eval(record)
        if out_of_time:
            break
    if best_state is not None:
        ema.load_state_dict(best_state)
    ema.conditions = None
    return SpeedPriorResult(ema.eval(), history, step, time.perf_counter() - start, best_step)


def load_speed_prior(path: str, device: str | torch.device,
                     ) -> tuple[ConditionedDenoiser, SpeedPriorConfig]:
    """The averaged weights of a `scripts/train_speed_prior.py` checkpoint, in eval mode and
    without gradients for its parameters."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = from_dict(SpeedPriorConfig, checkpoint["config"])
    model = ConditionedDenoiser(UNet(cfg.unet))
    model.load_state_dict(checkpoint["ema_state"])
    return model.to(device).eval().requires_grad_(False), cfg


def sample_speed_maps(
    model: ConditionedDenoiser,
    cfg: SpeedPriorConfig,
    hu: np.ndarray,
    c_ct: np.ndarray,
    n_samples: int,
    generator: torch.Generator,
    n_steps: int,
    batch_size: int = 8,
) -> np.ndarray:
    """Draw speed maps of one box from the prior [m/s], float32, (n_samples, nx, ny, nz).

    hu, c_ct: the box's CT numbers [HU] and CT prior speed [m/s], (nx, ny, nz).
    generator: CPU generator of the draws (a `recon_sampling` stream).
    n_steps: denoiser evaluations per sample (ancestral sampling).
    """
    device = next(model.parameters()).device
    conditions = torch.from_numpy(model_inputs(hu[None], c_ct[None], cfg)).to(device)
    model.condition(conditions)
    diffusion = GaussianDiffusion(cfg.diffusion)
    out = []
    with torch.no_grad():
        for first in range(0, n_samples, batch_size):
            n = min(batch_size, n_samples - first)
            x = diffusion.ancestral_sample(model, (n, 1, *cfg.padded), generator, n_steps=n_steps)
            out.append(to_speed(x.cpu().numpy(), c_ct, cfg))
    model.conditions = None
    return np.concatenate(out)
