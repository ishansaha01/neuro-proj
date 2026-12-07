"""recon.speed_prior: model space, conditioning, training and sampling on a tiny box."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neurosim.common.seeding import SeedTree
from neurosim.recon.diffusion import DiffusionConfig
from neurosim.recon.seeding import SAMPLING_STREAM, torch_generator
from neurosim.recon.speed_prior import (
    SpeedPriorConfig,
    model_inputs,
    sample_speed_maps,
    to_model,
    to_speed,
    train_speed_prior,
)
from neurosim.recon.train import TrainConfig
from neurosim.recon.unet import UNetConfig

BOX = (6, 7, 5)


def _cfg(n_steps: int = 3) -> SpeedPriorConfig:
    return SpeedPriorConfig(
        padded=(8, 8, 8),
        unet=UNetConfig(base_channels=8, channel_multipliers=(1, 2), dims=3, in_channels=3,
                        attention=False),
        diffusion=DiffusionConfig(n_timesteps=20),
        training=TrainConfig(n_steps=n_steps, batch_size=2, warmup_steps=0, eval_every=2,
                             eval_images=2),
    )


def _boxes(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    hu = rng.uniform(-100, 1500, (n, *BOX)).astype(np.float32)
    c_ct = (1500 + 0.9 * np.maximum(hu, 0)).astype(np.float32)
    c_true = (c_ct + rng.normal(0, 200, c_ct.shape)).astype(np.float32)
    return hu, c_ct, c_true


def test_model_space_round_trip_and_padding():
    cfg = _cfg()
    hu, c_ct, c_true = _boxes(3)
    x = to_model(c_true, c_ct, cfg)
    assert x.shape == (3, 1, 8, 8, 8)
    assert not x[:, :, BOX[0]:].any() and not x[:, :, :, BOX[1]:].any()
    np.testing.assert_allclose(to_speed(x, c_ct, cfg), c_true, atol=1e-2)
    conditions = model_inputs(hu, c_ct, cfg)
    assert conditions.shape == (3, 2, 8, 8, 8)
    assert conditions[:, 1].sum() == 3 * np.prod(BOX)  # the mask covers the real box only
    with pytest.raises(ValueError, match="larger"):
        to_model(np.zeros((1, 9, 1, 1)), np.zeros((1, 9, 1, 1)), cfg)


def test_training_runs_logs_and_samples_have_the_box_shape():
    cfg = _cfg()
    hu, c_ct, c_true = _boxes(4)
    data = (to_model(c_true, c_ct, cfg), model_inputs(hu, c_ct, cfg))
    result = train_speed_prior(cfg, data, data, SeedTree(0))
    assert result.steps_completed == 3 and len(result.history) == 2
    assert all(np.isfinite(r["train_loss"]) for r in result.history)
    draws = sample_speed_maps(result.ema_model, cfg, hu[0], c_ct[0], 3,
                              torch_generator(SeedTree(0), SAMPLING_STREAM, 0), n_steps=4,
                              batch_size=2)
    assert draws.shape == (3, *BOX) and np.isfinite(draws).all()
    again = sample_speed_maps(result.ema_model, cfg, hu[0], c_ct[0], 3,
                              torch_generator(SeedTree(0), SAMPLING_STREAM, 0), n_steps=4,
                              batch_size=2)
    np.testing.assert_array_equal(draws, again)  # seeded


def test_training_is_reproducible():
    cfg = _cfg(2)
    hu, c_ct, c_true = _boxes(4)
    data = (to_model(c_true, c_ct, cfg), model_inputs(hu, c_ct, cfg))
    first = train_speed_prior(cfg, data, data, SeedTree(1)).ema_model.state_dict()
    second = train_speed_prior(cfg, data, data, SeedTree(1)).ema_model.state_dict()
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_training_returns_the_weights_with_the_lowest_heldout_loss():
    """Evaluations at steps 2, 4 and 5; with this seed the held-out loss is lowest at step 4,
    so the weights returned are those of a run stopped there, not the last ones (the averaged
    weights at a step do not depend on later steps)."""
    cfg = _cfg(5)
    hu, c_ct, c_true = _boxes(4)
    data = (to_model(c_true, c_ct, cfg), model_inputs(hu, c_ct, cfg))
    result = train_speed_prior(cfg, data, data, SeedTree(5))
    losses = {r["step"]: np.mean(list(r["heldout_v"].values())) for r in result.history}
    assert result.best_step == min(losses, key=losses.get) == 4
    stopped = train_speed_prior(_cfg(4), data, data, SeedTree(5)).ema_model
    best, expected = result.ema_model.state_dict(), stopped.state_dict()
    assert all(torch.equal(best[k], expected[k]) for k in best)
    assert result.history[-1]["step"] == 5
