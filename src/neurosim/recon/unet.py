"""Small time-conditioned U-Net for single-channel images (the denoiser of the prior).

Layout after Ho et al. (2020), "Denoising diffusion probabilistic models",
appendix B: residual blocks with GroupNorm and SiLU, a sinusoidal timestep
embedding added inside every block, stride-2 downsampling, nearest-neighbour
upsampling, skip connections by concatenation, and one self-attention block at
the lowest resolution.

Parameter counts (`count_parameters`):
    configs/prior_default.yaml (base 16, multipliers 1-2-4-8, 1 block per level): 1,947,633
    configs/prior_small.yaml (base 8, multipliers 1-2, 1 block per level): 32,617
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from neurosim.common.config import field

# Longest period of the sinusoidal timestep embedding, in timesteps (Vaswani et al.
# 2017, "Attention is all you need", section 3.5; reused by Ho et al. 2020).
_MAX_PERIOD = 10_000.0
# Width of the timestep embedding relative to the base channel count (Ho et al. 2020).
_TIME_WIDTH_FACTOR = 4


@dataclass(frozen=True)
class UNetConfig:
    """Size of the U-Net. The image side must be divisible by ``2 ** (levels - 1)``."""

    base_channels: int = field(16, ge=2, doc="Channels at full resolution (even).")
    channel_multipliers: tuple[int, ...] = field(
        (1, 2, 4, 8),
        ge=1,
        doc="Channel count of each resolution level as a multiple of base_channels; "
        "the resolution halves between levels.",
    )
    blocks_per_level: int = field(1, ge=1, doc="Residual blocks per level on each path.")
    norm_groups: int = field(8, ge=1, doc="Groups of every GroupNorm.")
    attention: bool = field(
        True, doc="Self-attention between the two residual blocks at the lowest resolution."
    )
    dims: int = field(
        2, ge=2, le=3, doc="Spatial dimensions: 2 for CBV images, 3 for CBV volumes."
    )
    in_channels: int = field(
        1,
        ge=1,
        doc="Input channels: the noisy image, then any conditioning channels concatenated "
        "to it (`recon.speed_prior`); the output always has one channel.",
    )

    def __post_init__(self) -> None:
        if not self.channel_multipliers:
            raise ValueError("channel_multipliers must not be empty")
        if self.base_channels % 2:
            raise ValueError("base_channels must be even (sinusoidal embedding)")
        for multiplier in self.channel_multipliers:
            if (self.base_channels * multiplier) % self.norm_groups:
                raise ValueError(
                    f"norm_groups {self.norm_groups} must divide every channel count, "
                    f"got {self.base_channels * multiplier}"
                )

    @property
    def downsampling(self) -> int:
        """Factor between the full and the lowest resolution."""
        return 2 ** (len(self.channel_multipliers) - 1)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of timesteps.

    t: timestep indices, shape (batch,).
    dim: embedding size (even).

    Returns float32, shape (batch, dim): ``sin(t f_k)`` then ``cos(t f_k)`` with
    frequencies ``f_k`` spaced geometrically from 1 down to 1 / 10000.
    """
    half = dim // 2
    exponent = torch.arange(half, dtype=torch.float32, device=t.device) / half
    angles = t.to(torch.float32)[:, None] * torch.exp(-math.log(_MAX_PERIOD) * exponent)[None]
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)


def upsample2(x: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbour upsampling by 2 along every spatial axis of (batch, channels, ...).

    The same values as ``interpolate(x, scale_factor=2)``, written as a broadcast so that its
    backward is a plain sum: the 3D nearest-upsample backward of torch has no deterministic GPU
    kernel, and training runs with deterministic algorithms (ROADMAP D-004).
    """
    spatial = x.shape[2:]
    index = (slice(None), slice(None)) + (slice(None), None) * len(spatial)
    target = x.shape[:2] + tuple(d for n in spatial for d in (n, 2))
    return x[index].expand(target).reshape(*x.shape[:2], *(2 * n for n in spatial))


def _conv(dims: int) -> type[nn.Module]:
    """The convolution of a spatial dimension count."""
    return nn.Conv2d if dims == 2 else nn.Conv3d


class ResidualBlock(nn.Module):
    """GroupNorm-SiLU-conv twice, with the time embedding added in between."""

    def __init__(
        self, in_channels: int, out_channels: int, time_width: int, groups: int, dims: int = 2
    ):
        super().__init__()
        conv = _conv(dims)
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = conv(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_width, out_channels)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = conv(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else conv(in_channels, out_channels, 1)
        )

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv1(nn.functional.silu(self.norm1(x)))
        time = self.time(time_embedding)
        h = h + time.reshape(*time.shape, *([1] * (x.ndim - 2)))
        h = self.conv2(nn.functional.silu(self.norm2(h)))
        return self.skip(x) + h


class SelfAttention(nn.Module):
    """Single-head self-attention over the pixels (voxels) of a feature map, with a residual."""

    def __init__(self, channels: int, groups: int, dims: int = 2):
        super().__init__()
        conv = _conv(dims)
        self.norm = nn.GroupNorm(groups, channels)
        self.query_key_value = conv(channels, 3 * channels, 1)
        self.out = conv(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, *space = x.shape
        n = math.prod(space)
        query, key, value = (
            self.query_key_value(self.norm(x)).reshape(batch, 3, channels, n).unbind(1)
        )
        weights = torch.softmax(query.transpose(1, 2) @ key / math.sqrt(channels), dim=-1)
        attended = (value @ weights.transpose(1, 2)).reshape(batch, channels, *space)
        return x + self.out(attended)


class UNet(nn.Module):
    """Denoiser network: ``(x_t, t) -> prediction`` with the shape of ``x_t``.

    forward(x, t):
        x: noisy images in model space, float32, shape (batch, in_channels, n, n) (or
            (batch, in_channels, n, n, n) with `dims` 3), with n divisible by
            `UNetConfig.downsampling`; channel 0 is the noisy image, the rest conditioning.
        t: timestep indices, integer, shape (batch,).
        Returns float32, shape (batch, 1, n, n). What the output means (here the
        v-prediction) is set by the training loss in `recon.diffusion`.

    Build it with `build_unet`, which initialises the weights from an explicit
    generator.
    """

    def __init__(self, cfg: UNetConfig):
        super().__init__()
        self.config = cfg
        base, groups, dims = cfg.base_channels, cfg.norm_groups, cfg.dims
        conv = _conv(dims)
        widths = [base * multiplier for multiplier in cfg.channel_multipliers]
        time_width = _TIME_WIDTH_FACTOR * base
        self.time_mlp = nn.Sequential(
            nn.Linear(base, time_width), nn.SiLU(), nn.Linear(time_width, time_width)
        )
        self.conv_in = conv(cfg.in_channels, base, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_widths = []
        channels = base
        for level, width in enumerate(widths):
            for _ in range(cfg.blocks_per_level):
                self.down_blocks.append(ResidualBlock(channels, width, time_width, groups, dims))
                channels = width
                skip_widths.append(channels)
            if level < len(widths) - 1:
                self.downsamples.append(conv(channels, channels, 3, stride=2, padding=1))

        self.middle1 = ResidualBlock(channels, channels, time_width, groups, dims)
        self.attention = SelfAttention(channels, groups, dims) if cfg.attention else nn.Identity()
        self.middle2 = ResidualBlock(channels, channels, time_width, groups, dims)

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level, width in reversed(list(enumerate(widths))):
            for _ in range(cfg.blocks_per_level):
                self.up_blocks.append(
                    ResidualBlock(channels + skip_widths.pop(), width, time_width, groups, dims)
                )
                channels = width
            if level > 0:
                self.upsamples.append(conv(channels, channels, 3, padding=1))

        self.norm_out = nn.GroupNorm(groups, channels)
        self.conv_out = conv(channels, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if (
            x.ndim != cfg.dims + 2
            or x.shape[1] != cfg.in_channels
            or any(n % cfg.downsampling for n in x.shape[2:])
        ):
            raise ValueError(
                f"input of shape {tuple(x.shape)}: a side is not divisible by "
                f"{cfg.downsampling}, or the shape is not (batch, {cfg.in_channels}) plus "
                f"{cfg.dims} sides"
            )
        time_embedding = self.time_mlp(timestep_embedding(t, cfg.base_channels))
        n_levels = len(cfg.channel_multipliers)

        h = self.conv_in(x)
        skips = []
        down_blocks = iter(self.down_blocks)
        for level in range(n_levels):
            for _ in range(cfg.blocks_per_level):
                h = next(down_blocks)(h, time_embedding)
                skips.append(h)
            if level < n_levels - 1:
                h = self.downsamples[level](h)

        h = self.middle2(self.attention(self.middle1(h, time_embedding)), time_embedding)

        up_blocks = iter(self.up_blocks)
        for level in range(n_levels):
            for _ in range(cfg.blocks_per_level):
                h = next(up_blocks)(torch.cat((h, skips.pop()), dim=1), time_embedding)
            if level < n_levels - 1:
                h = self.upsamples[level](upsample2(h))
        return self.conv_out(nn.functional.silu(self.norm_out(h)))


def _initialise(model: UNet, generator: torch.Generator) -> None:
    """Draw every weight from `generator`; nothing is left from torch's global generator.

    Convolutions and linear layers: Xavier-uniform weights, zero biases. The
    second convolution of every residual block and the output convolution start
    at zero, so the network starts as the zero function (Ho et al. 2020 use the
    same zero initialisation).
    """
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Conv3d, nn.Linear)):
            nn.init.xavier_uniform_(module.weight, generator=generator)
            nn.init.zeros_(module.bias)
    for module in model.modules():
        if isinstance(module, ResidualBlock):
            nn.init.zeros_(module.conv2.weight)
    nn.init.zeros_(model.conv_out.weight)


def build_unet(cfg: UNetConfig, generator: torch.Generator) -> UNet:
    """Create a U-Net whose initial weights depend only on `cfg` and `generator`."""
    model = UNet(cfg)
    _initialise(model, generator)
    return model


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
