"""Version two CNNs for predicting acceptor usage from strand-oriented DNA sequence.

The original pilot model used three width-11 convolutions, so its receptive
field was only 31 bp regardless of whether the input was 80 or 400 bp. The
default model here uses a local width-11 stem followed by pre-activation
dilated residual blocks. Dilations double until the centre output can see the
entire requested context. For example, the 2 kb model uses dilations
1, 2, ..., 512 and has a 2,057 bp receptive field.

Input is one-hot sequence with shape ``(batch, 4, length)``. The model emits
one logit per example at the centre (acceptor junction) position.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


#: Centred window given to the dense local branch of the local_global architecture.
LOCAL_CONTEXT = 80


@dataclass(frozen=True)
class ModelConfig:
    """Serializable settings needed to reconstruct a checkpoint."""

    architecture: str = "dilated"
    context: int = 2000
    channels: int = 32
    kernel_size: int = 11
    n_layers: int = 3
    dropout: float = 0.1
    visible_context: int | None = None
    # Options below are read only by the "deep" architecture; the other
    # architectures ignore them, so existing checkpoints keep their behaviour.
    units_per_stage: int = 4
    convs_per_unit: int = 2
    norm: str = "group"
    norm_groups: int = 8
    multi_scale_head: bool = True
    positional_channels: int = 0
    separable: bool = False
    cap_receptive_field: bool = True

    def __post_init__(self) -> None:
        if self.architecture == "deep":
            if self.context <= 0 or self.context % 2:
                raise ValueError("the deep architecture requires a positive even context")
            if self.kernel_size <= 1 or self.kernel_size % 2 == 0:
                raise ValueError("deep kernel_size must be an odd integer greater than one")
            if self.units_per_stage < 1 or self.convs_per_unit < 1:
                raise ValueError("units_per_stage and convs_per_unit must be at least one")
            if self.norm not in {"batch", "group"}:
                raise ValueError("norm must be 'batch' or 'group'")
            if self.norm_groups < 1:
                raise ValueError("norm_groups must be at least one")
            if self.positional_channels < 0:
                raise ValueError("positional_channels must not be negative")
        if self.architecture == "local_global":
            if self.context <= LOCAL_CONTEXT or self.context % 2:
                raise ValueError(
                    "the local_global architecture requires an even context larger than "
                    f"the {LOCAL_CONTEXT} bp local window"
                )
            if self.visible_context is not None:
                raise ValueError("visible context masking is not supported by the local_global architecture")
            if self.kernel_size <= 1 or self.kernel_size % 2 == 0:
                raise ValueError("local_global kernel_size must be an odd integer greater than one")
        if self.visible_context is None:
            return
        if self.architecture not in {"dilated", "deep"}:
            raise ValueError("visible context masking requires the dilated or deep architecture")
        if not 0 < self.visible_context < self.context or self.visible_context % 2:
            raise ValueError("visible context must be a positive even length smaller than the input context")

    def to_dict(self) -> dict:
        return asdict(self)


def dilation_schedule(
    context: int,
    stem_kernel_size: int = 11,
    convs_per_stage: int = 1,
    cap: bool = False,
) -> tuple[int, ...]:
    """Return powers-of-two dilations whose receptive field covers ``context``.

    Each dilation stage holds ``convs_per_stage`` width-3 dilated convolutions,
    so it adds ``2 * convs_per_stage * dilation`` bases to the receptive field.
    With ``cap`` the final dilation is clamped to the smallest value that still
    covers ``context``, which avoids blocks that convolve mostly over padding:
    a 10 kb context ends ``..., 2048, 900`` instead of ``..., 2048, 4096``.
    """
    if context <= 0 or context % 2:
        raise ValueError(f"context must be a positive even integer, got {context}")
    if stem_kernel_size <= 0 or stem_kernel_size % 2 == 0:
        raise ValueError("stem_kernel_size must be a positive odd integer")
    if convs_per_stage < 1:
        raise ValueError("convs_per_stage must be at least one")
    dilations: list[int] = []
    receptive = stem_kernel_size
    dilation = 1
    while receptive < context:
        step = dilation
        if cap:
            needed = -(-(context - receptive) // (2 * convs_per_stage))
            step = max(1, min(step, needed))
        dilations.append(step)
        receptive += 2 * convs_per_stage * step
        dilation *= 2
    return tuple(dilations)


def receptive_field(
    kernel_size: int,
    dilations: tuple[int, ...] = (),
    n_layers: int = 1,
    convs_per_stage: int = 1,
) -> int:
    """Receptive field of the plain or dilated architecture."""
    if dilations:
        return kernel_size + 2 * convs_per_stage * sum(dilations)
    return 1 + n_layers * (kernel_size - 1)


def _make_norm(kind: str, channels: int, groups: int) -> nn.Module:
    """BatchNorm, or batch-size independent GroupNorm for small-batch runs."""
    if kind == "batch":
        return nn.BatchNorm1d(channels)
    if kind == "group":
        usable = min(groups, channels)
        while channels % usable:
            usable -= 1
        return nn.GroupNorm(usable, channels)
    raise ValueError(f"unknown norm: {kind!r}")


def _make_conv(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    dilation: int,
    separable: bool,
) -> nn.Module:
    """A padded dilated convolution, optionally depthwise-separable."""
    padding = dilation * (kernel_size - 1) // 2
    if not separable:
        return nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
    return nn.Sequential(
        nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
        ),
        nn.Conv1d(in_channels, out_channels, kernel_size=1),
    )


def positional_features(
    length: int,
    n_channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Signed distance from the centre plus sine/cosine pairs, ``(n, length)``.

    Convolutions are translation-equivariant, but the junction sits at a
    privileged position and the branch point and polypyrimidine tract lie at
    characteristic distances from it, so distance is given to the model
    explicitly.
    """
    if n_channels <= 0:
        raise ValueError("n_channels must be positive")
    centre = length // 2
    offset = (torch.arange(length, device=device, dtype=dtype) - centre) / max(centre, 1)
    rows = [offset]
    frequency = math.pi
    while len(rows) < n_channels:
        rows.append(torch.sin(frequency * offset))
        rows.append(torch.cos(frequency * offset))
        frequency *= 2
    return torch.stack(rows[:n_channels])


class ResidualDilatedBlock(nn.Module):
    """Pre-activation residual block with one width-3 dilated convolution."""

    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.BatchNorm1d(channels)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(self.dropout(self.activation(self.norm(x))))


class DilatedResidualCNN(nn.Module):
    """Dilated residual CNN with a receptive field covering the input context."""

    def __init__(
        self,
        context: int,
        channels: int = 32,
        kernel_size: int = 11,
        dropout: float = 0.1,
        visible_context: int | None = None,
    ):
        super().__init__()
        self.context = context
        self.channels = channels
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.masked_flank = 0 if visible_context is None else (context - visible_context) // 2
        self.dilations = dilation_schedule(context, kernel_size)
        self.receptive_field = receptive_field(kernel_size, self.dilations)
        self.stem = nn.Conv1d(4, channels, kernel_size, padding=kernel_size // 2)
        self.blocks = nn.Sequential(
            *(ResidualDilatedBlock(channels, dilation, dropout) for dilation in self.dilations)
        )
        self.final_norm = nn.BatchNorm1d(channels)
        self.head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, 4, length)`` input to centre-position logits."""
        if x.ndim != 3 or x.shape[1] != 4:
            raise ValueError(f"expected input shape (batch, 4, length), got {tuple(x.shape)}")
        if self.masked_flank:
            if x.shape[-1] != self.context:
                raise ValueError(f"masked model expects {self.context} bases, got {x.shape[-1]}")
            flank = self.masked_flank
            # All-zero channels represent unknown bases, with the junction index preserved.
            x = F.pad(x[..., flank:-flank], (flank, flank))
        features = self.blocks(self.stem(x))
        logits = self.head(F.relu(self.final_norm(features))).squeeze(1)
        return logits[:, x.shape[-1] // 2]


class LocalGlobalCNN(nn.Module):
    """Fuse a dense centre-window encoder with a full-context dilated encoder."""

    local_context = LOCAL_CONTEXT

    def __init__(self, context: int, channels: int, kernel_size: int, dropout: float):
        super().__init__()
        if context <= self.local_context or context % 2:
            raise ValueError(
                "the local_global architecture requires an even context larger than "
                f"the {self.local_context} bp local window"
            )
        if kernel_size <= 1 or kernel_size % 2 == 0:
            raise ValueError("local_global kernel_size must be an odd integer greater than one")
        self.context = context
        self.local_start = (context - self.local_context) // 2
        local_layers = (self.local_context - 2) // (kernel_size - 1) + 1
        self.local_receptive_field = 1 + local_layers * (kernel_size - 1)
        self.dilations = dilation_schedule(context, kernel_size)
        self.receptive_field = receptive_field(kernel_size, self.dilations)

        local_body: list[nn.Module] = []
        in_channels = 4
        for _ in range(local_layers):
            local_body.extend([
                nn.Conv1d(in_channels, channels, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_channels = channels
        self.local_body = nn.Sequential(*local_body)

        self.global_stem = nn.Conv1d(4, channels, kernel_size, padding=kernel_size // 2)
        self.global_blocks = nn.Sequential(
            *(ResidualDilatedBlock(channels, dilation, dropout) for dilation in self.dilations)
        )
        self.global_norm = nn.BatchNorm1d(channels)
        self.head = nn.Linear(channels * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one centre-position logit for a ``context`` bp sequence."""
        if x.ndim != 3 or x.shape[1] != 4:
            raise ValueError(f"expected input shape (batch, 4, length), got {tuple(x.shape)}")
        if x.shape[-1] != self.context:
            raise ValueError(f"local_global model expects {self.context} bases, got {x.shape[-1]}")
        local = x[..., self.local_start : self.local_start + self.local_context]
        local_features = self.local_body(local)[..., self.local_context // 2]
        global_features = self.global_blocks(self.global_stem(x))
        global_features = F.relu(self.global_norm(global_features))[..., self.context // 2]
        return self.head(torch.cat((local_features, global_features), dim=1)).squeeze(1)


class DeepResidualUnit(nn.Module):
    """Pre-activation residual unit holding ``n_convs`` dilated convolutions."""

    def __init__(
        self,
        channels: int,
        dilation: int,
        dropout: float,
        n_convs: int,
        norm: str,
        norm_groups: int,
        separable: bool,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(n_convs):
            layers.extend([
                _make_norm(norm, channels, norm_groups),
                nn.ReLU(),
                nn.Dropout1d(dropout),
                _make_conv(channels, channels, 3, dilation, separable),
            ])
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class DeepDilatedCNN(nn.Module):
    """Deeper dilated residual CNN with multi-scale fusion into the head.

    Differs from :class:`DilatedResidualCNN` in four ways: several residual
    units per dilation stage, each with several convolutions; batch-size
    independent normalisation; a head that reads the centre column of every
    stage rather than the last one alone; and optional relative-position input
    channels.
    """

    def __init__(
        self,
        context: int,
        channels: int = 32,
        kernel_size: int = 11,
        dropout: float = 0.1,
        units_per_stage: int = 4,
        convs_per_unit: int = 2,
        norm: str = "group",
        norm_groups: int = 8,
        multi_scale_head: bool = True,
        positional_channels: int = 0,
        separable: bool = False,
        cap_receptive_field: bool = True,
        visible_context: int | None = None,
    ):
        super().__init__()
        self.context = context
        self.channels = channels
        self.kernel_size = kernel_size
        self.positional_channels = positional_channels
        self.multi_scale_head = multi_scale_head
        self.masked_flank = 0 if visible_context is None else (context - visible_context) // 2
        convs_per_stage = units_per_stage * convs_per_unit
        self.dilations = dilation_schedule(
            context, kernel_size, convs_per_stage=convs_per_stage, cap=cap_receptive_field
        )
        self.receptive_field = receptive_field(
            kernel_size, self.dilations, convs_per_stage=convs_per_stage
        )

        self.stem = nn.Conv1d(
            4 + positional_channels, channels, kernel_size, padding=kernel_size // 2
        )
        self.stages = nn.ModuleList(
            nn.Sequential(
                *(
                    DeepResidualUnit(
                        channels, dilation, dropout, convs_per_unit, norm, norm_groups, separable
                    )
                    for _ in range(units_per_stage)
                )
            )
            for dilation in self.dilations
        )

        if multi_scale_head:
            # Stem plus one centre column per dilation stage.
            fused = channels * (1 + len(self.dilations))
            self.head_norm = nn.LayerNorm(fused)
            self.head = nn.Linear(fused, 1)
        else:
            self.final_norm = _make_norm(norm, channels, norm_groups)
            self.head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, 4, length)`` input to centre-position logits."""
        if x.ndim != 3 or x.shape[1] != 4:
            raise ValueError(f"expected input shape (batch, 4, length), got {tuple(x.shape)}")
        if self.masked_flank:
            if x.shape[-1] != self.context:
                raise ValueError(f"masked model expects {self.context} bases, got {x.shape[-1]}")
            flank = self.masked_flank
            # All-zero channels represent unknown bases, with the junction index preserved.
            x = F.pad(x[..., flank:-flank], (flank, flank))
        length = x.shape[-1]
        centre = length // 2
        if self.positional_channels:
            encoding = positional_features(length, self.positional_channels, x.device, x.dtype)
            x = torch.cat((x, encoding.expand(x.shape[0], -1, -1)), dim=1)

        features = self.stem(x)
        collected = [features[..., centre]] if self.multi_scale_head else []
        for stage in self.stages:
            features = stage(features)
            if self.multi_scale_head:
                collected.append(features[..., centre])
        if self.multi_scale_head:
            fused = self.head_norm(torch.cat(collected, dim=1))
            return self.head(fused).squeeze(1)
        logits = self.head(F.relu(self.final_norm(features))).squeeze(1)
        return logits[:, centre]


class SpliceCNN(nn.Module):
    """Legacy plain CNN retained for reproducing the 80 bp pilot."""

    def __init__(
        self,
        channels: int = 32,
        kernel_size: int = 11,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd so 'same' padding stays centred")
        layers: list[nn.Module] = []
        in_channels = 4
        for _ in range(n_layers):
            layers.extend([
                nn.Conv1d(in_channels, channels, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_channels = channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv1d(channels, 1, kernel_size=1)
        self.receptive_field = receptive_field(kernel_size, n_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.body(x)).squeeze(1)
        return logits[:, x.shape[-1] // 2]


def build_model(config: ModelConfig | dict) -> nn.Module:
    """Construct a model from a dataclass or checkpoint dictionary."""
    if isinstance(config, dict):
        config = ModelConfig(**config)
    if config.architecture == "dilated":
        return DilatedResidualCNN(
            context=config.context,
            channels=config.channels,
            kernel_size=config.kernel_size,
            dropout=config.dropout,
            visible_context=config.visible_context,
        )
    if config.architecture == "deep":
        return DeepDilatedCNN(
            context=config.context,
            channels=config.channels,
            kernel_size=config.kernel_size,
            dropout=config.dropout,
            units_per_stage=config.units_per_stage,
            convs_per_unit=config.convs_per_unit,
            norm=config.norm,
            norm_groups=config.norm_groups,
            multi_scale_head=config.multi_scale_head,
            positional_channels=config.positional_channels,
            separable=config.separable,
            cap_receptive_field=config.cap_receptive_field,
            visible_context=config.visible_context,
        )
    if config.architecture == "local_global":
        return LocalGlobalCNN(
            context=config.context,
            channels=config.channels,
            kernel_size=config.kernel_size,
            dropout=config.dropout,
        )
    if config.architecture == "plain":
        return SpliceCNN(
            channels=config.channels,
            kernel_size=config.kernel_size,
            n_layers=config.n_layers,
            dropout=config.dropout,
        )
    raise ValueError(f"unknown architecture: {config.architecture!r}")


def config_from_checkpoint(saved: dict) -> ModelConfig:
    """Read model settings, including compatibility with old pilot checkpoints."""
    if "model_config" in saved:
        return ModelConfig(**saved["model_config"])
    return ModelConfig(architecture="plain", context=int(saved["context"]))


def codes_to_one_hot(codes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert A/C/G/T/N codes (0..4) to ``(batch, 4, length)`` one-hot."""
    if codes.ndim != 2:
        raise ValueError(f"expected code shape (batch, length), got {tuple(codes.shape)}")
    codebook = torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]],
        device=codes.device,
        dtype=dtype,
    )
    return codebook[codes.long()].permute(0, 2, 1).contiguous()


def usage_loss(logits: torch.Tensor, usage: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Binary cross-entropy between predicted logits and 0-1 usage targets."""
    return F.binary_cross_entropy_with_logits(logits, usage.float(), weight=weight)


def predict_usage(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Predicted usage in [0, 1]."""
    return torch.sigmoid(model(x))
