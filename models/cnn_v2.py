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

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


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

    def __post_init__(self) -> None:
        if self.architecture == "local_global":
            if self.context != 400:
                raise ValueError("the local_global architecture requires a 400 bp context")
            if self.visible_context is not None:
                raise ValueError("visible context masking is not supported by the local_global architecture")
            if self.kernel_size <= 1 or self.kernel_size % 2 == 0:
                raise ValueError("local_global kernel_size must be an odd integer greater than one")
        if self.visible_context is None:
            return
        if self.architecture != "dilated":
            raise ValueError("visible context masking requires the dilated architecture")
        if not 0 < self.visible_context < self.context or self.visible_context % 2:
            raise ValueError("visible context must be a positive even length smaller than the input context")

    def to_dict(self) -> dict:
        return asdict(self)


def dilation_schedule(context: int, stem_kernel_size: int = 11) -> tuple[int, ...]:
    """Return powers-of-two dilations whose receptive field covers ``context``.

    Each residual block contains one width-3 dilated convolution, adding
    ``2 * dilation`` bases to the receptive field.
    """
    if context <= 0 or context % 2:
        raise ValueError(f"context must be a positive even integer, got {context}")
    if stem_kernel_size <= 0 or stem_kernel_size % 2 == 0:
        raise ValueError("stem_kernel_size must be a positive odd integer")
    dilations: list[int] = []
    receptive = stem_kernel_size
    dilation = 1
    while receptive < context:
        dilations.append(dilation)
        receptive += 2 * dilation
        dilation *= 2
    return tuple(dilations)


def receptive_field(kernel_size: int, dilations: tuple[int, ...] = (), n_layers: int = 1) -> int:
    """Receptive field of the plain or dilated architecture."""
    if dilations:
        return kernel_size + 2 * sum(dilations)
    return 1 + n_layers * (kernel_size - 1)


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

    local_context = 80

    def __init__(self, context: int, channels: int, kernel_size: int, dropout: float):
        super().__init__()
        if context != 400:
            raise ValueError("the local_global architecture requires a 400 bp context")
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
        """Return one centre-position logit for a 400 bp sequence."""
        if x.ndim != 3 or x.shape[1] != 4:
            raise ValueError(f"expected input shape (batch, 4, length), got {tuple(x.shape)}")
        if x.shape[-1] != self.context:
            raise ValueError(f"local_global model expects {self.context} bases, got {x.shape[-1]}")
        local = x[..., self.local_start : self.local_start + self.local_context]
        local_features = self.local_body(local)[..., self.local_context // 2]
        global_features = self.global_blocks(self.global_stem(x))
        global_features = F.relu(self.global_norm(global_features))[..., self.context // 2]
        return self.head(torch.cat((local_features, global_features), dim=1)).squeeze(1)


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
