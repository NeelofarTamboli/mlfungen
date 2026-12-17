"""Short-context CNNs for acceptor-usage prediction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _validate_model_shape(context: int | None, channels: int, kernel_size: int, n_layers: int) -> None:
    if context is not None and (type(context) is not int or context < 1):
        raise ValueError("context must be a positive integer or None")
    if type(channels) is not int or channels < 1:
        raise ValueError("channels must be a positive integer")
    if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if type(n_layers) is not int or n_layers < 1:
        raise ValueError("n_layers must be a positive integer")


def context_dilations(context: int, kernel_size: int, n_layers: int) -> tuple[int, ...]:
    """Choose positive dilations with contiguous support covering the context."""
    _validate_model_shape(context, 1, kernel_size, n_layers)
    if kernel_size == 1 and context > 1:
        raise ValueError("kernel_size=1 cannot cover context greater than 1")

    required_sum = (context - 2) // (kernel_size - 1) + 1 if context > 1 and kernel_size > 1 else 0
    dilations: list[int] = []
    for index in range(n_layers):
        remaining_layers = n_layers - index
        remaining_sum = max(0, required_sum - sum(dilations))
        candidate = 1 if not dilations else max(1, (remaining_sum + remaining_layers - 1) // remaining_layers)
        maximum_contiguous = 1 + (kernel_size - 1) * sum(dilations)
        dilations.append(min(candidate, maximum_contiguous))

    receptive_field = 1 + (kernel_size - 1) * sum(dilations)
    if receptive_field < context:
        raise ValueError(
            f"{n_layers} layers with kernel_size={kernel_size} cannot cover context={context}"
        )
    return tuple(dilations)


@dataclass(frozen=True)
class SpliceCNNConfig:
    context: int | None
    channels: int = 32
    kernel_size: int = 11
    n_layers: int = 3
    dropout: float = 0.1

    def __post_init__(self) -> None:
        _validate_model_shape(self.context, self.channels, self.kernel_size, self.n_layers)
        if type(self.dropout) not in (int, float) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.context is not None:
            context_dilations(self.context, self.kernel_size, self.n_layers)

    @property
    def dilations(self) -> tuple[int, ...]:
        if self.context is None:
            return (1,) * self.n_layers
        return context_dilations(self.context, self.kernel_size, self.n_layers)

    @property
    def receptive_field(self) -> int:
        return 1 + (self.kernel_size - 1) * sum(self.dilations)

    def to_dict(self) -> dict[str, int | float | None]:
        return {
            "context": self.context,
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "n_layers": self.n_layers,
            "dropout": float(self.dropout),
        }

    @classmethod
    def from_dict(cls, saved: Mapping[str, object]) -> SpliceCNNConfig:
        fields = {"context", "channels", "kernel_size", "n_layers", "dropout"}
        if set(saved) != fields:
            raise ValueError(f"model_config must contain exactly {sorted(fields)}")
        context = saved["context"]
        if context is not None and type(context) is not int:
            raise ValueError("model_config.context must be an integer or None")
        integer_fields = ("channels", "kernel_size", "n_layers")
        if any(type(saved[field]) is not int for field in integer_fields):
            raise ValueError("model_config channels, kernel_size, and n_layers must be integers")
        dropout = saved["dropout"]
        if type(dropout) not in (int, float):
            raise ValueError("model_config.dropout must be numeric")
        return cls(
            context=context,
            channels=saved["channels"],
            kernel_size=saved["kernel_size"],
            n_layers=saved["n_layers"],
            dropout=dropout,
        )


@dataclass(frozen=True)
class CNNCheckpointMetadata:
    format_version: int
    model_config: SpliceCNNConfig
    context: int
    target: str
    receptive_field: int

    def __post_init__(self) -> None:
        if type(self.format_version) is not int or self.format_version != 2:
            raise ValueError("checkpoint format_version must be 2")
        if type(self.context) is not int or self.context < 1:
            raise ValueError("checkpoint context must be a positive integer")
        if not isinstance(self.target, str) or not self.target:
            raise ValueError("checkpoint target must be a non-empty string")
        if self.model_config.context != self.context:
            raise ValueError("checkpoint context does not match model_config.context")
        if type(self.receptive_field) is not int or self.receptive_field != self.model_config.receptive_field:
            raise ValueError("checkpoint receptive_field does not match model_config")

    def to_dict(self) -> dict[str, object]:
        return {
            "format_version": self.format_version,
            "model_config": self.model_config.to_dict(),
            "context": self.context,
            "target": self.target,
            "receptive_field": self.receptive_field,
        }

    @classmethod
    def from_mapping(cls, saved: Mapping[str, object]) -> CNNCheckpointMetadata:
        required = {"format_version", "model_config", "context", "target", "receptive_field"}
        missing = required - set(saved)
        if missing:
            raise ValueError(f"checkpoint metadata is missing {sorted(missing)}")
        model_config = saved["model_config"]
        if not isinstance(model_config, Mapping):
            raise ValueError("checkpoint model_config must be a mapping")
        return cls(
            format_version=saved["format_version"],
            model_config=SpliceCNNConfig.from_dict(model_config),
            context=saved["context"],
            target=saved["target"],
            receptive_field=saved["receptive_field"],
        )


class SpliceCNN(nn.Module):
    """Conv1d stack with a centre-position readout."""

    def __init__(
        self,
        channels: int = 32,
        kernel_size: int = 11,
        n_layers: int = 3,
        dropout: float = 0.1,
        *,
        context: int | None = None,
    ) -> None:
        super().__init__()
        self._config = SpliceCNNConfig(
            context=context,
            channels=channels,
            kernel_size=kernel_size,
            n_layers=n_layers,
            dropout=dropout,
        )
        layers = []
        in_channels = 4
        for dilation in self._config.dilations:
            layers.extend(
                [
                    nn.Conv1d(
                        in_channels,
                        channels,
                        kernel_size,
                        padding=(kernel_size // 2) * dilation,
                        dilation=dilation,
                    ),
                    nn.BatchNorm1d(channels),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_channels = channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv1d(channels, 1, kernel_size=1)

    @property
    def config(self) -> SpliceCNNConfig:
        return self._config

    @property
    def receptive_field(self) -> int:
        return self._config.receptive_field

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, 4, context) input to one centre logit per example."""
        if x.ndim != 3 or x.shape[1] != 4:
            raise ValueError("input must have shape (batch, 4, context)")
        if x.shape[-1] < 1:
            raise ValueError("input context must be positive")
        if self.config.context is not None and x.shape[-1] != self.config.context:
            raise ValueError(
                f"input context {x.shape[-1]} does not match model context {self.config.context}"
            )
        logits = self.head(self.body(x)).squeeze(1)
        return logits[:, x.shape[-1] // 2]


def model_from_config(config: SpliceCNNConfig) -> SpliceCNN:
    return SpliceCNN(
        channels=config.channels,
        kernel_size=config.kernel_size,
        n_layers=config.n_layers,
        dropout=config.dropout,
        context=config.context,
    )


def reconstruct_checkpoint(saved: Mapping[str, object]) -> tuple[int, SpliceCNN]:
    """Rebuild a short-context checkpoint, retaining legacy dense semantics."""
    if not isinstance(saved, Mapping):
        raise ValueError("checkpoint must be a mapping")
    context = saved.get("context")
    if type(context) is not int or context < 1:
        raise ValueError("checkpoint context must be a positive integer")

    if "model_config" in saved:
        metadata = CNNCheckpointMetadata.from_mapping(saved)
        model = model_from_config(metadata.model_config)
    else:
        model = SpliceCNN()

    model_state = saved.get("model_state")
    if not isinstance(model_state, Mapping):
        raise ValueError("checkpoint model_state must be a mapping")
    model.load_state_dict(model_state, strict=True)
    return context, model


def usage_loss(logits: torch.Tensor, usage: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Binary cross-entropy between predicted logits and 0-1 usage targets."""
    return F.binary_cross_entropy_with_logits(logits, usage.float(), weight=weight)


def predict_usage(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Predicted usage in [0, 1]."""
    return torch.sigmoid(model(x))
