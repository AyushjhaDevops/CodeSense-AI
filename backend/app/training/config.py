"""Validated configuration for CodeSense AI model training."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Immutable training hyperparameters and execution settings."""

    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    temperature: float = 0.07
    gradient_clip_norm: float = 1.0
    patience: int = 3
    min_delta: float = 0.0
    seed: int = 42
    num_workers: int = 0
    max_sequence_length: int = 512
    device: str = "auto"

    def __post_init__(self) -> None:
        """Validate integer, numeric, and device configuration."""

        positive_integer_fields = (
            "epochs",
            "batch_size",
            "patience",
            "max_sequence_length",
        )

        nonnegative_integer_fields = (
            "seed",
            "num_workers",
        )

        for field_name in positive_integer_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")

            if value < 1:
                raise ValueError(f"{field_name} must be positive")

        for field_name in nonnegative_integer_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")

            if value < 0:
                raise ValueError(f"{field_name} must not be negative")

        positive_numeric_fields = (
            "learning_rate",
            "temperature",
            "gradient_clip_norm",
        )

        nonnegative_numeric_fields = (
            "weight_decay",
            "min_delta",
        )

        for field_name in positive_numeric_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be a number")

            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field_name} must be finite and positive")

        for field_name in nonnegative_numeric_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be a number")

            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field_name} must be finite and nonnegative")

        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, or mps")
