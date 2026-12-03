"""Configuration and validation for the CodeSenseNet architecture."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Immutable configuration for CodeSenseNet."""

    vocab_size: int
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 4
    feed_forward_dim: int = 1024
    max_sequence_length: int = 512
    projection_dim: int = 256
    dropout: float = 0.1
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        """Validate model dimensions and special-token configuration."""
        integer_fields = (
            "vocab_size",
            "d_model",
            "num_heads",
            "num_layers",
            "feed_forward_dim",
            "max_sequence_length",
            "projection_dim",
            "pad_token_id",
        )

        for field_name in integer_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")

        positive_fields = (
            "vocab_size",
            "d_model",
            "num_heads",
            "num_layers",
            "feed_forward_dim",
            "max_sequence_length",
            "projection_dim",
        )

        for field_name in positive_fields:
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be positive")

        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be within the vocabulary")

        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)):
            raise TypeError("dropout must be a number")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0.0, 1.0)")
