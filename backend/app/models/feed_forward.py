"""Position-wise feed-forward network for CodeSenseNet."""

from __future__ import annotations

import torch
from torch import nn


class FeedForwardNetwork(nn.Module):
    """Apply a two-layer position-wise feed-forward transformation."""

    def __init__(
        self,
        d_model: int,
        feed_forward_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        for name, value in (
            ("d_model", d_model),
            ("feed_forward_dim", feed_forward_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be a number.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.d_model = d_model
        self.feed_forward_dim = feed_forward_dim

        self.linear_in = nn.Linear(d_model, feed_forward_dim)
        self.activation = nn.GELU()
        self.dropout_in = nn.Dropout(dropout)
        self.linear_out = nn.Linear(feed_forward_dim, d_model)
        self.dropout_out = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Transform input shaped (batch, sequence_length, d_model)."""
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor.")

        if inputs.ndim != 3:
            raise ValueError(
                "inputs must have exactly three dimensions: "
                "(batch, sequence_length, d_model)."
            )

        if not inputs.is_floating_point():
            raise TypeError("inputs must have a floating-point dtype.")

        if inputs.shape[0] <= 0 or inputs.shape[1] <= 0:
            raise ValueError(
                "inputs must have non-empty batch and sequence dimensions."
            )

        if inputs.shape[-1] != self.d_model:
            raise ValueError(f"Input feature dimension must equal {self.d_model}.")

        hidden = self.linear_in(inputs)
        hidden = self.activation(hidden)
        hidden = self.dropout_in(hidden)
        output = self.linear_out(hidden)

        return self.dropout_out(output)
