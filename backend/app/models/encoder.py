"""Custom Transformer-style encoder blocks and encoder stack."""

from __future__ import annotations

import torch
from torch import nn

from app.models.attention import MultiHeadAttention
from app.models.config import ModelConfig
from app.models.feed_forward import FeedForwardNetwork


class EncoderBlock(nn.Module):
    """Self-attention and feed-forward block with residual normalization."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        feed_forward_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(d_model)

        self.feed_forward = FeedForwardNetwork(
            d_model=d_model,
            feed_forward_dim=feed_forward_dim,
            dropout=dropout,
        )

        self.feed_forward_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        inputs: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a batch of sequences.

        Args:
            inputs: (batch, sequence_length, d_model).
            padding_mask: Optional boolean tensor (batch, sequence_length).
                True identifies padding positions.
        """
        self._validate_inputs(inputs, padding_mask)

        if padding_mask is not None and padding_mask.all(dim=1).any():
            raise ValueError(
                "Every sequence must contain at least one non-padding token."
            )

        attention_output = self.self_attention(
            inputs,
            inputs,
            inputs,
            key_padding_mask=padding_mask,
        )

        hidden = self.attention_norm(inputs + self.attention_dropout(attention_output))

        feed_forward_output = self.feed_forward(hidden)

        output = self.feed_forward_norm(hidden + feed_forward_output)

        if padding_mask is not None:
            output = output.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        return output

    @staticmethod
    def _validate_inputs(
        inputs: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> None:
        """Validate encoder inputs and padding mask."""
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor.")

        if inputs.ndim != 3:
            raise ValueError(
                "inputs must have shape (batch, sequence_length, d_model)."
            )

        if not inputs.is_floating_point():
            raise TypeError("inputs must have a floating-point dtype.")

        if inputs.shape[0] <= 0 or inputs.shape[1] <= 0:
            raise ValueError(
                "inputs must have non-empty batch and sequence dimensions."
            )

        if padding_mask is not None:
            if not isinstance(padding_mask, torch.Tensor):
                raise TypeError("padding_mask must be a torch.Tensor.")

            if padding_mask.dtype != torch.bool:
                raise TypeError("padding_mask must have boolean dtype.")

            expected_shape = inputs.shape[:2]

            if tuple(padding_mask.shape) != tuple(expected_shape):
                raise ValueError(
                    f"padding_mask must have shape {tuple(expected_shape)}."
                )

            if padding_mask.device != inputs.device:
                raise ValueError("padding_mask and inputs must share a device.")


class EncoderStack(nn.Module):
    """Apply a configurable sequence of custom encoder blocks."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig instance.")

        self.d_model = config.d_model
        self.num_layers = config.num_layers

        self.layers = nn.ModuleList(
            [
                EncoderBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    feed_forward_dim=config.feed_forward_dim,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )

    def forward(
        self,
        inputs: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply all encoder blocks to the input sequence."""
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor.")

        if inputs.ndim != 3:
            raise ValueError(
                "inputs must have shape (batch, sequence_length, d_model)."
            )

        if inputs.shape[-1] != self.d_model:
            raise ValueError(f"Input feature dimension must equal {self.d_model}.")

        if padding_mask is not None:
            if not isinstance(padding_mask, torch.Tensor):
                raise TypeError("padding_mask must be a torch.Tensor.")

            if padding_mask.dtype != torch.bool:
                raise TypeError("padding_mask must have boolean dtype.")

            if tuple(padding_mask.shape) != tuple(inputs.shape[:2]):
                raise ValueError(
                    "padding_mask must match the batch and sequence dimensions."
                )

            if padding_mask.device != inputs.device:
                raise ValueError("padding_mask and inputs must share a device.")

            if padding_mask.all(dim=1).any():
                raise ValueError(
                    "Every sequence must contain at least one non-padding token."
                )

        output = inputs

        for layer in self.layers:
            output = layer(output, padding_mask)

        return output
