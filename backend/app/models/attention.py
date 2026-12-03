"""Custom scaled dot-product and multi-head attention layers."""

from __future__ import annotations

import math

import torch
from torch import nn


class ScaledDotProductAttention(nn.Module):
    """Compute scaled dot-product attention with optional key padding masks.

    The padding mask has shape (batch_size, key_sequence_length).
    A True value means that the corresponding key is padding.
    """

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the attention output and attention weights.

        Expected tensor shapes:
            query: (batch, heads, query_length, head_dimension)
            key:   (batch, heads, key_length, head_dimension)
            value: (batch, heads, key_length, head_dimension)

        Returns:
            A tuple containing:
                output:  (batch, heads, query_length, head_dimension)
                weights: (batch, heads, query_length, key_length)
        """
        self._validate_inputs(query, key, value, key_padding_mask)

        head_dimension = query.shape[-1]

        scores = torch.matmul(query, key.transpose(-2, -1))
        scores = scores / math.sqrt(head_dimension)

        if key_padding_mask is not None:
            valid_keys = ~key_padding_mask[:, None, None, :]
            scores = scores.masked_fill(~valid_keys, torch.finfo(scores.dtype).min)
        else:
            valid_keys = None

        weights = torch.softmax(scores, dim=-1)

        if valid_keys is not None:
            weights = weights.masked_fill(~valid_keys, 0.0)

            # Avoid division by zero for sequences containing only padding.
            denominator = weights.sum(dim=-1, keepdim=True)
            weights = weights / denominator.clamp_min(torch.finfo(weights.dtype).tiny)

        output = torch.matmul(weights, value)

        return output, weights

    @staticmethod
    def _validate_inputs(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
    ) -> None:
        """Validate attention tensor shapes and mask configuration."""
        tensors = {
            "query": query,
            "key": key,
            "value": value,
        }

        for name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor.")

            if tensor.ndim != 4:
                raise ValueError(
                    f"{name} must have four dimensions "
                    "(batch, heads, sequence, head_dimension)."
                )

            if not tensor.is_floating_point():
                raise TypeError(f"{name} must have a floating-point dtype.")

            if tensor.shape[0] <= 0 or tensor.shape[1] <= 0:
                raise ValueError(
                    f"{name} must have non-empty batch and head dimensions."
                )

            if tensor.shape[2] <= 0 or tensor.shape[3] <= 0:
                raise ValueError(
                    f"{name} must have non-empty sequence and feature dimensions."
                )

        if query.shape[:2] != key.shape[:2]:
            raise ValueError("Query and key batch/head dimensions must match.")

        if key.shape[:2] != value.shape[:2]:
            raise ValueError("Key and value batch/head dimensions must match.")

        if query.shape[-1] != key.shape[-1]:
            raise ValueError("Query and key head dimensions must match.")

        if key.shape[-2] != value.shape[-2]:
            raise ValueError("Key and value sequence lengths must match.")

        if query.device != key.device or key.device != value.device:
            raise ValueError("Query, key, and value must be on the same device.")

        if query.dtype != key.dtype or key.dtype != value.dtype:
            raise ValueError("Query, key, and value must have the same dtype.")

        if key_padding_mask is not None:
            if not isinstance(key_padding_mask, torch.Tensor):
                raise TypeError("key_padding_mask must be a torch.Tensor.")

            if key_padding_mask.dtype != torch.bool:
                raise TypeError("key_padding_mask must have boolean dtype.")

            expected_shape = (key.shape[0], key.shape[-2])

            if tuple(key_padding_mask.shape) != expected_shape:
                raise ValueError(
                    "key_padding_mask must have shape "
                    f"{expected_shape}, got {tuple(key_padding_mask.shape)}."
                )

            if key_padding_mask.device != key.device:
                raise ValueError(
                    "key_padding_mask and attention tensors must share a device."
                )


class MultiHeadAttention(nn.Module):
    """Manually implemented multi-head self/cross attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if isinstance(d_model, bool) or not isinstance(d_model, int):
            raise TypeError("d_model must be an integer.")

        if isinstance(num_heads, bool) or not isinstance(num_heads, int):
            raise TypeError("num_heads must be an integer.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if num_heads <= 0:
            raise ValueError("num_heads must be positive.")

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise TypeError("dropout must be a number.")

        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dimension = d_model // num_heads

        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention()
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        """Reshape (batch, sequence, features) into multiple heads."""
        batch_size, sequence_length, _ = tensor.shape

        tensor = tensor.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dimension,
        )

        return tensor.transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        *,
        need_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Calculate multi-head attention.

        Inputs use the shape (batch, sequence_length, d_model).

        If need_weights is True, return the output and per-head weights.
        """
        self._validate_input_shapes(query, key, value)

        projected_query = self._split_heads(self.query_projection(query))
        projected_key = self._split_heads(self.key_projection(key))
        projected_value = self._split_heads(self.value_projection(value))

        attended, weights = self.attention(
            projected_query,
            projected_key,
            projected_value,
            key_padding_mask,
        )

        attended = attended.transpose(1, 2).contiguous()

        batch_size, query_length = attended.shape[:2]

        attended = attended.reshape(
            batch_size,
            query_length,
            self.d_model,
        )

        output = self.output_projection(self.dropout(attended))

        # A completely padded key sequence must not produce a projection bias.
        if key_padding_mask is not None:
            has_valid_keys = (~key_padding_mask).any(dim=-1)
            output = output * has_valid_keys[:, None, None].to(output.dtype)

        if need_weights:
            return output, weights

        return output

    def _validate_input_shapes(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """Validate input tensors before applying linear projections."""
        tensors = {
            "query": query,
            "key": key,
            "value": value,
        }

        for name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor.")

            if tensor.ndim != 3:
                raise ValueError(
                    f"{name} must have shape (batch, sequence_length, d_model)."
                )

            if not tensor.is_floating_point():
                raise TypeError(f"{name} must have a floating-point dtype.")

            if tensor.shape[0] <= 0 or tensor.shape[1] <= 0:
                raise ValueError(
                    f"{name} must have non-empty batch and sequence dimensions."
                )

            if tensor.shape[-1] != self.d_model:
                raise ValueError(f"{name} feature dimension must equal {self.d_model}.")

        if query.shape[0] != key.shape[0] or key.shape[0] != value.shape[0]:
            raise ValueError("Query, key, and value batch sizes must match.")

        if key.shape[1] != value.shape[1]:
            raise ValueError("Key and value sequence lengths must match.")

        if query.device != key.device or key.device != value.device:
            raise ValueError("Query, key, and value must be on the same device.")

        if query.dtype != key.dtype or key.dtype != value.dtype:
            raise ValueError("Query, key, and value must have the same dtype.")
