"""Shared-backbone dual-encoder architecture for semantic code search."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from app.models.config import ModelConfig
from app.models.embeddings import EmbeddingLayer
from app.models.encoder import EncoderStack


class ProjectionHead(nn.Module):
    """Project pooled sequence representations into a shared embedding space."""

    def __init__(self, d_model: int, projection_dim: int) -> None:
        super().__init__()

        if isinstance(d_model, bool) or not isinstance(d_model, int):
            raise TypeError("d_model must be an integer")

        if isinstance(projection_dim, bool) or not isinstance(projection_dim, int):
            raise TypeError("projection_dim must be an integer")

        if d_model < 1 or projection_dim < 1:
            raise ValueError("Projection dimensions must be positive")

        self.network = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, projection_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Project pooled vectors and normalize them to unit length."""
        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor")

        if inputs.ndim != 2:
            raise ValueError("inputs must have shape (batch_size, d_model)")

        if not inputs.is_floating_point():
            raise TypeError("inputs must have a floating-point dtype")

        return F.normalize(self.network(inputs), p=2, dim=-1)


class _EncoderHead(nn.Module):
    """Pool valid sequence positions and project the resulting representation."""

    def __init__(self, d_model: int, projection_dim: int) -> None:
        super().__init__()
        self.projection = ProjectionHead(d_model, projection_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply masked mean pooling and project the sequence representation."""
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError("hidden_states must be a torch.Tensor")

        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape (batch, sequence_length, d_model)"
            )

        if not hidden_states.is_floating_point():
            raise TypeError("hidden_states must have a floating-point dtype")

        if not isinstance(valid_mask, torch.Tensor):
            raise TypeError("valid_mask must be a torch.Tensor")

        if valid_mask.dtype != torch.bool:
            raise TypeError("valid_mask must have boolean dtype")

        if tuple(valid_mask.shape) != tuple(hidden_states.shape[:2]):
            raise ValueError("valid_mask must match the batch and sequence dimensions")

        if valid_mask.device != hidden_states.device:
            raise ValueError("valid_mask and hidden_states must share a device")

        valid_counts = valid_mask.sum(dim=1, keepdim=True)

        if (valid_counts == 0).any():
            raise ValueError("Every sequence must contain at least one valid token")

        weights = valid_mask.unsqueeze(-1).to(hidden_states.dtype)

        pooled = (hidden_states * weights).sum(dim=1)
        pooled = pooled / valid_counts.to(hidden_states.dtype)

        return self.projection(pooled)


class QueryEncoder(_EncoderHead):
    """Project shared-backbone representations of natural-language queries."""

    def __init__(self, config: ModelConfig) -> None:
        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig instance")

        super().__init__(config.d_model, config.projection_dim)


class CodeEncoder(_EncoderHead):
    """Project shared-backbone representations of source-code chunks."""

    def __init__(self, config: ModelConfig) -> None:
        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig instance")

        super().__init__(config.d_model, config.projection_dim)


class CodeSenseNet(nn.Module):
    """Shared-backbone dual encoder for natural-language-to-code retrieval."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig instance")

        self.config = config

        # These modules are owned once and shared by both encoding paths.
        self.embedding = EmbeddingLayer(config)
        self.encoder = EncoderStack(config)

        # Separate projection heads allow task-specific representation mapping.
        self.query_encoder = QueryEncoder(config)
        self.code_encoder = CodeEncoder(config)

    def _validate_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate token IDs and return valid-token and padding masks."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")

        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch_size, sequence_length)")

        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")

        batch_size, sequence_length = input_ids.shape

        if batch_size < 1 or sequence_length < 1:
            raise ValueError(
                "input_ids must have non-empty batch and sequence dimensions"
            )

        if sequence_length > self.config.max_sequence_length:
            raise ValueError(
                "Sequence length exceeds configured maximum "
                f"of {self.config.max_sequence_length}"
            )

        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input_ids contain token IDs outside the vocabulary")

        valid_mask = input_ids.ne(self.config.pad_token_id)

        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor):
                raise TypeError("attention_mask must be a torch.Tensor")

            if tuple(attention_mask.shape) != tuple(input_ids.shape):
                raise ValueError("attention_mask must match input_ids shape")

            if attention_mask.device != input_ids.device:
                raise ValueError("attention_mask and input_ids must share a device")

            if attention_mask.dtype == torch.bool:
                supplied_mask = attention_mask
            elif (
                not attention_mask.is_floating_point()
                and not attention_mask.is_complex()
            ):
                if torch.any((attention_mask != 0) & (attention_mask != 1)):
                    raise ValueError("attention_mask values must be 0 or 1")

                supplied_mask = attention_mask.bool()
            else:
                raise TypeError("attention_mask must have boolean or integer dtype")

            if not torch.equal(supplied_mask, valid_mask):
                raise ValueError(
                    "attention_mask must identify exactly the non-padding token IDs"
                )

        padding_mask = ~valid_mask

        return valid_mask, padding_mask

    def _encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        head: _EncoderHead,
    ) -> torch.Tensor:
        """Run the shared backbone and a selected projection head."""
        valid_mask, padding_mask = self._validate_inputs(
            input_ids,
            attention_mask,
        )

        embeddings = self.embedding(input_ids)

        hidden_states = self.encoder(
            embeddings,
            padding_mask=padding_mask,
        )

        return head(hidden_states, valid_mask)

    def encode_queries(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode natural-language query token IDs."""
        return self._encode(
            input_ids,
            attention_mask,
            self.query_encoder,
        )

    def encode_code(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode source-code chunk token IDs."""
        return self._encode(
            input_ids,
            attention_mask,
            self.code_encoder,
        )

    def forward(
        self,
        query_input_ids: torch.Tensor,
        code_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor | None = None,
        code_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode paired queries and code chunks into a shared vector space."""
        query_embeddings = self.encode_queries(
            query_input_ids,
            query_attention_mask,
        )

        code_embeddings = self.encode_code(
            code_input_ids,
            code_attention_mask,
        )

        return {
            "query_embeddings": query_embeddings,
            "code_embeddings": code_embeddings,
        }
