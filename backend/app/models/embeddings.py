"""Trainable token and positional embedding layers."""

from __future__ import annotations

import torch
from torch import nn

from app.models.config import ModelConfig


class TokenEmbedding(nn.Module):
    """Map vocabulary token IDs to trainable dense vectors."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()

        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer")

        if isinstance(d_model, bool) or not isinstance(d_model, int):
            raise TypeError("d_model must be an integer")

        if isinstance(padding_idx, bool) or not isinstance(padding_idx, int):
            raise TypeError("padding_idx must be an integer")

        if vocab_size < 1:
            raise ValueError("vocab_size must be positive")

        if d_model < 1:
            raise ValueError("d_model must be positive")

        if not 0 <= padding_idx < vocab_size:
            raise ValueError("padding_idx must be within the vocabulary")

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx,
        )

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Convert a batch of token IDs into embedding vectors."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")

        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch_size, sequence_length)")

        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")

        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token")

        return self.embedding(input_ids)


class PositionalEmbedding(nn.Module):
    """Learnable embeddings representing token positions."""

    def __init__(self, max_sequence_length: int, d_model: int) -> None:
        super().__init__()

        if isinstance(max_sequence_length, bool) or not isinstance(
            max_sequence_length, int
        ):
            raise TypeError("max_sequence_length must be an integer")

        if isinstance(d_model, bool) or not isinstance(d_model, int):
            raise TypeError("d_model must be an integer")

        if max_sequence_length < 1:
            raise ValueError("max_sequence_length must be positive")

        if d_model < 1:
            raise ValueError("d_model must be positive")

        self.embedding = nn.Embedding(max_sequence_length, d_model)
        self.max_sequence_length = max_sequence_length
        self.d_model = d_model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Generate positional vectors for a batch of token sequences."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")

        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch_size, sequence_length)")

        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token")

        sequence_length = input_ids.shape[1]

        if sequence_length > self.max_sequence_length:
            raise ValueError(
                "Sequence length exceeds configured maximum "
                f"of {self.max_sequence_length}"
            )

        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
            dtype=torch.long,
        )

        return self.embedding(positions).unsqueeze(0)


class EmbeddingLayer(nn.Module):
    """Combine token and positional embeddings with dropout."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.token_embedding = TokenEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            padding_idx=config.pad_token_id,
        )

        self.position_embedding = PositionalEmbedding(
            max_sequence_length=config.max_sequence_length,
            d_model=config.d_model,
        )

        self.dropout = nn.Dropout(p=config.dropout)
        self.d_model = config.d_model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return combined token and position representations."""
        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(input_ids)

        return self.dropout(token_vectors + position_vectors)
