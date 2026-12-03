"""Contrastive objectives for semantic query-to-code retrieval."""

from __future__ import annotations

import math

import torch
from torch import nn


class ContrastiveLoss(nn.Module):
    """Multi-positive query-to-code InfoNCE loss.

    Each row represents one query and each column represents one code
    candidate. positive_mask identifies relevant query-code pairs.

    candidate_mask identifies which candidates are eligible for each query.
    This allows callers to exclude unrelated or potentially false-negative
    candidates instead of treating every other batch item as a negative.

    Every query must have at least one positive and one eligible candidate.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()

        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError("temperature must be a number")

        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")

        self.temperature = float(temperature)

    def forward(
        self,
        query_embeddings: torch.Tensor,
        code_embeddings: torch.Tensor,
        positive_mask: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Calculate mean multi-positive contrastive loss."""

        self._validate_embeddings(query_embeddings, "query_embeddings")
        self._validate_embeddings(code_embeddings, "code_embeddings")

        if query_embeddings.device != code_embeddings.device:
            raise ValueError("Query and code embeddings must share a device")

        if query_embeddings.dtype != code_embeddings.dtype:
            raise TypeError("Query and code embeddings must have the same dtype")

        if query_embeddings.shape[1] != code_embeddings.shape[1]:
            raise ValueError("Query and code embedding dimensions must match")

        expected_shape = (
            query_embeddings.shape[0],
            code_embeddings.shape[0],
        )

        self._validate_mask(positive_mask, "positive_mask", expected_shape)

        if candidate_mask is None:
            candidate_mask = torch.ones(
                expected_shape,
                dtype=torch.bool,
                device=query_embeddings.device,
            )
        else:
            self._validate_mask(
                candidate_mask,
                "candidate_mask",
                expected_shape,
            )

        if candidate_mask.device != query_embeddings.device:
            raise ValueError("Masks and embeddings must share a device")

        if torch.any(positive_mask & ~candidate_mask):
            raise ValueError("Every positive candidate must be eligible")

        positive_counts = positive_mask.sum(dim=1)
        candidate_counts = candidate_mask.sum(dim=1)

        if torch.any(positive_counts == 0):
            raise ValueError("Every query must have at least one positive candidate")

        if torch.any(candidate_counts == 0):
            raise ValueError("Every query must have at least one eligible candidate")

        similarities = (
            query_embeddings @ code_embeddings.transpose(0, 1)
        ) / self.temperature

        negative_infinity = torch.finfo(similarities.dtype).min

        candidate_logits = similarities.masked_fill(
            ~candidate_mask,
            negative_infinity,
        )

        positive_logits = similarities.masked_fill(
            ~positive_mask,
            negative_infinity,
        )

        log_denominator = torch.logsumexp(candidate_logits, dim=1)
        log_numerator = torch.logsumexp(positive_logits, dim=1)

        return (log_denominator - log_numerator).mean()

    @staticmethod
    def _validate_embeddings(
        embeddings: torch.Tensor,
        name: str,
    ) -> None:
        """Validate a batch of floating-point embedding vectors."""

        if not isinstance(embeddings, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

        if embeddings.ndim != 2:
            raise ValueError(f"{name} must have shape (batch_size, dimension)")

        if embeddings.shape[0] < 1 or embeddings.shape[1] < 1:
            raise ValueError(f"{name} must have non-empty dimensions")

        if not embeddings.is_floating_point():
            raise TypeError(f"{name} must have a floating-point dtype")

        if not torch.isfinite(embeddings).all():
            raise ValueError(f"{name} must contain only finite values")

    @staticmethod
    def _validate_mask(
        mask: torch.Tensor,
        name: str,
        expected_shape: tuple[int, int],
    ) -> None:
        """Validate a boolean query-candidate mask."""

        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

        if mask.dtype != torch.bool:
            raise TypeError(f"{name} must have boolean dtype")

        if tuple(mask.shape) != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}")
