"""Retrieval metrics for evaluating query-to-code ranking."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Aggregated retrieval metrics over a set of queries."""

    recall_at_k: tuple[tuple[int, float], ...]
    mean_reciprocal_rank: float
    query_count: int

    def as_dict(self) -> dict[str, float | int]:
        """Return metrics in a serialization-friendly dictionary."""

        result: dict[str, float | int] = {
            f"recall@{k}": value for k, value in self.recall_at_k
        }
        result["mrr"] = self.mean_reciprocal_rank
        result["query_count"] = self.query_count
        return result


def evaluate_retrieval(
    similarities: torch.Tensor,
    positive_mask: torch.Tensor,
    candidate_mask: torch.Tensor,
    *,
    ks: tuple[int, ...] = (1, 5, 10),
) -> RetrievalMetrics:
    """Calculate Recall@K and MRR using explicitly annotated candidates.

    Unannotated query-code pairs are excluded from ranking. Recall@K is the
    fraction of a query's known positive candidates retrieved in its top K.
    MRR uses the rank of the first known positive candidate.
    """

    if not isinstance(similarities, torch.Tensor):
        raise TypeError("similarities must be a torch.Tensor")

    if similarities.ndim != 2:
        raise ValueError("similarities must have shape (queries, candidates)")

    if similarities.shape[0] < 1 or similarities.shape[1] < 1:
        raise ValueError("similarities must have non-empty dimensions")

    if not similarities.is_floating_point():
        raise TypeError("similarities must have a floating-point dtype")

    if not torch.isfinite(similarities).all():
        raise ValueError("similarities must contain only finite values")

    expected_shape = tuple(similarities.shape)

    for name, mask in (
        ("positive_mask", positive_mask),
        ("candidate_mask", candidate_mask),
    ):
        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

        if mask.dtype != torch.bool:
            raise TypeError(f"{name} must have boolean dtype")

        if tuple(mask.shape) != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}")

        if mask.device != similarities.device:
            raise ValueError(f"{name} and similarities must share a device")

    if torch.any(positive_mask & ~candidate_mask):
        raise ValueError("Positive pairs must be eligible candidates")

    if not isinstance(ks, tuple) or not ks:
        raise TypeError("ks must be a non-empty tuple of positive integers")

    for k in ks:
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("Every k must be an integer")

        if k < 1:
            raise ValueError("Every k must be positive")

    if len(set(ks)) != len(ks):
        raise ValueError("ks must not contain duplicates")

    positive_counts = positive_mask.sum(dim=1)

    if torch.any(positive_counts == 0):
        raise ValueError("Every query must have at least one positive")

    if torch.any(candidate_mask.sum(dim=1) == 0):
        raise ValueError("Every query must have at least one candidate")

    recall_totals = {k: 0.0 for k in ks}
    reciprocal_rank_total = 0.0

    for query_index in range(similarities.shape[0]):
        eligible_indices = torch.where(candidate_mask[query_index])[0]

        eligible_scores = similarities[query_index, eligible_indices]

        # Stable ordering makes tied-score evaluation deterministic.
        ranking = torch.argsort(
            eligible_scores,
            descending=True,
            stable=True,
        )

        ranked_indices = eligible_indices[ranking]
        ranked_positive = positive_mask[query_index, ranked_indices]

        positive_count = int(positive_counts[query_index].item())
        positive_ranks = torch.where(ranked_positive)[0]

        first_positive_rank = int(positive_ranks[0].item()) + 1
        reciprocal_rank_total += 1.0 / first_positive_rank

        for k in ks:
            retrieved_count = int(ranked_positive[:k].sum().item())
            recall_totals[k] += retrieved_count / positive_count

    query_count = similarities.shape[0]

    return RetrievalMetrics(
        recall_at_k=tuple((k, recall_totals[k] / query_count) for k in sorted(ks)),
        mean_reciprocal_rank=reciprocal_rank_total / query_count,
        query_count=query_count,
    )
