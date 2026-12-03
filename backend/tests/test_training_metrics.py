import pytest
import torch

from app.training.metrics import RetrievalMetrics, evaluate_retrieval


def test_calculates_recall_and_mrr() -> None:
    similarities = torch.tensor(
        [
            [0.9, 0.8, 0.1],
            [0.1, 0.9, 0.8],
        ]
    )
    positive_mask = torch.tensor(
        [
            [True, False, True],
            [False, True, False],
        ]
    )
    candidate_mask = torch.ones_like(positive_mask)

    metrics = evaluate_retrieval(
        similarities,
        positive_mask,
        candidate_mask,
        ks=(1, 2, 3),
    )

    assert metrics == RetrievalMetrics(
        recall_at_k=((1, 0.75), (2, 0.75), (3, 1.0)),
        mean_reciprocal_rank=1.0,
        query_count=2,
    )


def test_excludes_unannotated_candidates() -> None:
    similarities = torch.tensor([[0.1, 0.9, 0.8]])
    positive_mask = torch.tensor([[True, False, False]])
    candidate_mask = torch.tensor([[True, False, True]])

    metrics = evaluate_retrieval(
        similarities,
        positive_mask,
        candidate_mask,
        ks=(1, 2),
    )

    assert metrics.recall_at_k == ((1, 0.0), (2, 1.0))
    assert metrics.mean_reciprocal_rank == 0.5


def test_recall_accounts_for_multiple_positives() -> None:
    similarities = torch.tensor([[0.9, 0.8, 0.7, 0.1]])
    positive_mask = torch.tensor([[True, False, True, False]])
    candidate_mask = torch.ones_like(positive_mask)

    metrics = evaluate_retrieval(
        similarities,
        positive_mask,
        candidate_mask,
        ks=(1, 2, 3, 4),
    )

    assert metrics.recall_at_k == (
        (1, 0.5),
        (2, 0.5),
        (3, 1.0),
        (4, 1.0),
    )


def test_returns_serializable_dictionary() -> None:
    similarities = torch.tensor([[0.9, 0.1]])
    positive_mask = torch.tensor([[True, False]])
    candidate_mask = torch.ones_like(positive_mask)

    metrics = evaluate_retrieval(
        similarities,
        positive_mask,
        candidate_mask,
        ks=(1, 5),
    )

    result = metrics.as_dict()

    assert result == {
        "recall@1": 1.0,
        "recall@5": 1.0,
        "mrr": 1.0,
        "query_count": 1,
    }


@pytest.mark.parametrize(
    "ks",
    [
        (),
        (0,),
        (-1,),
        (1, 1),
        (True,),
        [1, 5],
    ],
)
def test_rejects_invalid_k_values(ks: tuple[int, ...]) -> None:
    similarities = torch.tensor([[0.9, 0.1]])
    positive_mask = torch.tensor([[True, False]])
    candidate_mask = torch.ones_like(positive_mask)

    with pytest.raises((TypeError, ValueError)):
        evaluate_retrieval(
            similarities,
            positive_mask,
            candidate_mask,
            ks=ks,
        )


def test_rejects_query_without_positive() -> None:
    similarities = torch.tensor([[0.9, 0.1]])
    positive_mask = torch.tensor([[False, False]])
    candidate_mask = torch.ones_like(positive_mask)

    with pytest.raises(ValueError, match="positive"):
        evaluate_retrieval(
            similarities,
            positive_mask,
            candidate_mask,
        )


def test_rejects_positive_outside_candidate_mask() -> None:
    similarities = torch.tensor([[0.9, 0.1]])
    positive_mask = torch.tensor([[True, False]])
    candidate_mask = torch.tensor([[False, True]])

    with pytest.raises(ValueError, match="candidate"):
        evaluate_retrieval(
            similarities,
            positive_mask,
            candidate_mask,
        )


def test_rejects_non_finite_similarities() -> None:
    similarities = torch.tensor([[float("nan"), 0.1]])
    positive_mask = torch.tensor([[True, False]])
    candidate_mask = torch.ones_like(positive_mask)

    with pytest.raises(ValueError, match="finite"):
        evaluate_retrieval(
            similarities,
            positive_mask,
            candidate_mask,
        )
