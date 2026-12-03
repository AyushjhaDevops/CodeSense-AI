"""Tests for multi-positive query-to-code contrastive loss."""

import pytest
import torch

from app.training.losses import ContrastiveLoss


def test_loss_is_zero_when_all_candidates_are_positive() -> None:
    queries = torch.tensor([[1.0, 0.0]])
    codes = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    positive_mask = torch.tensor([[True, True]])

    loss = ContrastiveLoss()(
        queries,
        codes,
        positive_mask,
    )

    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_loss_is_lower_when_positive_similarity_is_higher() -> None:
    queries = torch.tensor([[1.0, 0.0]])

    positive_codes = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    negative_codes = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

    positive_mask = torch.tensor([[True, False]])

    criterion = ContrastiveLoss(temperature=0.1)

    good_loss = criterion(
        queries,
        positive_codes,
        positive_mask,
    )

    bad_loss = criterion(
        queries,
        negative_codes,
        positive_mask,
    )

    assert good_loss.item() < bad_loss.item()


def test_multiple_positive_candidates_are_supported() -> None:
    queries = torch.tensor([[1.0, 0.0]])
    codes = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
        ]
    )

    positive_mask = torch.tensor([[True, True, False]])

    loss = ContrastiveLoss()(
        queries,
        codes,
        positive_mask,
    )

    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_candidate_mask_excludes_unrelated_candidates() -> None:
    queries = torch.tensor([[1.0, 0.0]])
    codes = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.8, 0.6],
        ]
    )

    positive_mask = torch.tensor([[True, False, False]])
    candidate_mask = torch.tensor([[True, True, False]])

    criterion = ContrastiveLoss(temperature=0.1)

    masked_loss = criterion(
        queries,
        codes,
        positive_mask,
        candidate_mask,
    )

    unmasked_loss = criterion(
        queries,
        codes,
        positive_mask,
    )

    assert masked_loss.item() < unmasked_loss.item()


def test_loss_supports_multiple_queries() -> None:
    queries = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )

    codes = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )

    positive_mask = torch.tensor(
        [
            [True, False],
            [False, True],
        ]
    )

    loss = ContrastiveLoss()(queries, codes, positive_mask)

    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_loss_supports_gradient_backpropagation() -> None:
    queries = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0]],
        requires_grad=True,
    )

    codes = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
        requires_grad=True,
    )

    positive_mask = torch.tensor(
        [
            [True, False, False],
            [False, True, False],
        ]
    )

    loss = ContrastiveLoss()(
        queries,
        codes,
        positive_mask,
    )

    loss.backward()

    assert queries.grad is not None
    assert codes.grad is not None
    assert torch.isfinite(queries.grad).all()
    assert torch.isfinite(codes.grad).all()


def test_loss_rejects_query_without_positive_candidate() -> None:
    queries = torch.randn(2, 4)
    codes = torch.randn(3, 4)

    positive_mask = torch.tensor(
        [
            [True, False, False],
            [False, False, False],
        ]
    )

    with pytest.raises(ValueError, match="at least one positive"):
        ContrastiveLoss()(queries, codes, positive_mask)


def test_loss_rejects_positive_outside_candidate_mask() -> None:
    queries = torch.randn(1, 4)
    codes = torch.randn(2, 4)

    positive_mask = torch.tensor([[True, False]])
    candidate_mask = torch.tensor([[False, True]])

    with pytest.raises(ValueError, match="eligible"):
        ContrastiveLoss()(
            queries,
            codes,
            positive_mask,
            candidate_mask,
        )


def test_loss_rejects_invalid_temperature() -> None:
    with pytest.raises(ValueError):
        ContrastiveLoss(temperature=0.0)

    with pytest.raises(ValueError):
        ContrastiveLoss(temperature=float("nan"))

    with pytest.raises(TypeError):
        ContrastiveLoss(temperature=True)


def test_loss_rejects_incompatible_embedding_dimensions() -> None:
    queries = torch.randn(2, 4)
    codes = torch.randn(3, 5)
    positive_mask = torch.ones(2, 3, dtype=torch.bool)

    with pytest.raises(ValueError, match="dimensions must match"):
        ContrastiveLoss()(queries, codes, positive_mask)


def test_loss_rejects_non_boolean_masks() -> None:
    queries = torch.randn(1, 4)
    codes = torch.randn(2, 4)
    positive_mask = torch.tensor([[1, 0]])

    with pytest.raises(TypeError, match="boolean dtype"):
        ContrastiveLoss()(queries, codes, positive_mask)


def test_loss_rejects_mask_shape_mismatch() -> None:
    queries = torch.randn(2, 4)
    codes = torch.randn(3, 4)
    positive_mask = torch.ones(2, 2, dtype=torch.bool)

    with pytest.raises(ValueError, match="shape"):
        ContrastiveLoss()(queries, codes, positive_mask)


def test_loss_rejects_non_finite_embeddings() -> None:
    queries = torch.tensor([[float("nan"), 0.0]])
    codes = torch.tensor([[1.0, 0.0]])
    positive_mask = torch.tensor([[True]])

    with pytest.raises(ValueError, match="finite"):
        ContrastiveLoss()(queries, codes, positive_mask)


def test_loss_rejects_empty_embeddings() -> None:
    queries = torch.empty((0, 4))
    codes = torch.randn(1, 4)
    positive_mask = torch.empty((0, 1), dtype=torch.bool)

    with pytest.raises(ValueError, match="non-empty"):
        ContrastiveLoss()(queries, codes, positive_mask)
