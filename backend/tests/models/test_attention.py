"""Tests for custom attention layers."""

import pytest
import torch

from app.models.attention import (
    MultiHeadAttention,
    ScaledDotProductAttention,
)


@pytest.fixture
def attention_inputs():
    torch.manual_seed(42)

    query = torch.randn(2, 4, 5, 8)
    key = torch.randn(2, 4, 6, 8)
    value = torch.randn(2, 4, 6, 8)

    return query, key, value


def test_scaled_attention_output_and_weight_shapes(attention_inputs):
    query, key, value = attention_inputs

    output, weights = ScaledDotProductAttention()(query, key, value)

    assert output.shape == (2, 4, 5, 8)
    assert weights.shape == (2, 4, 5, 6)


def test_scaled_attention_weights_sum_to_one(attention_inputs):
    query, key, value = attention_inputs

    _, weights = ScaledDotProductAttention()(query, key, value)

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(2, 4, 5),
    )


def test_scaled_attention_ignores_padding_keys(attention_inputs):
    query, key, value = attention_inputs

    mask = torch.tensor(
        [
            [False, False, True, True, True, True],
            [False, False, False, True, True, True],
        ]
    )

    _, weights = ScaledDotProductAttention()(
        query,
        key,
        value,
        key_padding_mask=mask,
    )

    assert torch.all(weights.masked_select(mask[:, None, None, :]) == 0)

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(2, 4, 5),
    )


def test_scaled_attention_handles_fully_padded_sequences(attention_inputs):
    query, key, value = attention_inputs

    mask = torch.ones(2, 6, dtype=torch.bool)

    output, weights = ScaledDotProductAttention()(
        query,
        key,
        value,
        key_padding_mask=mask,
    )

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()
    assert torch.count_nonzero(output) == 0
    assert torch.count_nonzero(weights) == 0


def test_scaled_attention_supports_gradients(attention_inputs):
    query, key, value = (tensor.requires_grad_() for tensor in attention_inputs)

    output, _ = ScaledDotProductAttention()(query, key, value)
    output.sum().backward()

    assert query.grad is not None
    assert key.grad is not None
    assert value.grad is not None


def test_scaled_attention_rejects_wrong_tensor_rank():
    attention = ScaledDotProductAttention()

    with pytest.raises(ValueError, match="four dimensions"):
        attention(
            torch.randn(2, 5, 8),
            torch.randn(2, 4, 6, 8),
            torch.randn(2, 4, 6, 8),
        )


def test_scaled_attention_rejects_incompatible_query_key_dimensions():
    attention = ScaledDotProductAttention()

    with pytest.raises(ValueError, match="head dimensions"):
        attention(
            torch.randn(2, 4, 5, 8),
            torch.randn(2, 4, 6, 4),
            torch.randn(2, 4, 6, 4),
        )


def test_scaled_attention_rejects_incompatible_key_value_lengths():
    attention = ScaledDotProductAttention()

    with pytest.raises(ValueError, match="sequence lengths"):
        attention(
            torch.randn(2, 4, 5, 8),
            torch.randn(2, 4, 6, 8),
            torch.randn(2, 4, 5, 8),
        )


def test_scaled_attention_rejects_invalid_mask_shape(attention_inputs):
    query, key, value = attention_inputs

    with pytest.raises(ValueError, match="key_padding_mask"):
        ScaledDotProductAttention()(
            query,
            key,
            value,
            key_padding_mask=torch.zeros(2, 5, dtype=torch.bool),
        )


def test_scaled_attention_rejects_non_boolean_mask(attention_inputs):
    query, key, value = attention_inputs

    with pytest.raises(TypeError, match="boolean"):
        ScaledDotProductAttention()(
            query,
            key,
            value,
            key_padding_mask=torch.zeros(2, 6),
        )


def test_multi_head_attention_output_shape():
    attention = MultiHeadAttention(d_model=32, num_heads=4)
    query = torch.randn(2, 7, 32)

    output = attention(query, query, query)

    assert output.shape == (2, 7, 32)


def test_multi_head_attention_supports_different_query_and_key_lengths():
    attention = MultiHeadAttention(d_model=32, num_heads=4)

    query = torch.randn(2, 5, 32)
    key = torch.randn(2, 7, 32)
    value = torch.randn(2, 7, 32)

    output = attention(query, key, value)

    assert output.shape == (2, 5, 32)


def test_multi_head_attention_returns_weights_when_requested():
    attention = MultiHeadAttention(d_model=32, num_heads=4)

    query = torch.randn(2, 5, 32)

    output, weights = attention(
        query,
        query,
        query,
        need_weights=True,
    )

    assert output.shape == (2, 5, 32)
    assert weights.shape == (2, 4, 5, 5)


def test_multi_head_attention_masks_padding_keys():
    attention = MultiHeadAttention(
        d_model=32,
        num_heads=4,
        dropout=0.0,
    )

    attention.eval()

    query = torch.randn(2, 5, 32)

    mask = torch.tensor(
        [
            [False, False, False, True, True],
            [False, False, True, True, True],
        ]
    )

    _, weights = attention(
        query,
        query,
        query,
        key_padding_mask=mask,
        need_weights=True,
    )

    assert torch.all(weights.masked_select(mask[:, None, None, :]) == 0)


def test_multi_head_attention_handles_fully_padded_sequences():
    attention = MultiHeadAttention(d_model=32, num_heads=4)

    query = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5, dtype=torch.bool)

    output, weights = attention(
        query,
        query,
        query,
        key_padding_mask=mask,
        need_weights=True,
    )

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()
    assert torch.count_nonzero(output) == 0
    assert torch.count_nonzero(weights) == 0


def test_multi_head_attention_supports_backpropagation():
    attention = MultiHeadAttention(d_model=32, num_heads=4)

    query = torch.randn(2, 5, 32, requires_grad=True)

    output = attention(query, query, query)
    output.sum().backward()

    assert query.grad is not None
    assert torch.isfinite(query.grad).all()

    for parameter in attention.parameters():
        assert parameter.grad is not None


def test_multi_head_attention_rejects_non_divisible_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(d_model=30, num_heads=8)


@pytest.mark.parametrize("d_model", [0, -1])
def test_multi_head_attention_rejects_invalid_model_dimensions(d_model):
    with pytest.raises(ValueError, match="positive"):
        MultiHeadAttention(d_model=d_model, num_heads=2)


@pytest.mark.parametrize("num_heads", [0, -1])
def test_multi_head_attention_rejects_invalid_head_counts(num_heads):
    with pytest.raises(ValueError, match="positive"):
        MultiHeadAttention(d_model=32, num_heads=num_heads)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, float("inf"), float("nan")])
def test_multi_head_attention_rejects_invalid_dropout(dropout):
    with pytest.raises(ValueError, match="dropout"):
        MultiHeadAttention(d_model=32, num_heads=4, dropout=dropout)


def test_multi_head_attention_rejects_wrong_feature_dimension():
    attention = MultiHeadAttention(d_model=32, num_heads=4)

    query = torch.randn(2, 5, 16)

    with pytest.raises(ValueError, match="feature dimension"):
        attention(query, query, query)


def test_multi_head_attention_rejects_mismatched_batch_sizes():
    attention = MultiHeadAttention(d_model=32, num_heads=4)

    query = torch.randn(2, 5, 32)
    key = torch.randn(3, 5, 32)
    value = torch.randn(3, 5, 32)

    with pytest.raises(ValueError, match="batch sizes"):
        attention(query, key, value)


def test_multi_head_attention_rejects_invalid_mask_shape():
    attention = MultiHeadAttention(d_model=32, num_heads=4)

    query = torch.randn(2, 5, 32)
    mask = torch.zeros(2, 4, dtype=torch.bool)

    with pytest.raises(ValueError, match="key_padding_mask"):
        attention(
            query,
            query,
            query,
            key_padding_mask=mask,
        )
