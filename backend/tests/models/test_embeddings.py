"""Tests for custom token and positional embeddings."""

import pytest
import torch

from app.models.config import ModelConfig
from app.models.embeddings import (
    EmbeddingLayer,
    PositionalEmbedding,
    TokenEmbedding,
)


def test_token_embedding_output_shape() -> None:
    layer = TokenEmbedding(vocab_size=300, d_model=32)
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 0]])

    output = layer(input_ids)

    assert output.shape == (2, 3, 32)


def test_token_embedding_padding_vector_is_zero() -> None:
    layer = TokenEmbedding(vocab_size=300, d_model=32, padding_idx=0)
    input_ids = torch.tensor([[0, 1, 2]])

    output = layer(input_ids)

    assert torch.equal(output[0, 0], torch.zeros(32))


def test_token_embedding_supports_gradient_updates() -> None:
    layer = TokenEmbedding(vocab_size=300, d_model=32)
    input_ids = torch.tensor([[1, 2, 3]])

    layer(input_ids).sum().backward()

    assert layer.embedding.weight.grad is not None
    assert torch.count_nonzero(layer.embedding.weight.grad[1]) > 0


def test_token_embedding_rejects_wrong_input_rank() -> None:
    layer = TokenEmbedding(vocab_size=300, d_model=32)

    with pytest.raises(ValueError, match="shape"):
        layer(torch.tensor([1, 2, 3]))


def test_token_embedding_rejects_wrong_input_dtype() -> None:
    layer = TokenEmbedding(vocab_size=300, d_model=32)

    with pytest.raises(TypeError, match="torch.long"):
        layer(torch.tensor([[1.0, 2.0]]))


def test_token_embedding_rejects_empty_sequence() -> None:
    layer = TokenEmbedding(vocab_size=300, d_model=32)

    with pytest.raises(ValueError, match="at least one token"):
        layer(torch.empty((2, 0), dtype=torch.long))


def test_token_embedding_rejects_invalid_padding_index() -> None:
    with pytest.raises(ValueError, match="padding_idx"):
        TokenEmbedding(vocab_size=10, d_model=32, padding_idx=10)


def test_positional_embedding_output_shape() -> None:
    layer = PositionalEmbedding(max_sequence_length=64, d_model=32)
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 0]])

    output = layer(input_ids)

    assert output.shape == (1, 3, 32)


def test_positional_embedding_is_shared_across_batch() -> None:
    layer = PositionalEmbedding(max_sequence_length=64, d_model=32)
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])

    output = layer(input_ids)

    assert output.shape[0] == 1


def test_positional_embedding_rejects_excessive_sequence_length() -> None:
    layer = PositionalEmbedding(max_sequence_length=2, d_model=32)
    input_ids = torch.tensor([[1, 2, 3]])

    with pytest.raises(ValueError, match="exceeds"):
        layer(input_ids)


def test_positional_embedding_supports_gradients() -> None:
    layer = PositionalEmbedding(max_sequence_length=16, d_model=32)
    input_ids = torch.tensor([[1, 2, 3]])

    layer(input_ids).sum().backward()

    assert layer.embedding.weight.grad is not None


def test_combined_embedding_output_shape() -> None:
    config = ModelConfig(
        vocab_size=300,
        d_model=32,
        num_heads=4,
        max_sequence_length=64,
    )
    layer = EmbeddingLayer(config)
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 0]])

    output = layer(input_ids)

    assert output.shape == (2, 3, 32)


def test_combined_embedding_supports_backpropagation() -> None:
    config = ModelConfig(
        vocab_size=300,
        d_model=32,
        num_heads=4,
        max_sequence_length=64,
    )
    layer = EmbeddingLayer(config)
    input_ids = torch.tensor([[1, 2, 3]])

    layer(input_ids).sum().backward()

    assert layer.token_embedding.embedding.weight.grad is not None
    assert layer.position_embedding.embedding.weight.grad is not None


def test_combined_embedding_dropout_is_disabled_in_eval_mode() -> None:
    config = ModelConfig(
        vocab_size=300,
        d_model=32,
        num_heads=4,
        max_sequence_length=64,
        dropout=0.5,
    )
    layer = EmbeddingLayer(config)
    layer.eval()

    input_ids = torch.tensor([[1, 2, 3]])

    first = layer(input_ids)
    second = layer(input_ids)

    assert torch.equal(first, second)
