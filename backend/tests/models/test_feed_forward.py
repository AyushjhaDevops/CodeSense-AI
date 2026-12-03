"""Tests for the custom position-wise feed-forward network."""

import pytest
import torch

from app.models.feed_forward import FeedForwardNetwork


def test_feed_forward_output_shape():
    network = FeedForwardNetwork(32, 128)

    inputs = torch.randn(2, 7, 32)

    assert network(inputs).shape == (2, 7, 32)


def test_feed_forward_supports_gradients():
    network = FeedForwardNetwork(32, 128)
    inputs = torch.randn(2, 5, 32, requires_grad=True)

    network(inputs).sum().backward()

    assert inputs.grad is not None

    for parameter in network.parameters():
        assert parameter.grad is not None


def test_feed_forward_dropout_is_disabled_in_eval_mode():
    network = FeedForwardNetwork(32, 128, dropout=0.5)
    network.eval()

    inputs = torch.randn(2, 5, 32)

    torch.testing.assert_close(network(inputs), network(inputs))


def test_feed_forward_accepts_zero_dropout():
    network = FeedForwardNetwork(32, 128, dropout=0.0)

    assert network(torch.randn(2, 5, 32)).shape == (2, 5, 32)


@pytest.mark.parametrize("dimension", [0, -1])
def test_feed_forward_rejects_invalid_model_dimensions(dimension):
    with pytest.raises(ValueError, match="positive"):
        FeedForwardNetwork(dimension, 128)


@pytest.mark.parametrize("dimension", [0, -1])
def test_feed_forward_rejects_invalid_hidden_dimensions(dimension):
    with pytest.raises(ValueError, match="positive"):
        FeedForwardNetwork(32, dimension)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, float("inf"), float("nan")])
def test_feed_forward_rejects_invalid_dropout(dropout):
    with pytest.raises(ValueError, match="dropout"):
        FeedForwardNetwork(32, 128, dropout=dropout)


def test_feed_forward_rejects_wrong_input_rank():
    network = FeedForwardNetwork(32, 128)

    with pytest.raises(ValueError, match="three dimensions"):
        network(torch.randn(2, 32))


def test_feed_forward_rejects_wrong_feature_dimension():
    network = FeedForwardNetwork(32, 128)

    with pytest.raises(ValueError, match="feature dimension"):
        network(torch.randn(2, 5, 16))


def test_feed_forward_rejects_integer_inputs():
    network = FeedForwardNetwork(32, 128)

    with pytest.raises(TypeError, match="floating-point"):
        network(torch.ones(2, 5, 32, dtype=torch.long))
