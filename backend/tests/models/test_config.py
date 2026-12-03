"""Tests for CodeSenseNet model configuration."""

import pytest

from app.models.config import ModelConfig


def test_model_config_uses_documented_defaults() -> None:
    config = ModelConfig(vocab_size=1024)

    assert config.vocab_size == 1024
    assert config.d_model == 256
    assert config.num_heads == 8
    assert config.num_layers == 4
    assert config.feed_forward_dim == 1024
    assert config.max_sequence_length == 512
    assert config.projection_dim == 256
    assert config.dropout == 0.1
    assert config.pad_token_id == 0


def test_model_config_accepts_custom_dimensions() -> None:
    config = ModelConfig(
        vocab_size=512,
        d_model=64,
        num_heads=4,
        num_layers=2,
        feed_forward_dim=128,
        max_sequence_length=128,
        projection_dim=32,
        dropout=0.2,
        pad_token_id=1,
    )

    assert config.d_model == 64
    assert config.num_heads == 4
    assert config.projection_dim == 32


@pytest.mark.parametrize(
    "field,value",
    [
        ("vocab_size", 0),
        ("d_model", 0),
        ("num_heads", 0),
        ("num_layers", 0),
        ("feed_forward_dim", 0),
        ("max_sequence_length", 0),
        ("projection_dim", 0),
    ],
)
def test_model_config_rejects_non_positive_dimensions(
    field: str,
    value: int,
) -> None:
    config_values = {"vocab_size": 512}
    config_values[field] = value

    with pytest.raises(ValueError):
        ModelConfig(**config_values)


def test_model_config_rejects_incompatible_attention_dimensions() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(vocab_size=512, d_model=63, num_heads=8)


def test_model_config_rejects_invalid_padding_id() -> None:
    with pytest.raises(ValueError, match="pad_token_id"):
        ModelConfig(vocab_size=512, pad_token_id=512)


def test_model_config_rejects_invalid_dropout() -> None:
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(vocab_size=512, dropout=1.0)

    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(vocab_size=512, dropout=-0.1)


def test_model_config_rejects_boolean_dimensions() -> None:
    with pytest.raises(TypeError, match="vocab_size"):
        ModelConfig(vocab_size=True)  # type: ignore[arg-type]


def test_model_config_is_immutable() -> None:
    config = ModelConfig(vocab_size=512)

    with pytest.raises(AttributeError):
        config.d_model = 128  # type: ignore[misc]
