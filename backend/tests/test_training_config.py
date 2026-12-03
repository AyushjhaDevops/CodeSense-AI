"""Tests for model training configuration."""

import pytest

from app.training.config import TrainingConfig


def test_default_configuration_is_valid() -> None:
    config = TrainingConfig()

    assert config.epochs == 10
    assert config.batch_size == 16
    assert config.learning_rate == 2e-4
    assert config.temperature == 0.07
    assert config.seed == 42
    assert config.device == "auto"


def test_custom_configuration_is_preserved() -> None:
    config = TrainingConfig(
        epochs=5,
        batch_size=8,
        learning_rate=0.001,
        temperature=0.1,
        seed=123,
        device="cpu",
    )

    assert config.epochs == 5
    assert config.batch_size == 8
    assert config.learning_rate == 0.001
    assert config.temperature == 0.1
    assert config.seed == 123
    assert config.device == "cpu"


@pytest.mark.parametrize(
    "field_name",
    [
        "epochs",
        "batch_size",
        "patience",
        "max_sequence_length",
    ],
)
def test_positive_integer_fields_reject_zero(field_name: str) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(**{field_name: 0})


@pytest.mark.parametrize(
    "field_name",
    ["epochs", "batch_size", "patience", "max_sequence_length", "seed"],
)
def test_integer_fields_reject_boolean(field_name: str) -> None:
    with pytest.raises(TypeError):
        TrainingConfig(**{field_name: True})


@pytest.mark.parametrize(
    "field_name",
    ["seed", "num_workers"],
)
def test_nonnegative_integer_fields_reject_negative_values(
    field_name: str,
) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(**{field_name: -1})


@pytest.mark.parametrize(
    "field_name",
    ["learning_rate", "temperature", "gradient_clip_norm"],
)
def test_positive_numeric_fields_reject_zero(field_name: str) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(**{field_name: 0.0})


@pytest.mark.parametrize(
    "field_name",
    ["weight_decay", "min_delta"],
)
def test_nonnegative_numeric_fields_reject_negative_values(
    field_name: str,
) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(**{field_name: -0.1})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_learning_rate_rejects_non_finite_values(value: float) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(learning_rate=value)


def test_numeric_fields_reject_boolean() -> None:
    with pytest.raises(TypeError):
        TrainingConfig(learning_rate=True)


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda", "mps"])
def test_supported_devices(device: str) -> None:
    assert TrainingConfig(device=device).device == device


def test_unsupported_device_is_rejected() -> None:
    with pytest.raises(ValueError):
        TrainingConfig(device="tpu")


def test_configuration_is_immutable() -> None:
    config = TrainingConfig()

    with pytest.raises(AttributeError):
        config.epochs = 20  # type: ignore[misc]
