"""Tests for atomic training checkpoint persistence."""

import pytest
import torch
from torch import nn

from app.training.checkpoint import CheckpointError, CheckpointManager


@pytest.fixture
def model() -> nn.Module:
    torch.manual_seed(7)
    return nn.Linear(4, 2)


def test_saves_and_restores_model(
    tmp_path,
    model: nn.Module,
) -> None:
    path = tmp_path / "checkpoints" / "best.pt"
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    original_state = {key: value.clone() for key, value in model.state_dict().items()}

    CheckpointManager.save(
        path,
        model=model,
        optimizer=optimizer,
        epoch=3,
        best_validation_loss=0.42,
        metadata={"run": "unit-test"},
    )

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10)

    result = CheckpointManager.load(
        path,
        model=model,
        optimizer=optimizer,
    )

    assert result == {
        "epoch": 3,
        "best_validation_loss": 0.42,
        "metadata": {"run": "unit-test"},
    }

    for key, value in model.state_dict().items():
        assert torch.equal(value, original_state[key])


def test_saves_without_optimizer(
    tmp_path,
    model: nn.Module,
) -> None:
    path = tmp_path / "model.pt"

    CheckpointManager.save(
        path,
        model=model,
        epoch=1,
        best_validation_loss=0.5,
    )

    result = CheckpointManager.load(path, model=model)

    assert result["epoch"] == 1


def test_rejects_missing_checkpoint(
    tmp_path,
    model: nn.Module,
) -> None:
    with pytest.raises(CheckpointError, match="does not exist"):
        CheckpointManager.load(
            tmp_path / "missing.pt",
            model=model,
        )


def test_rejects_incompatible_model(
    tmp_path,
    model: nn.Module,
) -> None:
    path = tmp_path / "model.pt"

    CheckpointManager.save(
        path,
        model=model,
        epoch=1,
        best_validation_loss=0.5,
    )

    incompatible_model = nn.Linear(8, 2)

    with pytest.raises(CheckpointError, match="incompatible"):
        CheckpointManager.load(
            path,
            model=incompatible_model,
        )


def test_rejects_missing_optimizer_state(
    tmp_path,
    model: nn.Module,
) -> None:
    path = tmp_path / "model.pt"

    CheckpointManager.save(
        path,
        model=model,
        epoch=1,
        best_validation_loss=0.5,
    )

    optimizer = torch.optim.AdamW(model.parameters())

    with pytest.raises(CheckpointError, match="optimizer state"):
        CheckpointManager.load(
            path,
            model=model,
            optimizer=optimizer,
        )


@pytest.mark.parametrize("epoch", [-1, True, 1.5])
def test_rejects_invalid_epoch(
    tmp_path,
    model: nn.Module,
    epoch: int,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        CheckpointManager.save(
            tmp_path / "model.pt",
            model=model,
            epoch=epoch,
            best_validation_loss=0.5,
        )


def test_rejects_non_finite_validation_loss(
    tmp_path,
    model: nn.Module,
) -> None:
    with pytest.raises(ValueError, match="finite"):
        CheckpointManager.save(
            tmp_path / "model.pt",
            model=model,
            epoch=1,
            best_validation_loss=float("nan"),
        )
