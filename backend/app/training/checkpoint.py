"""Atomic persistence and restoration of training checkpoints."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is invalid or cannot be restored."""


class CheckpointManager:
    """Save and load model and optimizer state safely."""

    FORMAT_VERSION = 1

    @classmethod
    def save(
        cls,
        path: str | Path,
        *,
        model: nn.Module,
        optimizer: Optimizer | None = None,
        epoch: int,
        best_validation_loss: float,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically save a checkpoint to disk."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")

        if optimizer is not None and not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be a torch optimizer or None")

        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("epoch must be an integer")

        if epoch < 0:
            raise ValueError("epoch must not be negative")

        if isinstance(best_validation_loss, bool) or not isinstance(
            best_validation_loss, (int, float)
        ):
            raise TypeError("best_validation_loss must be a number")

        if not math.isfinite(float(best_validation_loss)):
            raise ValueError("best_validation_loss must be finite")

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary or None")

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "format_version": cls.FORMAT_VERSION,
            "epoch": epoch,
            "best_validation_loss": float(best_validation_loss),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict() if optimizer is not None else None
            ),
            "metadata": metadata or {},
        }

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                torch.save(checkpoint, temporary_file)

                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, destination)
            temporary_path = None

        except OSError as exc:
            raise CheckpointError(
                f"Could not save checkpoint to {destination}"
            ) from exc

        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        return destination

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        model: nn.Module,
        optimizer: Optimizer | None = None,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Restore model and optional optimizer state."""

        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")

        if optimizer is not None and not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be a torch optimizer or None")

        source = Path(path)

        if not source.is_file():
            raise CheckpointError(f"Checkpoint does not exist: {source}")

        try:
            checkpoint = torch.load(
                source,
                map_location=map_location,
                weights_only=True,
            )
        except (OSError, RuntimeError, ValueError, EOFError, TypeError) as exc:
            raise CheckpointError(f"Could not read checkpoint: {source}") from exc

        if not isinstance(checkpoint, dict):
            raise CheckpointError("Checkpoint must contain a dictionary")

        if checkpoint.get("format_version") != cls.FORMAT_VERSION:
            raise CheckpointError("Unsupported checkpoint format version")

        required_fields = {
            "epoch",
            "best_validation_loss",
            "model_state_dict",
            "optimizer_state_dict",
            "metadata",
        }

        if not required_fields.issubset(checkpoint):
            raise CheckpointError("Checkpoint is missing required fields")

        try:
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)

            optimizer_state = checkpoint["optimizer_state_dict"]

            if optimizer is not None:
                if optimizer_state is None:
                    raise CheckpointError("Checkpoint does not contain optimizer state")

                optimizer.load_state_dict(optimizer_state)

        except CheckpointError:
            # Preserve intentional checkpoint validation errors.
            raise

        except (RuntimeError, ValueError, TypeError) as exc:
            raise CheckpointError(
                "Checkpoint state is incompatible with the supplied model"
            ) from exc

        return {
            "epoch": checkpoint["epoch"],
            "best_validation_loss": checkpoint["best_validation_loss"],
            "metadata": checkpoint["metadata"],
        }
