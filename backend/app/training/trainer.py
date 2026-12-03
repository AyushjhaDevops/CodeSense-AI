"""Training and validation orchestration for CodeSense AI."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW, Optimizer

from app.models.dual_encoder import CodeSenseNet
from app.schemas.dataset import DatasetSplit
from app.training.checkpoint import CheckpointManager
from app.training.config import TrainingConfig
from app.training.dataset import TrainingBatch, TrainingDataset
from app.training.losses import ContrastiveLoss
from app.training.metrics import RetrievalMetrics, evaluate_retrieval


class TrainingError(RuntimeError):
    """Raised when a training or validation run cannot proceed."""


@dataclass(frozen=True, slots=True)
class EpochResult:
    """Metrics collected for one completed training epoch."""

    epoch: int
    training_loss: float
    validation_loss: float
    trained_query_count: int
    validation_query_count: int
    metrics: RetrievalMetrics


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Summary of a completed training run."""

    history: tuple[EpochResult, ...]
    best_epoch: int
    best_validation_loss: float
    stopped_early: bool
    checkpoint_path: Path | None
    best_metrics: RetrievalMetrics


class Trainer:
    """Train CodeSenseNet using explicit query-to-code relevance labels."""

    def __init__(
        self,
        model: CodeSenseNet,
        config: TrainingConfig,
        *,
        optimizer: Optimizer | None = None,
    ) -> None:
        if not isinstance(model, CodeSenseNet):
            raise TypeError("model must be a CodeSenseNet instance")

        if not isinstance(config, TrainingConfig):
            raise TypeError("config must be a TrainingConfig instance")

        if optimizer is not None and not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be a torch optimizer or None")

        self.config = config
        self.device = self._resolve_device(config.device)

        self._seed_everything(config.seed)
        self.model = model.to(self.device)
        self.optimizer = optimizer or AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.loss_function = ContrastiveLoss(config.temperature)

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        """Resolve the requested device or raise if it is unavailable."""

        if requested == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")

            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                return torch.device("mps")

            return torch.device("cpu")

        if requested == "cuda" and not torch.cuda.is_available():
            raise TrainingError("CUDA was requested but is not available")

        if requested == "mps":
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is None or not mps_backend.is_available():
                raise TrainingError("MPS was requested but is not available")

        return torch.device(requested)

    @staticmethod
    def _seed_everything(seed: int) -> None:
        """Seed Python and PyTorch random number generators."""

        random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def fit(
        self,
        training_dataset: TrainingDataset,
        validation_dataset: TrainingDataset,
        *,
        checkpoint_path: str | Path | None = None,
        ks: tuple[int, ...] = (1, 5, 10),
    ) -> TrainingResult:
        """Train for configured epochs and retain the best validation model."""

        self._validate_datasets(training_dataset, validation_dataset)
        self._validate_ks(ks)

        destination = Path(checkpoint_path) if checkpoint_path is not None else None
        history: list[EpochResult] = []

        best_validation_loss = math.inf
        best_epoch = 0
        best_metrics: RetrievalMetrics | None = None
        best_model_state: dict[str, torch.Tensor] | None = None
        epochs_without_improvement = 0
        stopped_early = False

        for epoch_index in range(self.config.epochs):
            epoch_number = epoch_index + 1

            training_loss, trained_query_count = self._train_epoch(
                training_dataset,
                epoch_index=epoch_index,
            )

            validation_loss, validation_query_count, metrics = self._validate_epoch(
                validation_dataset, ks=ks
            )

            epoch_result = EpochResult(
                epoch=epoch_number,
                training_loss=training_loss,
                validation_loss=validation_loss,
                trained_query_count=trained_query_count,
                validation_query_count=validation_query_count,
                metrics=metrics,
            )
            history.append(epoch_result)

            improved = validation_loss < best_validation_loss - self.config.min_delta

            if improved:
                best_validation_loss = validation_loss
                best_epoch = epoch_number
                best_metrics = metrics
                epochs_without_improvement = 0

                best_model_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in self.model.state_dict().items()
                }

                if destination is not None:
                    CheckpointManager.save(
                        destination,
                        model=self.model,
                        optimizer=self.optimizer,
                        epoch=epoch_number,
                        best_validation_loss=best_validation_loss,
                        metadata={
                            "training_seed": self.config.seed,
                            "device": str(self.device),
                            "trained_query_count": trained_query_count,
                            "validation_query_count": validation_query_count,
                        },
                    )
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self.config.patience:
                stopped_early = epoch_number < self.config.epochs
                break

        if best_model_state is None or best_metrics is None:
            raise TrainingError("Training completed without a valid checkpoint state")

        self.model.load_state_dict(best_model_state)

        return TrainingResult(
            history=tuple(history),
            best_epoch=best_epoch,
            best_validation_loss=best_validation_loss,
            stopped_early=stopped_early,
            checkpoint_path=destination,
            best_metrics=best_metrics,
        )

    @staticmethod
    def _validate_datasets(
        training_dataset: TrainingDataset,
        validation_dataset: TrainingDataset,
    ) -> None:
        """Ensure training and validation partitions are used correctly."""

        if not isinstance(training_dataset, TrainingDataset):
            raise TypeError("training_dataset must be a TrainingDataset")

        if not isinstance(validation_dataset, TrainingDataset):
            raise TypeError("validation_dataset must be a TrainingDataset")

        if training_dataset.split is not DatasetSplit.TRAINING:
            raise TrainingError("training_dataset must use the training split")

        if validation_dataset.split is not DatasetSplit.VALIDATION:
            raise TrainingError("validation_dataset must use the validation split")

    @staticmethod
    def _validate_ks(ks: tuple[int, ...]) -> None:
        """Validate requested retrieval cutoffs."""

        if not isinstance(ks, tuple) or not ks:
            raise TypeError("ks must be a non-empty tuple of positive integers")

        if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks):
            raise ValueError("Every k must be a positive integer")

        if len(set(ks)) != len(ks):
            raise ValueError("ks must not contain duplicate values")

    def _train_epoch(
        self,
        dataset: TrainingDataset,
        *,
        epoch_index: int,
    ) -> tuple[float, int]:
        """Run one training epoch, ignoring queries without explicit negatives."""

        self.model.train()

        total_loss = 0.0
        trained_query_count = 0

        batches = dataset.iter_batches(
            self.config.batch_size,
            shuffle=True,
            seed=self.config.seed + epoch_index,
        )

        for batch in batches:
            batch = self._move_batch(batch)

            trainable_rows = self._trainable_rows(
                batch.positive_mask,
                batch.candidate_mask,
            )

            if not torch.any(trainable_rows):
                continue

            self.optimizer.zero_grad(set_to_none=True)

            query_embeddings = self.model.encode_queries(
                batch.query_input_ids,
                batch.query_attention_mask,
            )
            code_embeddings = self.model.encode_code(
                batch.code_input_ids,
                batch.code_attention_mask,
            )

            loss = self.loss_function(
                query_embeddings[trainable_rows],
                code_embeddings,
                batch.positive_mask[trainable_rows],
                batch.candidate_mask[trainable_rows],
            )

            if not torch.isfinite(loss):
                raise TrainingError("Training loss became non-finite")

            loss.backward()

            gradient_norm = nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip_norm,
                error_if_nonfinite=True,
            )

            if not torch.isfinite(gradient_norm):
                raise TrainingError("Gradient norm became non-finite")

            self.optimizer.step()

            count = int(trainable_rows.sum().item())
            total_loss += float(loss.detach().item()) * count
            trained_query_count += count

        if trained_query_count == 0:
            raise TrainingError(
                "No training query has an explicitly labelled negative "
                "candidate; contrastive training cannot proceed"
            )

        return total_loss / trained_query_count, trained_query_count

    @torch.no_grad()
    def _validate_epoch(
        self,
        dataset: TrainingDataset,
        *,
        ks: tuple[int, ...],
    ) -> tuple[float, int, RetrievalMetrics]:
        """Evaluate all validation queries against the complete candidate pool."""

        self.model.eval()

        # A single full-partition batch prevents batch-local retrieval metrics.
        batch = next(
            dataset.iter_batches(
                batch_size=dataset.query_count,
                shuffle=False,
            )
        )
        batch = self._move_batch(batch)

        trainable_rows = self._trainable_rows(
            batch.positive_mask,
            batch.candidate_mask,
        )

        if not torch.any(trainable_rows):
            raise TrainingError(
                "Validation data contains no query with an explicitly "
                "labelled negative candidate; retrieval metrics would be "
                "misleading"
            )

        query_embeddings = self.model.encode_queries(
            batch.query_input_ids,
            batch.query_attention_mask,
        )
        code_embeddings = self.model.encode_code(
            batch.code_input_ids,
            batch.code_attention_mask,
        )

        selected_queries = query_embeddings[trainable_rows]
        selected_positive_mask = batch.positive_mask[trainable_rows]
        selected_candidate_mask = batch.candidate_mask[trainable_rows]

        loss = self.loss_function(
            selected_queries,
            code_embeddings,
            selected_positive_mask,
            selected_candidate_mask,
        )

        if not torch.isfinite(loss):
            raise TrainingError("Validation loss became non-finite")

        similarities = selected_queries @ code_embeddings.transpose(0, 1)

        metrics = evaluate_retrieval(
            similarities,
            selected_positive_mask,
            selected_candidate_mask,
            ks=ks,
        )

        query_count = int(trainable_rows.sum().item())

        return float(loss.item()), query_count, metrics

    def _move_batch(self, batch: TrainingBatch) -> TrainingBatch:
        """Move every batch tensor to the selected execution device."""

        return TrainingBatch(
            query_ids=batch.query_ids,
            chunk_ids=batch.chunk_ids,
            query_input_ids=batch.query_input_ids.to(self.device),
            query_attention_mask=batch.query_attention_mask.to(self.device),
            code_input_ids=batch.code_input_ids.to(self.device),
            code_attention_mask=batch.code_attention_mask.to(self.device),
            positive_mask=batch.positive_mask.to(self.device),
            candidate_mask=batch.candidate_mask.to(self.device),
        )

    @staticmethod
    def _trainable_rows(
        positive_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Select queries having at least one labelled negative candidate."""

        positive_counts = positive_mask.sum(dim=1)
        candidate_counts = candidate_mask.sum(dim=1)

        return candidate_counts > positive_counts
