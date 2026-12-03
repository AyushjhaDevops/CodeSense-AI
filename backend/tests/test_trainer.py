"""Tests for the CodeSense AI training orchestration."""

from pathlib import Path

import pytest
import torch

from app.models.config import ModelConfig
from app.models.dual_encoder import CodeSenseNet
from app.schemas.dataset import DatasetExample, DatasetSplit
from app.tokenization import SequenceEncoder, Tokenizer
from app.training import (
    Trainer,
    TrainingConfig,
    TrainingDataset,
    TrainingError,
)


def make_example(
    *,
    example_id: str,
    query_id: str,
    chunk_id: str,
    relevance: int,
    split: DatasetSplit,
    repository_id: str,
    query_text: str = "find a function that calculates a hash",
    code_text: str | None = None,
) -> DatasetExample:
    if code_text is None:
        code_text = f"def function_{chunk_id.replace('-', '_')}(): return 1"

    return DatasetExample(
        example_id=example_id,
        query_id=query_id,
        query_text=query_text,
        code_text=code_text,
        language="python",
        query_repository_id=repository_id,
        code_repository_id=repository_id,
        file_path=f"src/{chunk_id}.py",
        source_dataset="synthetic-unit-test",
        source_license="MIT",
        split=split,
        positive_pair_identifier=query_id,
        chunk_id=chunk_id,
        relevance=relevance,
    )


@pytest.fixture
def sequence_encoder() -> SequenceEncoder:
    tokenizer = Tokenizer()
    tokenizer.fit(
        [
            ("text", "find a function that calculates a hash"),
            ("text", "find a function that sorts a list"),
            ("python", "def calculate_hash(value): return hash(value)"),
            ("python", "def sort_items(items): return sorted(items)"),
            ("python", "def format_date(value): return value"),
        ],
        num_merges=20,
    )
    return SequenceEncoder(tokenizer)


@pytest.fixture
def model(sequence_encoder: SequenceEncoder) -> CodeSenseNet:
    return CodeSenseNet(
        ModelConfig(
            vocab_size=sequence_encoder.tokenizer.vocabulary.size,
            d_model=16,
            num_heads=4,
            num_layers=1,
            feed_forward_dim=32,
            max_sequence_length=16,
            projection_dim=8,
            dropout=0.0,
            pad_token_id=sequence_encoder.tokenizer.vocabulary.pad_id,
        )
    )


@pytest.fixture
def training_dataset(
    sequence_encoder: SequenceEncoder,
) -> TrainingDataset:
    examples = (
        make_example(
            example_id="train-1",
            query_id="train-q1",
            chunk_id="train-c1",
            relevance=1,
            split=DatasetSplit.TRAINING,
            repository_id="training-repository",
            code_text="def calculate_hash(value): return hash(value)",
        ),
        make_example(
            example_id="train-2",
            query_id="train-q1",
            chunk_id="train-c2",
            relevance=0,
            split=DatasetSplit.TRAINING,
            repository_id="training-repository",
            code_text="def sort_items(items): return sorted(items)",
        ),
        make_example(
            example_id="train-3",
            query_id="train-q2",
            chunk_id="train-c3",
            relevance=1,
            split=DatasetSplit.TRAINING,
            repository_id="training-repository",
            query_text="find a function that sorts a list",
            code_text="def sort_items(items): return sorted(items)",
        ),
        make_example(
            example_id="train-4",
            query_id="train-q2",
            chunk_id="train-c4",
            relevance=0,
            split=DatasetSplit.TRAINING,
            repository_id="training-repository",
            query_text="find a function that sorts a list",
            code_text="def format_date(value): return value",
        ),
    )

    return TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
        max_sequence_length=16,
    )


@pytest.fixture
def validation_dataset(
    sequence_encoder: SequenceEncoder,
) -> TrainingDataset:
    examples = (
        make_example(
            example_id="validation-1",
            query_id="validation-q1",
            chunk_id="validation-c1",
            relevance=1,
            split=DatasetSplit.VALIDATION,
            repository_id="validation-repository",
            code_text="def calculate_hash(value): return hash(value)",
        ),
        make_example(
            example_id="validation-2",
            query_id="validation-q1",
            chunk_id="validation-c2",
            relevance=0,
            split=DatasetSplit.VALIDATION,
            repository_id="validation-repository",
            code_text="def format_date(value): return value",
        ),
    )

    return TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.VALIDATION,
        max_sequence_length=16,
    )


@pytest.fixture
def config() -> TrainingConfig:
    return TrainingConfig(
        epochs=3,
        batch_size=2,
        learning_rate=1e-3,
        patience=3,
        seed=42,
        max_sequence_length=16,
        device="cpu",
    )


def test_trainer_uses_requested_cpu_device(
    model: CodeSenseNet,
    config: TrainingConfig,
) -> None:
    trainer = Trainer(model, config)

    assert trainer.device == torch.device("cpu")
    assert next(trainer.model.parameters()).device == torch.device("cpu")


def test_rejects_unavailable_cuda(
    model: CodeSenseNet,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    trainer_config = TrainingConfig(device="cuda")

    with pytest.raises(TrainingError, match="CUDA"):
        Trainer(model, trainer_config)


def test_fit_trains_model_and_saves_best_checkpoint(
    model: CodeSenseNet,
    config: TrainingConfig,
    training_dataset: TrainingDataset,
    validation_dataset: TrainingDataset,
    tmp_path: Path,
) -> None:
    trainer = Trainer(model, config)
    checkpoint_path = tmp_path / "checkpoints" / "best.pt"

    initial_parameters = [
        parameter.detach().clone() for parameter in model.parameters()
    ]

    result = trainer.fit(
        training_dataset,
        validation_dataset,
        checkpoint_path=checkpoint_path,
        ks=(1, 2),
    )

    assert checkpoint_path.is_file()
    assert 1 <= result.best_epoch <= config.epochs
    assert len(result.history) >= 1
    assert result.best_validation_loss >= 0
    assert result.checkpoint_path == checkpoint_path
    assert result.best_metrics.query_count == 1

    assert result.history[-1].trained_query_count == 2
    assert result.history[-1].validation_query_count == 1

    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(initial_parameters, model.parameters(), strict=True)
    )

    assert "mrr" in result.best_metrics.as_dict()
    assert "recall@1" in result.best_metrics.as_dict()


def test_fit_rejects_training_dataset_with_wrong_split(
    model: CodeSenseNet,
    config: TrainingConfig,
    validation_dataset: TrainingDataset,
) -> None:
    trainer = Trainer(model, config)

    with pytest.raises(TrainingError, match="training split"):
        trainer.fit(validation_dataset, validation_dataset)


def test_fit_rejects_validation_dataset_with_wrong_split(
    model: CodeSenseNet,
    config: TrainingConfig,
    training_dataset: TrainingDataset,
) -> None:
    trainer = Trainer(model, config)

    with pytest.raises(TrainingError, match="validation split"):
        trainer.fit(training_dataset, training_dataset)


def test_training_skips_queries_without_explicit_negatives(
    sequence_encoder: SequenceEncoder,
    model: CodeSenseNet,
    config: TrainingConfig,
    validation_dataset: TrainingDataset,
) -> None:
    examples = (
        make_example(
            example_id="mixed-1",
            query_id="query-with-negative",
            chunk_id="mixed-c1",
            relevance=1,
            split=DatasetSplit.TRAINING,
            repository_id="training-repository",
        ),
        make_example(
            example_id="mixed-2",
            query_id="query-with-negative",
            chunk_id="mixed-c2",
            relevance=0,
            split=DatasetSplit.TRAINING,
            repository_id="training-repository",
        ),
        make_example(
            example_id="mixed-3",
            query_id="positive-only-query",
            chunk_id="mixed-c3",
            relevance=1,
            split=DatasetSplit.TRAINING,
            repository_id="training-repository",
            query_text="find a function that sorts a list",
        ),
    )

    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
        max_sequence_length=16,
    )

    trainer = Trainer(model, config)
    result = trainer.fit(dataset, validation_dataset)

    assert result.history[0].trained_query_count == 1


def test_training_fails_without_any_explicit_negative(
    sequence_encoder: SequenceEncoder,
    model: CodeSenseNet,
    config: TrainingConfig,
    validation_dataset: TrainingDataset,
) -> None:
    dataset = TrainingDataset(
        [
            make_example(
                example_id="positive-only",
                query_id="positive-only-query",
                chunk_id="positive-only-chunk",
                relevance=1,
                split=DatasetSplit.TRAINING,
                repository_id="training-repository",
            )
        ],
        sequence_encoder,
        split=DatasetSplit.TRAINING,
        max_sequence_length=16,
    )

    trainer = Trainer(model, config)

    with pytest.raises(TrainingError, match="explicitly labelled negative"):
        trainer.fit(dataset, validation_dataset)


def test_validation_fails_without_explicit_negative(
    sequence_encoder: SequenceEncoder,
    model: CodeSenseNet,
    config: TrainingConfig,
    training_dataset: TrainingDataset,
) -> None:
    dataset = TrainingDataset(
        [
            make_example(
                example_id="validation-positive-only",
                query_id="validation-positive-only-query",
                chunk_id="validation-positive-only-chunk",
                relevance=1,
                split=DatasetSplit.VALIDATION,
                repository_id="validation-repository",
            )
        ],
        sequence_encoder,
        split=DatasetSplit.VALIDATION,
        max_sequence_length=16,
    )

    trainer = Trainer(model, config)

    with pytest.raises(TrainingError, match="Validation data contains no query"):
        trainer.fit(training_dataset, dataset)


def test_validation_uses_all_validation_query_groups(
    sequence_encoder: SequenceEncoder,
    model: CodeSenseNet,
    config: TrainingConfig,
) -> None:
    examples = (
        make_example(
            example_id="v1",
            query_id="validation-q1",
            chunk_id="validation-c1",
            relevance=1,
            split=DatasetSplit.VALIDATION,
            repository_id="validation-repository",
        ),
        make_example(
            example_id="v2",
            query_id="validation-q1",
            chunk_id="validation-c2",
            relevance=0,
            split=DatasetSplit.VALIDATION,
            repository_id="validation-repository",
        ),
        make_example(
            example_id="v3",
            query_id="validation-q2",
            chunk_id="validation-c3",
            relevance=1,
            split=DatasetSplit.VALIDATION,
            repository_id="validation-repository",
            query_text="find a function that sorts a list",
        ),
        make_example(
            example_id="v4",
            query_id="validation-q2",
            chunk_id="validation-c4",
            relevance=0,
            split=DatasetSplit.VALIDATION,
            repository_id="validation-repository",
            query_text="find a function that sorts a list",
        ),
    )

    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.VALIDATION,
        max_sequence_length=16,
    )

    trainer = Trainer(model, config)

    loss, query_count, metrics = trainer._validate_epoch(
        dataset,
        ks=(1, 2),
    )

    assert loss >= 0
    assert query_count == 2
    assert metrics.query_count == 2


def test_checkpoint_can_restore_best_model(
    model: CodeSenseNet,
    config: TrainingConfig,
    training_dataset: TrainingDataset,
    validation_dataset: TrainingDataset,
    tmp_path: Path,
) -> None:
    from app.training.checkpoint import CheckpointManager

    checkpoint_path = tmp_path / "best.pt"
    trainer = Trainer(model, config)

    result = trainer.fit(
        training_dataset,
        validation_dataset,
        checkpoint_path=checkpoint_path,
    )

    restored_model = CodeSenseNet(model.config)

    metadata = CheckpointManager.load(
        checkpoint_path,
        model=restored_model,
        map_location="cpu",
    )

    assert metadata["epoch"] == result.best_epoch
    assert metadata["best_validation_loss"] == pytest.approx(
        result.best_validation_loss
    )

    for expected, actual in zip(
        trainer.model.parameters(),
        restored_model.parameters(),
        strict=True,
    ):
        assert torch.equal(expected.cpu(), actual.cpu())
