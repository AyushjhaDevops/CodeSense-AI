"""Tests for validated training datasets and contrastive batching."""

from pathlib import Path

import pytest
import torch

from app.schemas.dataset import DatasetExample, DatasetSplit
from app.services.dataset_serializer import DatasetSerializer
from app.tokenization import SequenceEncoder, Tokenizer
from app.training.dataset import TrainingDataset


@pytest.fixture
def sequence_encoder() -> SequenceEncoder:
    tokenizer = Tokenizer()
    tokenizer.fit(
        [
            ("text", "find a function that calculates a hash"),
            ("text", "find a function that sorts a list"),
            ("python", "def calculate_hash(value): return hash(value)"),
            ("python", "def sort_items(items): return sorted(items)"),
            ("javascript", "function format_date(value) { return value; }"),
        ],
        num_merges=20,
    )
    return SequenceEncoder(tokenizer)


def make_example(
    *,
    example_id: str,
    query_id: str,
    chunk_id: str,
    relevance: int,
    query_text: str = "find a function that calculates a hash",
    code_text: str | None = None,
    language: str = "python",
    repository_id: str = "repository-001",
    split: DatasetSplit = DatasetSplit.TRAINING,
) -> DatasetExample:
    if code_text is None:
        code_text = f"def function_{chunk_id.replace('-', '_')}(): return 1"

    return DatasetExample(
        example_id=example_id,
        query_id=query_id,
        query_text=query_text,
        code_text=code_text,
        language=language,
        query_repository_id=repository_id,
        code_repository_id=repository_id,
        file_path=f"src/{chunk_id}.py",
        source_dataset="test-fixture",
        source_license="MIT",
        split=split,
        positive_pair_identifier=query_id,
        chunk_id=chunk_id,
        relevance=relevance,
    )


@pytest.fixture
def examples() -> tuple[DatasetExample, ...]:
    return (
        make_example(
            example_id="e1",
            query_id="q1",
            chunk_id="c1",
            relevance=1,
            code_text="def calculate_hash(value): return hash(value)",
        ),
        make_example(
            example_id="e2",
            query_id="q1",
            chunk_id="c2",
            relevance=0,
            code_text="def sort_items(items): return sorted(items)",
        ),
        make_example(
            example_id="e3",
            query_id="q2",
            chunk_id="c2",
            relevance=1,
            query_text="find a function that sorts a list",
            code_text="def sort_items(items): return sorted(items)",
        ),
        make_example(
            example_id="e4",
            query_id="q2",
            chunk_id="c3",
            relevance=0,
            query_text="find a function that sorts a list",
            code_text="function format_date(value) { return value; }",
            language="javascript",
        ),
    )


def test_dataset_counts_queries_and_examples(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    assert dataset.query_count == 2
    assert dataset.example_count == 4


def test_batch_contains_complete_query_groups(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    batches = list(dataset.iter_batches(batch_size=1))

    assert len(batches) == 2
    assert {batch.query_ids[0] for batch in batches} == {"q1", "q2"}


def test_batch_deduplicates_code_candidates(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    batch = next(dataset.iter_batches(batch_size=2))

    assert len(batch.chunk_ids) == 3
    assert batch.chunk_ids == ("c1", "c2", "c3")
    assert batch.code_input_ids.shape[0] == 3


def test_masks_use_only_explicit_annotations(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    batch = next(dataset.iter_batches(batch_size=2))

    assert batch.query_ids == ("q1", "q2")
    assert batch.chunk_ids == ("c1", "c2", "c3")

    expected_positive = torch.tensor(
        [
            [True, False, False],
            [False, True, False],
        ]
    )
    expected_candidates = torch.tensor(
        [
            [True, True, False],
            [False, True, True],
        ]
    )

    assert torch.equal(batch.positive_mask, expected_positive)
    assert torch.equal(batch.candidate_mask, expected_candidates)


def test_unannotated_pairs_are_not_candidates(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    batch = next(dataset.iter_batches(batch_size=2))

    # q1 has no annotation for c3; q2 has no annotation for c1.
    assert not batch.candidate_mask[0, 2]
    assert not batch.candidate_mask[1, 0]


def test_batch_has_model_ready_tensor_shapes(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
        max_sequence_length=32,
    )

    batch = next(dataset.iter_batches(batch_size=2))

    assert batch.query_input_ids.shape == (2, 32)
    assert batch.query_attention_mask.shape == (2, 32)
    assert batch.code_input_ids.shape == (3, 32)
    assert batch.code_attention_mask.shape == (3, 32)

    assert batch.query_input_ids.dtype == torch.long
    assert batch.code_input_ids.dtype == torch.long
    assert batch.query_attention_mask.dtype == torch.long
    assert batch.code_attention_mask.dtype == torch.long


def test_each_query_has_a_positive_and_candidate(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    for batch in dataset.iter_batches(batch_size=1):
        assert torch.all(batch.positive_mask.sum(dim=1) >= 1)
        assert torch.all(batch.candidate_mask.sum(dim=1) >= 1)


def test_batch_masks_can_be_used_by_contrastive_loss(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    from app.training.losses import ContrastiveLoss

    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    batch = next(dataset.iter_batches(batch_size=2))

    query_embeddings = torch.nn.functional.normalize(
        torch.randn(2, 8),
        dim=-1,
    )
    code_embeddings = torch.nn.functional.normalize(
        torch.randn(3, 8),
        dim=-1,
    )

    loss = ContrastiveLoss()(
        query_embeddings,
        code_embeddings,
        batch.positive_mask,
        batch.candidate_mask,
    )

    assert torch.isfinite(loss)
    assert loss.item() >= 0


def test_shuffling_is_deterministic(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    first = [
        batch.query_ids
        for batch in dataset.iter_batches(batch_size=1, shuffle=True, seed=123)
    ]
    second = [
        batch.query_ids
        for batch in dataset.iter_batches(batch_size=1, shuffle=True, seed=123)
    ]

    assert first == second


def test_different_seeds_can_change_query_order(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    first = [
        batch.query_ids
        for batch in dataset.iter_batches(batch_size=1, shuffle=True, seed=1)
    ]

    alternative_orders = [
        [
            batch.query_ids
            for batch in dataset.iter_batches(
                batch_size=1,
                shuffle=True,
                seed=seed,
            )
        ]
        for seed in range(2, 11)
    ]

    assert any(order != first for order in alternative_orders)


def test_drop_last_discards_incomplete_batch(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    batches = list(dataset.iter_batches(batch_size=3, drop_last=True))

    assert batches == []


def test_without_drop_last_keeps_incomplete_batch(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    batches = list(dataset.iter_batches(batch_size=3))

    assert len(batches) == 1
    assert len(batches[0].query_ids) == 2


def test_rejects_empty_dataset(sequence_encoder: SequenceEncoder) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        TrainingDataset(
            [],
            sequence_encoder,
            split=DatasetSplit.TRAINING,
        )


def test_rejects_testing_partition(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    testing_example = make_example(
        example_id="test",
        query_id="test-query",
        chunk_id="test-chunk",
        relevance=1,
        split=DatasetSplit.TESTING,
    )

    with pytest.raises(ValueError, match="only supports"):
        TrainingDataset(
            [testing_example],
            sequence_encoder,
            split=DatasetSplit.TESTING,
        )


def test_rejects_mixed_partitions(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    testing_example = make_example(
        example_id="test",
        query_id="test-query",
        chunk_id="test-chunk",
        relevance=1,
        split=DatasetSplit.TESTING,
        repository_id="repository-test",
    )

    with pytest.raises(ValueError, match="expected 'training'"):
        TrainingDataset(
            [*examples, testing_example],
            sequence_encoder,
            split=DatasetSplit.TRAINING,
        )


def test_rejects_invalid_batch_size(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    with pytest.raises(ValueError, match="positive"):
        list(dataset.iter_batches(batch_size=0))


def test_rejects_boolean_batch_size(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    dataset = TrainingDataset(
        examples,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    with pytest.raises(TypeError, match="integer"):
        list(dataset.iter_batches(batch_size=True))


def test_loads_training_partition_from_directory(
    tmp_path: Path,
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    DatasetSerializer.save_split(
        tmp_path,
        DatasetSplit.TRAINING,
        examples,
    )

    dataset = TrainingDataset.from_directory(
        tmp_path,
        sequence_encoder,
        split=DatasetSplit.TRAINING,
    )

    assert dataset.query_count == 2
    assert dataset.example_count == 4


def test_from_directory_rejects_testing_partition(
    tmp_path: Path,
    sequence_encoder: SequenceEncoder,
) -> None:
    with pytest.raises(ValueError, match="Testing data"):
        TrainingDataset.from_directory(
            tmp_path,
            sequence_encoder,
            split=DatasetSplit.TESTING,
        )


def test_rejects_invalid_max_sequence_length(
    examples: tuple[DatasetExample, ...],
    sequence_encoder: SequenceEncoder,
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        TrainingDataset(
            examples,
            sequence_encoder,
            split=DatasetSplit.TRAINING,
            max_sequence_length=0,
        )
