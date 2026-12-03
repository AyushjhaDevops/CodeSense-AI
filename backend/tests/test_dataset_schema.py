"""Tests for immutable dataset schemas."""

from dataclasses import FrozenInstanceError

import pytest

from app.schemas.dataset import (
    DatasetExample,
    DatasetSplit,
    DatasetStatistics,
)


def create_example(**overrides):
    """Create a valid positive dataset example."""
    values = {
        "example_id": "example-001",
        "query_id": "query-001",
        "query_text": "Find a function that adds two numbers",
        "code_text": "def add(a, b):\n    return a + b",
        "language": "python",
        "query_repository_id": "repository-a",
        "code_repository_id": "repository-a",
        "file_path": "src/math.py",
        "source_dataset": "project-created",
        "source_license": "MIT",
        "split": DatasetSplit.TRAINING,
        "positive_pair_identifier": "pair-001",
        "chunk_id": "chunk-001",
        "relevance": 1,
    }
    values.update(overrides)
    return DatasetExample(**values)


def test_creates_valid_positive_example():
    example = create_example()

    assert example.example_id == "example-001"
    assert example.relevance == 1
    assert example.split is DatasetSplit.TRAINING


def test_creates_valid_negative_example():
    example = create_example(
        example_id="example-002",
        code_repository_id="repository-b",
        relevance=0,
    )

    assert example.relevance == 0
    assert example.query_repository_id != example.code_repository_id


@pytest.mark.parametrize(
    "language",
    ["python", "javascript", "typescript", "java", "cpp"],
)
def test_accepts_supported_languages(language):
    example = create_example(language=language)

    assert example.language == language


@pytest.mark.parametrize(
    "field_name",
    [
        "example_id",
        "query_id",
        "query_text",
        "code_text",
        "language",
        "query_repository_id",
        "code_repository_id",
        "file_path",
        "source_dataset",
        "source_license",
        "positive_pair_identifier",
        "chunk_id",
    ],
)
def test_rejects_empty_required_string(field_name):
    with pytest.raises(ValueError, match=field_name):
        create_example(**{field_name: "  "})


def test_rejects_non_string_required_field():
    with pytest.raises(TypeError, match="query_text must be a string"):
        create_example(query_text=None)


def test_rejects_unsupported_language():
    with pytest.raises(ValueError, match="Unsupported language"):
        create_example(language="rust")


def test_rejects_invalid_split():
    with pytest.raises(TypeError, match="split must be a DatasetSplit"):
        create_example(split="training")


def test_rejects_boolean_relevance():
    with pytest.raises(TypeError, match="relevance must be an integer"):
        create_example(relevance=True)


@pytest.mark.parametrize("relevance", [-1, 2, 100])
def test_rejects_invalid_relevance(relevance):
    with pytest.raises(ValueError, match="relevance must be either 0 or 1"):
        create_example(relevance=relevance)


def test_positive_pair_can_have_different_repository_provenance():
    example = create_example(code_repository_id="repository-b")

    assert example.relevance == 1
    assert example.query_repository_id == "repository-a"
    assert example.code_repository_id == "repository-b"


def test_negative_pair_can_use_different_repository():
    example = create_example(
        relevance=0,
        code_repository_id="repository-b",
    )

    assert example.query_repository_id == "repository-a"
    assert example.code_repository_id == "repository-b"


def test_dataset_example_is_immutable():
    example = create_example()

    with pytest.raises(FrozenInstanceError):
        example.query_text = "Changed query"


def test_dataset_split_is_string_compatible():
    assert DatasetSplit.TRAINING == "training"
    assert str(DatasetSplit.TRAINING) == "training"


def test_creates_valid_dataset_statistics():
    statistics = DatasetStatistics(
        total_examples=10,
        positive_examples=4,
        negative_examples=6,
        repository_count=3,
        language_counts=(("python", 7), ("javascript", 3)),
    )

    assert statistics.total_examples == 10
    assert statistics.positive_examples == 4
    assert statistics.negative_examples == 6


def test_rejects_inconsistent_dataset_statistics():
    with pytest.raises(ValueError, match="total_examples must equal"):
        DatasetStatistics(
            total_examples=10,
            positive_examples=4,
            negative_examples=5,
            repository_count=3,
            language_counts=(),
        )


def test_rejects_negative_statistics_count():
    with pytest.raises(ValueError, match="must not be negative"):
        DatasetStatistics(
            total_examples=-1,
            positive_examples=0,
            negative_examples=0,
            repository_count=0,
            language_counts=(),
        )


def test_rejects_unsupported_statistics_language():
    with pytest.raises(ValueError, match="Unsupported language"):
        DatasetStatistics(
            total_examples=1,
            positive_examples=1,
            negative_examples=0,
            repository_count=1,
            language_counts=(("rust", 1),),
        )


def test_rejects_non_tuple_language_counts():
    with pytest.raises(TypeError, match="language_counts must be a tuple"):
        DatasetStatistics(
            total_examples=0,
            positive_examples=0,
            negative_examples=0,
            repository_count=0,
            language_counts=[],
        )
