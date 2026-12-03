"""Tests for dataset quality and leakage validation."""

from dataclasses import replace

import pytest

from app.schemas.dataset import DatasetExample, DatasetSplit, DatasetStatistics
from app.services.dataset_validator import DatasetValidator


def make_example(
    *,
    example_id: str = "example-001",
    query_id: str = "query-001",
    query_text: str = "Find a function that calculates a hash",
    code_text: str = "def calculate_hash(value):\n    return hash(value)",
    language: str = "python",
    query_repository_id: str = "repository-001",
    code_repository_id: str = "repository-001",
    file_path: str = "src/hash_utils.py",
    source_dataset: str = "project-created",
    source_license: str = "MIT",
    split: DatasetSplit = DatasetSplit.TRAINING,
    positive_pair_identifier: str = "pair-001",
    chunk_id: str = "chunk-001",
    relevance: int = 1,
) -> DatasetExample:
    return DatasetExample(
        example_id=example_id,
        query_id=query_id,
        query_text=query_text,
        code_text=code_text,
        language=language,
        query_repository_id=query_repository_id,
        code_repository_id=code_repository_id,
        file_path=file_path,
        source_dataset=source_dataset,
        source_license=source_license,
        split=split,
        positive_pair_identifier=positive_pair_identifier,
        chunk_id=chunk_id,
        relevance=relevance,
    )


def test_validates_positive_example():
    example = make_example()

    statistics = DatasetValidator.validate([example])

    assert statistics == DatasetStatistics(
        total_examples=1,
        positive_examples=1,
        negative_examples=0,
        repository_count=1,
        language_counts=(("python", 1),),
    )


def test_validates_positive_and_negative_pair():
    positive = make_example()

    negative = make_example(
        example_id="example-002",
        code_text="def format_date(value):\n    return str(value)",
        chunk_id="chunk-002",
        relevance=0,
    )

    statistics = DatasetValidator.validate([positive, negative])

    assert statistics.total_examples == 2
    assert statistics.positive_examples == 1
    assert statistics.negative_examples == 1


def test_returns_language_counts():
    python_example = make_example()

    javascript_example = make_example(
        example_id="example-002",
        query_id="query-002",
        query_text="Find an array sorting function",
        code_text="function sortItems(items) { return items.sort(); }",
        language="javascript",
        query_repository_id="repository-002",
        code_repository_id="repository-002",
        file_path="src/sort.js",
        positive_pair_identifier="pair-002",
        chunk_id="chunk-002",
    )

    statistics = DatasetValidator.validate([python_example, javascript_example])

    assert statistics.language_counts == (
        ("javascript", 1),
        ("python", 1),
    )
    assert statistics.repository_count == 2


def test_accepts_empty_dataset():
    statistics = DatasetValidator.validate([])

    assert statistics.total_examples == 0
    assert statistics.positive_examples == 0
    assert statistics.negative_examples == 0
    assert statistics.repository_count == 0
    assert statistics.language_counts == ()


def test_rejects_non_dataset_example():
    with pytest.raises(TypeError, match="DatasetExample"):
        DatasetValidator.validate(["invalid"])


def test_rejects_duplicate_example_ids():
    first = make_example()
    second = replace(
        first,
        query_id="query-002",
        positive_pair_identifier="pair-002",
    )

    with pytest.raises(ValueError, match="Duplicate example ID"):
        DatasetValidator.validate([first, second])


def test_rejects_duplicate_query_chunk_pairs():
    first = make_example()
    second = replace(first, example_id="example-002")

    with pytest.raises(ValueError, match="Duplicate query/chunk pair"):
        DatasetValidator.validate([first, second])


def test_rejects_repository_split_leakage():
    training = make_example()

    testing = make_example(
        example_id="example-002",
        query_id="query-002",
        query_text="Find a sorting function",
        query_repository_id="repository-002",
        code_repository_id="repository-001",
        file_path="src/sort.py",
        split=DatasetSplit.TESTING,
        positive_pair_identifier="pair-002",
        chunk_id="chunk-002",
    )

    with pytest.raises(ValueError, match="Repository leakage detected"):
        DatasetValidator.validate([training, testing])


def test_rejects_query_repository_partition_mismatch():
    example = make_example(
        query_repository_id="query-repository",
        code_repository_id="code-repository",
        split=DatasetSplit.TRAINING,
    )

    testing_example = replace(
        example,
        example_id="example-002",
        query_id="query-002",
        query_repository_id="query-repository",
        code_repository_id="another-code-repository",
        split=DatasetSplit.TESTING,
        positive_pair_identifier="pair-002",
        chunk_id="chunk-002",
    )

    with pytest.raises(ValueError, match="Repository leakage detected"):
        DatasetValidator.validate([example, testing_example])


def test_rejects_inconsistent_query_text():
    first = make_example()

    second = make_example(
        example_id="example-002",
        query_text="A different query",
        chunk_id="chunk-002",
        code_text="def other_function():\n    return None",
        file_path="src/other.py",
    )

    with pytest.raises(ValueError, match="Inconsistent query metadata"):
        DatasetValidator.validate([first, second])


def test_rejects_inconsistent_chunk_provenance():
    first = make_example()

    second = make_example(
        example_id="example-002",
        query_id="query-002",
        query_text="Find a hash function",
        code_repository_id="another-repository",
        file_path="src/different.py",
        positive_pair_identifier="pair-002",
    )

    with pytest.raises(ValueError, match="Inconsistent code provenance"):
        DatasetValidator.validate([first, second])


def test_rejects_negative_pair_without_positive():
    negative = make_example(relevance=0)

    with pytest.raises(ValueError, match="has no positive example"):
        DatasetValidator.validate([negative])


def test_rejects_pair_identifier_shared_by_different_queries():
    first = make_example()

    second = make_example(
        example_id="example-002",
        query_id="query-002",
        query_text="Find a sorting function",
        query_repository_id="repository-002",
        code_repository_id="repository-002",
        file_path="src/sort.py",
        chunk_id="chunk-002",
    )

    with pytest.raises(ValueError, match="Inconsistent query grouping"):
        DatasetValidator.validate([first, second])


def test_accepts_different_query_and_code_repositories_in_same_split():
    example = make_example(
        query_repository_id="query-repository",
        code_repository_id="code-repository",
    )

    statistics = DatasetValidator.validate([example])

    assert statistics.repository_count == 2


def test_validates_expected_split():
    example = make_example(split=DatasetSplit.VALIDATION)

    statistics = DatasetValidator.validate(
        [example],
        expected_split=DatasetSplit.VALIDATION,
    )

    assert statistics.total_examples == 1


def test_rejects_unexpected_split():
    example = make_example(split=DatasetSplit.TESTING)

    with pytest.raises(ValueError, match="expected 'training'"):
        DatasetValidator.validate(
            [example],
            expected_split=DatasetSplit.TRAINING,
        )


def test_rejects_invalid_expected_split():
    with pytest.raises(TypeError, match="expected_split"):
        DatasetValidator.validate([], expected_split="training")


def test_does_not_require_lexical_negatives_to_be_semantically_verified():
    positive = make_example()

    negative = make_example(
        example_id="example-002",
        code_text="def calculate_hash(value):\n    return hash(value)",
        chunk_id="chunk-002",
        relevance=0,
    )

    statistics = DatasetValidator.validate([positive, negative])

    assert statistics.negative_examples == 1
