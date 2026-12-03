"""Tests for deterministic positive dataset construction."""

from dataclasses import FrozenInstanceError

import pytest

from app.schemas.code_chunk import CodeChunk
from app.schemas.dataset import (
    DatasetBuildResult,
    DatasetQuery,
    DatasetSplit,
)
from app.services.dataset_builder import DatasetBuilder


@pytest.fixture
def builder() -> DatasetBuilder:
    return DatasetBuilder()


@pytest.fixture
def chunks() -> tuple[CodeChunk, ...]:
    return (
        CodeChunk(
            chunk_id="chunk-001",
            file_path="src/auth.py",
            language="python",
            symbol_name="authenticate",
            declaration_type="function",
            start_line=1,
            end_line=5,
            start_byte=0,
            end_byte=100,
            content="def authenticate(user):\n    return user.is_valid",
        ),
        CodeChunk(
            chunk_id="chunk-002",
            file_path="src/users.py",
            language="python",
            symbol_name="get_user",
            declaration_type="function",
            start_line=1,
            end_line=3,
            start_byte=0,
            end_byte=70,
            content="def get_user(user_id):\n    return database.get(user_id)",
        ),
    )


@pytest.fixture
def queries() -> tuple[DatasetQuery, ...]:
    return (
        DatasetQuery(
            query_id="query-002",
            query_text="Retrieve a user by identifier",
            chunk_id="chunk-002",
        ),
        DatasetQuery(
            query_id="query-001",
            query_text="Authenticate a user",
            chunk_id="chunk-001",
        ),
    )


@pytest.fixture
def repository_ids() -> dict[str, str]:
    return {
        "chunk-001": "code-repository-A",
        "chunk-002": "code-repository-B",
    }


@pytest.fixture
def query_repository_ids() -> dict[str, str]:
    return {
        "query-001": "query-source-X",
        "query-002": "query-source-Y",
    }


def build(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
    **overrides: object,
) -> DatasetBuildResult:
    """Build examples using common test metadata."""

    repository_splits = {
        repository_id: DatasetSplit.TRAINING
        for repository_id in (
            set(repository_ids.values()) | set(query_repository_ids.values())
        )
    }

    arguments: dict[str, object] = {
        "repository_ids": repository_ids,
        "query_repository_ids": query_repository_ids,
        "repository_splits": repository_splits,
        "source_dataset": "codesense-project-examples",
        "source_license": "CC0-1.0",
    }
    arguments.update(overrides)

    return builder.build_positive_examples(
        queries,
        chunks,
        **arguments,  # type: ignore[arg-type]
    )


def test_builds_positive_examples(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    result = build(builder, queries, chunks, repository_ids, query_repository_ids)

    assert isinstance(result, DatasetBuildResult)
    assert len(result.examples) == 2
    assert result.unmatched_queries == ()

    assert all(example.relevance == 1 for example in result.examples)
    assert all(example.split is DatasetSplit.TRAINING for example in result.examples)


def test_output_is_sorted_by_query_id(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    result = build(builder, queries, chunks, repository_ids, query_repository_ids)

    assert [example.query_id for example in result.examples] == [
        "query-001",
        "query-002",
    ]


def test_preserves_independent_repository_provenance(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    result = build(builder, queries, chunks, repository_ids, query_repository_ids)

    first = result.examples[0]

    assert first.query_repository_id == "query-source-X"
    assert first.code_repository_id == "code-repository-A"
    assert first.query_repository_id != first.code_repository_id


def test_example_ids_are_deterministic(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    first = build(builder, queries, chunks, repository_ids, query_repository_ids)
    second = build(builder, queries, chunks, repository_ids, query_repository_ids)

    assert [item.example_id for item in first.examples] == [
        item.example_id for item in second.examples
    ]


def test_example_ids_change_when_split_changes(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    training = build(builder, queries, chunks, repository_ids, query_repository_ids)
    validation_splits = {
        repository_id: DatasetSplit.VALIDATION
        for repository_id in (
            set(repository_ids.values()) | set(query_repository_ids.values())
        )
    }
    validation = build(
        builder,
        queries,
        chunks,
        repository_ids,
        query_repository_ids,
        repository_splits=validation_splits,
    )

    assert training.examples[0].example_id != validation.examples[0].example_id


def test_reports_unmatched_queries(
    builder: DatasetBuilder,
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    unmatched = DatasetQuery(
        query_id="query-missing",
        query_text="Find a missing implementation",
        chunk_id="chunk-does-not-exist",
    )

    result = build(
        builder,
        (unmatched,),
        chunks,
        repository_ids,
        query_repository_ids,
    )

    assert result.examples == ()
    assert result.unmatched_queries == (unmatched,)


def test_unmatched_query_does_not_require_repository_metadata(
    builder: DatasetBuilder,
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
) -> None:
    unmatched = DatasetQuery(
        query_id="query-missing",
        query_text="Find a missing implementation",
        chunk_id="chunk-does-not-exist",
    )

    result = build(
        builder,
        (unmatched,),
        chunks,
        repository_ids,
        {},
    )

    assert result.unmatched_queries == (unmatched,)


def test_rejects_duplicate_chunk_ids(
    builder: DatasetBuilder,
    chunks: tuple[CodeChunk, ...],
    queries: tuple[DatasetQuery, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    duplicate_chunks = (chunks[0], chunks[0])

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        build(
            builder,
            queries,
            duplicate_chunks,
            repository_ids,
            query_repository_ids,
        )


def test_rejects_duplicate_query_ids(
    builder: DatasetBuilder,
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    query = DatasetQuery(
        query_id="duplicate",
        query_text="Find a function",
        chunk_id="chunk-001",
    )

    with pytest.raises(ValueError, match="Duplicate query ID"):
        build(
            builder,
            (query, query),
            chunks,
            repository_ids,
            query_repository_ids,
        )


def test_rejects_missing_code_repository_id(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    query_repository_ids: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match="Missing repository ID for chunk"):
        build(builder, queries, chunks, {}, query_repository_ids)


def test_rejects_missing_query_repository_id(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match="Missing repository ID for query"):
        build(builder, queries, chunks, repository_ids, {})


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_dataset", ""),
        ("source_dataset", "   "),
        ("source_license", ""),
        ("source_license", "   "),
    ],
)
def test_rejects_empty_source_metadata(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
    field: str,
    value: str,
) -> None:
    with pytest.raises(ValueError, match=f"{field} must not be empty"):
        build(
            builder,
            queries,
            chunks,
            repository_ids,
            query_repository_ids,
            **{field: value},
        )


def test_rejects_non_enum_repository_assignment(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    invalid_splits = {
        repository_id: "training"
        for repository_id in (
            set(repository_ids.values()) | set(query_repository_ids.values())
        )
    }

    with pytest.raises(TypeError, match="Invalid partition"):
        build(
            builder,
            queries,
            chunks,
            repository_ids,
            query_repository_ids,
            repository_splits=invalid_splits,
        )


def test_dataset_build_result_is_immutable(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    result = build(builder, queries, chunks, repository_ids, query_repository_ids)

    with pytest.raises(FrozenInstanceError):
        result.examples = ()  # type: ignore[misc]


def test_rejects_query_and_code_repositories_in_different_splits(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    repository_splits = {
        "code-repository-A": DatasetSplit.TRAINING,
        "code-repository-B": DatasetSplit.TRAINING,
        "query-source-X": DatasetSplit.VALIDATION,
        "query-source-Y": DatasetSplit.TRAINING,
    }

    with pytest.raises(ValueError, match="Repository split leakage detected"):
        build(
            builder,
            queries,
            chunks,
            repository_ids,
            query_repository_ids,
            repository_splits=repository_splits,
        )


def test_rejects_missing_code_repository_assignment(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    repository_splits = {
        "query-source-X": DatasetSplit.TRAINING,
        "query-source-Y": DatasetSplit.TRAINING,
        "code-repository-B": DatasetSplit.TRAINING,
    }

    with pytest.raises(ValueError, match="Missing split assignment for code"):
        build(
            builder,
            queries,
            chunks,
            repository_ids,
            query_repository_ids,
            repository_splits=repository_splits,
        )


def test_rejects_missing_query_repository_assignment(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    repository_splits = {
        "code-repository-A": DatasetSplit.TRAINING,
        "code-repository-B": DatasetSplit.TRAINING,
        "query-source-Y": DatasetSplit.TRAINING,
    }

    with pytest.raises(ValueError, match="Missing split assignment for query"):
        build(
            builder,
            queries,
            chunks,
            repository_ids,
            query_repository_ids,
            repository_splits=repository_splits,
        )


def test_uses_partition_assigned_to_both_repositories(
    builder: DatasetBuilder,
    queries: tuple[DatasetQuery, ...],
    chunks: tuple[CodeChunk, ...],
    repository_ids: dict[str, str],
    query_repository_ids: dict[str, str],
) -> None:
    repository_splits = {
        "code-repository-A": DatasetSplit.VALIDATION,
        "code-repository-B": DatasetSplit.TESTING,
        "query-source-X": DatasetSplit.VALIDATION,
        "query-source-Y": DatasetSplit.TESTING,
    }

    result = build(
        builder,
        queries,
        chunks,
        repository_ids,
        query_repository_ids,
        repository_splits=repository_splits,
    )

    assert [example.split for example in result.examples] == [
        DatasetSplit.VALIDATION,
        DatasetSplit.TESTING,
    ]
