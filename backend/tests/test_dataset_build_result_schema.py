"""Tests for DatasetBuildResult validation."""

import pytest

from app.schemas.dataset import (
    DatasetBuildResult,
    DatasetExample,
    DatasetQuery,
    DatasetSplit,
)


@pytest.fixture
def example() -> DatasetExample:
    return DatasetExample(
        example_id="example-001",
        query_id="query-001",
        query_text="Find a user authentication function",
        code_text="def authenticate(user): return user.is_valid",
        language="python",
        query_repository_id="query-repo",
        code_repository_id="code-repo",
        file_path="src/auth.py",
        source_dataset="project-examples",
        source_license="CC0-1.0",
        split=DatasetSplit.TRAINING,
        positive_pair_identifier="query-001",
        chunk_id="chunk-001",
        relevance=1,
    )


@pytest.fixture
def query() -> DatasetQuery:
    return DatasetQuery(
        query_id="query-missing",
        query_text="Find an unavailable implementation",
        chunk_id="missing-chunk",
    )


def test_accepts_valid_result(
    example: DatasetExample,
    query: DatasetQuery,
) -> None:
    result = DatasetBuildResult(
        examples=(example,),
        unmatched_queries=(query,),
    )

    assert result.examples == (example,)
    assert result.unmatched_queries == (query,)


def test_accepts_empty_result() -> None:
    result = DatasetBuildResult(examples=(), unmatched_queries=())

    assert result.examples == ()
    assert result.unmatched_queries == ()


@pytest.mark.parametrize("examples", [[], None, "invalid"])
def test_rejects_non_tuple_examples(examples: object) -> None:
    with pytest.raises(TypeError, match="examples must be a tuple"):
        DatasetBuildResult(
            examples=examples,  # type: ignore[arg-type]
            unmatched_queries=(),
        )


@pytest.mark.parametrize(
    "unmatched_queries",
    [[], None, "invalid"],
)
def test_rejects_non_tuple_unmatched_queries(unmatched_queries: object) -> None:
    with pytest.raises(TypeError, match="unmatched_queries must be a tuple"):
        DatasetBuildResult(
            examples=(),
            unmatched_queries=unmatched_queries,  # type: ignore[arg-type]
        )


def test_rejects_invalid_example_members() -> None:
    with pytest.raises(
        TypeError,
        match="examples must contain only DatasetExample values",
    ):
        DatasetBuildResult(
            examples=("invalid",),  # type: ignore[arg-type]
            unmatched_queries=(),
        )


def test_rejects_invalid_unmatched_query_members() -> None:
    with pytest.raises(
        TypeError,
        match="unmatched_queries must contain only DatasetQuery values",
    ):
        DatasetBuildResult(
            examples=(),
            unmatched_queries=("invalid",),  # type: ignore[arg-type]
        )
