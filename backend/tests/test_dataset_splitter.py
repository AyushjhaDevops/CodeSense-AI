"""Tests for deterministic repository-level dataset splitting."""

import pytest

from app.schemas.dataset import DatasetQuery, DatasetSplit
from app.services.dataset_splitter import DatasetSplitter


def make_queries(count: int) -> tuple[DatasetQuery, ...]:
    return tuple(
        DatasetQuery(
            query_id=f"query-{index:03}",
            query_text=f"Find implementation {index}",
            chunk_id=f"chunk-{index:03}",
        )
        for index in range(count)
    )


def make_metadata(count: int) -> tuple[dict[str, str], dict[str, str]]:
    code_repositories = {
        f"chunk-{index:03}": f"code-repo-{index:03}" for index in range(count)
    }
    query_repositories = {
        f"query-{index:03}": f"query-repo-{index:03}" for index in range(count)
    }
    return code_repositories, query_repositories


@pytest.fixture
def splitter() -> DatasetSplitter:
    return DatasetSplitter()


def test_assigns_every_repository_once(splitter: DatasetSplitter) -> None:
    queries = make_queries(20)
    code_repos, query_repos = make_metadata(20)

    assignments = splitter.split_repositories(
        queries,
        repository_ids=code_repos,
        query_repository_ids=query_repos,
    )

    expected = set(code_repos.values()) | set(query_repos.values())

    assert set(assignments) == expected
    assert len(assignments) == len(expected)
    assert all(isinstance(value, DatasetSplit) for value in assignments.values())


def test_connected_query_and_code_repositories_share_partition(
    splitter: DatasetSplitter,
) -> None:
    queries = (
        DatasetQuery("q1", "Find authentication", "chunk-1"),
        DatasetQuery("q2", "Find authorization", "chunk-2"),
    )

    assignments = splitter.split_repositories(
        queries,
        repository_ids={
            "chunk-1": "repo-A",
            "chunk-2": "repo-B",
        },
        query_repository_ids={
            "q1": "repo-B",
            "q2": "repo-C",
        },
    )

    assert assignments["repo-A"] == assignments["repo-B"]
    assert assignments["repo-B"] == assignments["repo-C"]


def test_assignments_are_deterministic(splitter: DatasetSplitter) -> None:
    queries = make_queries(30)
    code_repos, query_repos = make_metadata(30)

    first = splitter.split_repositories(
        queries,
        repository_ids=code_repos,
        query_repository_ids=query_repos,
    )
    second = splitter.split_repositories(
        queries,
        repository_ids=code_repos,
        query_repository_ids=query_repos,
    )

    assert first == second


def test_assignments_do_not_depend_on_input_order(
    splitter: DatasetSplitter,
) -> None:
    queries = make_queries(20)
    code_repos, query_repos = make_metadata(20)

    first = splitter.split_repositories(
        queries,
        repository_ids=code_repos,
        query_repository_ids=query_repos,
    )
    second = splitter.split_repositories(
        reversed(queries),
        repository_ids=dict(reversed(list(code_repos.items()))),
        query_repository_ids=dict(reversed(list(query_repos.items()))),
    )

    assert first == second


def test_different_seed_can_change_assignments() -> None:
    queries = make_queries(40)
    code_repos, query_repos = make_metadata(40)

    first = DatasetSplitter(seed=42).split_repositories(
        queries,
        repository_ids=code_repos,
        query_repository_ids=query_repos,
    )
    second = DatasetSplitter(seed=99).split_repositories(
        queries,
        repository_ids=code_repos,
        query_repository_ids=query_repos,
    )

    assert first != second


def test_empty_input_returns_empty_assignments(
    splitter: DatasetSplitter,
) -> None:
    assert (
        splitter.split_repositories(
            (),
            repository_ids={},
            query_repository_ids={},
        )
        == {}
    )


def test_includes_unconnected_repositories(
    splitter: DatasetSplitter,
) -> None:
    assignments = splitter.split_repositories(
        (),
        repository_ids={"chunk-1": "code-repo"},
        query_repository_ids={"query-1": "query-repo"},
    )

    assert set(assignments) == {"code-repo", "query-repo"}


def test_unmatched_query_does_not_require_repository_metadata(
    splitter: DatasetSplitter,
) -> None:
    query = DatasetQuery("q1", "Find missing code", "missing-chunk")

    assignments = splitter.split_repositories(
        (query,),
        repository_ids={},
        query_repository_ids={},
    )

    assert assignments == {}


def test_rejects_duplicate_query_ids(splitter: DatasetSplitter) -> None:
    query = DatasetQuery("q1", "Find code", "chunk-1")

    with pytest.raises(ValueError, match="Duplicate query ID"):
        splitter.split_repositories(
            (query, query),
            repository_ids={},
            query_repository_ids={},
        )


def test_rejects_missing_query_repository_for_matched_query(
    splitter: DatasetSplitter,
) -> None:
    query = DatasetQuery("q1", "Find code", "chunk-1")

    with pytest.raises(ValueError, match="Missing repository ID for query"):
        splitter.split_repositories(
            (query,),
            repository_ids={"chunk-1": "code-repo"},
            query_repository_ids={},
        )


@pytest.mark.parametrize(
    ("ratios", "error"),
    [
        ((0.8, 0.1, 0.2), ValueError),
        ((0.0, 0.5, 0.5), ValueError),
        ((-0.1, 0.6, 0.5), ValueError),
        (("0.8", 0.1, 0.1), TypeError),
    ],
)
def test_rejects_invalid_ratios(
    ratios: tuple[object, object, object],
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        DatasetSplitter(*ratios)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [True, 1.5, "42"])
def test_rejects_invalid_seed(seed: object) -> None:
    with pytest.raises(TypeError, match="seed must be an integer"):
        DatasetSplitter(seed=seed)  # type: ignore[arg-type]


def test_validates_repository_assignments() -> None:
    DatasetSplitter.validate_no_repository_leakage(
        {
            "repo-A": DatasetSplit.TRAINING,
            "repo-B": DatasetSplit.VALIDATION,
            "repo-C": DatasetSplit.TESTING,
        }
    )


def test_rejects_invalid_partition_assignment() -> None:
    with pytest.raises(TypeError, match="Invalid partition"):
        DatasetSplitter.validate_no_repository_leakage(
            {"repo-A": "training"}  # type: ignore[dict-item]
        )


def test_partition_sizes_approximate_configured_ratios() -> None:
    splitter = DatasetSplitter(
        training_ratio=0.8,
        validation_ratio=0.1,
        testing_ratio=0.1,
    )
    queries = make_queries(100)
    code_repos, query_repos = make_metadata(100)

    assignments = splitter.split_repositories(
        queries,
        repository_ids=code_repos,
        query_repository_ids=query_repos,
    )

    counts = {
        split: sum(value is split for value in assignments.values())
        for split in DatasetSplit
    }

    assert counts[DatasetSplit.TRAINING] == 160
    assert counts[DatasetSplit.VALIDATION] == 20
    assert counts[DatasetSplit.TESTING] == 20
