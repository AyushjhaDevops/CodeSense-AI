"""Tests for deterministic and partition-safe negative sampling."""

import pytest

from app.schemas.dataset import DatasetExample, DatasetSplit
from app.services.negative_sampler import NegativeSampler


def make_example(
    *,
    query_id: str,
    chunk_id: str,
    query_text: str,
    code_text: str,
    language: str = "python",
    split: DatasetSplit = DatasetSplit.TRAINING,
    query_repository_id: str | None = None,
    code_repository_id: str | None = None,
    relevance: int = 1,
) -> DatasetExample:
    return DatasetExample(
        example_id=f"example-{query_id}-{chunk_id}",
        query_id=query_id,
        query_text=query_text,
        code_text=code_text,
        language=language,
        query_repository_id=query_repository_id or f"query-repo-{query_id}",
        code_repository_id=code_repository_id or f"code-repo-{chunk_id}",
        file_path=f"src/{chunk_id}.py",
        source_dataset="test-dataset",
        source_license="CC0-1.0",
        split=split,
        positive_pair_identifier=query_id,
        chunk_id=chunk_id,
        relevance=relevance,
    )


@pytest.fixture
def examples() -> tuple[DatasetExample, ...]:
    return (
        make_example(
            query_id="q1",
            chunk_id="positive-1",
            query_text="authenticate user password",
            code_text="def authenticate(user, password): return True",
        ),
        make_example(
            query_id="q2",
            chunk_id="candidate-python",
            query_text="retrieve user profile",
            code_text="def retrieve_user_profile(user_id): return None",
        ),
        make_example(
            query_id="q3",
            chunk_id="candidate-java",
            query_text="calculate invoice total",
            code_text="public class Invoice { double total; }",
            language="java",
        ),
        make_example(
            query_id="q4",
            chunk_id="candidate-javascript",
            query_text="render dashboard",
            code_text="function renderDashboard() { return null; }",
            language="javascript",
        ),
    )


def test_generates_negative_examples(examples: tuple[DatasetExample, ...]) -> None:
    result = NegativeSampler().sample(
        examples,
        random_per_query=1,
        same_language_per_query=0,
        cross_language_per_query=0,
        lexical_per_query=0,
    )

    assert result
    assert all(example.relevance == 0 for example in result)


def test_preserves_query_and_candidate_provenance(
    examples: tuple[DatasetExample, ...],
) -> None:
    result = NegativeSampler().sample(
        examples,
        random_per_query=1,
        same_language_per_query=0,
        cross_language_per_query=0,
        lexical_per_query=0,
    )

    q1_negatives = [item for item in result if item.query_id == "q1"]

    assert q1_negatives
    for negative in q1_negatives:
        assert negative.query_text == "authenticate user password"
        assert negative.query_repository_id == "query-repo-q1"
        assert negative.code_repository_id.startswith("code-repo-")
        assert negative.split is DatasetSplit.TRAINING
        assert negative.positive_pair_identifier == "q1"


def test_excludes_known_positive_chunks_for_each_query() -> None:
    examples = (
        make_example(
            query_id="q1",
            chunk_id="positive-1",
            query_text="find user",
            code_text="def find_user(): pass",
        ),
        make_example(
            query_id="q1",
            chunk_id="positive-2",
            query_text="find user",
            code_text="def lookup_user(): pass",
        ),
        make_example(
            query_id="q2",
            chunk_id="other-candidate",
            query_text="other query",
            code_text="def other(): pass",
        ),
    )

    result = NegativeSampler().sample(
        examples,
        random_per_query=10,
        same_language_per_query=0,
        cross_language_per_query=0,
        lexical_per_query=0,
    )

    q1_negatives = [item for item in result if item.query_id == "q1"]

    assert all(
        item.chunk_id not in {"positive-1", "positive-2"} for item in q1_negatives
    )


def test_never_samples_candidates_from_another_partition() -> None:
    examples = (
        make_example(
            query_id="q1",
            chunk_id="train-positive",
            query_text="find user",
            code_text="def find_user(): pass",
            split=DatasetSplit.TRAINING,
        ),
        make_example(
            query_id="q2",
            chunk_id="validation-candidate",
            query_text="find profile",
            code_text="def find_profile(): pass",
            split=DatasetSplit.VALIDATION,
        ),
        make_example(
            query_id="q3",
            chunk_id="test-candidate",
            query_text="find account",
            code_text="def find_account(): pass",
            split=DatasetSplit.TESTING,
        ),
    )

    result = NegativeSampler().sample(
        examples,
        random_per_query=10,
        same_language_per_query=0,
        cross_language_per_query=0,
        lexical_per_query=0,
    )

    q1_negatives = [item for item in result if item.query_id == "q1"]

    assert all(item.split is DatasetSplit.TRAINING for item in q1_negatives)
    assert all(
        item.chunk_id not in {"validation-candidate", "test-candidate"}
        for item in q1_negatives
    )


def test_generates_same_language_negatives(
    examples: tuple[DatasetExample, ...],
) -> None:
    result = NegativeSampler().sample(
        examples,
        random_per_query=0,
        same_language_per_query=1,
        cross_language_per_query=0,
        lexical_per_query=0,
    )

    q1_negatives = [item for item in result if item.query_id == "q1"]

    assert q1_negatives
    assert all(item.language == "python" for item in q1_negatives)


def test_generates_cross_language_negatives(
    examples: tuple[DatasetExample, ...],
) -> None:
    result = NegativeSampler().sample(
        examples,
        random_per_query=0,
        same_language_per_query=0,
        cross_language_per_query=2,
        lexical_per_query=0,
    )

    q1_negatives = [item for item in result if item.query_id == "q1"]

    assert q1_negatives
    assert all(item.language != "python" for item in q1_negatives)


def test_generates_lexical_negatives(
    examples: tuple[DatasetExample, ...],
) -> None:
    examples = (
        make_example(
            query_id="q1",
            chunk_id="positive",
            query_text="authenticate user password",
            code_text="def authenticate(user, password): pass",
        ),
        make_example(
            query_id="q2",
            chunk_id="lexical-candidate",
            query_text="other query",
            code_text="def authenticate_user_password_backup(): pass",
        ),
        make_example(
            query_id="q3",
            chunk_id="unrelated-candidate",
            query_text="other query",
            code_text="def calculate_invoice(): pass",
        ),
    )

    result = NegativeSampler().sample(
        examples,
        random_per_query=0,
        same_language_per_query=0,
        cross_language_per_query=0,
        lexical_per_query=1,
    )

    q1_negatives = [item for item in result if item.query_id == "q1"]

    assert len(q1_negatives) == 1
    assert q1_negatives[0].chunk_id == "lexical-candidate"


def test_sampling_is_deterministic(
    examples: tuple[DatasetExample, ...],
) -> None:
    sampler = NegativeSampler(seed=123)

    first = sampler.sample(examples)
    second = sampler.sample(examples)

    assert first == second


def test_sampling_is_independent_of_input_order(
    examples: tuple[DatasetExample, ...],
) -> None:
    sampler = NegativeSampler(seed=123)

    first = sampler.sample(examples)
    second = sampler.sample(reversed(examples))

    assert first == second


def test_does_not_duplicate_candidate_for_same_query(
    examples: tuple[DatasetExample, ...],
) -> None:
    result = NegativeSampler().sample(
        examples,
        random_per_query=5,
        same_language_per_query=5,
        cross_language_per_query=5,
        lexical_per_query=5,
    )

    query_chunks = [(item.query_id, item.chunk_id) for item in result]

    assert len(query_chunks) == len(set(query_chunks))


def test_returns_no_negatives_when_no_candidate_exists() -> None:
    only_positive = (
        make_example(
            query_id="q1",
            chunk_id="only-chunk",
            query_text="find user",
            code_text="def find_user(): pass",
        ),
    )

    assert NegativeSampler().sample(only_positive) == ()


def test_returns_empty_for_empty_input() -> None:
    assert NegativeSampler().sample(()) == ()


@pytest.mark.parametrize(
    ("argument", "value", "error"),
    [
        ("random_per_query", -1, ValueError),
        ("same_language_per_query", -1, ValueError),
        ("cross_language_per_query", -1, ValueError),
        ("lexical_per_query", -1, ValueError),
        ("random_per_query", True, TypeError),
        ("same_language_per_query", 1.5, TypeError),
    ],
)
def test_rejects_invalid_quotas(
    argument: str,
    value: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        NegativeSampler().sample((), **{argument: value})


def test_rejects_invalid_seed() -> None:
    with pytest.raises(TypeError, match="seed must be an integer"):
        NegativeSampler(seed=True)


def test_rejects_negative_examples_as_input() -> None:
    negative = make_example(
        query_id="q1",
        chunk_id="negative",
        query_text="find user",
        code_text="def unrelated(): pass",
        relevance=0,
    )

    with pytest.raises(ValueError, match="positive examples only"):
        NegativeSampler().sample((negative,))


def test_rejects_inconsistent_candidate_metadata() -> None:
    first = make_example(
        query_id="q1",
        chunk_id="shared-chunk",
        query_text="find user",
        code_text="def find_user(): pass",
    )
    second = make_example(
        query_id="q2",
        chunk_id="shared-chunk",
        query_text="find profile",
        code_text="def different_code(): pass",
    )

    with pytest.raises(ValueError, match="Inconsistent candidate metadata"):
        NegativeSampler().sample((first, second))


def test_rejects_inconsistent_query_metadata() -> None:
    first = make_example(
        query_id="q1",
        chunk_id="positive-1",
        query_text="find user",
        code_text="def find_user(): pass",
    )
    second = make_example(
        query_id="q1",
        chunk_id="positive-2",
        query_text="different query text",
        code_text="def lookup_user(): pass",
    )

    with pytest.raises(ValueError, match="Inconsistent positive-example metadata"):
        NegativeSampler().sample((first, second))
