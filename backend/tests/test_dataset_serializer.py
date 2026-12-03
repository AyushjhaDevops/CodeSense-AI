"""Tests for deterministic JSONL dataset serialization."""

import json
from dataclasses import replace

import pytest

from app.schemas.dataset import DatasetExample, DatasetSplit
from app.services.dataset_serializer import DatasetSerializer


@pytest.fixture
def example() -> DatasetExample:
    return DatasetExample(
        example_id="example-001",
        query_id="query-001",
        query_text="Find a user by identifier",
        code_text="def find_user(user_id):\n    return None\n",
        language="python",
        query_repository_id="query-repo",
        code_repository_id="code-repo",
        file_path="src/users.py",
        source_dataset="project-created",
        source_license="CC0-1.0",
        split=DatasetSplit.TRAINING,
        positive_pair_identifier="query-001",
        chunk_id="chunk-001",
        relevance=1,
    )


def test_serializes_dataset_example(example: DatasetExample) -> None:
    result = DatasetSerializer.serialize_example(example)
    payload = json.loads(result)

    assert payload["example_id"] == "example-001"
    assert payload["split"] == "training"
    assert payload["relevance"] == 1


def test_serialization_is_deterministic(example: DatasetExample) -> None:
    first = DatasetSerializer.serialize_example(example)
    second = DatasetSerializer.serialize_example(example)

    assert first == second


def test_deserializes_dataset_example(example: DatasetExample) -> None:
    serialized = DatasetSerializer.serialize_example(example)

    assert DatasetSerializer.deserialize_example(serialized) == example


def test_round_trip_preserves_all_fields(example: DatasetExample) -> None:
    assert DatasetSerializer.loads(DatasetSerializer.dumps((example,))) == (example,)


def test_dumps_multiple_examples(example: DatasetExample) -> None:
    second = replace(example, example_id="example-002")

    content = DatasetSerializer.dumps((example, second))

    assert len(content.splitlines()) == 2
    assert DatasetSerializer.loads(content) == (example, second)


def test_dumps_empty_collection() -> None:
    assert DatasetSerializer.dumps(()) == ""


def test_loads_empty_content() -> None:
    assert DatasetSerializer.loads("") == ()


def test_rejects_invalid_json() -> None:
    with pytest.raises(ValueError, match="Invalid dataset JSON"):
        DatasetSerializer.deserialize_example("{invalid")


@pytest.mark.parametrize("content", ["[]", '"text"', "null", "42"])
def test_rejects_non_object_records(content: str) -> None:
    with pytest.raises(ValueError, match="must be an object"):
        DatasetSerializer.deserialize_example(content)


def test_rejects_missing_fields(example: DatasetExample) -> None:
    payload = json.loads(DatasetSerializer.serialize_example(example))
    payload.pop("query_id")

    with pytest.raises(ValueError, match="missing fields"):
        DatasetSerializer.deserialize_example(json.dumps(payload))


def test_rejects_extra_fields(example: DatasetExample) -> None:
    payload = json.loads(DatasetSerializer.serialize_example(example))
    payload["unexpected"] = "value"

    with pytest.raises(ValueError, match="unexpected fields"):
        DatasetSerializer.deserialize_example(json.dumps(payload))


def test_rejects_invalid_split(example: DatasetExample) -> None:
    payload = json.loads(DatasetSerializer.serialize_example(example))
    payload["split"] = "development"

    with pytest.raises(ValueError, match="Unsupported dataset split"):
        DatasetSerializer.deserialize_example(json.dumps(payload))


def test_rejects_non_string_split(example: DatasetExample) -> None:
    payload = json.loads(DatasetSerializer.serialize_example(example))
    payload["split"] = 42

    with pytest.raises(ValueError, match="split must be a string"):
        DatasetSerializer.deserialize_example(json.dumps(payload))


def test_rejects_invalid_schema_values(example: DatasetExample) -> None:
    payload = json.loads(DatasetSerializer.serialize_example(example))
    payload["relevance"] = 3

    with pytest.raises(ValueError, match="Invalid dataset record"):
        DatasetSerializer.deserialize_example(json.dumps(payload))


def test_rejects_blank_jsonl_lines(example: DatasetExample) -> None:
    serialized = DatasetSerializer.serialize_example(example)

    with pytest.raises(ValueError, match="Blank JSONL record at line 2"):
        DatasetSerializer.loads(serialized + "\n\n")


def test_reports_invalid_jsonl_line_number() -> None:
    content = '{"invalid": true}\n'

    with pytest.raises(ValueError, match="line 1"):
        DatasetSerializer.loads(content)


def test_rejects_non_string_content() -> None:
    with pytest.raises(TypeError, match="content must be a string"):
        DatasetSerializer.loads(42)


def test_rejects_non_dataset_example() -> None:
    with pytest.raises(TypeError, match="example must be a DatasetExample"):
        DatasetSerializer.serialize_example({"example_id": "invalid"})


def test_saves_and_loads_dataset(
    tmp_path,
    example: DatasetExample,
) -> None:
    destination = tmp_path / "training" / "dataset.jsonl"

    DatasetSerializer.save(destination, (example,))

    assert destination.is_file()
    assert DatasetSerializer.load(destination) == (example,)


def test_save_replaces_existing_file(
    tmp_path,
    example: DatasetExample,
) -> None:
    destination = tmp_path / "dataset.jsonl"
    destination.write_text("old content", encoding="utf-8")

    DatasetSerializer.save(destination, (example,))

    assert DatasetSerializer.load(destination) == (example,)


def test_save_empty_dataset(
    tmp_path,
) -> None:
    destination = tmp_path / "empty.jsonl"

    DatasetSerializer.save(destination, ())

    assert destination.read_text(encoding="utf-8") == ""
    assert DatasetSerializer.load(destination) == ()


def test_load_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        DatasetSerializer.load(tmp_path / "missing.jsonl")


def _make_split_example(split, example_id="split-example-001"):
    from app.schemas.dataset import DatasetExample

    return DatasetExample(
        example_id=example_id,
        query_id="query-001",
        query_text="Find a function that calculates a hash",
        code_text="def calculate_hash(value):\n    return hash(value)",
        language="python",
        query_repository_id="repository-001",
        code_repository_id="repository-001",
        file_path="src/hash_utils.py",
        source_dataset="project-created",
        source_license="MIT",
        split=split,
        positive_pair_identifier="pair-001",
        chunk_id="chunk-001",
        relevance=1,
    )


def test_split_file_path_uses_partition_directory(tmp_path):
    from app.schemas.dataset import DatasetSplit

    expected = tmp_path / "training" / "examples.jsonl"

    assert (
        DatasetSerializer.split_file_path(tmp_path, DatasetSplit.TRAINING) == expected
    )


def test_split_file_path_rejects_invalid_split(tmp_path):
    with pytest.raises(TypeError, match="DatasetSplit"):
        DatasetSerializer.split_file_path(tmp_path, "training")


def test_save_split_and_load_split_round_trip(tmp_path):
    from app.schemas.dataset import DatasetSplit

    example = _make_split_example(DatasetSplit.TRAINING)

    saved_path = DatasetSerializer.save_split(
        tmp_path,
        DatasetSplit.TRAINING,
        [example],
    )

    assert saved_path == tmp_path / "training" / "examples.jsonl"
    assert saved_path.is_file()
    assert DatasetSerializer.load_split(
        tmp_path,
        DatasetSplit.TRAINING,
    ) == (example,)


def test_save_split_rejects_mismatched_examples(tmp_path):
    from app.schemas.dataset import DatasetSplit

    example = _make_split_example(DatasetSplit.VALIDATION)

    with pytest.raises(ValueError, match="belongs to"):
        DatasetSerializer.save_split(
            tmp_path,
            DatasetSplit.TRAINING,
            [example],
        )

    assert not (tmp_path / "training" / "examples.jsonl").exists()


def test_load_split_rejects_mismatched_records(tmp_path):
    from app.schemas.dataset import DatasetSplit

    example = _make_split_example(DatasetSplit.VALIDATION)
    wrong_partition_file = tmp_path / "training" / "examples.jsonl"

    DatasetSerializer.save(wrong_partition_file, [example])

    with pytest.raises(ValueError, match="contains example"):
        DatasetSerializer.load_split(tmp_path, DatasetSplit.TRAINING)


def test_save_split_supports_empty_partition(tmp_path):
    from app.schemas.dataset import DatasetSplit

    saved_path = DatasetSerializer.save_split(
        tmp_path,
        DatasetSplit.TESTING,
        [],
    )

    assert saved_path.is_file()
    assert saved_path.read_text(encoding="utf-8") == ""
    assert (
        DatasetSerializer.load_split(
            tmp_path,
            DatasetSplit.TESTING,
        )
        == ()
    )
