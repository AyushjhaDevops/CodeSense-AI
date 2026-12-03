"""Tests for versioned tokenizer serialization."""

import json

import pytest

from app.tokenization.serialization import (
    FORMAT_NAME,
    FORMAT_VERSION,
    TokenizerSerializationError,
    load_tokenizer,
    save_tokenizer,
    tokenizer_from_dict,
    tokenizer_to_dict,
)
from app.tokenization.tokenizer import Tokenizer


@pytest.fixture
def trained_tokenizer() -> Tokenizer:
    return Tokenizer().fit(
        [
            ("python", "def calculate(value): return value * 2"),
            ("javascript", "function calculate(value) { return value * 2; }"),
            ("typescript", "const total: number = 42;"),
            ("java", "public class Main { int value = 42; }"),
            ("cpp", "int main() { return 42; }"),
            ("text", "find functions that calculate values"),
        ],
        num_merges=100,
    )


def test_tokenizer_to_dict_contains_versioned_metadata(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)

    assert data["format"] == FORMAT_NAME
    assert data["version"] == FORMAT_VERSION
    assert "vocabulary" in data
    assert "bpe" in data
    assert data["bpe"]["trained"] is True


def test_serialization_preserves_vocabulary_ids(
    trained_tokenizer: Tokenizer,
) -> None:
    restored = tokenizer_from_dict(tokenizer_to_dict(trained_tokenizer))

    assert restored.vocabulary.id_to_token == (trained_tokenizer.vocabulary.id_to_token)
    assert restored.vocabulary.token_to_id == (trained_tokenizer.vocabulary.token_to_id)


def test_serialization_preserves_bpe_merge_order(
    trained_tokenizer: Tokenizer,
) -> None:
    restored = tokenizer_from_dict(tokenizer_to_dict(trained_tokenizer))

    assert restored.bpe.merges == trained_tokenizer.bpe.merges


def test_serialization_preserves_encoded_token_ids(
    trained_tokenizer: Tokenizer,
) -> None:
    restored = tokenizer_from_dict(tokenizer_to_dict(trained_tokenizer))

    samples = [
        ("python", "def add(a, b): return a + b"),
        ("javascript", "const message = 'hello';"),
        ("typescript", "const count: number = 42;"),
        ("java", "class Main { int value = 10; }"),
        ("cpp", "int main() { return 0; }"),
        ("text", "search for functions and classes"),
    ]

    for language, source in samples:
        assert restored.encode(source, language) == (
            trained_tokenizer.encode(source, language)
        )


def test_restored_tokenizer_decodes_losslessly(
    trained_tokenizer: Tokenizer,
) -> None:
    restored = tokenizer_from_dict(tokenizer_to_dict(trained_tokenizer))
    source = "def calculate(value):\n    return value * 2\n"

    assert restored.decode(restored.encode(source, "python")) == source


def test_save_and_load_round_trip(
    trained_tokenizer: Tokenizer,
    tmp_path,
) -> None:
    path = tmp_path / "tokenizer.json"

    saved_path = save_tokenizer(trained_tokenizer, path)
    restored = load_tokenizer(path)

    assert saved_path == path
    assert path.is_file()
    assert restored.vocabulary.id_to_token == (trained_tokenizer.vocabulary.id_to_token)
    assert restored.bpe.merges == trained_tokenizer.bpe.merges


def test_save_creates_parent_directories(
    trained_tokenizer: Tokenizer,
    tmp_path,
) -> None:
    path = tmp_path / "models" / "tokenizer.json"

    save_tokenizer(trained_tokenizer, path)

    assert path.is_file()


def test_saved_file_is_valid_json(
    trained_tokenizer: Tokenizer,
    tmp_path,
) -> None:
    path = tmp_path / "tokenizer.json"
    save_tokenizer(trained_tokenizer, path)

    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["format"] == FORMAT_NAME
    assert data["version"] == FORMAT_VERSION


def test_save_rejects_untrained_tokenizer(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="must be trained"):
        save_tokenizer(Tokenizer(), tmp_path / "tokenizer.json")


def test_tokenizer_to_dict_rejects_wrong_type() -> None:
    with pytest.raises(TypeError, match="Tokenizer instance"):
        tokenizer_to_dict(None)  # type: ignore[arg-type]


def test_tokenizer_from_dict_rejects_wrong_type() -> None:
    with pytest.raises(TypeError, match="must be a dictionary"):
        tokenizer_from_dict([])  # type: ignore[arg-type]


def test_load_rejects_invalid_json(tmp_path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(TokenizerSerializationError, match="invalid JSON"):
        load_tokenizer(path)


def test_load_rejects_wrong_format_identifier(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data["format"] = "other-format"

    with pytest.raises(TokenizerSerializationError, match="format identifier"):
        tokenizer_from_dict(data)


def test_load_rejects_unsupported_version(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data["version"] = FORMAT_VERSION + 1

    with pytest.raises(TokenizerSerializationError, match="Unsupported"):
        tokenizer_from_dict(data)


@pytest.mark.parametrize("version", [True, "1", None])
def test_load_rejects_invalid_version_type(
    trained_tokenizer: Tokenizer,
    version,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data["version"] = version

    with pytest.raises(TokenizerSerializationError, match="must be an integer"):
        tokenizer_from_dict(data)


def test_load_rejects_missing_bpe_data(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data.pop("bpe")

    with pytest.raises(TokenizerSerializationError, match="BPE data"):
        tokenizer_from_dict(data)


def test_load_rejects_untrained_bpe_data(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data["bpe"]["trained"] = False

    with pytest.raises(TokenizerSerializationError, match="must be trained"):
        tokenizer_from_dict(data)


def test_load_rejects_invalid_merge_list(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data["bpe"]["merges"] = "invalid"

    with pytest.raises(TokenizerSerializationError, match="must be a list"):
        tokenizer_from_dict(data)


def test_load_rejects_invalid_merge_hex(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data["bpe"]["merges"] = [{"left": "zz", "right": "61"}]

    with pytest.raises(TokenizerSerializationError, match="invalid hexadecimal"):
        tokenizer_from_dict(data)


def test_load_rejects_empty_merge_component(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data["bpe"]["merges"] = [{"left": "", "right": "61"}]

    with pytest.raises(TokenizerSerializationError, match="cannot be empty"):
        tokenizer_from_dict(data)


def test_load_rejects_merge_with_unavailable_component(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data["bpe"]["merges"] = [
        {"left": "6162", "right": "63"},
    ]

    with pytest.raises(TokenizerSerializationError, match="not available"):
        tokenizer_from_dict(data)


def test_load_rejects_invalid_vocabulary(
    trained_tokenizer: Tokenizer,
) -> None:
    data = tokenizer_to_dict(trained_tokenizer)
    data["vocabulary"] = {}

    with pytest.raises(TokenizerSerializationError, match="Invalid tokenizer"):
        tokenizer_from_dict(data)


def test_load_rejects_nonexistent_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_tokenizer(tmp_path / "missing.json")


def test_save_rejects_directory_destination(
    trained_tokenizer: Tokenizer,
    tmp_path,
) -> None:
    with pytest.raises(IsADirectoryError):
        save_tokenizer(trained_tokenizer, tmp_path)


def test_save_rejects_invalid_path_type(trained_tokenizer: Tokenizer) -> None:
    with pytest.raises(TypeError, match="path must be"):
        save_tokenizer(trained_tokenizer, 123)  # type: ignore[arg-type]


def test_load_rejects_invalid_path_type() -> None:
    with pytest.raises(TypeError, match="path must be"):
        load_tokenizer(123)  # type: ignore[arg-type]


def test_atomic_save_leaves_no_temporary_file(
    trained_tokenizer: Tokenizer,
    tmp_path,
) -> None:
    path = tmp_path / "tokenizer.json"

    save_tokenizer(trained_tokenizer, path)

    temporary_files = list(tmp_path.glob(".tokenizer.json.*.tmp"))

    assert path.is_file()
    assert temporary_files == []


def test_empty_training_tokenizer_can_be_serialized(tmp_path) -> None:
    tokenizer = Tokenizer().fit([], num_merges=0)
    path = tmp_path / "empty-tokenizer.json"

    save_tokenizer(tokenizer, path)
    restored = load_tokenizer(path)

    assert restored.is_trained
    assert restored.vocabulary.size == 260
    assert restored.encode_text("") == []
