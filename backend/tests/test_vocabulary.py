"""Tests for deterministic vocabulary construction."""

import pytest

from app.tokenization.vocabulary import Vocabulary


def test_vocabulary_starts_with_special_tokens() -> None:
    vocabulary = Vocabulary.build([])

    assert vocabulary.id_to_token[:4] == (
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>",
    )


def test_vocabulary_contains_all_256_byte_tokens() -> None:
    vocabulary = Vocabulary.build([])

    assert vocabulary.size == 260

    for value in range(256):
        token_id = vocabulary.byte_token_id(value)
        assert vocabulary.byte_value(token_id) == bytes([value])


def test_special_token_ids_are_stable() -> None:
    vocabulary = Vocabulary.build([])

    assert vocabulary.pad_id == 0
    assert vocabulary.unk_id == 1
    assert vocabulary.bos_id == 2
    assert vocabulary.eos_id == 3


def test_vocabulary_learns_observed_tokens() -> None:
    vocabulary = Vocabulary.build(
        [[b"hello", b"world", b"hello"]],
    )

    assert vocabulary.contains("<BYTE:68656c6c6f>")
    assert vocabulary.contains("<BYTE:776f726c64>")


def test_vocabulary_orders_by_frequency_then_lexicographically() -> None:
    vocabulary = Vocabulary.build(
        [
            [b"zz", b"aa", b"bb"],
            [b"zz", b"aa", b"cc"],
            [b"zz"],
        ],
    )

    learned = vocabulary.id_to_token[260:]

    assert learned == (
        "<BYTE:7a7a>",
        "<BYTE:6161>",
        "<BYTE:6262>",
        "<BYTE:6363>",
    )


def test_vocabulary_build_is_deterministic() -> None:
    sequences = [
        [b"alpha", b"beta"],
        [b"beta", b"gamma"],
    ]

    first = Vocabulary.build(sequences)
    second = Vocabulary.build(sequences)

    assert first.id_to_token == second.id_to_token
    assert first.token_to_id == second.token_to_id


def test_vocabulary_respects_minimum_frequency() -> None:
    vocabulary = Vocabulary.build(
        [[b"frequent", b"frequent", b"rare"]],
        min_frequency=2,
    )

    assert vocabulary.contains("<BYTE:6672657175656e74>")
    assert not vocabulary.contains("<BYTE:72617265>")


def test_vocabulary_respects_maximum_size() -> None:
    vocabulary = Vocabulary.build(
        [[b"alpha", b"beta", b"gamma"]],
        max_size=262,
    )

    assert vocabulary.size == 262


def test_vocabulary_rejects_too_small_maximum_size() -> None:
    with pytest.raises(ValueError, match="at least 260"):
        Vocabulary.build([], max_size=259)


def test_vocabulary_unknown_token_returns_unk_id() -> None:
    vocabulary = Vocabulary.build([])

    assert vocabulary.token_id("not-present") == vocabulary.unk_id


def test_vocabulary_token_lookup() -> None:
    vocabulary = Vocabulary.build([])

    assert vocabulary.token(vocabulary.pad_id) == "<PAD>"


def test_vocabulary_rejects_invalid_token_id() -> None:
    vocabulary = Vocabulary.build([])

    with pytest.raises(IndexError):
        vocabulary.token(-1)

    with pytest.raises(IndexError):
        vocabulary.token(vocabulary.size)


def test_vocabulary_rejects_boolean_token_id() -> None:
    vocabulary = Vocabulary.build([])

    with pytest.raises(TypeError):
        vocabulary.token(True)


def test_vocabulary_rejects_invalid_byte_value() -> None:
    vocabulary = Vocabulary.build([])

    with pytest.raises(ValueError):
        vocabulary.byte_token_id(256)

    with pytest.raises(ValueError):
        vocabulary.byte_token_id(-1)


def test_vocabulary_rejects_boolean_byte_value() -> None:
    vocabulary = Vocabulary.build([])

    with pytest.raises(TypeError):
        vocabulary.byte_token_id(True)


def test_vocabulary_rejects_non_byte_tokens() -> None:
    with pytest.raises(TypeError):
        Vocabulary.build([[b"valid", "invalid"]])  # type: ignore[list-item]


def test_vocabulary_rejects_empty_tokens() -> None:
    with pytest.raises(ValueError):
        Vocabulary.build([[b""]])


def test_vocabulary_rejects_invalid_sequence_type() -> None:
    with pytest.raises(TypeError):
        Vocabulary.build([b"not-a-token-list"])  # type: ignore[list-item]


def test_vocabulary_serialization_round_trip() -> None:
    original = Vocabulary.build([[b"alpha", b"beta"]])

    restored = Vocabulary.from_dict(original.to_dict())

    assert restored.token_to_id == original.token_to_id
    assert restored.id_to_token == original.id_to_token


def test_vocabulary_rejects_inconsistent_mappings() -> None:
    with pytest.raises(ValueError, match="inconsistent"):
        Vocabulary(
            token_to_id={
                "<PAD>": 1,
                "<UNK>": 0,
                "<BOS>": 2,
                "<EOS>": 3,
            },
            id_to_token=(
                "<PAD>",
                "<UNK>",
                "<BOS>",
                "<EOS>",
            ),
        )


def test_vocabulary_rejects_duplicate_tokens() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        Vocabulary(
            token_to_id={
                "<PAD>": 0,
                "<UNK>": 1,
                "<BOS>": 2,
                "<EOS>": 3,
                "extra": 4,
            },
            id_to_token=(
                "<PAD>",
                "<UNK>",
                "<BOS>",
                "<EOS>",
                "<PAD>",
            ),
        )


def test_vocabulary_rejects_invalid_serialized_data() -> None:
    with pytest.raises(TypeError):
        Vocabulary.from_dict([])  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        Vocabulary.from_dict(
            {
                "token_to_id": [],
                "id_to_token": [],
            }
        )


def test_vocabulary_rejects_non_string_lookup() -> None:
    vocabulary = Vocabulary.build([])

    with pytest.raises(TypeError):
        vocabulary.token_id(123)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        vocabulary.contains(123)  # type: ignore[arg-type]


def test_vocabulary_rejects_invalid_minimum_frequency() -> None:
    with pytest.raises(ValueError):
        Vocabulary.build([], min_frequency=0)

    with pytest.raises(TypeError):
        Vocabulary.build([], min_frequency=True)


def test_vocabulary_rejects_invalid_max_size_type() -> None:
    with pytest.raises(TypeError):
        Vocabulary.build([], max_size=True)


def test_vocabulary_supports_additional_tokens() -> None:
    vocabulary = Vocabulary.build(
        [[b"observed"]],
        additional_tokens=[b"additional"],
    )

    assert vocabulary.contains("<BYTE:6164646974696f6e616c>")
