"""Tests for the custom deterministic byte-level BPE engine."""

import pytest

from app.tokenization.bpe import BytePairEncoder, MergeRule


def test_bpe_trains_frequent_pairs() -> None:
    encoder = BytePairEncoder()

    merges = encoder.train(
        [b"abab", b"abab", b"abab"],
        num_merges=2,
    )

    assert len(merges) == 2
    assert merges[0] == MergeRule(b"a", b"b")
    assert merges[1] == MergeRule(b"ab", b"ab")


def test_bpe_training_is_deterministic() -> None:
    units = [b"banana", b"bandana", b"banana"]

    first = BytePairEncoder()
    second = BytePairEncoder()

    assert first.train(units, 8) == second.train(units, 8)


def test_bpe_uses_lexicographic_tie_breaking() -> None:
    encoder = BytePairEncoder()

    merges = encoder.train(
        [b"ab", b"ab", b"cd", b"cd"],
        num_merges=1,
        min_frequency=2,
    )

    assert merges == (MergeRule(b"a", b"b"),)


def test_bpe_does_not_merge_across_units() -> None:
    encoder = BytePairEncoder()

    merges = encoder.train(
        [b"a", b"b", b"a", b"b"],
        num_merges=1,
    )

    assert merges == ()


def test_bpe_stops_when_frequency_is_too_low() -> None:
    encoder = BytePairEncoder()

    merges = encoder.train(
        [b"abc", b"def"],
        num_merges=10,
        min_frequency=2,
    )

    assert merges == ()


def test_bpe_stops_when_no_pairs_remain() -> None:
    encoder = BytePairEncoder()

    merges = encoder.train(
        [b"a", b"b"],
        num_merges=10,
    )

    assert merges == ()


def test_bpe_encodes_and_decodes_unit() -> None:
    encoder = BytePairEncoder()
    encoder.train([b"banana", b"banana"], num_merges=10)

    original = b"banana"
    encoded = encoder.encode_unit(original)

    assert b"".join(encoded) == original
    assert encoder.decode_unit(encoded) == original


def test_bpe_encodes_and_decodes_multiple_units() -> None:
    encoder = BytePairEncoder()
    encoder.train(
        [b"calculate", b"calculation", b"calculate"],
        num_merges=20,
    )

    original = [b"calculate", b" ", b"calculation"]
    encoded = encoder.encode_units(original)

    assert encoder.decode_units(encoded) == tuple(original)


def test_bpe_handles_unicode_bytes() -> None:
    encoder = BytePairEncoder()
    original = "こんにちは 🌍".encode()

    encoder.train([original, original], num_merges=20)

    encoded = encoder.encode_unit(original)

    assert encoder.decode_unit(encoded).decode("utf-8") == "こんにちは 🌍"


def test_bpe_handles_empty_units() -> None:
    encoder = BytePairEncoder()
    encoder.train([b"", b""], num_merges=5)

    assert encoder.encode_unit(b"") == ()
    assert encoder.decode_unit(()) == b""


def test_bpe_requires_training_before_encoding() -> None:
    encoder = BytePairEncoder()

    with pytest.raises(RuntimeError, match="has not been trained"):
        encoder.encode_unit(b"hello")


def test_bpe_accepts_zero_merges() -> None:
    encoder = BytePairEncoder()

    assert encoder.train([b"hello"], num_merges=0) == ()
    assert encoder.is_trained


@pytest.mark.parametrize("num_merges", [-1, 1.5, True])
def test_bpe_rejects_invalid_merge_count(num_merges: object) -> None:
    encoder = BytePairEncoder()

    with pytest.raises((TypeError, ValueError)):
        encoder.train([b"hello"], num_merges=num_merges)  # type: ignore[arg-type]


@pytest.mark.parametrize("frequency", [0, 1, -1, 2.5, True])
def test_bpe_rejects_invalid_min_frequency(frequency: object) -> None:
    encoder = BytePairEncoder()

    with pytest.raises((TypeError, ValueError)):
        encoder.train(
            [b"hello"],
            num_merges=5,
            min_frequency=frequency,  # type: ignore[arg-type]
        )


def test_bpe_rejects_non_list_training_data() -> None:
    encoder = BytePairEncoder()

    with pytest.raises(TypeError, match="units must be a list"):
        encoder.train((b"hello",), 5)  # type: ignore[arg-type]


def test_bpe_rejects_non_byte_training_units() -> None:
    encoder = BytePairEncoder()

    with pytest.raises(TypeError, match="every unit must be bytes"):
        encoder.train([b"hello", "world"], 5)  # type: ignore[list-item]


def test_bpe_rejects_non_byte_encoding_input() -> None:
    encoder = BytePairEncoder()
    encoder.train([], 0)

    with pytest.raises(TypeError, match="unit must be bytes"):
        encoder.encode_unit("hello")  # type: ignore[arg-type]


def test_bpe_exposes_immutable_merge_rules() -> None:
    encoder = BytePairEncoder()
    encoder.train([b"abab", b"abab"], 1)

    assert isinstance(encoder.merges, tuple)
    assert isinstance(encoder.merges[0], MergeRule)
    assert encoder.is_trained
