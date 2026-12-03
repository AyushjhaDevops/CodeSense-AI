"""Tests for model-ready sequence encoding."""

import pytest

from app.tokenization.sequence import SequenceEncoder, SequenceEncoding
from app.tokenization.tokenizer import Tokenizer


@pytest.fixture
def sequence_encoder() -> SequenceEncoder:
    tokenizer = Tokenizer().fit(
        [
            ("python", "def calculate(value): return value * 2"),
            ("javascript", "function calculate(value) { return value * 2; }"),
            ("text", "find functions and calculate values"),
            ("text", "search for code and functions"),
        ],
        num_merges=100,
    )
    return SequenceEncoder(tokenizer)


def test_sequence_encoder_requires_tokenizer_instance() -> None:
    with pytest.raises(TypeError, match="tokenizer must be"):
        SequenceEncoder(None)  # type: ignore[arg-type]


def test_sequence_encoder_requires_trained_tokenizer() -> None:
    with pytest.raises(RuntimeError, match="must be trained"):
        SequenceEncoder(Tokenizer())


def test_encode_returns_sequence_encoding(
    sequence_encoder: SequenceEncoder,
) -> None:
    result = sequence_encoder.encode("hello world", "text")

    assert isinstance(result, SequenceEncoding)
    assert result.length == len(result.input_ids)
    assert result.attention_mask == (1,) * result.length


def test_encode_preserves_original_source(
    sequence_encoder: SequenceEncoder,
) -> None:
    source = "def add(a, b):\n    return a + b\n"

    result = sequence_encoder.encode(source, "python")

    assert sequence_encoder.tokenizer.decode(list(result.input_ids)) == source


def test_encode_supports_fixed_length_padding(
    sequence_encoder: SequenceEncoder,
) -> None:
    result = sequence_encoder.encode(
        "hello",
        "text",
        max_length=20,
        padding=True,
    )

    assert len(result.input_ids) == 20
    assert len(result.attention_mask) == 20
    assert result.length < 20
    assert result.attention_mask == (1,) * result.length + (0,) * (20 - result.length)
    assert result.input_ids[-1] == sequence_encoder.tokenizer.vocabulary.pad_id


def test_encode_supports_truncation(
    sequence_encoder: SequenceEncoder,
) -> None:
    result = sequence_encoder.encode(
        "this is a longer sentence",
        "text",
        max_length=5,
    )

    assert len(result.input_ids) == 5
    assert result.length == 5
    assert result.attention_mask == (1, 1, 1, 1, 1)


def test_encode_rejects_truncation_when_disabled(
    sequence_encoder: SequenceEncoder,
) -> None:
    with pytest.raises(ValueError, match="exceeds max_length"):
        sequence_encoder.encode(
            "this is a longer sentence",
            "text",
            max_length=2,
            truncation=False,
        )


def test_encode_requires_max_length_for_padding(
    sequence_encoder: SequenceEncoder,
) -> None:
    with pytest.raises(ValueError, match="max_length is required"):
        sequence_encoder.encode("hello", "text", padding=True)


def test_encode_supports_bos_and_eos(
    sequence_encoder: SequenceEncoder,
) -> None:
    result = sequence_encoder.encode(
        "hello",
        "text",
        add_bos=True,
        add_eos=True,
    )

    assert result.input_ids[0] == sequence_encoder.tokenizer.vocabulary.bos_id
    assert result.input_ids[-1] == sequence_encoder.tokenizer.vocabulary.eos_id


def test_encode_batch_pads_to_longest_sequence(
    sequence_encoder: SequenceEncoder,
) -> None:
    results = sequence_encoder.encode_batch(
        [
            ("text", "short"),
            ("text", "a longer sentence"),
        ]
    )

    assert len(results) == 2
    assert len(results[0].input_ids) == len(results[1].input_ids)
    assert results[0].length < results[1].length
    assert results[0].attention_mask[-1] == 0
    assert all(value == 1 for value in results[1].attention_mask)


def test_encode_batch_supports_fixed_length_padding(
    sequence_encoder: SequenceEncoder,
) -> None:
    results = sequence_encoder.encode_batch(
        [
            ("python", "x = 1"),
            ("javascript", "const x = 1;"),
        ],
        max_length=32,
        padding=True,
    )

    assert len(results) == 2

    for result in results:
        assert len(result.input_ids) == 32
        assert len(result.attention_mask) == 32


def test_encode_batch_supports_truncation(
    sequence_encoder: SequenceEncoder,
) -> None:
    results = sequence_encoder.encode_batch(
        [
            ("text", "this is a long sentence"),
            ("text", "short"),
        ],
        max_length=5,
    )

    assert all(len(result.input_ids) == 5 for result in results)


def test_encode_batch_without_padding(
    sequence_encoder: SequenceEncoder,
) -> None:
    results = sequence_encoder.encode_batch(
        [
            ("text", "short"),
            ("text", "a longer sentence"),
        ],
        padding=False,
    )

    assert len(results[0].input_ids) < len(results[1].input_ids)
    assert all(all(mask == 1 for mask in result.attention_mask) for result in results)


def test_encode_batch_supports_special_tokens(
    sequence_encoder: SequenceEncoder,
) -> None:
    results = sequence_encoder.encode_batch(
        [
            ("text", "hello"),
            ("text", "world"),
        ],
        add_bos=True,
        add_eos=True,
    )

    for result in results:
        assert result.input_ids[0] == sequence_encoder.tokenizer.vocabulary.bos_id
        assert result.input_ids[result.length - 1] == (
            sequence_encoder.tokenizer.vocabulary.eos_id
        )


def test_encode_batch_empty_input(
    sequence_encoder: SequenceEncoder,
) -> None:
    assert sequence_encoder.encode_batch([]) == []


@pytest.mark.parametrize("max_length", [0, -1, True, 1.5])
def test_encode_rejects_invalid_max_length(
    sequence_encoder: SequenceEncoder,
    max_length: int,
) -> None:
    with pytest.raises(ValueError, match="max_length must be"):
        sequence_encoder.encode("hello", "text", max_length=max_length)


def test_encode_rejects_non_boolean_truncation(
    sequence_encoder: SequenceEncoder,
) -> None:
    with pytest.raises(TypeError, match="truncation must be"):
        sequence_encoder.encode("hello", "text", truncation=1)  # type: ignore[arg-type]


def test_encode_rejects_non_boolean_padding(
    sequence_encoder: SequenceEncoder,
) -> None:
    with pytest.raises(TypeError, match="padding must be"):
        sequence_encoder.encode("hello", "text", padding=1)  # type: ignore[arg-type]


def test_encode_batch_rejects_non_list_samples(
    sequence_encoder: SequenceEncoder,
) -> None:
    with pytest.raises(TypeError, match="samples must be a list"):
        sequence_encoder.encode_batch((("text", "hello"),))  # type: ignore[arg-type]


def test_encode_batch_rejects_invalid_sample(
    sequence_encoder: SequenceEncoder,
) -> None:
    with pytest.raises(TypeError, match="Each sample must be"):
        sequence_encoder.encode_batch(["hello"])  # type: ignore[list-item]


def test_encode_batch_rejects_overlong_sequence_without_truncation(
    sequence_encoder: SequenceEncoder,
) -> None:
    with pytest.raises(ValueError, match="exceeds max_length"):
        sequence_encoder.encode_batch(
            [("text", "this is a long sentence")],
            max_length=2,
            truncation=False,
        )


def test_sequence_encoding_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="equal lengths"):
        SequenceEncoding(
            input_ids=(1, 2, 3),
            attention_mask=(1, 1),
            length=2,
        )


def test_sequence_encoding_rejects_invalid_attention_mask() -> None:
    with pytest.raises(ValueError, match="values must be 0 or 1"):
        SequenceEncoding(
            input_ids=(1, 2),
            attention_mask=(1, 2),
            length=2,
        )


def test_sequence_encoding_rejects_invalid_length() -> None:
    with pytest.raises(ValueError, match="between zero and sequence size"):
        SequenceEncoding(
            input_ids=(1, 2),
            attention_mask=(1, 1),
            length=3,
        )


def test_sequence_encoding_rejects_boolean_length() -> None:
    with pytest.raises(TypeError, match="length must be an integer"):
        SequenceEncoding(
            input_ids=(1,),
            attention_mask=(1,),
            length=True,  # type: ignore[arg-type]
        )
