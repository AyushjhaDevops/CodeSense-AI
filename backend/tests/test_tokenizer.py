"""Tests for the integrated custom tokenizer."""

import pytest

from app.tokenization.tokenizer import Tokenizer


@pytest.fixture
def tokenizer() -> Tokenizer:
    return Tokenizer().fit(
        [
            ("python", "def calculate_total(value):\n    return value * 2\n"),
            ("javascript", "function calculateTotal(value) { return value * 2; }"),
            ("typescript", "const total: number = 42;"),
            ("java", "public class Main { int value = 42; }"),
            ("cpp", "int main() { return 42; }"),
            ("text", "Find functions that calculate the total value."),
            ("text", "Search for functions that calculate a value."),
        ],
        num_merges=100,
    )


def test_tokenizer_requires_training() -> None:
    tokenizer = Tokenizer()

    assert not tokenizer.is_trained

    with pytest.raises(RuntimeError, match="has not been trained"):
        tokenizer.encode("hello", "text")


def test_fit_returns_tokenizer() -> None:
    tokenizer = Tokenizer()

    result = tokenizer.fit([("text", "hello world")], num_merges=10)

    assert result is tokenizer
    assert tokenizer.is_trained


def test_vocabulary_is_available_after_training(tokenizer: Tokenizer) -> None:
    assert tokenizer.vocabulary.size >= 260
    assert tokenizer.vocabulary.pad_id == 0
    assert tokenizer.vocabulary.unk_id == 1


@pytest.mark.parametrize(
    ("language", "source"),
    [
        ("python", "def add(a, b):\n    return a + b\n"),
        ("javascript", "function add(a, b) { return a + b; }\n"),
        ("typescript", "const total: number = 42;\n"),
        ("java", "public class Main { int total = 42; }\n"),
        ("cpp", "int main() { return 42; }\n"),
        ("js", "const message = 'hello';"),
        ("ts", "const count: number = 10;"),
        ("c++", "int main() { return 0; }"),
    ],
)
def test_code_encoding_decoding_is_lossless(
    tokenizer: Tokenizer,
    language: str,
    source: str,
) -> None:
    encoded = tokenizer.encode_code(source, language)

    assert encoded
    assert all(isinstance(token_id, int) for token_id in encoded)
    assert tokenizer.decode(encoded) == source


@pytest.mark.parametrize(
    "source",
    [
        "Find functions that calculate total cost.",
        "Search café functions — 你好 🌍",
        "multiple   spaces\nand\ttabs",
        "",
        "emoji 🚀 and symbols §",
    ],
)
def test_natural_language_encoding_decoding_is_lossless(
    tokenizer: Tokenizer,
    source: str,
) -> None:
    encoded = tokenizer.encode_text(source)

    assert tokenizer.decode(encoded) == source


def test_encoding_supports_bos_and_eos(tokenizer: Tokenizer) -> None:
    source = "find calculate"

    encoded = tokenizer.encode_text(source, add_bos=True, add_eos=True)

    assert encoded[0] == tokenizer.vocabulary.bos_id
    assert encoded[-1] == tokenizer.vocabulary.eos_id
    assert tokenizer.decode(encoded) == source


def test_encoding_without_special_tokens_does_not_add_markers(
    tokenizer: Tokenizer,
) -> None:
    encoded = tokenizer.encode_text("hello")

    assert tokenizer.vocabulary.bos_id not in encoded
    assert tokenizer.vocabulary.eos_id not in encoded


def test_decode_ignores_padding_and_special_markers(
    tokenizer: Tokenizer,
) -> None:
    encoded = tokenizer.encode_text("hello")

    wrapped = [
        tokenizer.vocabulary.pad_id,
        tokenizer.vocabulary.bos_id,
        *encoded,
        tokenizer.vocabulary.eos_id,
        tokenizer.vocabulary.pad_id,
    ]

    assert tokenizer.decode(wrapped) == "hello"


def test_bpe_does_not_merge_across_lexemes(tokenizer: Tokenizer) -> None:
    source = "value = value"

    lexemes = tokenizer.lexer.tokenize_code(source, "python")
    encoded = tokenizer.encode_code(source, "python")

    assert len(lexemes) > 1
    assert tokenizer.decode(encoded) == source


def test_encoding_is_deterministic(tokenizer: Tokenizer) -> None:
    source = "def calculate(value): return value + 1"

    assert tokenizer.encode_code(source, "python") == tokenizer.encode_code(
        source,
        "python",
    )


def test_unknown_test_time_content_falls_back_to_byte_tokens() -> None:
    tokenizer = Tokenizer().fit(
        [("text", "common training words")],
        num_merges=0,
        min_token_frequency=2,
    )

    source = "unseen 🧪 content"

    encoded = tokenizer.encode_text(source)

    assert tokenizer.decode(encoded) == source


def test_maximum_vocabulary_size_preserves_lossless_encoding() -> None:
    tokenizer = Tokenizer().fit(
        [
            ("text", "alpha beta gamma delta"),
            ("text", "alpha beta gamma delta"),
        ],
        num_merges=50,
        max_vocab_size=262,
    )

    source = "alpha beta unseen"

    assert tokenizer.vocabulary.size == 262
    assert tokenizer.decode(tokenizer.encode_text(source)) == source


def test_encode_rejects_invalid_source(tokenizer: Tokenizer) -> None:
    with pytest.raises(TypeError, match="source must be a string"):
        tokenizer.encode(None, "python")  # type: ignore[arg-type]


def test_encode_rejects_unsupported_language(tokenizer: Tokenizer) -> None:
    with pytest.raises(ValueError, match="Unsupported language"):
        tokenizer.encode("hello", "ruby")


def test_encode_rejects_invalid_special_token_flags(
    tokenizer: Tokenizer,
) -> None:
    with pytest.raises(TypeError, match="must be booleans"):
        tokenizer.encode("hello", "text", add_bos=1)  # type: ignore[arg-type]


def test_encode_code_rejects_text_language(tokenizer: Tokenizer) -> None:
    with pytest.raises(ValueError, match="does not accept the text language"):
        tokenizer.encode_code("hello", "text")


def test_decode_rejects_non_list_input(tokenizer: Tokenizer) -> None:
    with pytest.raises(TypeError, match="token_ids must be a list"):
        tokenizer.decode((1, 2))  # type: ignore[arg-type]


def test_decode_rejects_invalid_token_id(tokenizer: Tokenizer) -> None:
    with pytest.raises(IndexError):
        tokenizer.decode([tokenizer.vocabulary.size])


def test_decode_rejects_boolean_token_id(tokenizer: Tokenizer) -> None:
    with pytest.raises(TypeError):
        tokenizer.decode([True])  # type: ignore[list-item]


def test_decode_rejects_unk_token(tokenizer: Tokenizer) -> None:
    with pytest.raises(ValueError, match="Cannot losslessly decode"):
        tokenizer.decode([tokenizer.vocabulary.unk_id])


def test_fit_rejects_invalid_training_data() -> None:
    tokenizer = Tokenizer()

    with pytest.raises(TypeError, match="training_samples must be a list"):
        tokenizer.fit((("text", "hello"),))  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="training sample must be"):
        tokenizer.fit(["hello"])  # type: ignore[list-item]


def test_fit_rejects_invalid_training_language() -> None:
    tokenizer = Tokenizer()

    with pytest.raises(ValueError, match="Unsupported language"):
        tokenizer.fit([("ruby", "puts 'hello'")])


def test_fit_rejects_non_string_training_source() -> None:
    tokenizer = Tokenizer()

    with pytest.raises(TypeError, match="source must be a string"):
        tokenizer.fit([("text", None)])  # type: ignore[list-item]


def test_empty_training_samples_are_supported() -> None:
    tokenizer = Tokenizer().fit([], num_merges=0)

    assert tokenizer.is_trained
    assert tokenizer.vocabulary.size == 260
    assert tokenizer.encode_text("") == []
