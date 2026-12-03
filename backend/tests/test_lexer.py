"""Tests for lossless source-code and natural-language lexing."""

import pytest

from app.tokenization import Lexeme, Lexer


@pytest.fixture
def lexer() -> Lexer:
    return Lexer()


@pytest.mark.parametrize(
    ("language", "source"),
    [
        ("python", "def add(a, b):\n    return a + b\n"),
        ("javascript", "function add(a, b) {\n  return a + b;\n}\n"),
        ("typescript", "const count: number = 42;\n"),
        ("java", "public class Main { int count = 42; }\n"),
        ("cpp", "int main() { return 0; }\n"),
    ],
)
def test_code_lexer_preserves_source(
    lexer: Lexer,
    language: str,
    source: str,
) -> None:
    lexemes = lexer.tokenize_code(source, language)

    assert "".join(item.text for item in lexemes) == source
    assert all(isinstance(item, Lexeme) for item in lexemes)


@pytest.mark.parametrize(
    ("language", "source", "expected_kind"),
    [
        ("python", "def", "keyword"),
        ("javascript", "const", "keyword"),
        ("typescript", "interface", "keyword"),
        ("java", "public", "keyword"),
        ("cpp", "constexpr", "keyword"),
    ],
)
def test_code_lexer_recognizes_keywords(
    lexer: Lexer,
    language: str,
    source: str,
    expected_kind: str,
) -> None:
    assert lexer.tokenize_code(source, language) == (Lexeme(expected_kind, source),)


def test_python_lexer_recognizes_comments(lexer: Lexer) -> None:
    result = lexer.tokenize_code("# a comment\nx = 1", "python")

    assert result[0] == Lexeme("comment", "# a comment")
    assert result[1] == Lexeme("whitespace", "\n")


def test_javascript_lexer_recognizes_line_and_block_comments(
    lexer: Lexer,
) -> None:
    source = "// line\n/* block */"
    result = lexer.tokenize_code(source, "javascript")

    assert result[0] == Lexeme("comment", "// line")
    assert result[2] == Lexeme("comment", "/* block */")


def test_lexer_preserves_escaped_quotes(lexer: Lexer) -> None:
    source = r"""message = "hello \"world\"" """

    result = lexer.tokenize_code(source, "python")

    assert any(
        item.kind == "string" and item.text == r'"hello \"world\""' for item in result
    )
    assert "".join(item.text for item in result) == source


def test_python_lexer_recognizes_triple_quoted_strings(lexer: Lexer) -> None:
    source = 'message = """first line\nsecond line"""\n'

    result = lexer.tokenize_code(source, "python")

    assert any(
        item.kind == "string" and item.text == '"""first line\nsecond line"""'
        for item in result
    )
    assert "".join(item.text for item in result) == source


def test_javascript_lexer_recognizes_template_strings(lexer: Lexer) -> None:
    source = "const message = `hello ${name}`;"

    result = lexer.tokenize_code(source, "javascript")

    assert any(
        item.kind == "string" and item.text == "`hello ${name}`" for item in result
    )


def test_python_lexer_recognizes_string_prefixes(lexer: Lexer) -> None:
    source = "value = rf'hello {name}'"

    result = lexer.tokenize_code(source, "python")

    assert any(
        item.kind == "string" and item.text == "rf'hello {name}'" for item in result
    )


def test_lexer_recognizes_numbers_and_operators(lexer: Lexer) -> None:
    result = lexer.tokenize_code("total += 1.5e2", "python")

    assert Lexeme("operator", "+=") in result
    assert Lexeme("number", "1.5e2") in result


def test_lexer_preserves_unicode_identifiers_and_strings(
    lexer: Lexer,
) -> None:
    source = 'café = "こんにちは 🌍"'

    result = lexer.tokenize_code(source, "python")

    assert "".join(item.text for item in result) == source
    assert Lexeme("identifier", "café") in result
    assert Lexeme("string", '"こんにちは 🌍"') in result


def test_lexer_handles_empty_source(lexer: Lexer) -> None:
    assert lexer.tokenize_code("", "python") == ()


def test_lexer_handles_unknown_characters_without_losing_them(
    lexer: Lexer,
) -> None:
    source = "value § = 1"

    result = lexer.tokenize_code(source, "python")

    assert "".join(item.text for item in result) == source
    assert Lexeme("unknown", "§") in result


@pytest.mark.parametrize("language", ["js", "jsx", "ts", "tsx", "c++", "c"])
def test_lexer_normalizes_language_aliases(
    lexer: Lexer,
    language: str,
) -> None:
    assert lexer.normalize_language(language) in lexer.supported_languages


def test_lexer_rejects_unsupported_language(lexer: Lexer) -> None:
    with pytest.raises(ValueError, match="Unsupported language"):
        lexer.tokenize_code("hello", "ruby")


def test_lexer_rejects_non_string_source(lexer: Lexer) -> None:
    with pytest.raises(TypeError, match="source must be a string"):
        lexer.tokenize_code(b"hello", "python")  # type: ignore[arg-type]


def test_natural_language_lexer_preserves_text(lexer: Lexer) -> None:
    source = "Find functions that calculate total cost."

    result = lexer.tokenize_text(source)

    assert "".join(item.text for item in result) == source
    assert Lexeme("word", "Find") in result
    assert Lexeme("word", "functions") in result
    assert Lexeme("punctuation", ".") in result


def test_natural_language_lexer_preserves_unicode(lexer: Lexer) -> None:
    source = "Search café functions — 你好"

    result = lexer.tokenize_text(source)

    assert "".join(item.text for item in result) == source


def test_natural_language_lexer_handles_empty_text(lexer: Lexer) -> None:
    assert lexer.tokenize_text("") == ()


def test_natural_language_lexer_rejects_non_string_input(
    lexer: Lexer,
) -> None:
    with pytest.raises(TypeError, match="text must be a string"):
        lexer.tokenize_text(None)  # type: ignore[arg-type]
