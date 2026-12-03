"""Tests for multi-language Tree-sitter parsing."""

import pytest

from app.parsers import ParserRegistry


@pytest.fixture
def registry() -> ParserRegistry:
    return ParserRegistry()


@pytest.mark.parametrize(
    ("extension", "source", "language", "symbol", "declaration"),
    [
        (
            ".py",
            b"def calculate(a, b):\n    return a + b\n",
            "python",
            "calculate",
            "function",
        ),
        (
            ".js",
            b"function calculate(a, b) {\n    return a + b;\n}\n",
            "javascript",
            "calculate",
            "function",
        ),
        (
            ".ts",
            b"function calculate(a: number, b: number): number {\n"
            b"    return a + b;\n}\n",
            "typescript",
            "calculate",
            "function",
        ),
        (
            ".java",
            b"class Calculator {\n"
            b"    int calculate(int a, int b) {\n"
            b"        return a + b;\n"
            b"    }\n"
            b"}\n",
            "java",
            "Calculator",
            "class",
        ),
        (
            ".cpp",
            b"class Calculator {\n"
            b"public:\n"
            b"    int calculate(int a, int b) {\n"
            b"        return a + b;\n"
            b"    }\n"
            b"};\n",
            "cpp",
            "Calculator",
            "class",
        ),
    ],
)
def test_parser_extracts_declarations(
    registry: ParserRegistry,
    extension: str,
    source: bytes,
    language: str,
    symbol: str,
    declaration: str,
) -> None:
    parser = registry.get_parser(extension)

    result = parser.parse(source, f"src/example{extension}")

    assert result.language == language
    assert result.file_path == f"src/example{extension}"
    assert result.has_errors is False
    assert result.error_count == 0
    assert any(
        chunk.symbol_name == symbol and chunk.declaration_type == declaration
        for chunk in result.chunks
    )


@pytest.mark.parametrize(
    ("extension", "expected_language"),
    [
        (".py", "python"),
        (".pyi", "python"),
        (".js", "javascript"),
        (".jsx", "javascript"),
        (".mjs", "javascript"),
        (".cjs", "javascript"),
        (".ts", "typescript"),
        (".mts", "typescript"),
        (".cts", "typescript"),
        (".tsx", "typescript"),
        (".java", "java"),
        (".cc", "cpp"),
        (".cpp", "cpp"),
        (".cxx", "cpp"),
        (".h", "cpp"),
        (".hh", "cpp"),
        (".hpp", "cpp"),
        (".hxx", "cpp"),
    ],
)
def test_registry_resolves_supported_extensions(
    registry: ParserRegistry,
    extension: str,
    expected_language: str,
) -> None:
    parser = registry.get_parser(extension)

    assert parser.language == expected_language


def test_registry_accepts_extension_without_dot(
    registry: ParserRegistry,
) -> None:
    assert registry.get_parser("py").language == "python"


def test_registry_normalizes_extension_case(
    registry: ParserRegistry,
) -> None:
    assert registry.get_parser(".PY").language == "python"


def test_registry_rejects_unsupported_extension(
    registry: ParserRegistry,
) -> None:
    with pytest.raises(ValueError, match="Unsupported source file extension"):
        registry.get_parser(".txt")


def test_registry_exposes_sorted_extensions(
    registry: ParserRegistry,
) -> None:
    extensions = registry.supported_extensions

    assert extensions == tuple(sorted(extensions))
    assert ".py" in extensions
    assert ".tsx" in extensions
    assert ".cpp" in extensions


def test_python_extracts_class_and_nested_method(
    registry: ParserRegistry,
) -> None:
    source = (
        b"class Calculator:\n"
        b"    def add(self, a, b):\n"
        b"        return a + b\n"
        b"\n"
        b"def subtract(a, b):\n"
        b"    return a - b\n"
    )

    result = registry.get_parser(".py").parse(source, "calculator.py")

    declarations = {
        (chunk.symbol_name, chunk.declaration_type) for chunk in result.chunks
    }

    assert ("Calculator", "class") in declarations
    assert ("add", "function") in declarations
    assert ("subtract", "function") in declarations


def test_parser_preserves_source_locations(
    registry: ParserRegistry,
) -> None:
    source = b"# Calculator operations\ndef add(a, b):\n    return a + b\n"

    result = registry.get_parser(".py").parse(source, "math.py")

    chunk = next(chunk for chunk in result.chunks if chunk.symbol_name == "add")

    assert chunk.start_line == 2
    assert chunk.end_line == 3
    assert chunk.start_byte == source.index(b"def add")
    assert chunk.end_byte == len(source.rstrip(b"\n"))
    assert source[chunk.start_byte : chunk.end_byte] == chunk.content.encode()
    assert not chunk.content.endswith("\n")


def test_chunk_identifier_is_stable(
    registry: ParserRegistry,
) -> None:
    source = b"def add(a, b):\n    return a + b\n"
    parser = registry.get_parser(".py")

    first = parser.parse(source, "math.py")
    second = parser.parse(source, "math.py")

    assert first.chunks[0].chunk_id == second.chunks[0].chunk_id


def test_chunk_identifier_changes_when_file_path_changes(
    registry: ParserRegistry,
) -> None:
    source = b"def add(a, b):\n    return a + b\n"
    parser = registry.get_parser(".py")

    first = parser.parse(source, "first.py")
    second = parser.parse(source, "second.py")

    assert first.chunks[0].chunk_id != second.chunks[0].chunk_id


def test_chunk_content_matches_original_source(
    registry: ParserRegistry,
) -> None:
    source = b"def add(a, b):\n    return a + b\n"

    result = registry.get_parser(".py").parse(source, "math.py")

    for chunk in result.chunks:
        assert (
            source[chunk.start_byte : chunk.end_byte].decode("utf-8") == chunk.content
        )


def test_parser_handles_empty_source(
    registry: ParserRegistry,
) -> None:
    result = registry.get_parser(".py").parse(b"", "empty.py")

    assert result.chunks == ()
    assert result.has_errors is False
    assert result.error_count == 0


def test_parser_reports_malformed_source(
    registry: ParserRegistry,
) -> None:
    source = b"def broken(:\n    return 1\n"

    result = registry.get_parser(".py").parse(source, "broken.py")

    assert result.has_errors is True
    assert result.error_count > 0


def test_parser_returns_immutable_chunk_collection(
    registry: ParserRegistry,
) -> None:
    source = b"def add(a, b):\n    return a + b\n"

    result = registry.get_parser(".py").parse(source, "math.py")

    assert isinstance(result.chunks, tuple)


@pytest.mark.parametrize(
    ("extension", "source", "expected_language", "expected_symbol"),
    [
        (
            ".js",
            b"const add = (a, b) => a + b;\nconst count = 10;\n",
            "javascript",
            "add",
        ),
        (
            ".ts",
            b"const add = (a: number, b: number): number => a + b;\n"
            b"const count: number = 10;\n",
            "typescript",
            "add",
        ),
        (
            ".tsx",
            b"const Button = () => <button>Click</button>;\nconst count = 10;\n",
            "typescript",
            "Button",
        ),
    ],
)
def test_parser_extracts_arrow_functions_without_extracting_variables(
    registry: ParserRegistry,
    extension: str,
    source: bytes,
    expected_language: str,
    expected_symbol: str,
) -> None:
    result = registry.get_parser(extension).parse(
        source,
        f"src/example{extension}",
    )

    assert result.language == expected_language
    assert result.has_errors is False
    assert result.error_count == 0
    assert len(result.chunks) == 1

    chunk = result.chunks[0]

    assert chunk.symbol_name == expected_symbol
    assert chunk.declaration_type == "function"
    assert chunk.start_byte == source.index(expected_symbol.encode())
    assert source[chunk.start_byte : chunk.end_byte].decode("utf-8") == chunk.content
    assert "count" not in chunk.content


def test_cpp_parser_extracts_qualified_function_name(
    registry: ParserRegistry,
) -> None:
    source = (
        b"class Calculator {\n"
        b"public:\n"
        b"    int calculate(int a, int b);\n"
        b"};\n"
        b"\n"
        b"int Calculator::calculate(int a, int b) {\n"
        b"    return a + b;\n"
        b"}\n"
    )

    result = registry.get_parser(".cpp").parse(
        source,
        "calculator.cpp",
    )

    function_chunks = [
        chunk for chunk in result.chunks if chunk.declaration_type == "function"
    ]

    assert len(function_chunks) == 1

    chunk = function_chunks[0]

    assert chunk.symbol_name == "Calculator::calculate"
    assert chunk.start_line == 6
    assert chunk.end_line == 8

    assert source[chunk.start_byte : chunk.end_byte].decode() == chunk.content
    assert result.error_count == 0
