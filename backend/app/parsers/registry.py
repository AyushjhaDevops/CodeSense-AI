"""Registry of supported Tree-sitter language parsers."""

import tree_sitter_cpp
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language

from app.parsers.base import TreeSitterCodeParser


class ParserRegistry:
    """Resolve source file extensions to configured parsers."""

    def __init__(self) -> None:
        self._parsers = self._build_parsers()

    @staticmethod
    def _build_parsers() -> dict[str, TreeSitterCodeParser]:
        python_parser = TreeSitterCodeParser(
            "python",
            Language(tree_sitter_python.language()),
            {
                "function_definition": "function",
                "class_definition": "class",
            },
        )

        javascript_parser = TreeSitterCodeParser(
            "javascript",
            Language(tree_sitter_javascript.language()),
            {
                "function_declaration": "function",
                "generator_function_declaration": "function",
                "class_declaration": "class",
                "method_definition": "method",
            },
            function_value_types=frozenset({"arrow_function"}),
        )

        typescript_parser = TreeSitterCodeParser(
            "typescript",
            Language(tree_sitter_typescript.language_typescript()),
            {
                "function_declaration": "function",
                "generator_function_declaration": "function",
                "class_declaration": "class",
                "interface_declaration": "interface",
                "method_definition": "method",
                "enum_declaration": "enum",
            },
            function_value_types=frozenset({"arrow_function"}),
        )

        tsx_parser = TreeSitterCodeParser(
            "typescript",
            Language(tree_sitter_typescript.language_tsx()),
            {
                "function_declaration": "function",
                "generator_function_declaration": "function",
                "class_declaration": "class",
                "interface_declaration": "interface",
                "method_definition": "method",
                "enum_declaration": "enum",
            },
            function_value_types=frozenset({"arrow_function"}),
        )

        java_parser = TreeSitterCodeParser(
            "java",
            Language(tree_sitter_java.language()),
            {
                "class_declaration": "class",
                "interface_declaration": "interface",
                "enum_declaration": "enum",
                "record_declaration": "record",
                "method_declaration": "method",
                "constructor_declaration": "constructor",
            },
        )

        cpp_parser = TreeSitterCodeParser(
            "cpp",
            Language(tree_sitter_cpp.language()),
            {
                "function_definition": "function",
                "class_specifier": "class",
                "struct_specifier": "struct",
                "enum_specifier": "enum",
                "namespace_definition": "namespace",
            },
        )

        return {
            ".py": python_parser,
            ".pyi": python_parser,
            ".js": javascript_parser,
            ".jsx": javascript_parser,
            ".mjs": javascript_parser,
            ".cjs": javascript_parser,
            ".ts": typescript_parser,
            ".mts": typescript_parser,
            ".cts": typescript_parser,
            ".tsx": tsx_parser,
            ".java": java_parser,
            ".cc": cpp_parser,
            ".cpp": cpp_parser,
            ".cxx": cpp_parser,
            ".h": cpp_parser,
            ".hh": cpp_parser,
            ".hpp": cpp_parser,
            ".hxx": cpp_parser,
        }

    def get_parser(self, extension: str) -> TreeSitterCodeParser:
        """Return the parser registered for a file extension."""
        normalized = extension.lower()

        if not normalized.startswith("."):
            normalized = f".{normalized}"

        try:
            return self._parsers[normalized]
        except KeyError as exc:
            raise ValueError(f"Unsupported source file extension: {extension}") from exc

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Return all supported file extensions."""
        return tuple(sorted(self._parsers))
