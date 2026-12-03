"""Shared Tree-sitter parsing implementation."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import TYPE_CHECKING

from tree_sitter import Language, Parser

from app.schemas.code_chunk import CodeChunk, ParseResult

if TYPE_CHECKING:
    from tree_sitter import Node


class TreeSitterCodeParser:
    """Extract declarations from source code using a Tree-sitter grammar."""

    def __init__(
        self,
        language: str,
        grammar: Language,
        declaration_types: Mapping[str, str],
        function_value_types: frozenset[str] = frozenset(),
    ) -> None:
        self.language = language
        self.grammar = grammar
        self.declaration_types = dict(declaration_types)
        self.function_value_types = frozenset(function_value_types)

    @staticmethod
    def _find_name(node: Node) -> str:
        """Find a declaration name using its name field or identifier nodes."""
        name_node = node.child_by_field_name("name")

        if name_node is not None:
            return name_node.text.decode("utf-8", errors="replace")

        declarator = node.child_by_field_name("declarator")

        if declarator is not None:
            name = TreeSitterCodeParser._find_identifier(declarator)
            if name:
                return name

        return TreeSitterCodeParser._find_identifier(node) or "<anonymous>"

    @staticmethod
    def _find_identifier(node: Node) -> str | None:
        """Return the first identifier found in a syntax subtree."""
        if node.type == "qualified_identifier":
            return node.text.decode("utf-8", errors="replace")

        if node.type in {"identifier", "type_identifier"}:
            return node.text.decode("utf-8", errors="replace")

        for child in node.children:
            result = TreeSitterCodeParser._find_identifier(child)
            if result:
                return result

        return None

    def _count_errors(self, node: Node) -> int:
        """Count syntax error and missing nodes in a syntax tree."""
        count = int(node.type == "ERROR" or node.is_missing)

        for child in node.children:
            count += self._count_errors(child)

        return count

    def _extract_chunks(
        self,
        node: Node,
        source: bytes,
        file_path: str,
        chunks: list[CodeChunk],
    ) -> None:
        """Recursively extract supported declarations."""
        declaration_type = self.declaration_types.get(node.type)

        # JavaScript and TypeScript arrow functions are represented as
        # variable_declarator nodes whose value is an arrow_function.
        # Ordinary variable declarations are deliberately ignored.
        if node.type == "variable_declarator":
            value_node = node.child_by_field_name("value")

            if value_node is not None and value_node.type in self.function_value_types:
                declaration_type = "function"

        if declaration_type is not None:
            content_bytes = source[node.start_byte : node.end_byte]
            content = content_bytes.decode("utf-8", errors="replace")
            symbol_name = self._find_name(node)

            identity = (
                f"{file_path}:{self.language}:{node.type}:"
                f"{node.start_byte}:{node.end_byte}:"
            ).encode() + content_bytes

            chunk_id = hashlib.sha256(identity).hexdigest()

            chunks.append(
                CodeChunk(
                    chunk_id=chunk_id,
                    file_path=file_path,
                    language=self.language,
                    symbol_name=symbol_name,
                    declaration_type=declaration_type,
                    start_line=node.start_point.row + 1,
                    end_line=node.end_point.row + 1,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                    content=content,
                )
            )

        for child in node.children:
            self._extract_chunks(child, source, file_path, chunks)

    def parse(self, source: bytes, file_path: str) -> ParseResult:
        """Parse source bytes and return extracted declarations.

        A new Parser instance is created for each call so mutable parser
        state is never shared between concurrent parsing operations.
        """
        parser = Parser(self.grammar)
        tree = parser.parse(source)

        chunks: list[CodeChunk] = []

        self._extract_chunks(
            tree.root_node,
            source,
            file_path,
            chunks,
        )

        error_count = self._count_errors(tree.root_node)

        chunks.sort(
            key=lambda chunk: (
                chunk.start_byte,
                chunk.end_byte,
                chunk.declaration_type,
            )
        )

        return ParseResult(
            file_path=file_path,
            language=self.language,
            chunks=tuple(chunks),
            has_errors=error_count > 0,
            error_count=error_count,
        )
