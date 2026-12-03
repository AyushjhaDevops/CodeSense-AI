"""Data structures for syntax-aware source code chunks."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CodeChunk:
    """A source code declaration extracted from a syntax tree."""

    chunk_id: str
    file_path: str
    language: str
    symbol_name: str
    declaration_type: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    content: str


@dataclass(frozen=True, slots=True)
class ParseResult:
    """The result of parsing one source file."""

    file_path: str
    language: str
    chunks: tuple[CodeChunk, ...]
    has_errors: bool
    error_count: int
