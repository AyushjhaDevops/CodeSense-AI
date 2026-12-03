from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.schemas.code_chunk import CodeChunk

if TYPE_CHECKING:
    from app.services.repository_scanner import ScanIssue


@dataclass(frozen=True, slots=True)
class ChunkingIssue:
    file_path: str
    reason: str
    error_count: int = 0


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    root_path: str
    chunks: tuple[CodeChunk, ...]
    issues: tuple[ChunkingIssue, ...]
    scan_issues: tuple[ScanIssue, ...]
    scanned_file_count: int
    parsed_file_count: int
    syntax_error_file_count: int

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    @property
    def total_issues(self) -> int:
        return len(self.issues) + len(self.scan_issues)

    @property
    def total_syntax_errors(self) -> int:
        return sum(issue.error_count for issue in self.issues)

    @property
    def language_chunk_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}

        for chunk in self.chunks:
            counts[chunk.language] = counts.get(chunk.language, 0) + 1

        return dict(sorted(counts.items()))
