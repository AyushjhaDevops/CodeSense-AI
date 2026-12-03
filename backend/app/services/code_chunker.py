"""Repository-level syntax-aware code chunking."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath

from app.parsers.registry import ParserRegistry
from app.schemas.chunking import ChunkingIssue, ChunkingResult
from app.services.repository_scanner import ScanResult


class CodeChunker:
    """Convert scanned source files into syntax-aware code chunks."""

    def __init__(self, registry: ParserRegistry | None = None) -> None:
        self.registry = registry or ParserRegistry()

    @staticmethod
    def _resolve_file(root: Path, relative_path: str) -> Path:
        """Resolve a scanned relative path without following symlinks."""
        relative = PurePosixPath(relative_path)

        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
            or "." in relative.parts
        ):
            raise ValueError("invalid_relative_path")

        candidate = root.joinpath(*relative.parts)

        current = candidate
        while current != root:
            if current.is_symlink():
                raise ValueError("symlink_not_allowed")
            current = current.parent

        resolved = candidate.resolve(strict=True)

        if not resolved.is_relative_to(root):
            raise ValueError("path_outside_repository")

        if not resolved.is_file():
            raise ValueError("not_a_regular_file")

        return resolved

    def chunk(self, scan_result: ScanResult) -> ChunkingResult:
        """Parse all files from an existing repository scan."""
        root = Path(scan_result.root_path).resolve(strict=True)

        if not root.is_dir():
            raise NotADirectoryError(f"Repository root is not a directory: {root}")

        chunks = []
        issues: list[ChunkingIssue] = []
        parsed_file_count = 0
        syntax_error_file_count = 0

        for scanned_file in scan_result.files:
            try:
                file_path = self._resolve_file(root, scanned_file.path)
            except FileNotFoundError:
                issues.append(ChunkingIssue(scanned_file.path, "file_not_found"))
                continue
            except OSError:
                issues.append(ChunkingIssue(scanned_file.path, "file_access_error"))
                continue
            except ValueError as exc:
                issues.append(ChunkingIssue(scanned_file.path, str(exc)))
                continue

            try:
                with file_path.open("rb") as source_file:
                    source = source_file.read(scanned_file.size_bytes + 1)
            except OSError:
                issues.append(ChunkingIssue(scanned_file.path, "file_access_error"))
                continue

            if (
                len(source) != scanned_file.size_bytes
                or hashlib.sha256(source).hexdigest() != scanned_file.content_hash
            ):
                issues.append(
                    ChunkingIssue(
                        scanned_file.path,
                        "file_changed_since_scan",
                    )
                )
                continue

            if b"\x00" in source:
                issues.append(ChunkingIssue(scanned_file.path, "binary_file"))
                continue

            try:
                source.decode("utf-8-sig")
            except UnicodeDecodeError:
                issues.append(ChunkingIssue(scanned_file.path, "non_utf8_file"))
                continue

            try:
                parser = self.registry.get_parser(scanned_file.extension)
            except ValueError:
                issues.append(
                    ChunkingIssue(
                        scanned_file.path,
                        "unsupported_extension",
                    )
                )
                continue

            if parser.language != scanned_file.language:
                issues.append(
                    ChunkingIssue(
                        scanned_file.path,
                        "language_mismatch",
                    )
                )
                continue

            result = parser.parse(source, scanned_file.path)
            parsed_file_count += 1
            chunks.extend(result.chunks)

            if result.has_errors:
                syntax_error_file_count += 1
                issues.append(
                    ChunkingIssue(
                        file_path=scanned_file.path,
                        reason="syntax_errors",
                        error_count=result.error_count,
                    )
                )

        chunks.sort(
            key=lambda chunk: (
                chunk.file_path,
                chunk.start_byte,
                chunk.end_byte,
                chunk.declaration_type,
            )
        )
        issues.sort(key=lambda issue: (issue.file_path, issue.reason))

        return ChunkingResult(
            root_path=str(root),
            chunks=tuple(chunks),
            issues=tuple(issues),
            scan_issues=scan_result.issues,
            scanned_file_count=scan_result.total_files,
            parsed_file_count=parsed_file_count,
            syntax_error_file_count=syntax_error_file_count,
        )
