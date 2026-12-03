"""Repository discovery and source-file metadata extraction."""

from __future__ import annotations

import fnmatch
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

LANGUAGE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".java": "java",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".h": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
}

DEFAULT_EXCLUDED_DIRECTORIES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "node_modules",
        "dist",
        "build",
        "coverage",
        ".next",
        ".nuxt",
        "target",
        "vendor",
    }
)


@dataclass(frozen=True, slots=True)
class ScanConfig:
    """Configuration controlling repository scanning."""

    excluded_directories: frozenset[str] = field(
        default_factory=lambda: DEFAULT_EXCLUDED_DIRECTORIES
    )
    ignore_patterns: tuple[str, ...] = ()
    max_file_size_bytes: int = 1_048_576
    follow_symlinks: bool = False

    def __post_init__(self) -> None:
        if self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be greater than zero")


@dataclass(frozen=True, slots=True)
class ScannedFile:
    """Metadata extracted from a supported source file."""

    path: str
    language: str
    extension: str
    size_bytes: int
    line_count: int
    content_hash: str


@dataclass(frozen=True, slots=True)
class ScanIssue:
    """A file or directory that could not be scanned."""

    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Complete result of a repository scan."""

    root_path: str
    files: tuple[ScannedFile, ...]
    issues: tuple[ScanIssue, ...]

    @property
    def total_files(self) -> int:
        return len(self.files)

    @property
    def total_issues(self) -> int:
        return len(self.issues)

    @property
    def language_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}

        for scanned_file in self.files:
            counts[scanned_file.language] = counts.get(scanned_file.language, 0) + 1

        return dict(sorted(counts.items()))


class RepositoryScanner:
    """Discover supported source files and extract basic metadata."""

    def __init__(self, config: ScanConfig | None = None) -> None:
        self.config = config or ScanConfig()

    def scan(self, repository_path: str | Path) -> ScanResult:
        """Scan a local repository directory.

        Raises:
            FileNotFoundError: If the repository path does not exist.
            NotADirectoryError: If the path is not a directory.
        """
        requested_root = Path(repository_path).expanduser()

        if not requested_root.exists():
            raise FileNotFoundError(f"Repository path does not exist: {requested_root}")

        if not requested_root.is_dir():
            raise NotADirectoryError(
                f"Repository path is not a directory: {requested_root}"
            )

        root = requested_root.resolve(strict=True)
        scanned_files: list[ScannedFile] = []
        issues: list[ScanIssue] = []

        def record_walk_error(error: OSError) -> None:
            error_path = error.filename or str(root)
            issues.append(
                ScanIssue(
                    path=self._relative_path(root, Path(error_path)),
                    reason="directory_access_error",
                )
            )

        for current_directory, directory_names, filenames in os.walk(
            root,
            topdown=True,
            followlinks=self.config.follow_symlinks,
            onerror=record_walk_error,
        ):
            current_path = Path(current_directory)

            directory_names[:] = sorted(
                directory_name
                for directory_name in directory_names
                if self._should_visit_directory(
                    root,
                    current_path / directory_name,
                )
            )

            for filename in sorted(filenames):
                file_path = current_path / filename

                if self._is_ignored(root, file_path):
                    continue

                if file_path.is_symlink() and not self.config.follow_symlinks:
                    continue

                language = LANGUAGE_EXTENSIONS.get(file_path.suffix.lower())

                if language is None:
                    continue

                scanned_file = self._inspect_file(
                    root,
                    file_path,
                    language,
                    issues,
                )

                if scanned_file is not None:
                    scanned_files.append(scanned_file)

        scanned_files.sort(key=lambda item: item.path)
        issues.sort(key=lambda item: (item.path, item.reason))

        return ScanResult(
            root_path=str(root),
            files=tuple(scanned_files),
            issues=tuple(issues),
        )

    def _should_visit_directory(
        self,
        root: Path,
        directory: Path,
    ) -> bool:
        if (
            directory.name in self.config.excluded_directories
            and directory.name != root.name
        ):
            return False

        if directory.is_symlink() and not self.config.follow_symlinks:
            return False

        return not self._is_ignored(root, directory, is_directory=True)

    def _is_ignored(
        self,
        root: Path,
        path: Path,
        *,
        is_directory: bool = False,
    ) -> bool:
        relative_path = self._relative_path(root, path)
        basename = path.name

        for raw_pattern in self.config.ignore_patterns:
            pattern = raw_pattern.strip().replace("\\", "/")

            if not pattern:
                continue

            directory_pattern = pattern.endswith("/")
            normalized_pattern = pattern.rstrip("/")

            if fnmatch.fnmatchcase(relative_path, normalized_pattern):
                return True

            if "/" not in normalized_pattern and fnmatch.fnmatchcase(
                basename, normalized_pattern
            ):
                return True

            if directory_pattern and is_directory:
                if relative_path == normalized_pattern:
                    return True

        return False

    def _inspect_file(
        self,
        root: Path,
        file_path: Path,
        language: str,
        issues: list[ScanIssue],
    ) -> ScannedFile | None:
        relative_path = self._relative_path(root, file_path)

        try:
            file_stat = file_path.stat()

            if not file_path.is_file():
                return None

            if file_stat.st_size > self.config.max_file_size_bytes:
                issues.append(
                    ScanIssue(
                        path=relative_path,
                        reason="file_too_large",
                    )
                )
                return None

            with file_path.open("rb") as source_file:
                content = source_file.read(self.config.max_file_size_bytes + 1)

            if len(content) > self.config.max_file_size_bytes:
                issues.append(
                    ScanIssue(
                        path=relative_path,
                        reason="file_too_large",
                    )
                )
                return None

        except OSError:
            issues.append(
                ScanIssue(
                    path=relative_path,
                    reason="file_access_error",
                )
            )
            return None

        if b"\x00" in content:
            issues.append(
                ScanIssue(
                    path=relative_path,
                    reason="binary_file",
                )
            )
            return None

        try:
            text_content = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            issues.append(
                ScanIssue(
                    path=relative_path,
                    reason="non_utf8_file",
                )
            )
            return None

        line_count = self._count_lines(text_content)

        return ScannedFile(
            path=relative_path,
            language=language,
            extension=file_path.suffix.lower(),
            size_bytes=len(content),
            line_count=line_count,
            content_hash=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def _count_lines(content: str) -> int:
        if not content:
            return 0

        newline_count = content.count("\n")

        if content.endswith("\n"):
            return newline_count

        return newline_count + 1

    @staticmethod
    def _relative_path(root: Path, path: Path) -> str:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            return PurePosixPath(path.name).as_posix()
