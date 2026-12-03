"""Immutable schemas for CodeSense AI dataset construction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar


class DatasetSplit(StrEnum):
    """Supported dataset partitions."""

    TRAINING = "training"
    VALIDATION = "validation"
    TESTING = "testing"


@dataclass(frozen=True, slots=True)
class DatasetExample:
    """One natural-language query and one candidate code chunk.

    A positive example has relevance=1. A negative example has relevance=0.

    The positive_pair_identifier connects positive and negative candidates
    belonging to the same query's training group.

    source_dataset and source_license describe the provenance and license
    of the candidate code source.
    """

    example_id: str
    query_id: str
    query_text: str
    code_text: str
    language: str
    query_repository_id: str
    code_repository_id: str
    file_path: str
    source_dataset: str
    source_license: str
    split: DatasetSplit
    positive_pair_identifier: str
    chunk_id: str
    relevance: int

    SUPPORTED_LANGUAGES: ClassVar[frozenset[str]] = frozenset(
        {
            "python",
            "javascript",
            "typescript",
            "java",
            "cpp",
        }
    )

    def __post_init__(self) -> None:
        """Validate required values and supported metadata."""

        string_fields = (
            "example_id",
            "query_id",
            "query_text",
            "code_text",
            "language",
            "query_repository_id",
            "code_repository_id",
            "file_path",
            "source_dataset",
            "source_license",
            "positive_pair_identifier",
            "chunk_id",
        )

        for field_name in string_fields:
            value = getattr(self, field_name)

            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")

            if not value.strip():
                raise ValueError(f"{field_name} must not be empty")

        if self.language not in self.SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {self.language}")

        if not isinstance(self.split, DatasetSplit):
            raise TypeError("split must be a DatasetSplit value")

        if not isinstance(self.relevance, int) or isinstance(self.relevance, bool):
            raise TypeError("relevance must be an integer")

        if self.relevance not in (0, 1):
            raise ValueError("relevance must be either 0 or 1")


@dataclass(frozen=True, slots=True)
class DatasetStatistics:
    """Summary statistics for a dataset partition."""

    total_examples: int
    positive_examples: int
    negative_examples: int
    repository_count: int
    language_counts: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        """Validate dataset summary consistency."""

        integer_fields = (
            "total_examples",
            "positive_examples",
            "negative_examples",
            "repository_count",
        )

        for field_name in integer_fields:
            value = getattr(self, field_name)

            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{field_name} must be an integer")

            if value < 0:
                raise ValueError(f"{field_name} must not be negative")

        if self.total_examples != (self.positive_examples + self.negative_examples):
            raise ValueError(
                "total_examples must equal positive_examples plus negative_examples"
            )

        if not isinstance(self.language_counts, tuple):
            raise TypeError("language_counts must be a tuple")

        for language, count in self.language_counts:
            if language not in DatasetExample.SUPPORTED_LANGUAGES:
                raise ValueError(f"Unsupported language: {language}")

            if not isinstance(count, int) or isinstance(count, bool):
                raise TypeError("Language counts must be integers")

            if count < 0:
                raise ValueError("Language counts must not be negative")


@dataclass(frozen=True, slots=True)
class DatasetQuery:
    """A human-authored query annotation linked to a code chunk."""

    query_id: str
    query_text: str
    chunk_id: str

    def __post_init__(self) -> None:
        """Validate the query annotation."""

        for field_name in ("query_id", "query_text", "chunk_id"):
            value = getattr(self, field_name)

            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")

            if not value.strip():
                raise ValueError(f"{field_name} must not be empty")


@dataclass(frozen=True, slots=True)
class DatasetBuildResult:
    """Positive examples and query annotations that could not be matched."""

    examples: tuple[DatasetExample, ...]
    unmatched_queries: tuple[DatasetQuery, ...]

    def __post_init__(self) -> None:
        """Validate result collections and their members."""

        if not isinstance(self.examples, tuple):
            raise TypeError("examples must be a tuple")

        if not isinstance(self.unmatched_queries, tuple):
            raise TypeError("unmatched_queries must be a tuple")

        if not all(isinstance(item, DatasetExample) for item in self.examples):
            raise TypeError("examples must contain only DatasetExample values")

        if not all(isinstance(item, DatasetQuery) for item in self.unmatched_queries):
            raise TypeError("unmatched_queries must contain only DatasetQuery values")
