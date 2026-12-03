"""Validate dataset quality, provenance, and partition integrity."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from app.schemas.dataset import DatasetExample, DatasetSplit, DatasetStatistics


class DatasetValidator:
    """Validate query-code examples before training or evaluation."""

    @staticmethod
    def validate(
        examples: Iterable[DatasetExample],
        *,
        expected_split: DatasetSplit | None = None,
    ) -> DatasetStatistics:
        """Validate a dataset and return its summary statistics.

        Checks:
        - Example IDs and query/chunk pairs are unique.
        - Query metadata is consistent across its examples.
        - Chunk metadata and provenance are consistent.
        - Each repository belongs to exactly one partition.
        - Query and code repositories match the example partition.
        - Positive and negative examples use consistent pair metadata.
        - Every negative pair has at least one positive example.
        - An optional expected partition is respected.

        Lexical similarity is deliberately not treated as proof of
        semantic correctness or incorrectness.
        """

        if expected_split is not None and not isinstance(expected_split, DatasetSplit):
            raise TypeError("expected_split must be a DatasetSplit value")

        records = tuple(examples)

        for example in records:
            if not isinstance(example, DatasetExample):
                raise TypeError("examples must contain only DatasetExample values")

        seen_example_ids: set[str] = set()
        seen_query_chunks: set[tuple[str, str]] = set()

        repository_splits: dict[str, DatasetSplit] = {}
        query_metadata: dict[str, tuple[str, str, DatasetSplit, str]] = {}
        chunk_metadata: dict[str, tuple[str, ...]] = {}

        pair_examples: dict[str, list[DatasetExample]] = defaultdict(list)

        for example in records:
            if example.example_id in seen_example_ids:
                raise ValueError(f"Duplicate example ID: {example.example_id}")
            seen_example_ids.add(example.example_id)

            query_chunk = (example.query_id, example.chunk_id)
            if query_chunk in seen_query_chunks:
                raise ValueError(
                    "Duplicate query/chunk pair: "
                    f"query={example.query_id}, chunk={example.chunk_id}"
                )
            seen_query_chunks.add(query_chunk)

            if expected_split is not None and example.split is not expected_split:
                raise ValueError(
                    f"Example {example.example_id!r} belongs to "
                    f"{example.split.value!r}, expected {expected_split.value!r}"
                )

            DatasetValidator._register_repository(
                repository_splits,
                example.query_repository_id,
                example.split,
            )
            DatasetValidator._register_repository(
                repository_splits,
                example.code_repository_id,
                example.split,
            )

            current_query_metadata = (
                example.query_text,
                example.query_repository_id,
                example.split,
                example.positive_pair_identifier,
            )

            previous_query_metadata = query_metadata.get(example.query_id)

            if (
                previous_query_metadata is not None
                and previous_query_metadata != current_query_metadata
            ):
                raise ValueError(
                    f"Inconsistent query metadata for query {example.query_id}"
                )

            query_metadata[example.query_id] = current_query_metadata

            current_chunk_metadata = (
                example.code_text,
                example.language,
                example.code_repository_id,
                example.file_path,
                example.source_dataset,
                example.source_license,
                example.split.value,
            )

            previous_chunk_metadata = chunk_metadata.get(example.chunk_id)

            if (
                previous_chunk_metadata is not None
                and previous_chunk_metadata != current_chunk_metadata
            ):
                raise ValueError(
                    f"Inconsistent code provenance for chunk {example.chunk_id}"
                )

            chunk_metadata[example.chunk_id] = current_chunk_metadata

            pair_examples[example.positive_pair_identifier].append(example)

        for pair_identifier, group in pair_examples.items():
            DatasetValidator._validate_pair_group(pair_identifier, group)

        language_counts: dict[str, int] = defaultdict(int)
        positive_count = 0
        negative_count = 0

        for example in records:
            language_counts[example.language] += 1

            if example.relevance == 1:
                positive_count += 1
            else:
                negative_count += 1

        return DatasetStatistics(
            total_examples=len(records),
            positive_examples=positive_count,
            negative_examples=negative_count,
            repository_count=len(repository_splits),
            language_counts=tuple(sorted(language_counts.items())),
        )

    @staticmethod
    def _register_repository(
        assignments: dict[str, DatasetSplit],
        repository_id: str,
        split: DatasetSplit,
    ) -> None:
        """Ensure a repository never appears in multiple partitions."""

        previous_split = assignments.get(repository_id)

        if previous_split is not None and previous_split is not split:
            raise ValueError(
                f"Repository leakage detected for {repository_id}: "
                f"assigned to both {previous_split.value} and {split.value}"
            )

        assignments[repository_id] = split

    @staticmethod
    def _validate_pair_group(
        pair_identifier: str,
        examples: list[DatasetExample],
    ) -> None:
        """Validate positive and negative examples belonging to one query."""

        first = examples[0]

        for example in examples[1:]:
            if (
                example.query_id != first.query_id
                or example.query_text != first.query_text
                or example.query_repository_id != first.query_repository_id
                or example.split is not first.split
            ):
                raise ValueError(
                    f"Inconsistent query grouping for pair {pair_identifier}"
                )

        has_positive = any(example.relevance == 1 for example in examples)

        if not has_positive:
            raise ValueError(
                f"Negative pair group {pair_identifier} has no positive example"
            )
