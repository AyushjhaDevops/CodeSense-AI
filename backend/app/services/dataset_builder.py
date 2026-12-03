"""Build deterministic positive query-code dataset examples."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping

from app.schemas.code_chunk import CodeChunk
from app.schemas.dataset import (
    DatasetBuildResult,
    DatasetExample,
    DatasetQuery,
    DatasetSplit,
)
from app.services.dataset_splitter import DatasetSplitter


class DatasetBuilder:
    """Construct positive query-code examples from human annotations."""

    def build_positive_examples(
        self,
        queries: Iterable[DatasetQuery],
        chunks: Iterable[CodeChunk],
        *,
        repository_ids: Mapping[str, str],
        query_repository_ids: Mapping[str, str],
        repository_splits: Mapping[str, DatasetSplit],
        source_dataset: str,
        source_license: str,
    ) -> DatasetBuildResult:
        """Build positive examples using precomputed repository partitions.

        repository_ids maps chunk IDs to code repositories.
        query_repository_ids maps query IDs to query-source repositories.
        repository_splits maps repository IDs to their assigned partitions.

        Both repositories associated with a positive pair must belong to
        the same partition. Repository assignments must be computed before
        this method is called.
        """

        DatasetSplitter.validate_no_repository_leakage(repository_splits)

        if not isinstance(source_dataset, str) or not source_dataset.strip():
            raise ValueError("source_dataset must not be empty")

        if not isinstance(source_license, str) or not source_license.strip():
            raise ValueError("source_license must not be empty")

        chunk_by_id: dict[str, CodeChunk] = {}

        for chunk in chunks:
            if not isinstance(chunk, CodeChunk):
                raise TypeError("chunks must contain only CodeChunk values")

            if chunk.chunk_id in chunk_by_id:
                raise ValueError(f"Duplicate chunk ID: {chunk.chunk_id}")

            chunk_by_id[chunk.chunk_id] = chunk

        query_list = list(queries)
        seen_query_ids: set[str] = set()

        for query in query_list:
            if not isinstance(query, DatasetQuery):
                raise TypeError("queries must contain only DatasetQuery values")

            if query.query_id in seen_query_ids:
                raise ValueError(f"Duplicate query ID: {query.query_id}")

            seen_query_ids.add(query.query_id)

        examples: list[DatasetExample] = []
        unmatched_queries: list[DatasetQuery] = []

        for query in sorted(query_list, key=lambda item: item.query_id):
            chunk = chunk_by_id.get(query.chunk_id)

            if chunk is None:
                unmatched_queries.append(query)
                continue

            code_repository_id = repository_ids.get(chunk.chunk_id)

            if (
                not isinstance(code_repository_id, str)
                or not code_repository_id.strip()
            ):
                raise ValueError(f"Missing repository ID for chunk: {chunk.chunk_id}")

            query_repository_id = query_repository_ids.get(query.query_id)

            if (
                not isinstance(query_repository_id, str)
                or not query_repository_id.strip()
            ):
                raise ValueError(f"Missing repository ID for query: {query.query_id}")

            code_split = repository_splits.get(code_repository_id)
            if code_split is None:
                raise ValueError(
                    f"Missing split assignment for code repository: "
                    f"{code_repository_id}"
                )

            query_split = repository_splits.get(query_repository_id)
            if query_split is None:
                raise ValueError(
                    f"Missing split assignment for query repository: "
                    f"{query_repository_id}"
                )

            if code_split is not query_split:
                raise ValueError(
                    "Repository split leakage detected for query "
                    f"{query.query_id}: query repository "
                    f"{query_repository_id} is assigned to "
                    f"{query_split.value}, but code repository "
                    f"{code_repository_id} is assigned to {code_split.value}"
                )

            example_id = self._stable_example_id(
                query_id=query.query_id,
                chunk_id=chunk.chunk_id,
                split=code_split,
                source_dataset=source_dataset,
            )

            examples.append(
                DatasetExample(
                    example_id=example_id,
                    query_id=query.query_id,
                    query_text=query.query_text,
                    code_text=chunk.content,
                    language=chunk.language,
                    query_repository_id=query_repository_id,
                    code_repository_id=code_repository_id,
                    file_path=chunk.file_path,
                    source_dataset=source_dataset,
                    source_license=source_license,
                    split=code_split,
                    positive_pair_identifier=query.query_id,
                    chunk_id=chunk.chunk_id,
                    relevance=1,
                )
            )

        return DatasetBuildResult(
            examples=tuple(examples),
            unmatched_queries=tuple(unmatched_queries),
        )

    @staticmethod
    def _stable_example_id(
        *,
        query_id: str,
        chunk_id: str,
        split: DatasetSplit,
        source_dataset: str,
    ) -> str:
        """Return a deterministic ID for a query-code pair."""

        payload = json.dumps(
            {
                "query_id": query_id,
                "chunk_id": chunk_id,
                "split": split.value,
                "source_dataset": source_dataset,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

        return f"example-{digest}"
