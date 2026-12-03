"""Deterministic repository-level dataset partitioning."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

from app.schemas.dataset import DatasetQuery, DatasetSplit


class DatasetSplitter:
    """Assign connected repositories to leakage-safe dataset partitions."""

    def __init__(
        self,
        training_ratio: float = 0.8,
        validation_ratio: float = 0.1,
        testing_ratio: float = 0.1,
        seed: int = 42,
    ) -> None:
        ratios = (training_ratio, validation_ratio, testing_ratio)

        for ratio in ratios:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
                raise TypeError("Split ratios must be numeric")
            if ratio <= 0:
                raise ValueError("Split ratios must be greater than zero")

        if abs(sum(ratios) - 1.0) > 1e-9:
            raise ValueError("Split ratios must sum to 1.0")

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        self.ratios = {
            DatasetSplit.TRAINING: float(training_ratio),
            DatasetSplit.VALIDATION: float(validation_ratio),
            DatasetSplit.TESTING: float(testing_ratio),
        }
        self.seed = seed

    def split_repositories(
        self,
        queries: Iterable[DatasetQuery],
        *,
        repository_ids: Mapping[str, str],
        query_repository_ids: Mapping[str, str],
    ) -> dict[str, DatasetSplit]:
        """Assign repositories before positive examples are constructed.

        repository_ids maps chunk IDs to code repositories.
        query_repository_ids maps query IDs to query-source repositories.

        Repositories connected by a query-to-code pair are kept together.
        """

        if not isinstance(repository_ids, Mapping):
            raise TypeError("repository_ids must be a mapping")
        if not isinstance(query_repository_ids, Mapping):
            raise TypeError("query_repository_ids must be a mapping")

        query_list = list(queries)
        seen_query_ids: set[str] = set()

        for query in query_list:
            if not isinstance(query, DatasetQuery):
                raise TypeError("queries must contain DatasetQuery values")
            if query.query_id in seen_query_ids:
                raise ValueError(f"Duplicate query ID: {query.query_id}")
            seen_query_ids.add(query.query_id)

        parent: dict[str, str] = {}
        rank: dict[str, int] = {}

        def add(repository_id: str) -> None:
            if not isinstance(repository_id, str) or not repository_id.strip():
                raise ValueError("Repository IDs must be non-empty strings")
            if repository_id not in parent:
                parent[repository_id] = repository_id
                rank[repository_id] = 0

        def find(repository_id: str) -> str:
            if parent[repository_id] != repository_id:
                parent[repository_id] = find(parent[repository_id])
            return parent[repository_id]

        def union(first: str, second: str) -> None:
            root_first = find(first)
            root_second = find(second)

            if root_first == root_second:
                return

            if rank[root_first] < rank[root_second]:
                root_first, root_second = root_second, root_first

            parent[root_second] = root_first

            if rank[root_first] == rank[root_second]:
                rank[root_first] += 1

        # Include all supplied repository metadata, even if some records
        # are not linked to a query in this particular batch.
        for repository_id in repository_ids.values():
            add(repository_id)

        for repository_id in query_repository_ids.values():
            add(repository_id)

        for query in query_list:
            code_repository_id = repository_ids.get(query.chunk_id)

            # An unmatched query does not create a positive-pair connection.
            if code_repository_id is None:
                continue

            query_repository_id = query_repository_ids.get(query.query_id)

            if query_repository_id is None:
                raise ValueError(f"Missing repository ID for query: {query.query_id}")

            add(code_repository_id)
            add(query_repository_id)
            union(query_repository_id, code_repository_id)

        components: dict[str, list[str]] = {}

        for repository_id in sorted(parent):
            root = find(repository_id)
            components.setdefault(root, []).append(repository_id)

        groups = list(components.values())

        def group_key(group: list[str]) -> tuple[int, str]:
            identity = "\0".join(sorted(group))
            digest = hashlib.sha256(f"{self.seed}\0{identity}".encode()).hexdigest()
            return (-len(group), digest)

        groups.sort(key=group_key)

        total_repositories = len(parent)
        targets = {
            split: total_repositories * ratio for split, ratio in self.ratios.items()
        }
        counts = {split: 0 for split in self.ratios}
        assignments: dict[str, DatasetSplit] = {}

        for group in groups:
            # Choose the partition that minimizes the increase in total
            # squared deviation from the target repository counts.
            group_size = len(group)

            selected = min(
                self.ratios,
                key=lambda split, size=group_size: (
                    (counts[split] + size - targets[split]) ** 2
                    - (counts[split] - targets[split]) ** 2
                ),
            )

            for repository_id in group:
                assignments[repository_id] = selected

            counts[selected] += group_size

        return assignments

    @staticmethod
    def validate_no_repository_leakage(
        assignments: Mapping[str, DatasetSplit],
    ) -> None:
        """Validate that each repository has exactly one valid partition."""

        if not isinstance(assignments, Mapping):
            raise TypeError("assignments must be a mapping")

        for repository_id, split in assignments.items():
            if not isinstance(repository_id, str) or not repository_id.strip():
                raise ValueError("Repository IDs must be non-empty strings")
            if not isinstance(split, DatasetSplit):
                raise TypeError(f"Invalid partition for repository: {repository_id}")
