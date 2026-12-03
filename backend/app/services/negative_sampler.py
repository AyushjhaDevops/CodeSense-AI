"""Generate deterministic, partition-safe negative dataset examples."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable

from app.schemas.dataset import DatasetExample


class NegativeSampler:
    """Generate negative candidates without crossing dataset partitions."""

    def __init__(self, seed: int = 42) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        self.seed = seed

    def sample(
        self,
        positive_examples: Iterable[DatasetExample],
        *,
        random_per_query: int = 1,
        same_language_per_query: int = 1,
        cross_language_per_query: int = 1,
        lexical_per_query: int = 1,
    ) -> tuple[DatasetExample, ...]:
        """Generate negative examples from known positive examples.

        Candidate code is drawn only from the same partition as the query.
        All known positive chunks for a query are excluded.

        Lexical similarity is based on token overlap between the natural
        language query and candidate code. Generated negatives should be
        reviewed before being treated as confirmed semantic negatives.
        """

        quotas = {
            "random": random_per_query,
            "same_language": same_language_per_query,
            "cross_language": cross_language_per_query,
            "lexical": lexical_per_query,
        }

        for category, count in quotas.items():
            if isinstance(count, bool) or not isinstance(count, int):
                raise TypeError(f"{category}_per_query must be an integer")
            if count < 0:
                raise ValueError(f"{category}_per_query must not be negative")

        examples = list(positive_examples)

        for example in examples:
            if not isinstance(example, DatasetExample):
                raise TypeError(
                    "positive_examples must contain only DatasetExample values"
                )
            if example.relevance != 1:
                raise ValueError("NegativeSampler accepts positive examples only")

        if not examples or not any(quotas.values()):
            return ()

        queries: dict[str, list[DatasetExample]] = defaultdict(list)
        candidates: dict[str, DatasetExample] = {}

        for example in examples:
            queries[example.query_id].append(example)

            existing = candidates.get(example.chunk_id)
            if existing is not None:
                self._validate_same_candidate(existing, example)
            else:
                candidates[example.chunk_id] = example

        generated: list[DatasetExample] = []

        for query_id in sorted(queries):
            query_examples = sorted(
                queries[query_id],
                key=lambda item: item.chunk_id,
            )
            representative = query_examples[0]

            self._validate_query_group(query_examples)

            positive_chunk_ids = {example.chunk_id for example in query_examples}
            positive_languages = {example.language for example in query_examples}

            available = [
                candidate
                for candidate in candidates.values()
                if candidate.split is representative.split
                and candidate.chunk_id not in positive_chunk_ids
            ]

            selected_ids: set[str] = set()

            # Select more informative hard negatives before random negatives
            # so the random pool does not consume their candidate chunks.
            lexical_candidates = [
                candidate
                for candidate in available
                if self._lexical_similarity(
                    representative.query_text,
                    candidate.code_text,
                )
                > 0
            ]
            lexical_candidates.sort(
                key=lambda candidate: (
                    -self._lexical_similarity(
                        representative.query_text,
                        candidate.code_text,
                    ),
                    self._candidate_key(query_id, "lexical", candidate.chunk_id),
                )
            )

            same_language_candidates = [
                candidate
                for candidate in available
                if candidate.language in positive_languages
            ]
            same_language_candidates.sort(
                key=lambda candidate: self._candidate_key(
                    query_id, "same_language", candidate.chunk_id
                )
            )

            cross_language_candidates = [
                candidate
                for candidate in available
                if candidate.language not in positive_languages
            ]
            cross_language_candidates.sort(
                key=lambda candidate: self._candidate_key(
                    query_id, "cross_language", candidate.chunk_id
                )
            )

            random_candidates = sorted(
                available,
                key=lambda candidate: self._candidate_key(
                    query_id, "random", candidate.chunk_id
                ),
            )

            categories = (
                ("lexical", lexical_candidates),
                ("same_language", same_language_candidates),
                ("cross_language", cross_language_candidates),
                ("random", random_candidates),
            )

            for category, pool in categories:
                quota = quotas[category]
                selected = 0

                for candidate in pool:
                    if selected >= quota:
                        break

                    if candidate.chunk_id in selected_ids:
                        continue

                    generated.append(
                        self._make_negative(
                            representative,
                            candidate,
                        )
                    )
                    selected_ids.add(candidate.chunk_id)
                    selected += 1

        return tuple(generated)

    def _candidate_key(
        self,
        query_id: str,
        category: str,
        chunk_id: str,
    ) -> str:
        """Return a deterministic pseudo-random ordering key."""

        payload = f"{self.seed}\0{query_id}\0{category}\0{chunk_id}"
        return hashlib.sha256(payload.encode()).hexdigest()

    @staticmethod
    def _lexical_similarity(query_text: str, code_text: str) -> float:
        """Calculate Jaccard overlap using identifier-aware code tokens."""

        def extract_tokens(text: str) -> set[str]:
            # Separate camelCase and PascalCase boundaries before splitting
            # identifiers such as authenticate_user_password.
            normalized = re.sub(r"([a-z0-9])([A-Z])", r"\\1 \\2", text)
            identifiers = re.findall(
                r"[a-zA-Z_][a-zA-Z0-9_]*|\\d+",
                normalized,
            )

            return {
                part.casefold()
                for identifier in identifiers
                for part in identifier.split("_")
                if part
            }

        query_tokens = extract_tokens(query_text)
        code_tokens = extract_tokens(code_text)

        if not query_tokens or not code_tokens:
            return 0.0

        intersection = query_tokens & code_tokens
        union = query_tokens | code_tokens

        return len(intersection) / len(union)

    @staticmethod
    def _validate_query_group(
        examples: list[DatasetExample],
    ) -> None:
        """Ensure examples belonging to one query have consistent metadata."""

        first = examples[0]

        for example in examples[1:]:
            if (
                example.query_text != first.query_text
                or example.query_repository_id != first.query_repository_id
                or example.split is not first.split
                or example.positive_pair_identifier != first.positive_pair_identifier
            ):
                raise ValueError(
                    f"Inconsistent positive-example metadata for query {first.query_id}"
                )

    @staticmethod
    def _validate_same_candidate(
        first: DatasetExample,
        second: DatasetExample,
    ) -> None:
        """Ensure repeated chunk IDs describe the same candidate code."""

        fields = (
            "code_text",
            "language",
            "code_repository_id",
            "file_path",
            "source_dataset",
            "source_license",
            "split",
        )

        for field in fields:
            if getattr(first, field) != getattr(second, field):
                raise ValueError(
                    f"Inconsistent candidate metadata for chunk "
                    f"{first.chunk_id}: {field}"
                )

    @staticmethod
    def _make_negative(
        query_example: DatasetExample,
        candidate: DatasetExample,
    ) -> DatasetExample:
        """Create a negative pair using query and candidate provenance."""

        payload = (
            f"{query_example.query_id}\0"
            f"{candidate.chunk_id}\0"
            f"{query_example.split.value}\0"
            f"{candidate.source_dataset}\0negative"
        )
        digest = hashlib.sha256(payload.encode()).hexdigest()

        return DatasetExample(
            example_id=f"negative-{digest}",
            query_id=query_example.query_id,
            query_text=query_example.query_text,
            code_text=candidate.code_text,
            language=candidate.language,
            query_repository_id=query_example.query_repository_id,
            code_repository_id=candidate.code_repository_id,
            file_path=candidate.file_path,
            source_dataset=candidate.source_dataset,
            source_license=candidate.source_license,
            split=query_example.split,
            positive_pair_identifier=query_example.positive_pair_identifier,
            chunk_id=candidate.chunk_id,
            relevance=0,
        )
