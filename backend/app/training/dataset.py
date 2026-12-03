"""Validated dataset loading and query-group-aware training batches."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from app.schemas.dataset import DatasetExample, DatasetSplit
from app.services.dataset_serializer import DatasetSerializer
from app.services.dataset_validator import DatasetValidator
from app.tokenization.sequence import SequenceEncoder


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    """Tensor batch containing queries, unique code candidates, and labels."""

    query_ids: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    query_input_ids: torch.Tensor
    query_attention_mask: torch.Tensor
    code_input_ids: torch.Tensor
    code_attention_mask: torch.Tensor
    positive_mask: torch.Tensor
    candidate_mask: torch.Tensor

    def __post_init__(self) -> None:
        """Validate tensor dimensions and contrastive labels."""

        query_count = len(self.query_ids)
        code_count = len(self.chunk_ids)

        expected_query_shape = (
            query_count,
            self.query_input_ids.shape[1] if self.query_input_ids.ndim == 2 else -1,
        )
        expected_code_shape = (
            code_count,
            self.code_input_ids.shape[1] if self.code_input_ids.ndim == 2 else -1,
        )

        tensor_shapes = (
            ("query_input_ids", self.query_input_ids, expected_query_shape),
            ("query_attention_mask", self.query_attention_mask, expected_query_shape),
            ("code_input_ids", self.code_input_ids, expected_code_shape),
            ("code_attention_mask", self.code_attention_mask, expected_code_shape),
        )

        for name, tensor, expected in tensor_shapes:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")

            if tensor.ndim != 2 or tuple(tensor.shape) != expected:
                raise ValueError(f"{name} has an invalid shape")

        expected_mask_shape = (query_count, code_count)

        for name, mask in (
            ("positive_mask", self.positive_mask),
            ("candidate_mask", self.candidate_mask),
        ):
            if not isinstance(mask, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")

            if mask.dtype != torch.bool:
                raise TypeError(f"{name} must have boolean dtype")

            if tuple(mask.shape) != expected_mask_shape:
                raise ValueError(f"{name} must have shape {expected_mask_shape}")

        if query_count == 0 or code_count == 0:
            raise ValueError("A training batch must contain queries and code")

        if torch.any(self.positive_mask & ~self.candidate_mask):
            raise ValueError("Positive pairs must be eligible candidates")

        if torch.any(self.positive_mask.sum(dim=1) == 0):
            raise ValueError("Every query must have at least one positive")

        if torch.any(self.candidate_mask.sum(dim=1) == 0):
            raise ValueError("Every query must have at least one candidate")


class TrainingDataset:
    """Load a validated partition and produce contrastive training batches.

    Only training and validation partitions are supported. Testing data is
    intentionally excluded from this training pipeline.

    Each batch contains complete query groups. Code chunks are deduplicated
    across those groups, while positive and candidate masks retain the
    explicit annotations for each individual query.
    """

    def __init__(
        self,
        examples: Iterable[DatasetExample],
        sequence_encoder: SequenceEncoder,
        *,
        split: DatasetSplit,
        max_sequence_length: int = 512,
    ) -> None:
        if split not in (DatasetSplit.TRAINING, DatasetSplit.VALIDATION):
            raise ValueError("TrainingDataset only supports training and validation")

        if not isinstance(sequence_encoder, SequenceEncoder):
            raise TypeError("sequence_encoder must be a SequenceEncoder")

        if (
            isinstance(max_sequence_length, bool)
            or not isinstance(max_sequence_length, int)
            or max_sequence_length < 1
        ):
            raise ValueError("max_sequence_length must be a positive integer")

        records = tuple(examples)

        if not records:
            raise ValueError("Dataset partition must not be empty")

        DatasetValidator.validate(records, expected_split=split)

        self.examples = records
        self.sequence_encoder = sequence_encoder
        self.split = split
        self.max_sequence_length = max_sequence_length

        query_groups: dict[str, list[DatasetExample]] = defaultdict(list)

        for example in records:
            query_groups[example.query_id].append(example)

        self._query_groups = {
            query_id: tuple(sorted(group, key=lambda example: example.chunk_id))
            for query_id, group in sorted(query_groups.items())
        }

    @classmethod
    def from_directory(
        cls,
        dataset_root: str | Path,
        sequence_encoder: SequenceEncoder,
        *,
        split: DatasetSplit,
        max_sequence_length: int = 512,
    ) -> TrainingDataset:
        """Load a validated JSONL partition from its dataset directory."""

        if split not in (DatasetSplit.TRAINING, DatasetSplit.VALIDATION):
            raise ValueError("Testing data cannot be loaded into TrainingDataset")

        examples = DatasetSerializer.load_split(dataset_root, split)

        return cls(
            examples,
            sequence_encoder,
            split=split,
            max_sequence_length=max_sequence_length,
        )

    @property
    def query_count(self) -> int:
        """Return the number of unique queries."""

        return len(self._query_groups)

    @property
    def example_count(self) -> int:
        """Return the number of annotated query-code pairs."""

        return len(self.examples)

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = 42,
        drop_last: bool = False,
    ) -> Iterator[TrainingBatch]:
        """Yield batches containing complete query groups."""

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")

        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a boolean")

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")

        if not isinstance(drop_last, bool):
            raise TypeError("drop_last must be a boolean")

        query_ids = list(self._query_groups)

        if shuffle:
            random.Random(seed).shuffle(query_ids)

        for start in range(0, len(query_ids), batch_size):
            selected_queries = query_ids[start : start + batch_size]

            if drop_last and len(selected_queries) < batch_size:
                break

            yield self._build_batch(selected_queries)

    def _build_batch(self, query_ids: list[str]) -> TrainingBatch:
        """Encode query groups and construct explicit relevance masks."""

        query_texts: list[str] = []
        candidate_by_id: dict[str, DatasetExample] = {}

        for query_id in query_ids:
            group = self._query_groups[query_id]
            query_texts.append(group[0].query_text)

            for example in group:
                existing = candidate_by_id.get(example.chunk_id)

                if existing is not None:
                    self._validate_same_candidate(existing, example)
                else:
                    candidate_by_id[example.chunk_id] = example

        chunk_ids = sorted(candidate_by_id)

        query_encodings = self.sequence_encoder.encode_batch(
            [("text", query_text) for query_text in query_texts],
            max_length=self.max_sequence_length,
            padding=True,
        )

        code_encodings = self.sequence_encoder.encode_batch(
            [
                (
                    candidate_by_id[chunk_id].language,
                    candidate_by_id[chunk_id].code_text,
                )
                for chunk_id in chunk_ids
            ],
            max_length=self.max_sequence_length,
            padding=True,
        )

        query_input_ids = torch.tensor(
            [encoding.input_ids for encoding in query_encodings],
            dtype=torch.long,
        )
        query_attention_mask = torch.tensor(
            [encoding.attention_mask for encoding in query_encodings],
            dtype=torch.long,
        )

        code_input_ids = torch.tensor(
            [encoding.input_ids for encoding in code_encodings],
            dtype=torch.long,
        )
        code_attention_mask = torch.tensor(
            [encoding.attention_mask for encoding in code_encodings],
            dtype=torch.long,
        )

        candidate_indices = {
            chunk_id: index for index, chunk_id in enumerate(chunk_ids)
        }

        positive_mask = torch.zeros(
            (len(query_ids), len(chunk_ids)),
            dtype=torch.bool,
        )
        candidate_mask = torch.zeros_like(positive_mask)

        for query_index, query_id in enumerate(query_ids):
            for example in self._query_groups[query_id]:
                candidate_index = candidate_indices[example.chunk_id]

                candidate_mask[query_index, candidate_index] = True

                if example.relevance == 1:
                    positive_mask[query_index, candidate_index] = True

        return TrainingBatch(
            query_ids=tuple(query_ids),
            chunk_ids=tuple(chunk_ids),
            query_input_ids=query_input_ids,
            query_attention_mask=query_attention_mask,
            code_input_ids=code_input_ids,
            code_attention_mask=code_attention_mask,
            positive_mask=positive_mask,
            candidate_mask=candidate_mask,
        )

    @staticmethod
    def _validate_same_candidate(
        first: DatasetExample,
        second: DatasetExample,
    ) -> None:
        """Ensure a shared chunk ID has identical code and provenance."""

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
