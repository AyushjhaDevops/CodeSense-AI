"""Deterministic JSONL persistence for CodeSense AI datasets."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import fields
from pathlib import Path
from typing import Any

from app.schemas.dataset import DatasetExample, DatasetSplit


class DatasetSerializer:
    """Serialize and load validated dataset examples as JSONL."""

    _FIELD_NAMES = frozenset(field.name for field in fields(DatasetExample))

    @classmethod
    def serialize_example(cls, example: DatasetExample) -> str:
        """Convert one validated example into deterministic JSON."""

        if not isinstance(example, DatasetExample):
            raise TypeError("example must be a DatasetExample")

        payload = {
            field.name: (
                getattr(example, field.name).value
                if field.name == "split"
                else getattr(example, field.name)
            )
            for field in fields(DatasetExample)
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @classmethod
    def deserialize_example(cls, line: str) -> DatasetExample:
        """Reconstruct and validate one example from a JSON object."""

        if not isinstance(line, str):
            raise TypeError("line must be a string")

        try:
            payload: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid dataset JSON") from exc

        if not isinstance(payload, dict):
            raise ValueError("Each dataset JSONL record must be an object")

        actual_fields = set(payload)
        missing_fields = cls._FIELD_NAMES - actual_fields
        extra_fields = actual_fields - cls._FIELD_NAMES

        if missing_fields:
            raise ValueError(
                f"Dataset record is missing fields: {sorted(missing_fields)}"
            )

        if extra_fields:
            raise ValueError(
                f"Dataset record contains unexpected fields: {sorted(extra_fields)}"
            )

        if not isinstance(payload["split"], str):
            raise ValueError("Dataset split must be a string")

        try:
            payload["split"] = DatasetSplit(payload["split"])
        except ValueError as exc:
            raise ValueError(f"Unsupported dataset split: {payload['split']}") from exc

        try:
            return DatasetExample(**payload)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid dataset record: {exc}") from exc

    @classmethod
    def dumps(cls, examples: Iterable[DatasetExample]) -> str:
        """Serialize examples as newline-delimited JSON."""

        lines = [cls.serialize_example(example) for example in examples]

        if not lines:
            return ""

        return "\n".join(lines) + "\n"

    @classmethod
    def loads(cls, content: str) -> tuple[DatasetExample, ...]:
        """Load and validate examples from JSONL content."""

        if not isinstance(content, str):
            raise TypeError("content must be a string")

        examples: list[DatasetExample] = []

        for line_number, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL record at line {line_number}")

            try:
                examples.append(cls.deserialize_example(line))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid dataset record at line {line_number}: {exc}"
                ) from exc

        return tuple(examples)

    @classmethod
    def split_file_path(
        cls,
        dataset_root: str | Path,
        split: DatasetSplit,
    ) -> Path:
        """Return the canonical JSONL path for a dataset partition."""

        if not isinstance(split, DatasetSplit):
            raise TypeError("split must be a DatasetSplit value")

        return Path(dataset_root) / split.value / "examples.jsonl"

    @classmethod
    def save_split(
        cls,
        dataset_root: str | Path,
        split: DatasetSplit,
        examples: Iterable[DatasetExample],
    ) -> Path:
        """Validate and atomically save one dataset partition."""

        if not isinstance(split, DatasetSplit):
            raise TypeError("split must be a DatasetSplit value")

        records = tuple(examples)

        for example in records:
            if not isinstance(example, DatasetExample):
                raise TypeError("examples must contain only DatasetExample values")

            if example.split != split:
                raise ValueError(
                    f"Example {example.example_id!r} belongs to "
                    f"{example.split.value!r}, not {split.value!r}"
                )

        destination = cls.split_file_path(dataset_root, split)
        cls.save(destination, records)

        return destination

    @classmethod
    def load_split(
        cls,
        dataset_root: str | Path,
        split: DatasetSplit,
    ) -> tuple[DatasetExample, ...]:
        """Load a partition and verify every record's split assignment."""

        source = cls.split_file_path(dataset_root, split)
        examples = cls.load(source)

        for example in examples:
            if example.split != split:
                raise ValueError(
                    f"Dataset file for {split.value!r} contains example "
                    f"{example.example_id!r} assigned to {example.split.value!r}"
                )

        return examples

    @classmethod
    def save(
        cls,
        path: str | Path,
        examples: Iterable[DatasetExample],
    ) -> None:
        """Atomically save a JSONL dataset."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        content = cls.dumps(examples)
        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, destination)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> tuple[DatasetExample, ...]:
        """Load a JSONL dataset from disk."""

        source = Path(path)

        with source.open("r", encoding="utf-8") as dataset_file:
            return cls.loads(dataset_file.read())
