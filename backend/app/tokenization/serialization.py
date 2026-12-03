"""Versioned JSON persistence for trained CodeSense AI tokenizers."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from app.tokenization.bpe import BytePairEncoder, MergeRule
from app.tokenization.tokenizer import Tokenizer
from app.tokenization.vocabulary import Vocabulary

FORMAT_NAME = "codesense-ai-tokenizer"
FORMAT_VERSION = 1


class TokenizerSerializationError(ValueError):
    """Raised when tokenizer serialization data is invalid or incompatible."""


def tokenizer_to_dict(tokenizer: Tokenizer) -> dict[str, Any]:
    """Convert a trained tokenizer into a versioned JSON-compatible dictionary."""
    if not isinstance(tokenizer, Tokenizer):
        raise TypeError("tokenizer must be a Tokenizer instance")

    if not tokenizer.is_trained:
        raise RuntimeError("Tokenizer must be trained before serialization")

    return {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "vocabulary": tokenizer.vocabulary.to_dict(),
        "bpe": {
            "trained": tokenizer.bpe.is_trained,
            "merges": [
                {
                    "left": rule.left.hex(),
                    "right": rule.right.hex(),
                }
                for rule in tokenizer.bpe.merges
            ],
        },
    }


def tokenizer_from_dict(data: dict[str, Any]) -> Tokenizer:
    """Restore a trained tokenizer without retraining or changing token IDs."""
    if not isinstance(data, dict):
        raise TypeError("Tokenizer data must be a dictionary")

    if data.get("format") != FORMAT_NAME:
        raise TokenizerSerializationError("Invalid tokenizer format identifier")

    version = data.get("version")

    if isinstance(version, bool) or not isinstance(version, int):
        raise TokenizerSerializationError("Tokenizer version must be an integer")

    if version != FORMAT_VERSION:
        raise TokenizerSerializationError(
            f"Unsupported tokenizer format version: {version}"
        )

    vocabulary_data = data.get("vocabulary")
    bpe_data = data.get("bpe")

    try:
        vocabulary = Vocabulary.from_dict(vocabulary_data)

        if not isinstance(bpe_data, dict):
            raise TokenizerSerializationError("BPE data must be a dictionary")

        if bpe_data.get("trained") is not True:
            raise TokenizerSerializationError("Serialized BPE must be trained")

        merge_data = bpe_data.get("merges")

        if not isinstance(merge_data, list):
            raise TokenizerSerializationError("BPE merges must be a list")

        merges: list[MergeRule] = []

        for item in merge_data:
            if not isinstance(item, dict):
                raise TokenizerSerializationError(
                    "Every BPE merge must be a dictionary"
                )

            left = item.get("left")
            right = item.get("right")

            if not isinstance(left, str) or not isinstance(right, str):
                raise TokenizerSerializationError(
                    "BPE merge components must be hexadecimal strings"
                )

            try:
                left_bytes = bytes.fromhex(left)
                right_bytes = bytes.fromhex(right)
            except ValueError as exc:
                raise TokenizerSerializationError(
                    "BPE merge contains invalid hexadecimal data"
                ) from exc

            if not left_bytes or not right_bytes:
                raise TokenizerSerializationError(
                    "BPE merge components cannot be empty"
                )

            merges.append(MergeRule(left_bytes, right_bytes))

        _validate_merge_rules(merges, vocabulary)

        encoder = BytePairEncoder()
        encoder._merges = tuple(merges)
        encoder._trained = True

        tokenizer = Tokenizer()
        tokenizer.bpe = encoder
        tokenizer._vocabulary = vocabulary
        tokenizer._trained = True

        return tokenizer

    except TokenizerSerializationError:
        raise
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise TokenizerSerializationError(
            f"Invalid tokenizer serialization data: {exc}"
        ) from exc


def _validate_merge_rules(
    merges: list[MergeRule],
    vocabulary: Vocabulary,
) -> None:
    """Validate merge rules and their relationship to the vocabulary."""
    available = {bytes((value,)) for value in range(256)}

    for rule in merges:
        if rule.left not in available:
            raise TokenizerSerializationError(
                "BPE merge left component was not available at that merge step"
            )

        if rule.right not in available:
            raise TokenizerSerializationError(
                "BPE merge right component was not available at that merge step"
            )

        if rule.merged in available:
            raise TokenizerSerializationError("Duplicate BPE merge result")

        available.add(rule.merged)

    for token in vocabulary.id_to_token[260:]:
        try:
            piece = vocabulary.byte_value(vocabulary.token_id(token))
        except (TypeError, ValueError, IndexError) as exc:
            raise TokenizerSerializationError(
                "Vocabulary contains an invalid learned byte token"
            ) from exc

        if piece not in available:
            raise TokenizerSerializationError(
                "Vocabulary contains a token not produced by BPE merges"
            )


def save_tokenizer(tokenizer: Tokenizer, path: str | Path) -> Path:
    """Atomically save a trained tokenizer as JSON."""
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or Path")

    destination = Path(path)

    if destination.exists() and destination.is_dir():
        raise IsADirectoryError(destination)

    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)

    data = tokenizer_to_dict(tokenizer)

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            json.dump(
                data,
                temporary_file,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, destination)
        temporary_path = None

        return destination

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a tokenizer from a versioned JSON artifact."""
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or Path")

    source = Path(path)

    try:
        with source.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise TokenizerSerializationError(
            f"Tokenizer file contains invalid JSON: {exc}"
        ) from exc

    return tokenizer_from_dict(data)
