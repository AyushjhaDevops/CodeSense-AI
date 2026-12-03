"""Deterministic vocabulary management for the custom tokenizer."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """Immutable token-to-ID vocabulary."""

    SPECIAL_TOKENS: ClassVar[tuple[str, ...]] = (
        "<PAD>",
        "<UNK>",
        "<BOS>",
        "<EOS>",
    )

    BYTE_TOKEN_PREFIX: ClassVar[str] = "<BYTE:"
    BYTE_TOKEN_SUFFIX: ClassVar[str] = ">"

    token_to_id: dict[str, int]
    id_to_token: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate vocabulary consistency."""
        if not isinstance(self.token_to_id, dict):
            raise TypeError("token_to_id must be a dictionary")

        if not isinstance(self.id_to_token, tuple):
            raise TypeError("id_to_token must be a tuple")

        if not self.id_to_token:
            raise ValueError("Vocabulary cannot be empty")

        if len(self.token_to_id) != len(self.id_to_token):
            raise ValueError("Vocabulary mappings have different sizes")

        if len(set(self.id_to_token)) != len(self.id_to_token):
            raise ValueError("Vocabulary contains duplicate tokens")

        for token_id, token in enumerate(self.id_to_token):
            if self.token_to_id.get(token) != token_id:
                raise ValueError("Vocabulary mappings are inconsistent")

        if self.id_to_token[: len(self.SPECIAL_TOKENS)] != self.SPECIAL_TOKENS:
            raise ValueError("Special tokens must appear first in fixed order")

    @classmethod
    def build(
        cls,
        token_sequences: list[list[bytes]],
        min_frequency: int = 1,
        max_size: int | None = None,
        additional_tokens: list[bytes] | None = None,
    ) -> Vocabulary:
        """Build a deterministic vocabulary from byte-token sequences.

        The four special tokens are followed by all 256 single-byte tokens.
        Remaining observed byte tokens are sorted by descending frequency
        and then lexicographically to guarantee deterministic IDs.
        """
        if not isinstance(token_sequences, list):
            raise TypeError("token_sequences must be a list")

        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int):
            raise TypeError("min_frequency must be an integer")

        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")

        if max_size is not None:
            if isinstance(max_size, bool) or not isinstance(max_size, int):
                raise TypeError("max_size must be an integer or None")

            minimum_size = len(cls.SPECIAL_TOKENS) + 256

            if max_size < minimum_size:
                raise ValueError(f"max_size must be at least {minimum_size}")

        if additional_tokens is not None and not isinstance(additional_tokens, list):
            raise TypeError("additional_tokens must be a list or None")

        frequencies: Counter[bytes] = Counter()
        forced_tokens: set[bytes] = set()

        for sequence in token_sequences:
            if not isinstance(sequence, list):
                raise TypeError("Each token sequence must be a list")

            for token in sequence:
                if not isinstance(token, bytes):
                    raise TypeError("Vocabulary tokens must be bytes")

                if not token:
                    raise ValueError("Empty byte tokens are not allowed")

                frequencies[token] += 1

        if additional_tokens is not None:
            for token in additional_tokens:
                if not isinstance(token, bytes):
                    raise TypeError("Additional tokens must be bytes")

                if not token:
                    raise ValueError("Empty additional tokens are not allowed")

                frequencies[token] += 0
                forced_tokens.add(token)

        byte_tokens = [bytes([value]) for value in range(256)]

        reserved = set(byte_tokens)

        learned_tokens = [
            token
            for token, frequency in frequencies.items()
            if token not in reserved
            and (frequency >= min_frequency or token in forced_tokens)
        ]

        learned_tokens.sort(key=lambda token: (-frequencies[token], token))

        ordered_tokens = list(cls.SPECIAL_TOKENS)
        ordered_tokens.extend(cls._format_byte_token(token) for token in byte_tokens)

        remaining_capacity = (
            None if max_size is None else max_size - len(ordered_tokens)
        )

        if remaining_capacity is not None:
            learned_tokens = learned_tokens[:remaining_capacity]

        ordered_tokens.extend(cls._format_byte_token(token) for token in learned_tokens)

        token_to_id = {token: token_id for token_id, token in enumerate(ordered_tokens)}

        return cls(
            token_to_id=token_to_id,
            id_to_token=tuple(ordered_tokens),
        )

    @classmethod
    def _format_byte_token(cls, token: bytes) -> str:
        """Convert arbitrary bytes into a stable vocabulary token."""
        return f"{cls.BYTE_TOKEN_PREFIX}{token.hex()}{cls.BYTE_TOKEN_SUFFIX}"

    @property
    def size(self) -> int:
        """Return the number of vocabulary entries."""
        return len(self.id_to_token)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<PAD>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<UNK>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<BOS>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<EOS>"]

    def token_id(self, token: str) -> int:
        """Return the ID for a token, or UNK for unknown tokens."""
        if not isinstance(token, str):
            raise TypeError("token must be a string")

        return self.token_to_id.get(token, self.unk_id)

    def token(self, token_id: int) -> str:
        """Return a token by ID, or raise IndexError."""
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("token_id must be an integer")

        if token_id < 0 or token_id >= self.size:
            raise IndexError("token_id is outside the vocabulary")

        return self.id_to_token[token_id]

    def contains(self, token: str) -> bool:
        """Check whether a token exists in the vocabulary."""
        if not isinstance(token, str):
            raise TypeError("token must be a string")

        return token in self.token_to_id

    def byte_token_id(self, value: int) -> int:
        """Return the vocabulary ID for a single byte value."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("Byte value must be an integer")

        if value < 0 or value > 255:
            raise ValueError("Byte value must be between 0 and 255")

        token = self._format_byte_token(bytes([value]))
        return self.token_to_id[token]

    def byte_value(self, token_id: int) -> bytes:
        """Decode a byte-token ID into its underlying bytes."""
        token = self.token(token_id)

        if not (
            token.startswith(self.BYTE_TOKEN_PREFIX)
            and token.endswith(self.BYTE_TOKEN_SUFFIX)
        ):
            raise ValueError("Vocabulary entry is not a byte token")

        hexadecimal = token[len(self.BYTE_TOKEN_PREFIX) : -len(self.BYTE_TOKEN_SUFFIX)]

        try:
            return bytes.fromhex(hexadecimal)
        except ValueError as exc:
            raise ValueError("Invalid encoded byte token") from exc

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible vocabulary representation."""
        return {
            "token_to_id": dict(self.token_to_id),
            "id_to_token": list(self.id_to_token),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Vocabulary:
        """Restore a vocabulary from its dictionary representation."""
        if not isinstance(data, dict):
            raise TypeError("Vocabulary data must be a dictionary")

        token_to_id = data.get("token_to_id")
        id_to_token = data.get("id_to_token")

        if not isinstance(token_to_id, dict):
            raise TypeError("token_to_id must be a dictionary")

        if not isinstance(id_to_token, list):
            raise TypeError("id_to_token must be a list")

        if not all(isinstance(key, str) for key in token_to_id):
            raise TypeError("Vocabulary token keys must be strings")

        if not all(isinstance(value, int) for value in token_to_id.values()):
            raise TypeError("Vocabulary IDs must be integers")

        if not all(isinstance(token, str) for token in id_to_token):
            raise TypeError("Vocabulary entries must be strings")

        if any(isinstance(value, bool) for value in token_to_id.values()):
            raise TypeError("Boolean values are not valid token IDs")

        return cls(
            token_to_id=dict(token_to_id),
            id_to_token=tuple(id_to_token),
        )
