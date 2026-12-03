"""Custom deterministic byte-level Byte Pair Encoding implementation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MergeRule:
    """One ordered BPE merge operation."""

    left: bytes
    right: bytes

    @property
    def merged(self) -> bytes:
        return self.left + self.right


class BytePairEncoder:
    """Train and apply byte-level BPE without external tokenizer libraries."""

    def __init__(self) -> None:
        self._merges: tuple[MergeRule, ...] = ()
        self._trained = False

    @property
    def merges(self) -> tuple[MergeRule, ...]:
        """Return learned merge rules in application order."""
        return self._merges

    @property
    def is_trained(self) -> bool:
        return self._trained

    @staticmethod
    def _validate_units(units: list[bytes]) -> None:
        if not isinstance(units, list):
            raise TypeError("units must be a list of byte sequences")

        if any(not isinstance(unit, bytes) for unit in units):
            raise TypeError("every unit must be bytes")

    @staticmethod
    def _count_pairs(
        sequences: list[tuple[bytes, ...]],
    ) -> Counter[tuple[bytes, bytes]]:
        counts: Counter[tuple[bytes, bytes]] = Counter()

        for sequence in sequences:
            counts.update(zip(sequence, sequence[1:], strict=False))

        return counts

    @staticmethod
    def _apply_pair(
        sequence: tuple[bytes, ...],
        pair: tuple[bytes, bytes],
    ) -> tuple[bytes, ...]:
        merged: list[bytes] = []
        position = 0

        while position < len(sequence):
            if (
                position + 1 < len(sequence)
                and sequence[position] == pair[0]
                and sequence[position + 1] == pair[1]
            ):
                merged.append(pair[0] + pair[1])
                position += 2
            else:
                merged.append(sequence[position])
                position += 1

        return tuple(merged)

    def train(
        self,
        units: list[bytes],
        num_merges: int,
        min_frequency: int = 2,
    ) -> tuple[MergeRule, ...]:
        """Learn deterministic BPE merges from independent byte sequences."""
        self._validate_units(units)

        if isinstance(num_merges, bool) or not isinstance(num_merges, int):
            raise TypeError("num_merges must be an integer")

        if num_merges < 0:
            raise ValueError("num_merges must be non-negative")

        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int):
            raise TypeError("min_frequency must be an integer")

        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2")

        sequences = [tuple(bytes((value,)) for value in unit) for unit in units]

        learned: list[MergeRule] = []

        for _ in range(num_merges):
            counts = self._count_pairs(sequences)

            if not counts:
                break

            highest_frequency = max(counts.values())

            if highest_frequency < min_frequency:
                break

            # Lexicographic byte ordering resolves equal-frequency ties.
            best_pair = min(
                pair
                for pair, frequency in counts.items()
                if frequency == highest_frequency
            )

            learned.append(MergeRule(*best_pair))

            sequences = [
                self._apply_pair(sequence, best_pair) for sequence in sequences
            ]

        self._merges = tuple(learned)
        self._trained = True

        return self._merges

    def encode_unit(self, unit: bytes) -> tuple[bytes, ...]:
        """Apply all learned merges to one independent byte sequence."""
        if not isinstance(unit, bytes):
            raise TypeError("unit must be bytes")

        if not self._trained:
            raise RuntimeError("BPE encoder has not been trained")

        sequence = tuple(bytes((value,)) for value in unit)

        for rule in self._merges:
            sequence = self._apply_pair(
                sequence,
                (rule.left, rule.right),
            )

        return sequence

    def encode_units(
        self,
        units: list[bytes],
    ) -> tuple[tuple[bytes, ...], ...]:
        """Encode multiple units without merging across their boundaries."""
        self._validate_units(units)

        return tuple(self.encode_unit(unit) for unit in units)

    def decode_unit(self, pieces: tuple[bytes, ...]) -> bytes:
        """Reconstruct the original bytes from BPE pieces."""
        if not isinstance(pieces, tuple):
            raise TypeError("pieces must be a tuple of byte sequences")

        if any(not isinstance(piece, bytes) for piece in pieces):
            raise TypeError("every piece must be bytes")

        return b"".join(pieces)

    def decode_units(
        self,
        units: tuple[tuple[bytes, ...], ...],
    ) -> tuple[bytes, ...]:
        """Reconstruct each independently encoded unit."""
        if not isinstance(units, tuple):
            raise TypeError("units must be a tuple")

        return tuple(self.decode_unit(unit) for unit in units)
