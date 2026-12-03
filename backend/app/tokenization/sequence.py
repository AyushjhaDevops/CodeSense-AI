"""Sequence encoding, truncation, padding and attention-mask generation."""

from __future__ import annotations

from dataclasses import dataclass

from app.tokenization.tokenizer import Tokenizer


@dataclass(frozen=True, slots=True)
class SequenceEncoding:
    """Immutable model-ready token sequence."""

    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    length: int

    def __post_init__(self) -> None:
        if len(self.input_ids) != len(self.attention_mask):
            raise ValueError("input_ids and attention_mask must have equal lengths")

        if not isinstance(self.length, int) or isinstance(self.length, bool):
            raise TypeError("length must be an integer")

        if not 0 <= self.length <= len(self.input_ids):
            raise ValueError("length must be between zero and sequence size")

        if any(mask not in (0, 1) for mask in self.attention_mask):
            raise ValueError("attention_mask values must be 0 or 1")

        if sum(self.attention_mask) != self.length:
            raise ValueError(
                "length must equal the number of active attention positions"
            )


class SequenceEncoder:
    """Convert tokenizer output into padded or truncated model-ready sequences."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        if not isinstance(tokenizer, Tokenizer):
            raise TypeError("tokenizer must be a Tokenizer instance")

        if not tokenizer.is_trained:
            raise RuntimeError("Tokenizer must be trained before sequence encoding")

        self.tokenizer = tokenizer

    @staticmethod
    def _validate_max_length(max_length: int | None) -> None:
        if max_length is not None and (
            not isinstance(max_length, int)
            or isinstance(max_length, bool)
            or max_length < 1
        ):
            raise ValueError("max_length must be a positive integer or None")

    @staticmethod
    def _validate_boolean(name: str, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean")

    def encode(
        self,
        source: str,
        language: str = "python",
        max_length: int | None = None,
        truncation: bool = True,
        padding: bool = False,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> SequenceEncoding:
        """Encode one sample with optional truncation and fixed-length padding."""
        self._validate_max_length(max_length)
        self._validate_boolean("truncation", truncation)
        self._validate_boolean("padding", padding)

        if padding and max_length is None:
            raise ValueError("max_length is required when padding a single sequence")

        token_ids = self.tokenizer.encode(
            source,
            language,
            add_bos=add_bos,
            add_eos=add_eos,
        )

        if max_length is not None and len(token_ids) > max_length:
            if not truncation:
                raise ValueError(
                    f"Sequence length {len(token_ids)} exceeds max_length {max_length}"
                )

            token_ids = token_ids[:max_length]

        actual_length = len(token_ids)
        attention_mask = [1] * actual_length

        if padding and max_length is not None:
            padding_length = max_length - actual_length
            token_ids.extend([self.tokenizer.vocabulary.pad_id] * padding_length)
            attention_mask.extend([0] * padding_length)

        return SequenceEncoding(
            input_ids=tuple(token_ids),
            attention_mask=tuple(attention_mask),
            length=actual_length,
        )

    def encode_batch(
        self,
        samples: list[tuple[str, str]],
        max_length: int | None = None,
        truncation: bool = True,
        padding: bool = True,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[SequenceEncoding]:
        """Encode a batch of (language, source) samples.

        With padding enabled and no max_length, sequences are padded to the
        longest sequence in the batch. With max_length, that fixed size is used.
        """
        self._validate_max_length(max_length)
        self._validate_boolean("truncation", truncation)
        self._validate_boolean("padding", padding)

        if not isinstance(samples, list):
            raise TypeError("samples must be a list")

        if not samples:
            return []

        encoded: list[list[int]] = []

        for sample in samples:
            if not isinstance(sample, tuple) or len(sample) != 2:
                raise TypeError("Each sample must be a (language, source) tuple")

            language, source = sample
            token_ids = self.tokenizer.encode(
                source,
                language,
                add_bos=add_bos,
                add_eos=add_eos,
            )

            if max_length is not None and len(token_ids) > max_length:
                if not truncation:
                    raise ValueError(
                        f"Sequence length {len(token_ids)} exceeds "
                        f"max_length {max_length}"
                    )

                token_ids = token_ids[:max_length]

            encoded.append(token_ids)

        if padding:
            target_length = (
                max_length
                if max_length is not None
                else max(len(token_ids) for token_ids in encoded)
            )
        else:
            target_length = None

        results: list[SequenceEncoding] = []

        for token_ids in encoded:
            actual_length = len(token_ids)
            attention_mask = [1] * actual_length

            if target_length is not None:
                padding_length = target_length - actual_length
                token_ids.extend([self.tokenizer.vocabulary.pad_id] * padding_length)
                attention_mask.extend([0] * padding_length)

            results.append(
                SequenceEncoding(
                    input_ids=tuple(token_ids),
                    attention_mask=tuple(attention_mask),
                    length=actual_length,
                )
            )

        return results
