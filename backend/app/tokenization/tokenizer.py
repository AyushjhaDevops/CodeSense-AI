"""Trainable lossless tokenizer using lexical analysis, BPE and vocabulary."""

from __future__ import annotations

from app.tokenization.bpe import BytePairEncoder
from app.tokenization.lexer import Lexer
from app.tokenization.vocabulary import Vocabulary


class Tokenizer:
    """Custom tokenizer for source code and natural-language text.

    Training samples must be supplied explicitly to ``fit``. Only those
    samples are used to learn BPE merges and construct the vocabulary.
    """

    TEXT_LANGUAGE = "text"
    SUPPORTED_LANGUAGES = (*Lexer.supported_languages, TEXT_LANGUAGE)

    def __init__(self) -> None:
        self.lexer = Lexer()
        self.bpe = BytePairEncoder()
        self._vocabulary: Vocabulary | None = None
        self._trained = False

    @property
    def is_trained(self) -> bool:
        """Return whether the tokenizer has been fitted."""
        return self._trained

    @property
    def vocabulary(self) -> Vocabulary:
        """Return the fitted vocabulary."""
        self._require_trained()
        assert self._vocabulary is not None
        return self._vocabulary

    def _require_trained(self) -> None:
        if not self._trained or self._vocabulary is None:
            raise RuntimeError("Tokenizer has not been trained")

    def _lex(self, source: str, language: str):
        if not isinstance(source, str):
            raise TypeError("source must be a string")

        if not isinstance(language, str):
            raise TypeError("language must be a string")

        normalized = language.lower()

        if normalized == self.TEXT_LANGUAGE:
            return self.lexer.tokenize_text(source)

        return self.lexer.tokenize_code(source, normalized)

    def fit(
        self,
        training_samples: list[tuple[str, str]],
        num_merges: int = 1000,
        bpe_min_frequency: int = 2,
        min_token_frequency: int = 1,
        max_vocab_size: int | None = None,
    ) -> Tokenizer:
        """Train BPE and vocabulary from explicit (language, source) samples."""
        if not isinstance(training_samples, list):
            raise TypeError("training_samples must be a list")

        training_units: list[bytes] = []

        for sample in training_samples:
            if not isinstance(sample, tuple) or len(sample) != 2:
                raise TypeError(
                    "Each training sample must be a (language, source) tuple"
                )

            language, source = sample
            lexemes = self._lex(source, language)

            training_units.extend(
                lexeme.text.encode("utf-8") for lexeme in lexemes if lexeme.text
            )

        self.bpe.train(
            training_units,
            num_merges=num_merges,
            min_frequency=bpe_min_frequency,
        )

        encoded_sequences = [
            list(self.bpe.encode_unit(unit)) for unit in training_units
        ]

        self._vocabulary = Vocabulary.build(
            encoded_sequences,
            min_frequency=min_token_frequency,
            max_size=max_vocab_size,
        )
        self._trained = True

        return self

    @staticmethod
    def _byte_token(piece: bytes) -> str:
        return f"<BYTE:{piece.hex()}>"

    def _piece_to_ids(self, piece: bytes) -> list[int]:
        """Use a learned token when available, otherwise emit individual bytes."""
        vocabulary = self.vocabulary
        token = self._byte_token(piece)

        if vocabulary.contains(token):
            return [vocabulary.token_id(token)]

        return [vocabulary.byte_token_id(value) for value in piece]

    def encode(
        self,
        source: str,
        language: str = "python",
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode source code or natural-language text into vocabulary IDs."""
        self._require_trained()

        if not isinstance(add_bos, bool) or not isinstance(add_eos, bool):
            raise TypeError("add_bos and add_eos must be booleans")

        lexemes = self._lex(source, language)
        token_ids: list[int] = []

        for lexeme in lexemes:
            unit = lexeme.text.encode("utf-8")

            if not unit:
                continue

            for piece in self.bpe.encode_unit(unit):
                token_ids.extend(self._piece_to_ids(piece))

        if add_bos:
            token_ids.insert(0, self.vocabulary.bos_id)

        if add_eos:
            token_ids.append(self.vocabulary.eos_id)

        return token_ids

    def encode_code(
        self,
        source: str,
        language: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode source code in one of the supported programming languages."""
        if language.lower() == self.TEXT_LANGUAGE:
            raise ValueError("encode_code does not accept the text language")

        return self.encode(source, language, add_bos, add_eos)

    def encode_text(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode natural-language text."""
        return self.encode(text, self.TEXT_LANGUAGE, add_bos, add_eos)

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs and reconstruct the original UTF-8 text.

        PAD, BOS and EOS markers are ignored. UNK cannot be decoded losslessly
        and therefore raises an error.
        """
        self._require_trained()

        if not isinstance(token_ids, list):
            raise TypeError("token_ids must be a list")

        output = bytearray()
        vocabulary = self.vocabulary

        ignored_ids = {
            vocabulary.pad_id,
            vocabulary.bos_id,
            vocabulary.eos_id,
        }

        for token_id in token_ids:
            vocabulary.token(token_id)

            if token_id in ignored_ids:
                continue

            if token_id == vocabulary.unk_id:
                raise ValueError("Cannot losslessly decode an UNK token")

            output.extend(vocabulary.byte_value(token_id))

        try:
            return output.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Decoded token sequence is not valid UTF-8") from exc
