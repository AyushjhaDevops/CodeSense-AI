# Phase 4 — Custom Tokenizer and Vocabulary System

## 1. Objective

Implement a project-owned tokenizer that converts source code in all supported
languages and natural-language queries into deterministic token ID sequences.

The tokenizer must be trained from project training data only and must not rely on
pretrained tokenizers, pretrained model weights, or external AI APIs.

## 2. Implemented Components

### 2.1 Lexer

File: `backend/app/tokenization/lexer.py`

Implemented lexical analysis for:

- Python
- JavaScript
- TypeScript
- Java
- C++

The lexer identifies keywords, identifiers, numbers, strings, operators,
punctuation, comments, whitespace, and unknown characters. It also supports
natural-language text.

Lexemes preserve their exact text, allowing the original source to be reconstructed.

### 2.2 Byte Pair Encoder

File: `backend/app/tokenization/bpe.py`

Implemented a custom byte-level BPE engine.

Features:

- UTF-8 byte-level input.
- Frequency-based pair selection.
- Deterministic tie-breaking.
- Configurable merge count and minimum frequency.
- Independent encoding of lexical units.
- Byte-preserving decoding.

### 2.3 Vocabulary

File: `backend/app/tokenization/vocabulary.py`

Implemented deterministic vocabulary construction.

Reserved token IDs:

- 0: PAD
- 1: UNK
- 2: BOS
- 3: EOS

All 256 single-byte tokens are reserved after the special tokens. Learned tokens
are ordered by frequency and deterministic tie-breaking.

### 2.4 Tokenizer Integration

File: `backend/app/tokenization/tokenizer.py`

Integrated lexer, BPE, and vocabulary.

The tokenizer supports:

- Training from `(language, source)` samples.
- Code and natural-language encoding.
- Optional BOS and EOS tokens.
- Decoding token IDs to reconstruct source text.
- Fitting only on explicitly supplied training samples.

### 2.5 Sequence Encoding

File: `backend/app/tokenization/sequence.py`

Implemented model-ready sequence preparation:

- Input token IDs.
- Attention masks.
- Sequence lengths.
- Optional truncation.
- Fixed-length padding.
- Dynamic batch padding.
- Optional BOS and EOS tokens.

### 2.6 Serialization

File: `backend/app/tokenization/serialization.py`

Implemented versioned JSON persistence:

- Conversion to and from dictionaries.
- Saving and loading tokenizer artifacts.
- Format and version validation.
- Vocabulary and BPE merge-rule validation.
- Atomic file replacement during saving.

Malformed serialized artifacts raise `TokenizerSerializationError`.

## 3. Package Layout

```text
backend/
├── app/
│   └── tokenization/
│       ├── __init__.py
│       ├── lexer.py
│       ├── bpe.py
│       ├── vocabulary.py
│       ├── tokenizer.py
│       ├── sequence.py
│       └── serialization.py
└── tests/
    ├── test_lexer.py
    ├── test_bpe.py
    ├── test_vocabulary.py
    ├── test_tokenizer.py
    ├── test_sequence.py
    └── test_tokenizer_serialization.py
```

## 4. Data Leakage Controls

Tokenizer fitting accepts only the samples passed to `Tokenizer.fit()`.

The dataset pipeline must split repositories or source groups before tokenizer
training. Only the training partition may be used to learn BPE merges and vocabulary
entries. Validation and test partitions must remain excluded from fitting.

The serialized tokenizer must be retained with the model artifact so inference uses
the same token-to-ID mapping and merge rules as training.

## 5. Validation

The complete backend validation performed for this phase:

| Check | Result |
|---|---|
| Backend test suite | 253 passed |
| Ruff lint | Passed |
| Ruff formatting | Passed; 30 files already formatted |
| Python compilation | Passed |
| Dependency validation | No broken requirements |
| Git whitespace validation | Passed |

The test run reported one existing Starlette deprecation warning concerning the
use of `httpx` with `starlette.testclient`. It did not cause a test failure.

## 6. Completion Criteria

- [x] Custom lexer for all five supported languages.
- [x] Natural-language lexing.
- [x] Lossless lexeme reconstruction.
- [x] Custom byte-level BPE.
- [x] Deterministic vocabulary construction.
- [x] Shared code and natural-language tokenizer.
- [x] Token ID encoding and decoding.
- [x] Sequence padding, truncation, and attention masks.
- [x] Versioned tokenizer serialization.
- [x] Dedicated tokenizer tests.
- [x] Full backend validation.
- [x] Technical documentation.

## 7. Next Phase

Phase 5: Custom Neural Network Architecture.

The next phase will implement project-owned PyTorch modules for token embeddings,
positional embeddings, attention, feed-forward layers, encoder blocks, pooling,
and query/code encoders. The tokenizer and vocabulary produced in this phase will
supply the token IDs.

The neural architecture must continue to avoid `torch.nn.Transformer` and
pretrained model implementations.
