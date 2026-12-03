# Custom Tokenizer and Vocabulary System

## 1. Purpose

CodeSense AI uses a project-owned tokenizer for source code and natural-language
queries. It converts input into deterministic token ID sequences for later neural
network processing.

The implementation uses Python's standard library and does not depend on pretrained
tokenizers, Hugging Face Tokenizers, or external AI APIs.

## 2. Supported Languages

The lexer supports:

- Python
- JavaScript
- TypeScript
- Java
- C++

Language aliases are normalized:

| Input alias | Normalized language |
|---|---|
| `js`, `jsx` | `javascript` |
| `ts`, `tsx` | `typescript` |
| `c`, `c++` | `cpp` |

Natural-language input is supported separately through `Lexer.tokenize_text()`.

## 3. Lexer

Module: `app.tokenization.lexer`

Public interface:

- `Lexer.supported_languages`
- `Lexer.normalize_language(language)`
- `Lexer.tokenize_code(source, language)`
- `Lexer.tokenize_text(text)`

The lexer returns immutable `Lexeme` objects containing:

- `kind`: lexical category.
- `text`: exact source text represented by the lexeme.

Code lexical categories include:

- keyword
- identifier
- number
- string
- operator
- punctuation
- comment
- whitespace
- unknown

Natural-language lexemes distinguish words, whitespace, and punctuation.

Whitespace, comments, strings, and unknown characters are retained. The concatenation
of the returned lexeme text reconstructs the original input exactly. This is important
for lossless tokenization and decoding.

## 4. Byte-Level Byte Pair Encoding

Module: `app.tokenization.bpe`

The custom `BytePairEncoder` learns byte-pair merge rules from explicitly supplied
training units.

Each lexical unit is converted to UTF-8 bytes. BPE operates independently within
each unit; it does not merge across lexer boundaries. This preserves lexical
separation while allowing frequently occurring byte sequences to become subword
units.

Training behavior:

1. Initialize each unit as individual byte symbols.
2. Count adjacent symbol pairs within each unit.
3. Select the most frequent pair meeting `min_frequency`.
4. Resolve frequency ties deterministically using lexicographic ordering.
5. Merge the selected pair and repeat until the requested merge count is reached
   or no eligible pair remains.

The implementation exposes:

- `MergeRule`
- `BytePairEncoder.train()`
- `BytePairEncoder.encode_unit()`
- `BytePairEncoder.encode_units()`
- `BytePairEncoder.decode_unit()`
- `BytePairEncoder.decode_units()`

BPE training is deterministic for the same input and configuration.

## 5. Vocabulary

Module: `app.tokenization.vocabulary`

The vocabulary assigns deterministic integer IDs.

The initial reserved entries are:

| ID | Token |
|---:|---|
| 0 | `<PAD>` |
| 1 | `<UNK>` |
| 2 | `<BOS>` |
| 3 | `<EOS>` |

The next 256 entries represent all possible single-byte values. Learned byte tokens
follow these reserved entries.

Learned tokens are ordered by descending frequency, with lexicographic ordering
used to break ties. Vocabulary construction supports a minimum frequency,
an optional maximum size, and additional tokens.

The `Vocabulary` interface includes:

- `Vocabulary.build()`
- `Vocabulary.from_dict()`
- `Vocabulary.to_dict()`
- `token_id()`
- `token()`
- `contains()`
- `byte_token_id()`
- `byte_value()`

It also exposes `size`, `pad_id`, `unk_id`, `bos_id`, and `eos_id`.

## 6. Tokenizer Integration

Module: `app.tokenization.tokenizer`

`Tokenizer.fit()` accepts training samples as `(language, source)` pairs.

Example:

```python
from app.tokenization.tokenizer import Tokenizer

training_samples = [
    ("python", "def add(a, b): return a + b"),
    ("javascript", "function add(a, b) { return a + b; }"),
    ("text", "Add two numbers and return the result."),
]

tokenizer = Tokenizer()
tokenizer.fit(
    training_samples,
    num_merges=1000,
    bpe_min_frequency=2,
    min_token_frequency=1,
)
```

The fitting process:

1. Lexes each supplied training sample.
2. Converts each lexeme to a separate UTF-8 byte unit.
3. Trains BPE using those units only.
4. Builds the vocabulary from the resulting encoded units.
5. Marks the tokenizer as trained.

The caller is responsible for supplying training-partition data only. Validation
and test data must not be used to fit BPE merges or vocabulary entries.

Public encoding methods:

- `encode(source, language="python", add_bos=False, add_eos=False)`
- `encode_code(source, language, ...)`
- `encode_text(text, ...)`
- `decode(token_ids)`

Encoding uses learned multi-byte tokens where available and falls back to reserved
single-byte tokens. This supports lossless reconstruction of valid UTF-8 input.
Decoding ignores PAD, BOS, and EOS control tokens. An UNK token cannot be decoded
as original source content and raises an error.

## 7. Sequence Encoding

Module: `app.tokenization.sequence`

`SequenceEncoder` converts tokenizer output into model-ready sequences.

`SequenceEncoding` contains:

- `input_ids`: token IDs.
- `attention_mask`: 1 for actual sequence positions and 0 for padding.
- `length`: number of non-padding positions.

`SequenceEncoder.encode()` supports:

- Optional BOS and EOS tokens.
- Optional maximum sequence length.
- Truncation control.
- Optional fixed-length padding.

`SequenceEncoder.encode_batch()` accepts `(language, source)` samples and supports
batch padding. Dynamic batch padding and fixed maximum-length padding are available
through the `padding` and `max_length` arguments.

The tokenizer must be trained before a `SequenceEncoder` can be constructed.

## 8. Serialization

Module: `app.tokenization.serialization`

The tokenizer can be saved and restored as versioned JSON.

Public interface:

- `tokenizer_to_dict(tokenizer)`
- `tokenizer_from_dict(data)`
- `save_tokenizer(tokenizer, path)`
- `load_tokenizer(path)`
- `TokenizerSerializationError`

The serialized representation records:

- Format identifier.
- Serialization format version.
- Vocabulary mapping and token ordering.
- BPE trained state.
- Ordered BPE merge rules, represented as hexadecimal byte strings.

The loader validates the format, version, vocabulary, and merge-rule structure.
Unsupported or malformed serialized data raises `TokenizerSerializationError`.

Saving uses a temporary file in the destination directory followed by an atomic
replacement, reducing the chance of leaving a partially written tokenizer artifact.

The serialization format is versioned. Future incompatible changes must use an
appropriate format-version update.

## 9. Reproducibility and Data Leakage

- Fit the tokenizer only on the training partition.
- Split datasets by repository or source group before fitting.
- Do not fit or update vocabulary using validation or test examples.
- Preserve the tokenizer artifact with the model checkpoint.
- Record tokenizer format version and training configuration.
- Use deterministic vocabulary ordering and BPE tie-breaking.

## 10. Current Scope and Limitations

- The lexer is a project-owned lexical scanner, not a complete compiler frontend.
- Syntax-aware code chunking is provided by the separate parsing subsystem.
- BPE merges are restricted to individual lexical units.
- The current special-token set does not include a separator token.
- The tokenizer does not train neural embeddings or perform semantic retrieval.
- The tokenizer does not use pretrained weights or external AI services.

## 11. Tests

Tokenizer behavior is covered by dedicated tests for:

- Lexical classification and exact source reconstruction.
- BPE training, deterministic merges, and decoding.
- Vocabulary IDs, reserved byte tokens, and frequency ordering.
- Tokenizer fitting, encoding, and lossless decoding.
- Sequence truncation, padding, and attention masks.
- Serialization, validation, and save/load round trips.
