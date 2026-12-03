# Multi-Language Parsing and Syntax-Aware Code Chunking

## 1. Overview

CodeSense AI uses Tree-sitter to parse supported programming languages and
extract meaningful code declarations.

Instead of splitting source files into arbitrary fixed-size text blocks,
the system identifies syntax-aware declarations such as functions, classes,
methods, interfaces, enums, and namespaces.

The extracted declarations are represented as structured CodeChunk objects.

## 2. Supported Languages and Extensions

| Language | Supported Extensions |
|---|---|
| Python | .py, .pyi |
| JavaScript | .js, .jsx, .mjs, .cjs |
| TypeScript | .ts, .mts, .cts, .tsx |
| Java | .java |
| C++ | .cc, .cpp, .cxx, .h, .hh, .hpp, .hxx |

The `.c` extension is intentionally excluded because this phase supports
C++, not C.

## 3. Parser Architecture

The parser implementation is located in:

`backend/app/parsers/`

### TreeSitterCodeParser

`base.py` provides the shared Tree-sitter parser implementation.

Responsibilities:

- Parse source code using the configured Tree-sitter grammar.
- Extract configured declaration node types.
- Support configured function expressions such as JavaScript and TypeScript
  arrow functions.
- Extract declaration names.
- Preserve source locations and exact source content.
- Generate deterministic SHA-256-based chunk identifiers.
- Report syntax errors, including ERROR and missing syntax nodes.

A fresh Tree-sitter Parser instance is created for each parse operation.

### ParserRegistry

`registry.py` provides extension-based parser selection.

Responsibilities:

- Register supported language grammars.
- Map file extensions to language parsers.
- Normalize extensions, including uppercase and extensions without a dot.
- Return the correct parser for a supported extension.
- Reject unsupported extensions with ValueError.
- Expose a sorted collection of supported extensions.

## 4. Declaration Extraction

The parser extracts configured syntax node types.

| Language | Declaration Types |
|---|---|
| Python | Functions and classes |
| JavaScript | Functions, generator functions, classes, methods, arrow functions |
| TypeScript | Functions, generator functions, classes, methods, interfaces, enums, arrow functions |
| Java | Classes, interfaces, enums, records, methods, constructors |
| C++ | Functions, classes, structs, enums, namespaces |

The extracted declarations retain their source boundaries.

Nested declarations can produce separate chunks. Consequently, nested
declarations may have overlapping source ranges.

## 5. CodeChunk Schema

The structured code chunk is defined in:

`backend/app/schemas/code_chunk.py`

A CodeChunk contains:

| Field | Description |
|---|---|
| chunk_id | Deterministic chunk identifier |
| file_path | Repository-relative source file path |
| language | Programming language |
| symbol_name | Extracted declaration name |
| declaration_type | Normalized declaration category, such as function or class |
| start_line | Starting source line |
| end_line | Ending source line |
| start_byte | Starting byte offset |
| end_byte | Exclusive ending byte offset |
| content | Exact extracted source content |

CodeChunk and ParseResult are immutable, slotted dataclasses.

## 6. Deterministic Chunk Identifiers

Chunk identifiers are generated using SHA-256.

The identifier incorporates:

- File path
- Programming language
- Declaration node type
- Start and end byte offsets
- Extracted source content

This makes identifiers deterministic for identical inputs while allowing
changes in source content or location to produce different identifiers.

## 7. Source Locations

The parser records both line positions and byte offsets.

Byte offsets use Tree-sitter's source-byte positions.

The ending byte offset is exclusive, following Python slicing conventions.

The extracted content is taken from the original source bytes to preserve
the exact source representation.

## 8. CodeChunker

The chunking service is located at:

`backend/app/services/code_chunker.py`

The CodeChunker coordinates repository file validation and syntax parsing.

Its workflow:

1. Resolve the repository root.
2. Validate the supplied relative file path.
3. Reject symlinks and paths outside the repository.
4. Confirm that the target is a regular file.
5. Read the source file as bytes.
6. Verify the scanned file size and SHA-256 content hash.
7. Reject binary files containing NUL bytes.
8. Validate UTF-8 encoding, including UTF-8 BOM handling.
9. Select the parser using the file extension.
10. Verify the expected language.
11. Parse the source and extract declarations.
12. Record syntax errors and chunking issues.
13. Return deterministic chunk and issue collections.

## 9. Chunking Schemas

The chunking result schemas are defined in:

`backend/app/schemas/chunking.py`

### ChunkingIssue

Represents a file-level processing issue.

Fields:

- file_path
- reason
- error_count

### ChunkingResult

Contains:

- root_path
- chunks
- issues
- scan_issues
- scanned_file_count
- parsed_file_count
- syntax_error_file_count

It also exposes computed properties:

- total_chunks
- total_issues
- total_syntax_errors
- language_chunk_counts

## 10. Chunking Error Reasons

The CodeChunker can report the following issue reasons:

| Reason | Meaning |
|---|---|
| invalid_relative_path | Supplied path is not a valid repository-relative path |
| symlink_not_allowed | Target path is a symbolic link |
| path_outside_repository | Resolved path is outside the repository |
| not_a_regular_file | Target is not a regular file |
| file_not_found | Source file does not exist |
| file_access_error | Source file could not be accessed |
| file_changed_since_scan | File size or content hash differs from scan metadata |
| binary_file | Source contains NUL bytes |
| non_utf8_file | Source cannot be decoded as UTF-8 |
| unsupported_extension | No parser is registered for the extension |
| language_mismatch | Expected and detected languages do not match |
| syntax_errors | Source contains Tree-sitter syntax errors |

## 11. Scanner Integration

The repository scanner records a SHA-256 content hash for every scanned
source file.

The CodeChunker uses this metadata to detect files that changed between
repository scanning and chunk extraction.

The scanner and parser registry use the supported language extensions
listed in this document.

The scanner's default configuration does not follow symbolic links.
The CodeChunker independently rejects symbolic links.
The scanner checks file size before reading and limits the read to the configured maximum plus one byte, preventing an unexpectedly growing file from being read without a bound.

## 12. Security and Reliability Considerations

The implementation includes:

- Repository-relative path validation.
- Resolved-path containment checks.
- Symbolic-link rejection.
- Regular-file validation.
- File-size verification.
- SHA-256 content verification.
- Binary-file detection.
- UTF-8 validation.
- Deterministic parsing output.

These checks reduce common file-processing risks.

They do not eliminate all filesystem race conditions. A file can potentially
change between validation and subsequent filesystem operations.

The scanner and chunker should therefore be used with a consistent
repository state during processing.

## 13. Current Limitations

- Only configured Tree-sitter declaration node types are extracted.
- Not every possible language construct is represented as an independent chunk.
- Some variable-assigned function expressions are not extracted unless
  explicitly supported by the parser configuration.
- Python decorators may require additional handling to define the desired
  declaration boundary.
- Nested declarations can produce overlapping chunks.
- Symbolic links are rejected by the chunker even if a scanner configuration
  is changed to follow them.
- Filesystem time-of-check/time-of-use races are not completely eliminated.
- Parser behavior depends on the installed Tree-sitter grammar versions.

## 14. Testing

Phase 3 tests cover:

- Parser registration and extension routing.
- Python, JavaScript, TypeScript, TSX, Java, and C++ declarations.
- JavaScript and TypeScript arrow functions.
- C++ qualified identifiers.
- Exact source content extraction.
- Source line and byte boundaries.
- Deterministic chunk identifiers.
- Syntax error reporting.
- Empty source handling.
- Immutable result collections.
- Repository path validation.
- Symlink rejection.
- File hash and size verification.
- BOM and UTF-8 handling.
- Binary and unsupported file handling.

Latest recorded full backend validation:

- 76 tests passed.
- Ruff checks passed.
- Ruff formatting check passed.
- Python compilation passed.
- pip dependency check passed.

A Starlette deprecation warning was reported by the test environment;
the test suite still passed.

## 15. Subsequent Phase Status

Phase 4 — Custom Tokenizer and Vocabulary System — is complete. The
syntax-aware chunks produced in this phase are processed by the project-owned
lexer and tokenizer. See [TOKENIZER.md](TOKENIZER.md).

Phase 5 — Custom Neural Network Architecture — is implemented and has passed
full backend validation. See [PHASE_5_NEURAL_ARCHITECTURE.md](PHASES/PHASE_5_NEURAL_ARCHITECTURE.md)
and [MODEL_DESIGN.md](MODEL_DESIGN.md).

Phase 6 — Dataset Construction is implemented and validated. The next phase is Phase 7: Model Training.
