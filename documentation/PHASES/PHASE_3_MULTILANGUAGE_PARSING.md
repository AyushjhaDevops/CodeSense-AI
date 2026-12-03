# Phase 3: Multi-Language Parsing and Syntax-Aware Code Chunking

## 1. Objective

Implement a multi-language parsing system that converts scanned source files
into structured, syntax-aware code chunks.

The implementation uses Tree-sitter grammars and a shared parser abstraction
to extract meaningful code declarations.

## 2. Implemented Components

### Parser Infrastructure

Location: `backend/app/parsers/`

- Shared TreeSitterCodeParser implementation.
- ParserRegistry for extension-based parser selection.
- Language-specific Tree-sitter grammar configuration.
- Declaration extraction.
- Function-expression support for JavaScript and TypeScript arrow functions.
- Declaration-name extraction, including qualified C++ identifiers.
- Deterministic chunk identifiers.
- Syntax error reporting.

### Supported Languages

- Python
- JavaScript
- TypeScript
- Java
- C++

### Structured Schemas

Location: `backend/app/schemas/`

- CodeChunk
- ParseResult
- ChunkingIssue
- ChunkingResult

### Chunking Service

Location: `backend/app/services/code_chunker.py`

Implemented capabilities:

- Repository-relative path validation.
- Repository containment validation.
- Symbolic-link rejection.
- Regular-file validation.
- File size verification.
- SHA-256 content hash verification.
- Binary-file detection.
- UTF-8 and BOM handling.
- Parser selection.
- Language consistency validation.
- Syntax error collection.
- Deterministic chunk ordering.
- Structured issue reporting.

### Repository Scanner Integration

The repository scanner now records SHA-256 content hashes and supports the
language extensions registered by the parser system.

## 3. Supported Extensions

| Language | Extensions |
|---|---|
| Python | .py, .pyi |
| JavaScript | .js, .jsx, .mjs, .cjs |
| TypeScript | .ts, .mts, .cts, .tsx |
| Java | .java |
| C++ | .cc, .cpp, .cxx, .h, .hh, .hpp, .hxx |

The `.c` extension is not included.

## 4. Tests

Phase 3 test coverage includes:

- 39 parser tests.
- 13 code chunker tests.
- 21 repository scanner tests.
- 3 API health tests.

Latest recorded full backend test result:

`78 passed`

Additional validation:

- Ruff lint: passed.
- Ruff format check: passed.
- Python compileall: passed.
- pip check: passed.
- git diff --check: passed.

The test environment reported a Starlette deprecation warning related to
the use of httpx with starlette.testclient. It did not cause test failures.

## 5. Known Limitations

- Declaration extraction is limited to configured syntax node types.
- Some function expressions and language constructs may require additional
  parser configuration.
- Nested declarations can create overlapping source ranges.
- Python decorator boundary handling may need refinement.
- The chunker rejects symbolic links independently of scanner configuration.
- Filesystem time-of-check/time-of-use races are not completely eliminated.
- Tree-sitter grammar behavior depends on installed grammar versions.

## 6. Phase 3 Completion Checklist

- [x] Shared Tree-sitter parser abstraction implemented.
- [x] Parser registry implemented.
- [x] Python parser support implemented.
- [x] JavaScript parser support implemented.
- [x] TypeScript and TSX parser support implemented.
- [x] Java parser support implemented.
- [x] C++ parser support implemented.
- [x] Structured code chunk schemas implemented.
- [x] Deterministic chunk identifiers implemented.
- [x] Syntax error reporting implemented.
- [x] Repository-aware CodeChunker implemented.
- [x] Scanner SHA-256 integration implemented.
- [x] Parser and chunker tests implemented.
- [x] Full backend test suite passed.
- [x] Lint and formatting checks passed.
- [x] Phase documentation created.

## 7. Git and Review Status

Implementation and documentation must be reviewed before the Phase 3 commit.

The phase is not considered merged until:

1. All implementation and documentation changes are reviewed.
2. Changes are committed on the Phase 3 feature branch.
3. The feature branch is pushed to GitHub.
4. A pull request is created and reviewed.
5. The pull request is merged into main.
6. Local main is synchronized with origin/main.
7. The working tree is verified clean.

## 8. Next Phase

Phase 4: Custom Tokenizer and Vocabulary System.

The tokenizer will convert syntax-aware code chunks into token sequences
that can be used by the custom neural code representation model.
