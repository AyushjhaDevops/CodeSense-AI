# Repository Scanner

## Overview

The Repository Scanner is the source-code discovery component of CodeSense AI.
It recursively scans local repositories, identifies supported programming
languages, and extracts metadata required by subsequent indexing stages.

## Supported Languages

| Language | Extensions |
|---|---|
| Python | .py, .pyi |
| JavaScript | .js, .jsx, .mjs, .cjs |
| TypeScript | .ts, .tsx, .mts, .cts |
| Java | .java |
| C++ | .cc, .cpp, .cxx, .h, .hh, .hpp, .hxx |

## Architecture

The scanner is implemented in:

`backend/app/services/repository_scanner.py`

Main components:

- `ScanConfig`: Scanner configuration.
- `ScannedFile`: Metadata for a discovered source file.
- `ScanIssue`: Information about skipped or inaccessible files.
- `ScanResult`: Complete repository scanning result.
- `RepositoryScanner`: Recursive discovery and metadata extraction.

## Scanning Workflow

1. Validate the supplied repository directory.
2. Resolve the repository root.
3. Traverse directories recursively.
4. Exclude generated and configured directories.
5. Identify supported source-code extensions.
6. Enforce the configured file-size limit.
7. Read at most the configured size limit plus one byte and reject files that exceed the limit.
8. Validate UTF-8 source files.
8. Calculate file metadata.
9. Return deterministically sorted results.

## Extracted Metadata

Each discovered source file contains:

- Relative file path
- Programming language
- File extension
- File size in bytes
- Number of source lines
- SHA-256 content hash

## Default Exclusions

The scanner excludes common generated and dependency directories:

- .git
- .hg
- .svn
- .venv
- venv
- env
- __pycache__
- .mypy_cache
- .pytest_cache
- .ruff_cache
- .tox
- node_modules
- dist
- build
- coverage
- .next
- .nuxt
- target
- vendor

## Configuration

`ScanConfig` supports:

- Custom excluded directories
- Custom ignore patterns
- Maximum source-file size
- Optional symbolic-link traversal

The default maximum file size is 1 MiB. The scanner checks the size before reading and bounds the read to the configured limit plus one byte, protecting against files that grow after the initial check.

Symbolic links are not followed by default.

## Error Handling

The scanner records issues for:

- Files exceeding the size limit
- Binary files
- Non-UTF-8 files
- File access errors
- Directory access errors

Missing repository paths and non-directory paths raise appropriate exceptions.

## Security Considerations

- Repository paths are resolved before scanning.
- File paths in results are relative to the repository root.
- Symbolic-link traversal is disabled by default.
- Oversized files are skipped.
- Binary and invalid UTF-8 files are not treated as source code.

The scanner is intended for local repository discovery. It does not execute
repository files or install repository dependencies.

## Testing

Tests are located in:

`backend/tests/test_repository_scanner.py`

Coverage includes language detection, nested traversal, metadata extraction,
directory exclusions, custom ignore patterns, file-size limits, binary files,
UTF-8 validation, deterministic ordering, symbolic links, and invalid paths.

## Phase Boundary

This phase implements repository discovery and metadata extraction only.

Tree-sitter parsing, syntax-aware chunking, and code structure extraction
are implemented in Phase 3. See `documentation/MULTI_LANGUAGE_PARSING.md`.
