# Software Requirements Specification

## 1. Purpose
This document defines the functional and non-functional requirements of CodeSense AI.

## 2. User Classes
- Developer: indexes repositories and searches code.
- Researcher: evaluates retrieval quality and training experiments.
- Administrator: manages application configuration and local data.

The initial release is designed primarily for a single local user.

## 3. Functional Requirements

### FR-01: Repository Registration
The system shall accept a valid local repository directory.

### FR-02: Repository Validation
The system shall validate that the supplied path exists and is a directory.

### FR-03: File Discovery
The scanner shall discover supported source files recursively.

### FR-04: File Exclusion
The scanner shall exclude configurable directories and files, including version-control
metadata, virtual environments, dependency directories, generated files, and binary files.

### FR-05: Language Detection
The system shall identify supported languages using file extensions and parser availability.

### FR-06: Syntax Parsing
The parser shall use the corresponding Tree-sitter grammar when available.

### FR-07: Code Chunking
The system shall produce code chunks with repository ID, file path, language, line range,
and source content.

### FR-08: Tokenization
The system shall tokenize code and natural-language queries using a project-owned tokenizer.

### FR-09: Model Encoding
The model shall generate fixed-dimensional embeddings for queries and code chunks.

### FR-10: Vector Indexing
The system shall store normalized code embeddings in a FAISS index.

### FR-11: Semantic Search
The system shall retrieve code chunks using query-to-code vector similarity.

### FR-12: Hybrid Ranking
The system shall support combining semantic and lexical relevance scores.

### FR-13: Search Results
Each result shall include a code snippet, file path, language, line range, and relevance score.

### FR-14: Repository Management
The system shall list and remove registered repository metadata and associated index entries.

### FR-15: Health Monitoring
The backend shall expose a health endpoint.

### FR-16: Evaluation
The system shall calculate retrieval metrics on held-out evaluation data.

## 4. Non-Functional Requirements

### NFR-01: Modularity
Parsing, tokenization, modeling, indexing, retrieval, and API layers shall be separated.

### NFR-02: Reproducibility
Training configurations, random seeds, dataset versions, and experiment results shall be recorded.

### NFR-03: Data Integrity
Repository and chunk metadata shall use stable identifiers and database constraints.

### NFR-04: Security
The scanner shall not execute repository source code. File paths shall be validated and
restricted to the registered repository root.

### NFR-05: Reliability
Invalid repositories, unsupported files, parser failures, and missing model artifacts
shall produce controlled errors.

### NFR-06: Maintainability
Python code shall follow configured Ruff rules and have automated tests.

### NFR-07: Usability
Search results shall clearly identify the matching file and source-code location.

### NFR-08: Performance
Indexing and retrieval latency shall be measured and reported on documented hardware.

### NFR-09: Privacy
The initial implementation shall process repositories locally and shall not transmit
source code to external AI services.

## 5. Constraints and Assumptions
- Python 3.12 or later is the current project target.
- Model training requires compatible PyTorch and hardware.
- FAISS installation and supported Python versions must be verified.
- Dataset usage must comply with source licenses and dataset terms.
- Initial persistence uses SQLite.
- The initial system targets local repositories.

## 6. Acceptance Criteria
- Supported source files are discovered correctly.
- Unsupported and excluded files are skipped safely.
- Parser output contains valid source locations.
- Tokenizer handles all supported language samples.
- Model returns finite, fixed-size embeddings.
- FAISS retrieves indexed vectors.
- API returns structured search results.
- Automated tests cover critical success and failure paths.
- Evaluation results are reproducible from documented instructions.
