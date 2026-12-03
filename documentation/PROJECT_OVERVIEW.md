# CodeSense AI — Project Overview

## 1. Project Title
CodeSense AI: A Multi-Language Semantic Code Search Engine Using Custom Neural Embeddings.

## 2. Abstract
CodeSense AI is an intelligent source-code search system that retrieves relevant code
snippets from repositories using natural-language queries. Unlike traditional keyword
search, it learns semantic representations of both natural-language descriptions and
source code using a custom-trained neural network.

The system supports Python, JavaScript, TypeScript, Java, and C++. It uses Tree-sitter
for syntax-aware parsing, a custom dual-encoder neural architecture implemented with
PyTorch, and FAISS for vector similarity retrieval. FastAPI exposes the backend services,
React provides the user interface, and SQLite stores repository and code-chunk metadata.

The intended model training data consists of permitted code-description pairs. The training infrastructure is implemented, but no real-data training run has been completed.
model, pretrained code model, or external AI inference API will be used.

## 3. Problem Statement
Developers frequently need to locate code that performs a particular task across large
repositories. Conventional text search depends heavily on exact keywords and can miss
relevant implementations when different identifiers, naming conventions, or programming
languages express the same concept.

CodeSense AI aims to address this problem by learning semantic relationships between
natural-language queries and source-code snippets.

## 4. Objectives
- Search source code using natural-language descriptions.
- Support Python, JavaScript, TypeScript, Java, and C++.
- Parse source files into syntax-aware code chunks.
- Build a custom tokenizer and vocabulary.
- Implement a dual-encoder neural model from scratch.
- Train embeddings using multi-positive query-to-code contrastive learning.
- Retrieve similar code using FAISS.
- Combine semantic and lexical relevance scores.
- Provide repository indexing and search APIs.
- Evaluate retrieval quality using standard information-retrieval metrics.

## 5. Scope
### Included
- Local repository scanning.
- Supported-language detection.
- Syntax-aware code parsing and chunking.
- Natural-language query processing.
- Custom model training and inference.
- Vector indexing and semantic retrieval.
- Search result ranking and metadata storage.
- Web-based search interface.
- Offline evaluation and benchmarking.

### Excluded from the initial release
- Automatic code generation or modification.
- Automatic execution of indexed source code.
- Cloud-hosted repository synchronization.
- IDE extensions.
- Pretrained foundation models.
- External AI inference APIs.

## 6. Supported Languages
| Language | Extension examples |
|---|---|
| Python | .py |
| JavaScript | .js, .jsx, .mjs |
| TypeScript | .ts, .tsx |
| Java | .java |
| C++ | .cpp, .cc, .cxx, .hpp, .h |

Language support depends on the availability and validation of the corresponding
Tree-sitter grammar.

## 7. Technology Stack
| Layer | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | React, Vite |
| Deep learning | PyTorch |
| Parsing | Tree-sitter |
| Vector retrieval | FAISS |
| Database | SQLite, SQLAlchemy |
| Testing | Pytest, Vitest |
| Code quality | Ruff, Oxlint |
| Version control | Git, GitHub |

## 8. Project Constraints
- Neural architecture must be implemented manually using PyTorch tensor operations
  and autograd-compatible components.
- Do not use torch.nn.Transformer.
- Do not use pretrained model weights or pretrained tokenizers.
- Keep repository-level training, validation, and test splits separate.
- Record dataset provenance and applicable licenses.
- Do not execute indexed source code during scanning or search.

## 9. Implementation Progress

Phases 0–7 have implementation and automated validation records.

Implemented components include repository scanning, multi-language parsing,
syntax-aware chunking, custom tokenization, CodeSenseNet architecture,
dataset construction, and model training infrastructure.

Phase 7 provides contrastive loss, training batches, validation metrics,
checkpoint management, and a training loop.

The existence of training infrastructure does not mean that a production
dataset has been assembled or that a real model training run has completed.
Vector indexing, semantic retrieval, and end-to-end evaluation remain future
implementation phases.

See [Phase 7 — Model Training](PHASES/PHASE_7_MODEL_TRAINING.md).

## 10. Expected Deliverables
- Documented source code.
- Multi-language repository scanner and parser.
- Custom tokenizer and vocabulary.
- Custom dual-encoder neural architecture.
- Training and evaluation pipeline.
- FAISS-based retrieval engine.
- FastAPI backend.
- React frontend.
- Automated tests and benchmark reports.
- Installation and usage documentation.

## 11. Success Criteria
The project will be considered functionally complete when a user can index a supported
repository, submit a natural-language query, and receive ranked source-code results with
repository, file, language, and location metadata.

Retrieval quality will be measured against documented baselines. Numerical performance
targets will be finalized after a reproducible pilot experiment.
