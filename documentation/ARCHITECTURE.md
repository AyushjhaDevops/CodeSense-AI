# System Architecture

## 1. Architectural Style
CodeSense AI follows a modular layered architecture. The frontend communicates with
FastAPI. Backend services coordinate repository scanning, parsing, tokenization,
embedding generation, vector retrieval, ranking, and persistence.

## 2. High-Level Components

1. React frontend
2. FastAPI application and API routers
3. Repository management service
4. Repository scanner
5. Language detection and Tree-sitter parser
6. Syntax-aware chunking service
7. Custom tokenizer and vocabulary
8. Query encoder and code encoder
9. Embedding and inference service
10. FAISS vector index
11. Lexical and hybrid ranking service
12. SQLAlchemy persistence layer
13. SQLite database

## 3. High-Level Data Flow

```mermaid
flowchart TD
    A[User] --> B[React Frontend]
    B --> C[FastAPI]
    C --> D[Repository Scanner]
    D --> E[Language Detection]
    E --> F[Tree-sitter Parser]
    F --> G[Code Chunker]
    G --> H[Custom Tokenizer]
    H --> I[Code Encoder]
    I --> J[Embedding Vectors]
    J --> K[FAISS Index]
    G --> L[Metadata Persistence]
    L --> M[SQLite Database]
    B --> N[Natural Language Query]
    N --> C
    C --> O[Query Tokenizer]
    O --> P[Query Encoder]
    P --> Q[Query Embedding]
    Q --> K
    K --> R[Candidate Chunks]
    R --> S[Hybrid Ranking]
    M --> S
    S --> T[Ranked Results]
    T --> B
```

## 4. Indexing Workflow
1. Register a repository path.
2. Validate the path and create repository metadata.
3. Discover supported source files.
4. Apply exclusion and file-size policies.
5. Detect the language of each file.
6. Parse source files with Tree-sitter.
7. Extract syntax-aware chunks.
8. Tokenize each chunk.
9. Generate code embeddings in batches.
10. Add normalized vectors to FAISS.
11. Persist chunk metadata and vector-ID mappings.
12. Mark indexing status and report errors.

## 5. Search Workflow
1. Receive a natural-language query.
2. Validate query length and requested filters.
3. Tokenize the query.
4. Generate a query embedding.
5. Normalize the embedding.
6. Retrieve top-k candidates from FAISS.
7. Retrieve corresponding metadata from SQLite.
8. Calculate lexical scores for candidates.
9. Combine semantic and lexical scores.
10. Return ranked results with source locations.

## 6. Neural Model Architecture
The model contains separate query and code encoders. Both encoders use the project's
custom vocabulary and manually implemented Transformer-style blocks.

The initial design shares token embedding and encoder parameters between the two towers.
Separate projection heads map the representations into a common embedding space.

No pretrained weights are loaded. Attention, multi-head attention, feed-forward layers,
residual connections, and layer normalization are implemented as project-owned modules.

## 7. Storage Responsibilities
SQLite stores repositories, source files, code chunks, indexing jobs, and vector mappings.
FAISS stores numerical vectors. The vector index and its metadata mapping must be backed
up and versioned consistently.

## 8. Error Handling
- Invalid repository path: reject registration.
- Unsupported file: skip and record the reason.
- Parser error: record file-level error and continue where safe.
- Empty chunk: discard.
- Missing model checkpoint: report model unavailable.
- Missing FAISS index: require indexing or index restoration.
- Database error: return a controlled server error and log diagnostic details.

## 9. Security Boundaries
- Never execute indexed code.
- Resolve and validate filesystem paths.
- Prevent path traversal outside the repository root.
- Apply file-size and request-size limits.
- Do not expose environment variables or secrets in API responses.
- Treat repository source code as untrusted input.

## 10. Architectural Decisions
- Use SQLite initially to simplify local development.
- Use FAISS IndexFlatIP with normalized vectors as the first retrieval baseline.
- Begin with syntax-aware chunking and add more advanced chunking only after baseline evaluation.
- Keep vector IDs explicitly mapped to chunk IDs.
- Introduce asynchronous/background indexing only when required by measured workload.
