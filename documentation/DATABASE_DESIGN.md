# Database Design

## 1. Database
SQLite is the initial relational database. SQLAlchemy provides database access and model
mapping. Database migrations will be managed with Alembic when the persistence layer is
implemented.

## 2. Design Principles
- Use UUID identifiers for application entities.
- Store timestamps in UTC.
- Add foreign keys and indexes for frequently queried relationships.
- Keep vector data in FAISS, not as large binary blobs in SQLite.
- Persist the mapping between FAISS vector IDs and code chunk IDs.
- Store repository-relative paths rather than machine-specific absolute paths where possible.

## 3. Entities

### Repository
- id: UUID, primary key
- name: string, required
- root_path: string, required
- status: string, required
- created_at: datetime
- updated_at: datetime

### SourceFile
- id: UUID, primary key
- repository_id: UUID, foreign key
- relative_path: string, required
- language: string, required
- content_hash: string, required
- file_size: integer
- last_indexed_at: datetime, nullable

Unique constraint: repository_id + relative_path.

### CodeChunk
- id: UUID, primary key
- source_file_id: UUID, foreign key
- chunk_index: integer
- symbol_name: string, nullable
- symbol_type: string, nullable
- start_line: integer
- end_line: integer
- content: text
- content_hash: string
- token_count: integer
- created_at: datetime

### VectorMapping
- id: integer, primary key
- chunk_id: UUID, foreign key, unique
- faiss_vector_id: integer, unique
- embedding_model_version: string
- index_version: string
- created_at: datetime

### IndexingJob
- id: UUID, primary key
- repository_id: UUID, foreign key
- status: string
- files_discovered: integer
- files_processed: integer
- chunks_created: integer
- error_count: integer
- started_at: datetime, nullable
- completed_at: datetime, nullable

## 4. Relationships

```mermaid
erDiagram
    REPOSITORY ||--o{ SOURCE_FILE : contains
    SOURCE_FILE ||--o{ CODE_CHUNK : produces
    CODE_CHUNK ||--o| VECTOR_MAPPING : maps
    REPOSITORY ||--o{ INDEXING_JOB : has
```

## 5. Indexes and Constraints
- SourceFile(repository_id, relative_path): unique.
- SourceFile(language): index.
- CodeChunk(source_file_id, chunk_index): unique.
- CodeChunk(content_hash): index where useful.
- VectorMapping(faiss_vector_id): unique.
- VectorMapping(chunk_id): unique.
- IndexingJob(repository_id, status): index.

## 6. Data Lifecycle
Removing a repository must remove its source files, chunks, vector mappings, and indexing
jobs according to defined foreign-key cascade rules. Its FAISS vectors must also be
removed or the index must be rebuilt. SQLite and FAISS updates must be coordinated so
that stale vector mappings cannot silently return incorrect results.

## 7. FAISS Metadata
FAISS is not the source of truth for repository metadata. The application maintains an
explicit mapping from FAISS vector IDs to CodeChunk IDs. Index version and model version
must be stored to detect incompatible artifacts.

## 8. Future Extensions
Potential future entities include users, workspaces, repository access permissions,
search history, and model evaluation runs. They are outside the initial single-user schema.
