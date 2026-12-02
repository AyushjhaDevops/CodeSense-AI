# API Documentation

## 1. Overview
The backend uses FastAPI and JSON over HTTP. The initial API is versioned under
/api/v1.

Base URL during local development:
http://127.0.0.1:8000

Interactive OpenAPI documentation:
http://127.0.0.1:8000/docs

## 2. Existing Endpoints

### GET /
Returns basic application information.

### GET /api/v1/health
Returns application health status.

## 3. Planned Repository Endpoints

### POST /api/v1/repositories
Register a local repository.

Proposed request:
{
  "name": "example-project",
  "root_path": "/absolute/path/to/repository"
}

Proposed response:
{
  "id": "repository-uuid",
  "name": "example-project",
  "status": "registered"
}

### GET /api/v1/repositories
List registered repositories.

### GET /api/v1/repositories/{repository_id}
Get repository details and indexing status.

### DELETE /api/v1/repositories/{repository_id}
Remove repository metadata and associated index data.

## 4. Planned Indexing Endpoints

### POST /api/v1/repositories/{repository_id}/index
Start repository indexing.

### GET /api/v1/indexing-jobs/{job_id}
Retrieve indexing job status and progress.

## 5. Planned Search Endpoint

### POST /api/v1/search

Proposed request:
{
  "query": "Find code that validates an email address",
  "top_k": 10,
  "language": "python",
  "repository_id": null
}

Proposed response:
{
  "query": "Find code that validates an email address",
  "results": [
    {
      "chunk_id": "chunk-uuid",
      "repository_id": "repository-uuid",
      "file_path": "src/validators.py",
      "language": "python",
      "symbol_name": "validate_email",
      "start_line": 10,
      "end_line": 24,
      "score": 0.91,
      "snippet": "..."
    }
  ]
}

Scores and example values above are illustrative, not measured results.

## 6. Error Responses
Use consistent JSON error responses with appropriate HTTP status codes.

- 400: invalid request parameters.
- 404: repository, job, or resource not found.
- 409: conflicting repository registration or indexing state.
- 422: request validation failure.
- 500: unexpected internal failure.
- 503: model or vector index unavailable.

Do not expose stack traces, secrets, or internal filesystem details to clients.

## 7. API Validation
- Enforce query length limits.
- Enforce top_k bounds.
- Validate UUID parameters.
- Validate repository paths.
- Validate language filters against supported languages.
- Use typed Pydantic request and response models.

## 8. API Versioning
Breaking changes should be introduced under a new API version. Existing versioned
routes should remain stable where practical.

Note: Repository, indexing, and search endpoints in this document are design contracts.
They are not implemented in Phase 0.
