# Testing Strategy

## 1. Objectives
Verify correctness, safety, reproducibility, and retrieval quality across all components.

## 2. Backend Tests
Use Pytest.

Test categories:
- Configuration tests.
- API route tests.
- Repository validation tests.
- File discovery tests.
- Language detection tests.
- Parser and chunker tests.
- Tokenizer tests.
- Neural module shape and numerical tests.
- Training loss tests.
- Embedding normalization tests.
- FAISS indexing and retrieval tests.
- Database relationship and cascade tests.
- Hybrid ranking tests.
- Error-handling tests.

## 3. Frontend Tests
Use Vitest and React Testing Library.

Test:
- Application rendering.
- Search form validation.
- Repository list rendering.
- Search result rendering.
- Loading and error states.
- API response handling.
- Empty result state.
- Language filters.

## 4. Neural Model Tests
Verify:
- Output dimensions.
- Padding-mask behavior.
- Attention tensor shapes.
- Finite forward outputs.
- Finite gradients.
- Gradient propagation.
- Embedding L2 norm.
- Query/code embedding dimension compatibility.
- Contrastive loss behavior on a small synthetic batch.
- Save/load checkpoint consistency.

## 5. Retrieval Tests
Use a small deterministic corpus with known relevant results.

Verify:
- Indexed vectors can be retrieved.
- Vector IDs map to the correct chunk IDs.
- Exact and near-duplicate chunks are handled.
- Filters do not return unrelated repositories or languages.
- Ranking is deterministic under fixed inputs and configuration.

## 6. Security Tests
- Reject paths outside permitted repository roots.
- Handle symbolic links safely.
- Ignore excluded directories.
- Never execute scanned source code.
- Handle large and malformed files safely.
- Avoid exposing secrets in errors or logs.

## 7. Evaluation Metrics
- Precision@1.
- Precision@5.
- Recall@5.
- Mean Reciprocal Rank.
- NDCG@10.
- Indexing throughput.
- Query latency.

Define relevance judgments before calculating retrieval metrics.

## 8. Baselines
Compare:
1. Keyword search.
2. TF-IDF retrieval.
3. Custom neural semantic retrieval.
4. Hybrid retrieval.

Use the same held-out evaluation queries and corpus for fair comparisons.

## 9. Reproducibility
Record:
- Dataset version.
- Repository split identifiers.
- Random seeds.
- Model configuration.
- Vocabulary version.
- Hardware and software environment.
- Checkpoint identifier.
- Evaluation script version.

## 10. Quality Gates
A phase cannot be considered complete until:
- Relevant automated tests pass.
- Lint and formatting checks pass.
- Critical failure cases are covered.
- Documentation matches implemented behavior.
- Git changes are reviewed and committed.
