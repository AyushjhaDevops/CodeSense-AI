# Phase 6 — Dataset Construction

## 1. Objective

Implement a deterministic, auditable dataset construction pipeline for
natural-language query and source-code pairs.

The pipeline prepares positive examples, assigns repository-level partitions,
generates negative candidates, persists records in JSONL format, and validates
dataset integrity before model training.

This phase implements the dataset infrastructure. It does not claim that
external datasets have been downloaded, that a production-sized corpus exists,
or that the model has been trained.

## 2. Supported Languages

Dataset records support:

- Python
- JavaScript
- TypeScript
- Java
- C++

Language values are validated against the supported language set.

## 3. Dataset Schema

Implementation: `backend/app/schemas/dataset.py`

The immutable `DatasetExample` record contains:

- `example_id`
- `query_id`
- `query_text`
- `code_text`
- `language`
- `query_repository_id`
- `code_repository_id`
- `file_path`
- `source_dataset`
- `source_license`
- `split`
- `positive_pair_identifier`
- `chunk_id`
- `relevance`

Relevance is binary:

- `1`: positive query-code pair.
- `0`: negative query-code candidate.

Query and code repository provenance are stored independently. This supports
datasets in which a natural-language query and its relevant code originate
from different repositories.

Additional immutable records include `DatasetQuery`, `DatasetBuildResult`,
and `DatasetStatistics`.

Schema validation rejects invalid required fields, unsupported languages,
invalid partitions, and invalid relevance values.

## 4. Positive Example Construction

Implementation: `backend/app/services/dataset_builder.py`

`DatasetBuilder` constructs positive examples by matching dataset queries
to code chunks.

The builder:

- Validates query and chunk types.
- Rejects duplicate query and chunk identifiers.
- Preserves query and code repository provenance.
- Reports unmatched queries.
- Requires repository partition assignments for matched queries and chunks.
- Rejects query-code pairs whose repositories belong to different partitions.
- Produces deterministic example identifiers.
- Returns a structured `DatasetBuildResult`.

Unmatched queries are reported rather than silently converted into examples.

## 5. Repository-Level Dataset Splitting

Implementation: `backend/app/services/dataset_splitter.py`

`DatasetSplitter` assigns repositories to:

- Training
- Validation
- Testing

The default configured ratios are 80%, 10%, and 10%, respectively.

The splitter:

- Uses a configurable randomization seed.
- Produces deterministic assignments.
- Groups connected query and code repositories into the same partition.
- Uses connected components to prevent linked repositories from crossing
  partition boundaries.
- Includes unconnected repositories in the assignment.
- Validates repository metadata and partition assignments.

Partition sizes are approximate when connected components have different
sizes. The splitter prioritizes keeping linked repositories together rather
than breaking components to achieve exact ratios.

Splitting must happen before derived examples and training-only artifacts are
created. Validation and testing data must remain isolated from training.

## 6. Negative Sampling

Implementation: `backend/app/services/negative_sampler.py`

`NegativeSampler` generates negative query-code candidates from existing
positive examples.

Supported candidate categories:

- Random candidates.
- Same-language candidates.
- Cross-language candidates.
- Lexically similar candidates.

The sampler:

- Uses a configurable seed.
- Supports independent per-query quotas.
- Preserves query and candidate provenance.
- Restricts candidates to the query's partition.
- Excludes known positive chunks for the query.
- Avoids duplicate candidate chunks for a query.
- Produces deterministic results independent of input ordering.

### Important limitation

Lexical similarity is a heuristic based on token overlap and identifier
normalization. It does not establish semantic incorrectness.

A sampled candidate may be relevant even if it was not recorded as a known
positive. Negative candidates, especially lexical hard negatives, require
additional review or relevance judgments before being treated as reliable
ground-truth negatives.

## 7. JSONL Serialization

Implementation: `backend/app/services/dataset_serializer.py`

`DatasetSerializer` provides:

- Deterministic JSON serialization.
- Strict schema validation during deserialization.
- JSON Lines serialization and loading.
- Multi-record round trips.
- Atomic file replacement.
- Split-specific persistence and loading.

Partition files use the following layout:

```text
datasets/
├── raw/
├── processed/
├── training/
│   └── examples.jsonl
├── validation/
│   └── examples.jsonl
└── testing/
    └── examples.jsonl
```

Split-specific saving verifies that every record belongs to the requested
partition. Split-specific loading also rejects records assigned to another
partition.

Raw and generated dataset artifacts remain outside version control unless
their size and redistribution rights explicitly permit committing them.

## 8. Dataset Validation

Implementation: `backend/app/services/dataset_validator.py`

`DatasetValidator` checks dataset integrity and returns `DatasetStatistics`.

Validation includes:

- Record type validation.
- Unique example identifiers.
- Duplicate query-code pair detection.
- Repository partition leakage detection.
- Expected partition validation.
- Consistent query metadata.
- Consistent chunk content and provenance.
- Positive-pair identifier consistency.
- At least one positive example for each represented positive-pair group.
- Total, positive, negative, repository, and language statistics.

The validator checks structural integrity and provenance. It does not prove
that a negative candidate is semantically irrelevant.

## 9. Reproducibility and Leakage Prevention

The implementation uses deterministic identifiers, configurable seeds, stable
ordering, and repository-level partition assignments.

Required workflow:

1. Identify source repositories and provenance.
2. Assign repositories to partitions.
3. Build positive examples using the assignments.
4. Generate negative candidates within each partition.
5. Validate each partition.
6. Persist partition-specific JSONL files.
7. Fit tokenizer artifacts using training data only.
8. Keep validation and testing data isolated from training and tuning.

Near-duplicate detection and source-level audits remain important dataset
preparation responsibilities. Repository partitioning alone cannot guarantee
that unrelated repositories do not contain duplicated code.

## 10. Testing and Validation

Phase 6 dataset-specific tests cover schemas, query records, build results,
positive example construction, repository splitting, negative sampling,
serialization, and dataset validation.

Dataset-specific test result:

- 165 passed.

Full backend validation after Phase 6 implementation:

- 534 passed.
- 1 existing Starlette deprecation warning.
- Ruff lint passed.
- Ruff format check passed.
- Python compile check passed.
- Dependency check passed.
- Git whitespace check passed.

## 11. Current Scope and Limitations

This phase implements reusable dataset construction infrastructure.

It does not yet provide:

- Automated downloads or ingestion of CodeSearchNet, CoSQA, StaQC, or other
  external datasets.
- Verification of external dataset licenses.
- A populated production dataset.
- A completed duplicate or near-duplicate audit across a real corpus.
- Human-reviewed semantic labels for all negative candidates.
- Model training or retrieval evaluation.

External source usage must be audited independently. Record dataset versions,
access dates, official sources, license terms, languages, cleaning operations,
exclusion reasons, and partition counts before using external data.

## 12. Phase 7 Result and Next Phase

Phase 7 — Model Training is implemented and automated validation is
complete.

The training infrastructure includes contrastive loss, training and
validation batching, retrieval metrics, checkpoint management, and a
CodeSenseNet trainer.

See [Phase 7 — Model Training](PHASE_7_MODEL_TRAINING.md) and
[TRAINING.md](../TRAINING.md).

No populated production dataset or real-data training run is claimed.

The next phase is Phase 8 — Vector Index.
