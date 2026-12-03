# Dataset Strategy

## 1. Objective

Build a clean, legally usable dataset of natural-language descriptions paired
with relevant source-code snippets.

The dataset pipeline must preserve provenance, support multiple programming
languages, prevent repository-level leakage, and provide reproducible
training, validation, and testing partitions.

## 2. Candidate Sources

Potential sources include:

- CodeSearchNet.
- CoSQA.
- StaQC.
- Public GitHub repositories with clearly documented compatible licenses.
- Project-created query-code examples for controlled evaluation.

Dataset availability, language coverage, license terms, and redistribution
rules must be checked before downloading or using any source.

CodeSearchNet's commonly used language subset does not cover every target
language. Additional permitted sources or carefully documented project-created
examples will be needed for complete JavaScript, TypeScript, and C++ coverage.

No external dataset download or license verification is claimed by the current
implementation.

## 3. Dataset Record

The normalized record is implemented in
`backend/app/schemas/dataset.py`.

Fields:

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

Relevance is binary: `1` for a positive pair and `0` for a negative candidate.

Query and code repository identifiers are separate because some datasets may
provide a query and its relevant code from different repositories.

Do not assume that every repository or dataset permits redistribution of raw
source code.

## 4. Data Cleaning

The dataset preparation workflow must:

- Remove empty query and code records.
- Remove malformed records.
- Normalize line endings.
- Remove exact duplicates.
- Detect near-duplicate code where practical.
- Enforce maximum token and sequence limits.
- Preserve language and provenance metadata.
- Avoid deleting meaningful code syntax during normalization.

The current schema and validator enforce structural requirements and metadata
consistency. Full-corpus cleaning and near-duplicate auditing remain future
data-ingestion responsibilities.

## 5. Data Splitting

Split by repository or another source-group identifier, not by randomly
distributing individual examples. This reduces leakage from duplicated or
related files.

Required partitions:

- Training.
- Validation.
- Testing.

The test set must remain untouched during model development and hyperparameter
tuning.

Implemented in `backend/app/services/dataset_splitter.py`.

The splitter groups connected query and code repositories into the same
partition. This prevents linked repositories from being assigned to different
partitions.

Default ratios are:

- Training: 80%.
- Validation: 10%.
- Testing: 10%.

Ratios are approximate when connected components have unequal sizes. Keeping
connected repositories together takes priority over exact partition sizes.

## 6. Positive Example Construction

Implemented in `backend/app/services/dataset_builder.py`.

The builder matches query records to code chunks and creates positive
`DatasetExample` records.

It validates identifiers, repository provenance, and partition assignments.
Matched query and code repositories must belong to the same partition.
Unmatched queries are returned separately for inspection.

Example identifiers are deterministic.

## 7. Negative Examples

The implemented negative sampler supports:

- Random negatives from unrelated candidates.
- Same-language candidates.
- Cross-language candidates where appropriate.
- Lexically similar candidates.

Implemented in `backend/app/services/negative_sampler.py`.

Sampling uses configurable per-query quotas and a deterministic seed.
Candidates are restricted to the query's partition, and known positive chunks
are excluded.

### Negative-label limitation

Lexically similar candidates are selected using token overlap and identifier
normalization. Lexical similarity does not prove semantic incorrectness.

A candidate not known to be positive may still be relevant. Negative candidates
must be reviewed or evaluated with additional relevance judgments before they
are treated as ground-truth negatives.

## 8. Data Leakage Prevention

Required safeguards:

- Split repositories before generating derived examples.
- Keep linked repositories within one partition.
- Keep near-duplicate groups within one partition.
- Build vocabulary from training data only.
- Mine training negatives from training data.
- Do not tune on test results.
- Document any shared upstream dataset sources.

The implemented builder rejects matched query-code pairs that cross partitions.
The negative sampler restricts candidate selection to the query's partition.
The dataset validator checks repository partition consistency.

Repository splitting alone does not detect every possible duplicate across
unrelated repositories. Corpus-wide duplicate auditing remains necessary.

## 9. Dataset Validation

Implemented in `backend/app/services/dataset_validator.py`.

The validator checks:

- Dataset record types.
- Unique example identifiers.
- Duplicate query-code pairs.
- Repository partition leakage.
- Expected partition membership.
- Query metadata consistency.
- Chunk content and provenance consistency.
- Positive-pair identifier consistency.
- Positive examples for represented pair groups.

It returns total, positive, negative, repository, and language statistics.

Structural validation does not establish semantic correctness of negative
candidates.

## 10. Dataset Serialization and Storage

Implemented in `backend/app/services/dataset_serializer.py`.

The serializer provides deterministic JSONL serialization, strict
deserialization, atomic file replacement, and partition-aware save/load
operations.

Storage layout:

```text
datasets/
├── raw/
├── processed/
├── training/
├── validation/
└── testing/
```

Partition-specific records are stored as `examples.jsonl` within their
respective directories.

Large raw datasets and generated training artifacts should not be committed
to Git unless their size and redistribution rights explicitly permit it.

## 11. Initial Pilot

The original planning target is a small, auditable pilot:

- Approximately 5,000 positive pairs if suitable data is available.
- A repository-level training/validation/test split.
- A small negative pool.
- Language coverage report.
- Duplicate and license audit.

These are planning targets, not claims about currently available data or
completed dataset volume.

Expand only after the pipeline and evaluation process are working.

## 12. Dataset Documentation

For each external source, record:

- Dataset name and version.
- Download or access date.
- Official source.
- License and terms.
- Included languages.
- Number of usable examples.
- Cleaning operations.
- Exclusion reasons.
- Train/validation/test counts.

Do not use external data until its terms and intended use have been reviewed.

## 13. Tokenizer Fitting

The custom tokenizer must be trained only from the training partition.

- Split repositories or source groups before tokenizer fitting.
- Fit BPE merge rules and vocabulary entries using training samples only.
- Do not use validation or test examples to update the tokenizer.
- Use the same serialized tokenizer artifact for validation, testing, and
  inference.
- Record the tokenizer format version and fitting configuration with model
  artifacts.

See [Custom Tokenizer and Vocabulary System](TOKENIZER.md).

## 14. Implementation Status

Phase 6 provides the following dataset infrastructure:

- Immutable dataset schemas and query records.
- Positive query-code example construction.
- Deterministic repository-level partitioning.
- Random, same-language, cross-language, and lexical negative candidate
  sampling.
- Deterministic JSONL serialization and partition-specific persistence.
- Dataset integrity and leakage validation.

Phase 6 dataset-specific tests: 165 passed.

Full backend tests after implementation: 534 passed, with one existing
Starlette deprecation warning.

The implementation does not claim that external datasets have been ingested,
that license audits have been completed, or that a production dataset has
been assembled.

See [Phase 6 — Dataset Construction](PHASES/PHASE_6_DATASET_CONSTRUCTION.md)
for implementation details and limitations.

## 15. Training Integration

Phase 7 provides `TrainingDataset` and `TrainingBatch` in
`backend/app/training/dataset.py`.

The training dataset accepts validated examples from the training or
validation partition. The testing partition is deliberately excluded from
this interface.

Batches group examples by query, deduplicate code candidates, and construct
explicit positive and candidate eligibility masks.

Only explicitly annotated query-code pairs are eligible for the contrastive
objective. Unlabeled pairs are not assumed to be negative.

The trainer excludes query rows that do not have at least one eligible
negative candidate. Positive-only groups can exist in the dataset but cannot
contribute to contrastive optimization without eligible negatives.

The tokenizer must be fitted using training partition text only. Validation
and testing records must not be used to update BPE merges or vocabulary
entries.

The same serialized tokenizer artifact must be used for validation and
subsequent inference.

See [TRAINING.md](TRAINING.md) and
[Phase 7 — Model Training](PHASES/PHASE_7_MODEL_TRAINING.md).

Phase 7 implements the training infrastructure. It does not claim that a
production dataset has been assembled or that a real-data training run has
been completed.
