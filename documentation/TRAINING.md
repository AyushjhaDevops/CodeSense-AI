# CodeSense AI — Model Training

## 1. Objective

Phase 7 implements a reproducible training infrastructure for CodeSenseNet.

The training pipeline connects:

- The custom tokenizer and sequence encoder from Phase 4.
- The CodeSenseNet dual-encoder architecture from Phase 5.
- The validated dataset partitions from Phase 6.
- A multi-positive query-to-code contrastive learning objective.
- Validation-based retrieval metrics and checkpoint selection.

The implementation uses PyTorch and project-owned components. It does not
download pretrained models, use pretrained tokenizers, or call external AI
inference APIs.

This document describes implemented training infrastructure. It does not
claim that a production dataset has been assembled or that a real model
training run has been completed.

## 2. Package Structure

Implementation is located in `backend/app/training/`.

| Module | Responsibility |
|---|---|
| `config.py` | Immutable training configuration and validation |
| `losses.py` | Multi-positive query-to-code contrastive loss |
| `dataset.py` | Training batches, query grouping, and relevance masks |
| `metrics.py` | Retrieval metrics |
| `checkpoint.py` | Atomic checkpoint persistence and restoration |
| `trainer.py` | Training loop, validation, early stopping, and best-model restoration |
| `__init__.py` | Public training package exports |

## 3. Training Configuration

`TrainingConfig` is an immutable configuration object.

Default values:

| Parameter | Default |
|---|---:|
| Epochs | 10 |
| Batch size | 16 |
| Learning rate | 0.0002 |
| Weight decay | 0.01 |
| Contrastive temperature | 0.07 |
| Gradient clipping norm | 1.0 |
| Early-stopping patience | 3 |
| Minimum improvement delta | 0 |
| Random seed | 42 |
| Number of workers | 0 |
| Maximum sequence length | 512 |
| Device | auto |

The configuration validates numeric values, rejects invalid types and
non-finite values, and restricts the device setting to `auto`, `cpu`, `cuda`,
or `mps`.

Automatic device selection prefers CUDA, then MPS, then CPU. An explicitly
requested unavailable CUDA or MPS device raises a training error.

The `num_workers` field is reserved configuration at this stage. The current
batching implementation does not use a PyTorch DataLoader or worker
processes.

## 4. Contrastive Learning Objective

Implemented in `losses.py` as `ContrastiveLoss`.

The objective is multi-positive query-to-code InfoNCE.

For each query:

1. Compute similarities between its query embedding and code embeddings.
2. Divide similarities by the configured temperature.
3. Include only explicitly eligible candidates in the denominator.
4. Treat every explicitly labeled positive candidate as positive.
5. Calculate the difference between the log-sum-exp of eligible candidates
   and the log-sum-exp of positive candidates.
6. Average the loss across queries.

The implementation accepts:

- Query embeddings.
- Code embeddings.
- A positive relevance mask.
- An optional candidate eligibility mask.

The candidate mask is important for avoiding accidental treatment of
unlabeled query-code pairs as negatives.

Every query must have at least one positive and at least one eligible
candidate. Positive candidates must also be eligible candidates.

This is a query-to-code objective. It is not a symmetric
query-to-code/code-to-query loss.

## 5. Training Dataset and Batching

Implemented in `dataset.py`:

- `TrainingBatch`
- `TrainingDataset`

The training dataset consumes validated `DatasetExample` records and a
project-provided sequence encoder.

It supports the training and validation partitions. The testing partition
is deliberately not supported by this training dataset interface.

The dataset:

- Groups examples by query.
- Encodes query and code text into model input sequences.
- Deduplicates code candidates within a batch.
- Builds positive relevance masks.
- Builds explicit candidate eligibility masks.
- Supports deterministic shuffling.
- Supports dropping incomplete query-group batches.

Batch size controls the number of query groups, not the number of unique
code candidates.

A candidate is eligible only when an explicit annotation exists for that
query-code pair. Unlabeled pairs are not automatically converted into
negative examples.

Positive-only query groups can be represented by the dataset. The trainer
excludes rows without an eligible negative candidate from contrastive
optimization.

## 6. Training Loop

Implemented in `trainer.py` as `Trainer`.

The trainer:

- Accepts a `CodeSenseNet` model and `TrainingConfig`.
- Uses AdamW when an optimizer is not supplied.
- Seeds Python and PyTorch random number generators.
- Resolves the execution device.
- Trains over training batches.
- Clips gradients to the configured norm.
- Validates after each epoch.
- Tracks validation loss and retrieval metrics.
- Selects the best model using validation loss.
- Supports patience-based early stopping.
- Restores the best model weights after training.

The public result structures are:

- `EpochResult`: per-epoch loss, query counts, and retrieval metrics.
- `TrainingResult`: training history, best epoch, best validation loss,
  early-stopping status, checkpoint path, and best metrics.
- `TrainingError`: training and validation failures.

Training and validation datasets must use their corresponding partitions.

The trainer requires usable explicit negative candidates. It raises an error
when a training or validation run cannot produce valid contrastive rows.

## 7. Validation and Retrieval Metrics

Implemented in `metrics.py`:

- `RetrievalMetrics`
- `evaluate_retrieval(...)`

The evaluator receives:

- A query-by-code similarity matrix.
- A positive relevance mask.
- A candidate eligibility mask.
- Requested retrieval cutoffs.

Only eligible candidates participate in ranking.

Implemented metrics:

### Recall@K

The proportion of relevant candidates retrieved within the top K positions,
divided by the total number of relevant candidates for that query.

### Mean Reciprocal Rank (MRR)

The mean reciprocal rank of the first relevant result across evaluated
queries.

`RetrievalMetrics.as_dict()` provides a serialization-friendly mapping
containing recall values, MRR, and query count.

The current trainer evaluates the validation candidate pool as one batch.
This gives validation queries a shared candidate pool, but memory use grows
with the number of validation queries and unique code candidates.

Large validation datasets may therefore require a future batched or
memory-efficient evaluation implementation.

## 8. Checkpoint Management

Implemented in `checkpoint.py`:

- `CheckpointManager`
- `CheckpointError`

Checkpoint format version: `1`.

A checkpoint stores:

- Format version.
- Epoch.
- Best validation loss.
- Model state dictionary.
- Optional optimizer state dictionary.
- Optional metadata.

Saving uses a temporary file in the destination directory followed by an
atomic replacement. The implementation flushes and synchronizes the
temporary file before replacement.

Loading validates the checkpoint structure and format version before
restoring model state. Optimizer state can also be restored when supplied.

The loader uses PyTorch's `weights_only=True` loading mode.

The trainer saves a checkpoint when a new best validation loss is observed,
if a checkpoint path is supplied.

The current trainer does not expose a complete training-resume workflow.
Checkpoint persistence and restoration should not be interpreted as a
verified resume-from-interruption feature.

The tokenizer artifact and model configuration must be versioned and retained
alongside model artifacts. The caller is responsible for supplying the
appropriate metadata and preserving the matching tokenizer artifact.

## 9. Data Leakage and Reproducibility

The training pipeline relies on the Phase 6 repository-level partitioning
and dataset validation.

Required safeguards:

- Fit tokenizer vocabulary and BPE merges using training data only.
- Do not fit or update tokenizer state using validation or testing data.
- Use the serialized training-fitted tokenizer for validation and inference.
- Train only on the training partition.
- Select checkpoints using validation data.
- Do not use the testing partition for training or hyperparameter selection.
- Keep explicit relevance annotations and provenance metadata.
- Review negative candidates for false negatives.

The testing partition remains reserved for a future evaluation phase.

## 10. Testing and Validation

Phase 7 test modules:

- `test_training_config.py`
- `test_contrastive_loss.py`
- `test_training_dataset.py`
- `test_training_metrics.py`
- `test_training_checkpoint.py`
- `test_trainer.py`

Phase 7-specific tests:

- 94 passed.

Full backend validation:

- 628 passed.
- 1 existing Starlette deprecation warning.

Quality checks:

- Ruff lint passed.
- Ruff format check passed.
- Python compile check passed.
- Dependency check passed.
- Git whitespace check passed.

The existing warning concerns Starlette's use of `httpx` through
`starlette.testclient`. It is non-blocking and does not indicate a failed
test.

## 11. Current Limitations

Phase 7 implements and tests the training infrastructure. It does not yet
provide:

- A populated production dataset.
- Verified external dataset ingestion or license audits.
- Human-reviewed relevance judgments for every negative candidate.
- A completed real-data training run.
- Measured retrieval performance.
- A completed test-set evaluation.
- Learning-rate scheduling.
- DataLoader worker-process execution.
- Memory-efficient large-scale validation.
- A complete training-resume workflow.

No model-quality or retrieval-performance claim should be made until a
documented dataset has been prepared and a reproducible training and
evaluation experiment has been completed.

## 12. Public API

The package exports:

- `TrainingConfig`
- `ContrastiveLoss`
- `TrainingBatch`
- `TrainingDataset`
- `RetrievalMetrics`
- `evaluate_retrieval`
- `CheckpointManager`
- `CheckpointError`
- `Trainer`
- `TrainingError`
- `EpochResult`
- `TrainingResult`

Import these components from `app.training`.

See the implementation in `backend/app/training/` and the Phase 7 tests
in `backend/tests/`.

## 13. Next Phase

Phase 8 — Vector Index.

The next phase will implement persistent vector indexing for CodeSenseNet
embeddings. It must preserve the relationship between indexed vectors,
code chunks, repository metadata, and model/tokenizer versions.
