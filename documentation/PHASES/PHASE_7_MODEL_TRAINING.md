# Phase 7 — Model Training

## 1. Objective

Implement reproducible training infrastructure for CodeSenseNet using the
custom tokenizer, neural architecture, and dataset pipeline from Phases 4–6.

The implementation must support contrastive learning, explicit relevance
labels, validation-based checkpoint selection, retrieval metrics, and
reproducible execution without pretrained models or external AI APIs.

## 2. Scope

Implemented:

- Immutable and validated training configuration.
- Multi-positive query-to-code contrastive loss.
- Training and validation dataset batching.
- Explicit positive and candidate eligibility masks.
- Retrieval metrics: Recall@K and MRR.
- Atomic model checkpoint saving and restoration.
- AdamW-based training.
- Gradient clipping.
- Validation after each epoch.
- Best-validation-loss model selection.
- Patience-based early stopping.
- Best-model weight restoration.
- CPU, CUDA, and MPS device selection.

## 3. Implementation Files

| File | Responsibility |
|---|---|
| `backend/app/training/__init__.py` | Public package exports |
| `backend/app/training/config.py` | Training configuration |
| `backend/app/training/losses.py` | Contrastive loss |
| `backend/app/training/dataset.py` | Training batches and datasets |
| `backend/app/training/metrics.py` | Retrieval metrics |
| `backend/app/training/checkpoint.py` | Checkpoint persistence |
| `backend/app/training/trainer.py` | Training and validation orchestration |

Tests:

- `backend/tests/test_training_config.py`
- `backend/tests/test_contrastive_loss.py`
- `backend/tests/test_training_dataset.py`
- `backend/tests/test_training_metrics.py`
- `backend/tests/test_training_checkpoint.py`
- `backend/tests/test_trainer.py`

## 4. Training Configuration

The `TrainingConfig` dataclass provides validated settings for:

- Epoch count.
- Query-group batch size.
- Learning rate and weight decay.
- Contrastive temperature.
- Gradient clipping.
- Early-stopping patience and minimum improvement.
- Random seed.
- Worker count setting.
- Maximum sequence length.
- Execution device.

Defaults:

| Parameter | Value |
|---|---:|
| Epochs | 10 |
| Batch size | 16 |
| Learning rate | 0.0002 |
| Weight decay | 0.01 |
| Temperature | 0.07 |
| Gradient clip norm | 1.0 |
| Patience | 3 |
| Minimum delta | 0 |
| Seed | 42 |
| Number of workers | 0 |
| Maximum sequence length | 512 |
| Device | auto |

The worker count is currently a reserved setting and is not used to launch
worker processes.

## 5. Contrastive Objective

`ContrastiveLoss` implements multi-positive query-to-code InfoNCE.

The loss accepts query and code embeddings, a positive mask, and an optional
candidate eligibility mask.

For each query, it compares the log-sum-exp of eligible candidates against
the log-sum-exp of positive candidates. The resulting per-query losses are
averaged.

The explicit candidate mask prevents unlabeled pairs from silently becoming
negative examples.

Every query used by the loss must have at least one positive and one eligible
candidate. Positive candidates must be eligible.

This implementation is query-to-code directional, not symmetric.

## 6. Dataset and Batch Semantics

`TrainingDataset` validates input examples and supports training and
validation partitions.

It groups records by query and constructs batches containing:

- Query identifiers.
- Code chunk identifiers.
- Query input IDs and attention masks.
- Code input IDs and attention masks.
- Positive relevance mask.
- Candidate eligibility mask.

Code candidates are deduplicated within each batch.

Batch size represents the number of query groups. The number of code
candidates may differ from the number of queries.

Only explicitly annotated query-code pairs are eligible candidates.
Unlabeled pairs are masked out rather than assumed negative.

The testing partition is intentionally not accepted by `TrainingDataset`.

## 7. Training Orchestration

`Trainer` coordinates model optimization and validation.

The trainer uses AdamW by default and supports a caller-supplied optimizer.
It seeds Python and PyTorch random generators, selects the configured device,
trains on the training partition, and validates on the validation partition.

Rows without explicit negative candidates are excluded from contrastive
optimization.

Each epoch records training loss, validation loss, query counts, and
retrieval metrics.

The best model is selected by validation loss. Early stopping uses the
configured patience and minimum improvement. The best model weights are
restored at the end of the run.

## 8. Retrieval Evaluation

`evaluate_retrieval` evaluates similarity matrices using positive and
candidate eligibility masks.

It ranks only eligible candidates and calculates:

- Recall@K for requested cutoffs.
- Mean Reciprocal Rank.
- Query count.

The current trainer computes validation retrieval over a shared validation
candidate pool in one batch. This is suitable for the current tested
infrastructure but can consume substantial memory for large datasets.

## 9. Checkpoint Format

`CheckpointManager` uses checkpoint format version 1.

Saved fields include:

- Format version.
- Epoch.
- Best validation loss.
- Model state dictionary.
- Optional optimizer state dictionary.
- Optional metadata.

Checkpoint writes use a temporary file and atomic replacement. Loading
validates the format and uses `weights_only=True`.

The trainer can save a checkpoint when validation loss improves. A complete
training-resume workflow is not implemented.

The caller must preserve the matching tokenizer artifact and model
configuration alongside the checkpoint.

## 10. Reproducibility and Leakage Controls

The training pipeline expects Phase 6 repository-separated partitions.

The tokenizer must be fitted exclusively on training partition text.
Validation and testing text must not update tokenizer vocabulary or BPE
merges.

Training uses the training partition. Validation is used for checkpoint
selection and early stopping. Testing remains reserved for a later evaluation
phase.

Explicit negative annotations must be reviewed for false negatives.

## 11. Validation Results

Phase 7-specific tests:

| Test module | Result |
|---|---:|
| Training configuration | 28 passed |
| Contrastive loss | 14 passed |
| Training dataset | 20 passed |
| Retrieval metrics | 13 passed |
| Checkpoint management | 9 passed |
| Trainer | 10 passed |
| **Total** | **94 passed** |

Full backend suite:

- 628 passed.
- 1 existing Starlette deprecation warning.

Quality checks:

| Check | Result |
|---|---|
| Ruff lint | Passed |
| Ruff format | Passed — 71 files already formatted |
| Python compileall | Passed |
| pip check | No broken requirements |
| git diff --check | Passed |

The warning is from Starlette's deprecated integration with `httpx` through
`starlette.testclient`. It is non-blocking.

## 12. Limitations and Non-Claims

This phase delivers tested training infrastructure, not a trained production
model.

At the time of this phase's implementation:

- No populated production dataset has been confirmed.
- No real-data model training run has been completed.
- No retrieval performance results have been measured.
- No testing-partition evaluation has been performed.
- External dataset license audits remain outstanding.
- Negative candidates may require human semantic review.
- Validation currently evaluates the complete candidate pool in one batch.
- `num_workers` is not currently used.
- Learning-rate scheduling is not implemented.
- Full training resumption is not implemented.

These limitations must be addressed or explicitly documented before
performance claims or deployment.

## 13. Phase Status

Phase 7 implementation and automated validation are complete.

The next phase is Phase 8 — Vector Index.
