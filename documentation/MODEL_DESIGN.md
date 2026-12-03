# CodeSenseNet — Neural Model Design

## 1. Objective

Learn a shared embedding space in which a natural-language description and
its relevant source-code implementation have high semantic similarity.

The model is named CodeSenseNet and uses a custom dual-encoder architecture.

## 2. Model Architecture

CodeSenseNet contains:

- Query encoder: processes natural-language queries.
- Code encoder: processes tokenized source-code chunks.
- Shared embedding layer and encoder stack.
- Separate query and code projection heads.
- A shared output embedding space.

The initial implementation shares the embedding and encoder parameters.
Query and code projection heads have separate parameters.

This architecture provides a common representation backbone while allowing
the two input paths to learn task-specific projections.

## 3. Input Processing

The project-owned tokenizer supports natural-language input and five source
languages:

- Python
- JavaScript
- TypeScript
- Java
- C++

It uses a custom lexer and byte-level BPE. BPE merges operate within
individual lexical units, and vocabulary construction uses training data only.

See [TOKENIZER.md](TOKENIZER.md) for tokenizer implementation details.

Implemented special tokens:

- PAD (ID 0)
- UNK (ID 1)
- BOS (ID 2)
- EOS (ID 3)

A separator token is not currently implemented. The vocabulary reserves all
256 single-byte tokens after the four special tokens.

The tokenizer supports versioned JSON serialization. Its vocabulary and
configuration must be versioned with every model checkpoint.

## 4. Model Configuration

The initial experimental configuration is:

| Parameter | Value |
|---|---:|
| Model dimension | 256 |
| Attention heads | 8 |
| Encoder layers | 4 |
| Feed-forward dimension | 1024 |
| Maximum sequence length | 512 |
| Projection dimension | 256 |
| Dropout | 0.1 |
| Padding token ID | 0 |

These are starting hyperparameters, not guaranteed optimal values.
The vocabulary size is supplied through the model configuration.

## 5. Embedding Layer

Implemented in `backend/app/models/embeddings.py`.

Each token ID maps to a trainable vector of dimension `d_model`.
Trainable positional embeddings represent token order.

The embedding layer combines token and positional representations and
applies dropout.

## 6. Custom Transformer Encoder

The encoder implementation is in:

- `backend/app/models/attention.py`
- `backend/app/models/feed_forward.py`
- `backend/app/models/encoder.py`

Each encoder block contains:

1. Multi-head self-attention.
2. Residual connection.
3. Layer normalization.
4. Position-wise feed-forward network.
5. Residual connection.
6. Layer normalization.

Scaled dot-product attention is:

\[
Attention(Q,K,V) =
softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

The attention implementation applies key-padding masks. Padded query
positions are zeroed by the encoder blocks. Fully padded sequences are
rejected.

The implementation manually constructs attention and encoder operations.
It does not use `torch.nn.Transformer`, `torch.nn.TransformerEncoder`,
`torch.nn.TransformerDecoder`, or `torch.nn.MultiheadAttention`.

Standard PyTorch modules such as `nn.Linear`, `nn.Embedding`,
`nn.LayerNorm`, and `nn.Dropout`, along with PyTorch autograd, are allowed.

## 7. Dual Encoder and Projection

Implemented in `backend/app/models/dual_encoder.py`.

`CodeSenseNet` owns a shared embedding layer and encoder stack. It exposes
separate query and code encoding methods:

- `encode_queries(...)`
- `encode_code(...)`

Each path uses its own projection head.

The `forward(...)` method returns a dictionary containing
`query_embeddings` and `code_embeddings`.

The query and code inputs may have different batch sizes.

## 8. Pooling and Normalization

The model uses masked mean pooling to obtain a fixed-size representation.

Padding positions are excluded from the pooling calculation. Each pooled
representation passes through a projection MLP with GELU activation.

The projected vectors are L2-normalized to support similarity comparisons
in the shared embedding space.

## 9. Attention Mask Convention

The tokenizer's sequence encoding uses:

- `1` for valid tokens.
- `0` for padding.

The model accepts this convention and boolean masks. If an attention mask
is supplied, it must agree with the token IDs and configured padding token.

The model derives a padding mask internally for attention operations.

## 10. Training Objective — Planned

The planned training objective is symmetric contrastive learning on positive
query-code pairs.

For a batch of N positive pairs:

1. Encode the queries.
2. Encode the corresponding code chunks.
3. Calculate normalized query-code similarities.
4. Apply temperature scaling.
5. Calculate query-to-code cross-entropy.
6. Calculate code-to-query cross-entropy.
7. Average both directional losses.

The symmetric objective is planned for the training phase; it is not part
of the currently implemented neural architecture.

Training data is expected to include:

- Positive query-code pairs.
- Random negatives.
- Hard negatives selected from semantically or lexically similar but
  incorrect chunks.

Hard negatives must be checked carefully to avoid treating valid solutions
as incorrect examples.

## 11. Training Controls — Planned

The training pipeline should support:

- Fixed random seeds.
- Training-only vocabulary construction.
- Repository-level data splits.
- Validation-based checkpoint selection.
- Learning-rate scheduling.
- Gradient clipping.
- Early stopping where appropriate.
- Checkpoint and optimizer-state persistence.
- Experiment configuration logging.

These controls will be implemented in the dataset and training phases.

## 12. Evaluation — Planned

Evaluate against:

- Keyword-search baseline.
- TF-IDF baseline.
- Custom CodeSenseNet.
- Hybrid semantic and lexical ranking.

Metrics:

- Precision@1
- Precision@5
- Recall@5
- Mean Reciprocal Rank
- NDCG@10
- Query latency

## 13. Model Artifact Versioning

Each model artifact must record:

- Model architecture version.
- Vocabulary version.
- Embedding dimension.
- Maximum sequence length.
- Training dataset version.
- Training configuration.
- Checkpoint identifier.

The tokenizer artifact must be retained with the model checkpoint so
inference uses the same token-to-ID mapping and merge rules as training.

## 14. Dependencies and Compute

The backend declares PyTorch and NumPy dependencies.

The initial development and validation environment uses CPU-only PyTorch.
CUDA availability is not assumed by the model design.

The architecture should remain testable and reproducible on CPU before
larger training workloads are introduced.

## 15. Risks

- Limited training data can reduce semantic generalization.
- Cross-language pairs may be difficult to align.
- Long source-code chunks may exceed sequence limits.
- Hard-negative mining can introduce false negatives.
- Training from scratch may require substantial compute.

The initial implementation prioritizes a reproducible small-scale baseline
before increasing dataset size or model complexity.

## 16. Implementation Status

The custom neural architecture is implemented in
`backend/app/models/` and has dedicated tests in `backend/tests/models/`.

The complete backend test suite passed with 369 tests after Phase 5
implementation.

Dataset construction, contrastive training, checkpoint management,
vector indexing, and semantic retrieval remain future phases.
