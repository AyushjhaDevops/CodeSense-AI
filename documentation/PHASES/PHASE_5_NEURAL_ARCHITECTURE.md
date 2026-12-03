# Phase 5 — Custom Neural Network Architecture

## 1. Objective

Implement CodeSenseNet, a project-owned PyTorch dual-encoder neural network
for mapping natural-language queries and source-code chunks into a shared
semantic embedding space.

The implementation must use custom neural network modules and must not depend
on pretrained model weights, pretrained Transformer implementations, external
AI APIs, or `torch.nn.Transformer`.

## 2. Architecture Overview

CodeSenseNet uses a shared backbone with separate query and code projection
heads.

The architecture consists of:

1. Token embeddings.
2. Trainable positional embeddings.
3. Multi-head self-attention.
4. Position-wise feed-forward networks.
5. Residual connections and layer normalization.
6. A stack of custom encoder blocks.
7. Masked mean pooling.
8. Separate query and code projection heads.
9. L2-normalized output embeddings.

Both input types use the same embedding layer and encoder stack. Separate
projection heads transform the encoded query and code representations into
the shared embedding space.

## 3. Implemented Components

### 3.1 Model Configuration

File: `backend/app/models/config.py`

Implemented a frozen `ModelConfig` dataclass containing the model
hyperparameters.

Initial configuration:

| Parameter | Default |
|---|---:|
| Vocabulary size | Required |
| Model dimension | 256 |
| Attention heads | 8 |
| Encoder layers | 4 |
| Feed-forward dimension | 1024 |
| Maximum sequence length | 512 |
| Projection dimension | 256 |
| Dropout | 0.1 |
| Padding token ID | 0 |

Configuration validation checks positive dimensions, attention-head
compatibility, vocabulary and padding-token constraints, and dropout range.

### 3.2 Embedding Layers

File: `backend/app/models/embeddings.py`

Implemented:

- `TokenEmbedding`
- `PositionalEmbedding`
- `EmbeddingLayer`

Token embeddings map vocabulary IDs into trainable vectors. Positional
embeddings represent sequence order. The embedding layer combines both
representations and applies dropout.

The token embedding uses the configured padding index. Padding positions
are additionally handled by the attention and pooling masks.

### 3.3 Attention

File: `backend/app/models/attention.py`

Implemented:

- `ScaledDotProductAttention`
- `MultiHeadAttention`

Scaled dot-product attention computes:

\[
Attention(Q,K,V) =
softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

The implementation includes:

- Explicit query, key, and value projections.
- Manual head splitting and merging.
- Scaled attention scores.
- Key-padding masks.
- Optional attention-weight output.
- Safe handling of fully masked key rows.
- Output projection.

The implementation does not use `torch.nn.MultiheadAttention`.

### 3.4 Feed-Forward Network

File: `backend/app/models/feed_forward.py`

Implemented `FeedForwardNetwork` using:

- An input linear projection.
- GELU activation.
- Dropout.
- An output linear projection.

The network operates on the final feature dimension of the encoded sequence.

### 3.5 Encoder

File: `backend/app/models/encoder.py`

Implemented:

- `EncoderBlock`
- `EncoderStack`

Each encoder block contains:

1. Multi-head self-attention.
2. Attention residual connection.
3. Layer normalization.
4. Position-wise feed-forward network.
5. Feed-forward residual connection.
6. Layer normalization.

Padding masks are propagated through the encoder. Padded query positions
are zeroed after each encoder block. Fully padded sequences are rejected.

### 3.6 Dual Encoder

File: `backend/app/models/dual_encoder.py`

Implemented:

- `ProjectionHead`
- `QueryEncoder`
- `CodeEncoder`
- `CodeSenseNet`

`CodeSenseNet` owns one shared embedding layer and one shared encoder stack.

The query and code paths use separate projection heads. This allows both
representations to share the learned backbone while retaining independent
projection parameters.

The model exposes:

- `encode_queries(...)`
- `encode_code(...)`
- `forward(...)`

The forward method returns a dictionary containing:

- `query_embeddings`
- `code_embeddings`

Query and code batches may have different batch sizes.

### 3.7 Pooling and Normalization

The encoded sequence is reduced using masked mean pooling.

Padding positions are excluded from the pooling calculation. The resulting
representation is passed through its corresponding projection head.

The projection head uses an MLP with GELU activation and L2 normalization.

### 3.8 Attention Mask Convention

The model supports the tokenizer's sequence attention-mask convention:

- `1` means a valid token.
- `0` means padding.

Boolean masks are also accepted. Supplied masks must agree with the padding
positions derived from the token IDs.

The model internally converts valid-token masks into padding masks for
attention operations.

## 4. Package Layout

```text
backend/
├── app/
│   └── models/
│       ├── __init__.py
│       ├── config.py
│       ├── embeddings.py
│       ├── attention.py
│       ├── feed_forward.py
│       ├── encoder.py
│       └── dual_encoder.py
└── tests/
    └── models/
        ├── test_config.py
        ├── test_embeddings.py
        ├── test_attention.py
        ├── test_feed_forward.py
        ├── test_encoder.py
        └── test_dual_encoder.py
```

## 5. Dependency and Compute Environment

The backend declares:

- PyTorch: `torch>=2.15,<3.0`
- NumPy: `numpy>=2.2,<3.0`

The implementation was validated using the CPU-only PyTorch installation
in the development environment.

CUDA was not available in that environment. The architecture does not
require CUDA for its tests or CPU execution.

## 6. Design Constraints

The implementation uses standard PyTorch building blocks such as:

- `nn.Linear`
- `nn.Embedding`
- `nn.LayerNorm`
- `nn.Dropout`
- PyTorch tensor operations and autograd

The following built-in Transformer components are not used:

- `nn.Transformer`
- `nn.TransformerEncoder`
- `nn.TransformerDecoder`
- `nn.MultiheadAttention`

No pretrained model or external AI API is used.

## 7. Validation

Full backend validation after the Phase 5 implementation:

| Check | Result |
|---|---|
| Backend test suite | 369 passed |
| Ruff lint | Passed |
| Ruff formatting | Passed; 43 files already formatted |
| Python compilation | Passed |
| Dependency validation | No broken requirements |
| Built-in Transformer scan | No prohibited components found |
| Git whitespace validation | Passed |

The test run reported one Starlette deprecation warning concerning the use
of `httpx` with `starlette.testclient`. It did not cause a test failure.

## 8. Completion Checklist

- [x] Model configuration and validation.
- [x] Token embedding implementation.
- [x] Positional embedding implementation.
- [x] Custom scaled dot-product attention.
- [x] Custom multi-head attention.
- [x] Feed-forward network.
- [x] Encoder block.
- [x] Encoder stack.
- [x] Shared dual-encoder backbone.
- [x] Separate query and code projection heads.
- [x] Masked mean pooling.
- [x] L2-normalized embeddings.
- [x] Padding-mask validation and handling.
- [x] Dedicated model tests.
- [x] Full backend validation.
- [x] Phase documentation.

## 9. Not Yet Implemented

The neural architecture is implemented, but the following training and
retrieval capabilities remain future work:

- Training and validation data pipelines.
- Symmetric contrastive training objective.
- Temperature-scaled similarity loss.
- Optimizer and learning-rate scheduling.
- Checkpoint management and training experiments.
- Vector indexing and semantic retrieval.

These capabilities must be implemented in their respective future phases.
Their inclusion in the model design does not mean they are already operational.

## 10. Subsequent Phase Status

Phase 6 — Dataset Construction — is implemented and validated. The pipeline
provides dataset schemas, positive example construction, repository-level
partitioning, negative candidate sampling, JSONL serialization, and dataset
integrity validation. See [PHASE_6_DATASET_CONSTRUCTION.md](PHASE_6_DATASET_CONSTRUCTION.md)
and [DATASET.md](../DATASET.md).

The next phase is Phase 7 — Model Training.

Phase 7 will use the Phase 4 custom tokenizer, Phase 5 CodeSenseNet
architecture, and Phase 6 validated dataset partitions to implement
reproducible model training.
