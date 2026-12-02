# CodeSenseNet — Neural Model Design

## 1. Objective
Learn a shared embedding space in which a natural-language description and its relevant
source-code implementation have high similarity.

## 2. Model Type
A custom dual-encoder neural network:
- Query encoder: encodes natural-language queries.
- Code encoder: encodes tokenized source-code chunks.
- Projection heads: map both representations into a shared embedding space.

The initial experiment will share the embedding and Transformer encoder parameters.
The design may later compare shared and separate encoder weights.

## 3. Input Processing
A custom tokenizer will be developed for both natural-language and source-code input.
It will support identifiers, punctuation, operators, keywords, literals, and subword-like
splitting rules. Vocabulary construction will use only the training corpus.

Special tokens:
- PAD
- UNK
- BOS
- EOS
- SEP

The vocabulary and tokenizer configuration must be versioned with every checkpoint.

## 4. Embedding Layer
Each token ID is mapped to a trainable vector of dimension d_model.
Positional embeddings represent token order.

Initial experimental configuration:
- d_model: 256
- attention heads: 8
- encoder layers: 4
- feed-forward dimension: 1024
- maximum sequence length: 512
- projection dimension: 256

These are starting hyperparameters, not guaranteed optimal values.

## 5. Transformer Encoder Block
Each encoder block contains:
1. Multi-head self-attention.
2. Residual connection.
3. Layer normalization.
4. Position-wise feed-forward network.
5. Residual connection.
6. Layer normalization.

Scaled dot-product attention:

Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V

The implementation must apply padding masks so padding tokens do not contribute
to attention or final pooling.

## 6. Manual Implementation Requirement
Implement project-owned PyTorch modules for:
- TokenEmbedding
- PositionalEmbedding
- ScaledDotProductAttention
- MultiHeadAttention
- FeedForwardNetwork
- EncoderBlock
- EncoderStack
- QueryEncoder
- CodeEncoder
- ProjectionHead
- CodeSenseNet

Do not use torch.nn.Transformer or pretrained model libraries. Standard trainable
components such as nn.Linear, nn.Embedding, nn.LayerNorm, nn.Dropout, and PyTorch
autograd are allowed.

## 7. Pooling and Projection
Use masked mean pooling or a documented special-token pooling strategy to obtain a
fixed-size representation. A projection head maps the pooled representation to the
embedding dimension. L2 normalization produces unit-length vectors.

## 8. Training Objective
Use contrastive learning on positive query-code pairs.

For a batch of N pairs, calculate normalized query and code embeddings and their
temperature-scaled similarity matrix. Use a symmetric cross-entropy objective:
- Query-to-code classification.
- Code-to-query classification.

The final loss is the mean of both directions.

Training data should include:
- Positive query-code pairs.
- Random negatives.
- Hard negatives selected from semantically or lexically similar but incorrect chunks.

Hard negatives must be checked carefully to avoid accidentally treating valid solutions
as incorrect examples.

## 9. Training Controls
- Fixed random seeds.
- Training-only vocabulary construction.
- Repository-level data splits.
- Validation-based checkpoint selection.
- Learning-rate scheduling.
- Gradient clipping.
- Early stopping where appropriate.
- Checkpoint and optimizer-state persistence.
- Experiment configuration logging.

## 10. Evaluation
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

## 11. Model Artifact Versioning
Each model artifact must record:
- Model architecture version.
- Vocabulary version.
- Embedding dimension.
- Maximum sequence length.
- Training dataset version.
- Training configuration.
- Checkpoint identifier.

## 12. Risks
- Limited training data can reduce semantic generalization.
- Cross-language pairs may be difficult to align.
- Long source files may exceed sequence limits.
- Hard-negative mining can introduce false negatives.
- Training from scratch may require substantial compute.

The initial implementation must prioritize a reproducible small-scale baseline before
increasing dataset size or model complexity.
