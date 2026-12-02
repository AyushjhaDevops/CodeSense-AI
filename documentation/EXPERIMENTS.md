# Experiment Plan

## 1. Purpose
Define controlled experiments for evaluating CodeSenseNet and the retrieval pipeline.

## 2. Research Questions
- Does custom semantic retrieval outperform keyword search?
- Does contrastive training improve query-code alignment?
- Does syntax-aware chunking improve retrieval?
- Does hybrid ranking improve results over semantic similarity alone?
- How does embedding dimension affect quality and latency?
- How does training data size affect retrieval quality?
- How does cross-language training affect language-specific performance?

## 3. Baselines
- Keyword matching.
- TF-IDF with cosine similarity.
- Custom neural embedding retrieval.
- Hybrid semantic and lexical ranking.

## 4. Initial Model Configuration
| Parameter | Initial value |
|---|---:|
| Embedding dimension | 256 |
| Attention heads | 8 |
| Encoder blocks | 4 |
| Feed-forward dimension | 1024 |
| Maximum sequence length | 512 |
| Projection dimension | 256 |

All values are experimental starting points and may be changed based on validation results.

## 5. Experiment Groups
### E-01: Retrieval Baselines
Compare keyword and TF-IDF retrieval on a fixed evaluation set.

### E-02: Neural Model Baseline
Train the initial dual encoder and measure retrieval metrics.

### E-03: Chunking Strategy
Compare syntax-aware chunks with fixed-size chunks.

### E-04: Contrastive Learning
Compare training configurations and negative sampling strategies.

### E-05: Embedding Dimension
Compare multiple embedding dimensions while controlling other variables.

### E-06: Hybrid Ranking
Evaluate multiple semantic/lexical weighting configurations on validation data.

### E-07: Language Generalization
Report performance separately for each supported language and across languages.

## 6. Hybrid Ranking
Initial proposed formula:

S_final = alpha * S_semantic + (1 - alpha) * S_lexical

Begin with alpha = 0.8 as an experimental setting. Tune alpha using validation data only.

Scores must be normalized or calibrated before combining them. The exact lexical scoring
method and normalization strategy must be documented.

## 7. Metrics
- Precision@1.
- Precision@5.
- Recall@5.
- MRR.
- NDCG@10.
- Query latency.
- Indexing throughput.
- Memory usage.

## 8. Experiment Record
Each experiment must record:
- Experiment ID.
- Research question.
- Dataset version.
- Train/validation/test split.
- Model configuration.
- Random seed.
- Hardware.
- Training duration.
- Evaluation metrics.
- Checkpoint path.
- Observations and limitations.

## 9. Reporting Rules
- Do not report target metrics as achieved results.
- Do not tune hyperparameters on the test set.
- Report per-language results as well as aggregate results.
- Include failed and negative experiments where they inform design decisions.
- Preserve the configuration required to reproduce every reported result.
