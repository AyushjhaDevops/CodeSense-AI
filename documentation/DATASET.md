# Dataset Strategy

## 1. Objective

Build a clean, legally usable dataset of natural-language descriptions paired with
relevant source-code snippets.

## 2. Candidate Sources

Potential sources include:
- CodeSearchNet.
- CoSQA.
- StaQC.
- Public GitHub repositories with clearly documented compatible licenses.
- Project-created query-code examples for controlled evaluation.

Dataset availability, language coverage, license terms, and redistribution rules
must be checked before downloading or using any source.

CodeSearchNet's commonly used language subset does not cover every target language.
Additional permitted sources or carefully documented project-created examples will
be needed for complete JavaScript, TypeScript, and C++ coverage.

## 3. Dataset Record

A normalized record should contain:
- example_id
- query_text
- code_text
- language
- repository_id
- file_path or source identifier where permitted
- source_dataset
- source_license
- split
- positive_pair_identifier

Do not assume that every repository or dataset permits redistribution of raw source
code.

## 4. Data Cleaning

- Remove empty query and code records.
- Remove malformed records.
- Normalize line endings.
- Remove exact duplicates.
- Detect near-duplicate code where practical.
- Enforce maximum token and sequence limits.
- Preserve language and provenance metadata.
- Avoid deleting meaningful code syntax during normalization.

## 5. Data Splitting

Split by repository or another source-group identifier, not by randomly distributing
individual examples. This reduces leakage from duplicated or related files.

Required partitions:
- Training.
- Validation.
- Testing.

The test set must remain untouched during model development and hyperparameter tuning.

## 6. Negative Examples

Create:
- Random negatives from unrelated code.
- Same-language hard negatives.
- Cross-language hard negatives where appropriate.
- Lexically similar but semantically incorrect candidates.

Review the negative sampling procedure to reduce false negatives.

## 7. Initial Pilot

Start with a small, auditable pilot:
- Approximately 5,000 positive pairs if suitable data is available.
- A repository-level training/validation/test split.
- A small negative pool.
- Language coverage report.
- Duplicate and license audit.

These are planning targets, not claims about currently available data. Expand only
after the pipeline and evaluation process are working.

## 8. Data Leakage Prevention

- Split repositories before generating derived examples.
- Keep near-duplicate groups within one partition.
- Build vocabulary from training data only.
- Mine training negatives from training data.
- Do not tune on test results.
- Document any shared upstream dataset sources.

## 9. Dataset Documentation

For each source, record:
- Dataset name and version.
- Download or access date.
- Official source.
- License and terms.
- Included languages.
- Number of usable examples.
- Cleaning operations.
- Exclusion reasons.
- Train/validation/test counts.

## 10. Storage Layout

datasets/
- raw/
- processed/
- training/
- validation/
- testing/

Large raw datasets and generated training artifacts should not be committed to Git
unless their size and redistribution rights explicitly permit it.

## 11. Tokenizer Fitting

The custom tokenizer is trained only from the training partition.

- Split repositories or source groups before tokenizer fitting.
- Fit BPE merge rules and vocabulary entries using training samples only.
- Do not use validation or test examples to update the tokenizer.
- Use the same serialized tokenizer artifact for validation, testing, and inference.
- Record the tokenizer format version and fitting configuration with model artifacts.

See [Custom Tokenizer and Vocabulary System](TOKENIZER.md) for the implementation.
