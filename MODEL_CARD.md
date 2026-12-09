# Model Card

## Intended use

ContextSense demonstrates multiclass text classification and ML engineering with SVM, LSTM, BERT and a transparent ensemble of the three. It is intended for education, benchmarking and technical evaluation.

## Prohibited use

Do not use these models for diagnosis, treatment, crisis triage, surveillance, employment, education access, insurance, policing, or any decision affecting a person's rights or care.

## Models

| Model | Version | Notes |
|---|---|---|
| SVM | `svm-v2` | TF-IDF (10,000 features) + LinearSVC |
| LSTM | `lstm-v2` | PyTorch, 128-d embeddings and hidden state, `pack_padded_sequence` |
| BERT | `bert-v1` | Fine-tuned sequence classifier, inputs truncated to 128 tokens |
| ContextSense | n/a | Mean of the available models' probability vectors, a narrow short-text guardrail, and abstention on weak input |

## Classes

Anxiety, Bipolar, Depression, Normal, Personality disorder, Stress and Suicidal.

These are dataset annotations, not clinical findings.

## Data

Kaggle "Sentiment Analysis for Mental Health": 53,043 labelled statements, 52,681 usable after dropping rows with no text. English, from public platforms; review the dataset's provenance and terms before reuse.

## Evaluation

SVM and LSTM are validated on a stratified 70/30 split (seed 42, 15,805 rows). BERT is validated on its own 15,913-row split. Re-scoring the shipped BERT weights reproduces the committed predictions exactly, and gives lower accuracy than that run's training log reported (0.8228 against 0.8360), so the lower figure is the one used.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| BERT | 0.8228 | 0.8044 |
| SVM | 0.7699 | 0.7306 |
| LSTM | 0.7548 | 0.7057 |

On the 4,697 rows common to all three validation sets: BERT 0.8244 / 0.8104, SVM 0.7716 / 0.7260, LSTM 0.7622 / 0.7101 (accuracy / macro-F1). The ContextSense ensemble scores 0.8310 / 0.8150 on the same rows. Its edge over BERT alone (+0.65 points accuracy) is within noise: the paired-bootstrap 95% interval is -0.2 to +1.5 points. What the ensemble adds is a disagreement signal and a score that stays calibrated, which the uncertainty layer uses, not a proven accuracy gain.

Confidence is temperature-scaled per model; expected calibration error on held-out rows is 0.024 (SVM), 0.023 (LSTM) and 0.049 (BERT). Run `python evaluate.py` and `python calibrate.py` for per-class reports, confusion matrices and calibration reports.

## Risks

- Class imbalance may suppress performance on Personality disorder and Stress.
- Source-platform and annotation bias may not generalize to real populations.
- English-centric preprocessing can degrade other languages and dialects; non-Latin scripts are reported as unsupported.
- The BERT validation split is reconstructed from its seed and cannot be independently verified.
- There is no external, temporal or cross-platform validation.
- User-authored mental-health text is highly sensitive.
- False negatives for crisis-related language can cause serious harm if this tool is misused.

## Mitigations

- Prominent non-diagnostic disclaimer.
- Independent high-risk phrase escalation with human-support resources; it never changes the classifier result.
- Abstention (`needs_clarification`) for low-information, unsupported-language, off-task, negation-contradicted and low-confidence (calibrated score below 0.45) input; confidence bands are derived from the calibrated score.
- No input-text retention in telemetry, feedback or logs.
- Calibrated, explicitly labelled score semantics and runtime availability.
- Per-class evaluation, model provenance and explicit limitations.

These mitigations do not make the system suitable for clinical or emergency use.
