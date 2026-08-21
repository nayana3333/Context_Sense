# Model Card

## Intended use

ContextSense demonstrates multiclass text classification and ML engineering with SVM, LSTM, and BERT. It is intended for education, benchmarking, and technical evaluation.

## Prohibited use

Do not use these models for diagnosis, treatment, crisis triage, surveillance, employment, education access, insurance, policing, or any decision affecting a person's rights or care.

## Classes

Anxiety, Bipolar, Depression, Normal, Personality disorder, Stress, and Suicidal.

These are dataset annotations, not clinical findings.

## Evaluation

Saved validation predictions use a 70/30 split with seed 42. BERT has the strongest historical macro-F1 (0.8106), followed by SVM (0.7306) and LSTM (0.7057). Run `python evaluate.py` for per-class reports and confusion matrices.

## Risks

- Class imbalance may suppress performance on Personality disorder and Stress.
- Source-platform and annotation bias may not generalize to real populations.
- English-centric preprocessing can degrade other languages and dialects.
- User-authored mental-health text is highly sensitive.
- False negatives for crisis-related language can cause serious harm if this tool is misused.

## Mitigations

- Prominent non-diagnostic disclaimer.
- Independent high-risk phrase escalation with human-support resources.
- No input-text retention in built-in telemetry.
- Transparent score semantics and runtime availability.
- Per-class evaluation, model provenance, and explicit limitations.

These mitigations do not make the system suitable for clinical or emergency use.
