# ContextSense

### Mental-health text classification with SVM, LSTM, and BERT

[![CI](https://github.com/nayana3333/Context_Sense/actions/workflows/ci.yml/badge.svg)](https://github.com/nayana3333/Context_Sense/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-2D211D?logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-AD4F35?logo=pytorch&logoColor=white)

ContextSense is an end-to-end NLP system for comparing three model families on the same seven-class text-classification task. It combines reproducible evaluation, versioned inference APIs, uncertainty handling, model explanations, batch processing, and a small web interface in one repository.

The system is designed for engineering evaluation and education. Its labels are dataset categories, not clinical findings, and its outputs must not be used for diagnosis, treatment, crisis triage, or decisions affecting a person’s rights or access to services.

**Repository:** [github.com/nayana3333/Context_Sense](https://github.com/nayana3333/Context_Sense)

**Maintainer:** [Nayana](https://github.com/nayana3333)

## Contents

- [Interface](#interface)
- [At a glance](#at-a-glance)
- [Evaluation](#evaluation)
- [System architecture](#system-architecture)
- [What the system supports](#what-the-system-supports)
- [Engineering decisions](#engineering-decisions)
- [Repository layout](#repository-layout)
- [Local setup](#local-setup)
- [API](#api)
- [Configuration](#configuration)
- [Optional OpenRouter response layer](#optional-openrouter-response-layer)
- [Testing and verification](#testing-and-verification)
- [Docker](#docker)
- [Training](#training)
- [Limitations](#limitations)

## Interface

![ContextSense classifier workspace](docs/images/workspace.png)

<table>
  <tr>
    <td width="50%"><img src="docs/images/model-comparison.png" alt="Side-by-side SVM, LSTM, and BERT comparison" /></td>
    <td width="50%"><img src="docs/images/evaluation.png" alt="Validation metrics and error analysis" /></td>
  </tr>
  <tr>
    <td><strong>Model comparison</strong><br />The same statement is evaluated by SVM, LSTM, and BERT, with score bands, alternatives, explanations, and runtime shown separately.</td>
    <td><strong>Evaluation</strong><br />Saved validation predictions drive the comparison table, confidence intervals, class distribution, and common-error analysis.</td>
  </tr>
</table>

## At a glance

| Area | Implementation |
|---|---|
| Task | Seven-class English text classification |
| Dataset | 53,043 labelled statements (52,681 after dropping rows with no statement text) |
| Validation | ~15.8-15.9K samples; fixed 70/30 split; random seed 42 (exact count varies slightly by model -- see note below) |
| Models | TF-IDF + LinearSVC, PyTorch LSTM, fine-tuned BERT |
| Best result | BERT — 0.8360 accuracy and 0.8106 macro-F1 |
| Serving | Flask API, Waitress, Docker, health checks |
| Interfaces | Single prediction, three-model comparison, batch CSV workflow, evaluation report |
| Explainability | TF-IDF feature contribution (SVM); gradient × input token saliency (LSTM, BERT) |
| Calibration | Per-model temperature scaling, fit to minimize expected calibration error |
| Quality controls | 64 tests, Ruff, dependency audit, GitHub Actions |

## Evaluation

Every model is evaluated against the same saved validation rows. Macro-F1 is the primary comparison metric because the class distribution is imbalanced: the largest validation class contains 4,993 samples and the smallest contains 370.

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Weighted-F1 | Cohen’s κ |
|---|---:|---:|---:|---:|---:|---:|
| **BERT** | **0.8360** | **0.8048** | **0.8185** | **0.8106** | **0.8367** | **0.7871** |
| SVM | 0.7699 | 0.7244 | 0.7386 | 0.7306 | 0.7688 | 0.7008 |
| LSTM | 0.7548 | 0.7131 | 0.7000 | 0.7057 | 0.7562 | 0.6799 |

BERT improves macro-F1 by 8.0 percentage points over the SVM baseline on this split. Its 95% Wilson accuracy interval is 0.8301–0.8417. These figures describe this validation set only; they are not evidence of clinical validity or performance on a new population.

**A found-and-fixed correctness bug:** LSTM's batched validation accuracy (measured with `DataLoader` batches of 32-64) looked fine at ~72-74%, but real single-statement API accuracy -- exactly how every production request is scored -- was only ~50%. The cause: `nn.LSTM` has no notion of padding on its own, so the model's final hidden state was silently contaminated by trailing pad-zero timesteps whenever a shorter statement shared a batch with a longer one. A single statement scored alone has no padding and was therefore evaluated on an out-of-distribution computation the model never saw cleanly during training. Fixed by switching the LSTM forward pass to `pack_padded_sequence`/masked hidden-state extraction across `lstm.py`, `registry.py`, and `calibrate.py`; verified mathematically that scores are now identical whether a statement is classified alone or padded in a batch, then retrained. Single-statement accuracy is now 0.7548, matching the (also-corrected) batched validation number.

**Note on split sizes:** SVM and LSTM were retrained on a corrected dataset load (52,681 usable rows after dropping ~362 rows with missing statement text; validation = 15,805). BERT's weights predate that fix (validation = 15,913) and are scheduled for retraining. Because `scikit-learn`'s stratified shuffling is not guaranteed bit-stable across library versions, these are two different (though same-seed, same-fraction) splits -- so cross-model prediction agreement is temporarily unavailable in the Evaluation dashboard until BERT is retrained on the same corrected split; each model's own accuracy/macro-F1/confusion matrix above remains independently valid.

The committed prediction files and reports are the source of the table above:

```text
preds/val_predictions_{svm,lstm,bert}.csv
reports/evaluation_summary.json
reports/classification_report_{svm,lstm,bert}.csv
reports/confusion_matrix_{svm,lstm,bert}.csv
```

Recompute every metric with:

```bash
python evaluate.py
```

## System architecture

```mermaid
flowchart LR
    UI[Web workspace] --> API[Flask API v1]
    CLIENT[API client] --> API

    API --> VALIDATE[Validation, authentication<br/>and rate limiting]
    VALIDATE --> REGISTRY[Lazy model registry]

    REGISTRY --> SVM[TF-IDF + LinearSVC]
    REGISTRY --> LSTM[PyTorch LSTM]
    REGISTRY --> BERT[Fine-tuned BERT]

    API --> UNDERSTAND[Language, theme and<br/>input-quality analysis]
    API --> SAFETY[Independent safety check]
    API --> TELEMETRY[Aggregate telemetry]
    API --> FEEDBACK[Structured feedback]
    API -. explicit opt-in .-> OPENROUTER[OpenRouter response layer]

    SVM --> RESPONSE[Prediction response]
    LSTM --> RESPONSE
    BERT --> RESPONSE
    UNDERSTAND --> RESPONSE
    SAFETY --> RESPONSE
```

The model registry reports artifact and runtime availability separately. Neural dependencies load only when requested, so the SVM path remains usable when a neural artifact or dependency is unavailable.

## What the system supports

### Inference workflows

- **Single:** select a model and inspect its label, score semantics, top alternatives, extracted themes, and explanation metadata. Every model now returns a real explanation: TF-IDF feature contribution for SVM, and gradient x input token saliency for LSTM and BERT (a fresh, grad-enabled forward pass computed via `torch.autograd.grad`, kept separate from the fast `inference_mode` prediction path).
- **Compare:** send the same statement to SVM, LSTM, and BERT and inspect agreement or disagreement.
- **Batch:** classify up to 32 statements from pasted text, TXT, or CSV and export a spreadsheet-safe CSV report.
- **Evaluation:** review overall metrics, per-class precision/recall/F1, confidence intervals, class balance, common errors, confusion matrices, and model agreement.

### Decision and uncertainty handling

Raw SVM, LSTM, and BERT predictions remain available as independent outputs. The optional `contextsense` policy combines available model scores and applies a narrow short-text correction only when an explicit cue is detected. The response identifies the policy, constituent predictions, and any correction that was applied.

Low-information, out-of-domain, or uncertain inputs can return `needs_clarification` at the product layer without modifying the underlying model prediction. Scores are explicitly reported as model or policy scores, not calibrated probabilities.

### Confidence calibration

`calibrate.py` fits a per-model temperature (grid-searched to minimize expected calibration error, ECE, on a held-out validation split) and `registry.py` applies it before softmax at inference time. Temperature scaling divides every class's raw score by the same constant, so it cannot change which label wins -- accuracy and macro-F1 are exactly as reported in Evaluation -- it only makes the reported confidence value track how often the model is actually right at that confidence level. The Evaluation page's Calibration section shows each model's fitted temperature, ECE before/after, and a reliability diagram. The feature degrades gracefully: if `calibrate.py` hasn't been run for a model, it serves uncalibrated softmax scores exactly as before.

### Privacy and safety boundaries

| Boundary | Behaviour |
|---|---|
| Submitted text | Not stored in built-in telemetry or feedback records |
| Conversation context | Stores derived labels and themes for 30 minutes; never stores raw statements |
| Feedback | Stores request ID, rating, reason code, and optional corrected label |
| Safety check | Adds support information but never changes the classifier result |
| OpenRouter | Disabled by default; text is transmitted only after explicit user opt-in |
| Logs | Use request IDs and aggregate operational fields rather than input text |

Safety phrase matching cannot determine intent or imminent danger. It is a separate support mechanism, not a crisis-assessment model.

## Engineering decisions

| Decision | Reason |
|---|---|
| Fixed split and seed | Keeps comparisons repeatable across model families |
| Saved predictions | Allows metric regeneration without rerunning expensive inference |
| Macro-F1 as the lead metric | Prevents the largest classes from dominating the comparison |
| Lazy model loading | Reduces startup cost and isolates unavailable artifacts |
| Explicit score semantics | Avoids presenting normalized scores as calibrated likelihoods |
| Model output separated from product policy | Preserves inspectability and benchmark integrity |
| Independent safety metadata | Prevents support logic from silently altering predictions |
| Temperature scaling, not retraining | Improves confidence honesty without touching the trained decision boundary or benchmarked accuracy |
| Gradient x input over model-specific hacks | One explanation method (differentiate the predicted logit w.r.t. input embeddings) works for both LSTM and BERT without bespoke tooling per architecture |
| `pack_padded_sequence` for LSTM | Makes the final hidden state depend only on a statement's real tokens, not on which other statements happened to share its batch |
| Graceful degradation over hard failure | The Evaluation API reports each model's own metrics independently and marks cross-model agreement "unavailable" (with a reason) rather than 500ing when validation splits differ in size |
| Git LFS for BERT | Keeps the 418 MB weight file outside normal Git object storage |
| Non-root container | Reduces the privileges available to the serving process |

## Repository layout

```text
ContextSense/
├── app.py                     # Application factory, routes and response assembly
├── wsgi.py                    # Waitress entry point
├── mental_health/             # Registry, inference, safety, telemetry and training utilities
├── templates/                 # Server-rendered interface
├── static/                    # CSS and browser-side workflows
├── tests/                     # API, model, privacy, safety and policy tests
├── configs/training.json      # Shared training configuration
├── results/                   # Versioned model bundles
├── preds/                     # Saved validation predictions
├── reports/                   # Evaluation reports and confusion matrices
├── tools/                     # Artifact-packaging utility
├── evaluate.py                 # Reproducible evaluation entry point
├── calibrate.py                # Per-model temperature scaling and ECE reports
├── svm.py / lstm.py / bert.py  # Model training entry points
├── Dockerfile
├── DEPLOYMENT.md               # Hugging Face Spaces deployment guide
└── .github/workflows/ci.yml
```

## Local setup

### Requirements

- Python 3.11 or 3.12
- Git LFS
- At least 2 GB RAM when running BERT

Clone the repository and download the model weights:

```bash
git clone https://github.com/nayana3333/Context_Sense.git
cd Context_Sense
git lfs install
git lfs pull
```

Create an environment and install dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:PORT = "5001"
python app.py
```

macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
PORT=5001 python app.py
```

Open [http://127.0.0.1:5001](http://127.0.0.1:5001).

## API

All current endpoints use the `/api/v1` prefix. `/healthz` is intentionally small so container platforms can check readiness without loading the full metadata response.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/healthz` | Readiness check |
| `GET` | `/api/v1/health` | Service, model artifact, and runtime status |
| `GET` | `/api/v1/models` | Model registry metadata |
| `GET` | `/api/v1/metrics` | Validation summary |
| `GET` | `/api/v1/evaluation` | Per-class reports, matrices, audit data, and agreement |
| `GET` | `/api/v1/monitoring` | Aggregate latency, usage, errors, feedback, and drift indicator |
| `POST` | `/api/v1/predict` | Single prediction |
| `POST` | `/api/v1/predict/batch` | Batch prediction; maximum 32 statements |
| `POST` | `/api/v1/compare` | Run SVM, LSTM, and BERT on the same statement |
| `POST` | `/api/v1/conversations` | Create derived-only short-lived context |
| `GET` / `DELETE` | `/api/v1/conversations/{id}` | Read or delete conversation context |
| `POST` | `/api/v1/feedback` | Store structured feedback for a request |

Example request:

```bash
curl -X POST http://127.0.0.1:5001/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"statement":"I feel anxious and cannot stop worrying.","model":"svm"}'
```

The response includes the original model label, score type, top three outputs, explanation data, uncertainty state, product-level decision, independent safety result, model version, latency, and request ID.

```json
{
  "model": "SVM",
  "model_version": "legacy-svm-v1",
  "label": "Anxiety",
  "confidence": 0.509,
  "confidence_type": "temperature-scaled softmax-normalized decision score (T=0.5, fit to minimize validation ECE; still not a clinical probability)",
  "top_predictions": [
    {"label": "Anxiety", "score": 0.509},
    {"label": "Depression", "score": 0.228},
    {"label": "Suicidal", "score": 0.222}
  ],
  "explanation": {
    "method": "TF-IDF feature contribution",
    "top_terms": [
      {"term": "anxious", "contribution": 1.4414},
      {"term": "worrying", "contribution": 0.7883}
    ]
  },
  "decision": {
    "status": "prediction_available",
    "presented_label": "Anxiety",
    "model_prediction_preserved": "Anxiety"
  },
  "uncertainty": {
    "abstained": false,
    "confidence_band": "high"
  },
  "safety": {
    "high_risk_language": false
  }
}
```

Values are from the example request above. The excerpt shows the response structure and omits additional fields. LSTM and BERT return the same `explanation` shape via gradient × input token saliency instead of TF-IDF weights.

## Configuration

Copy `.env.example` when you need a reference for local or hosted configuration. The application reads environment variables directly.

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `5000` | HTTP port |
| `LOG_LEVEL` | `INFO` | Application log level |
| `CONTEXTSENSE_API_KEY` | unset | Enables `X-API-Key` protection for API routes |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-client fixed-window request limit |
| `OPENROUTER_API_KEY` | unset | Enables the optional response layer |
| `OPENROUTER_MODEL` | `openrouter/auto` | Requested OpenRouter model or route |
| `OPENROUTER_TIMEOUT_SECONDS` | `20` | Provider timeout |
| `PUBLIC_BASE_URL` | local URL | Provider attribution origin |

Never commit an API key. Use an environment variable or managed secret store and rotate any credential that has appeared in chat, logs, screenshots, or source control.

## Optional OpenRouter response layer

Local classification is the default path. When `OPENROUTER_API_KEY` is configured, a user may explicitly opt in to sending the current statement to OpenRouter for supportive wording. The generated response:

- follows a validated JSON schema;
- cannot change the local classification or safety result;
- reports provider/model and token usage to aggregate telemetry;
- falls back to the local result on authentication, credit, rate-limit, network, timeout, or schema failure.

For Windows local use, `run_secure.ps1` prompts for the key without writing it to a project file.

## Testing and verification

Install the development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the same checks used in CI:

```bash
ruff check app.py mental_health tests tools evaluate.py calibrate.py
python -m pip_audit -r requirements.txt
pytest --cov=mental_health --cov=app --cov-report=term-missing
python evaluate.py
```

The 64-test suite covers request validation, API contracts, real model inference, model provenance, batch limits, abstention, conversation privacy, feedback privacy, safety separation, OpenRouter fallback, legacy route compatibility, and the calibration math itself (softmax temperature scaling, ECE, reliability binning).

## Docker

```bash
docker compose up --build
```

The container:

- installs CPU-only PyTorch;
- runs the application with Waitress;
- uses a non-root user;
- exposes `/healthz` as its health check;
- stores feedback data in a named volume;
- applies a 2 GB memory limit in the Compose configuration.

The application is available at [http://127.0.0.1:5001](http://127.0.0.1:5001).

## Training

Training parameters shared across scripts are stored in `configs/training.json`.

```bash
python svm.py
python lstm.py
python bert.py
python evaluate.py
python calibrate.py  # optional: fits per-model temperature scaling for honest confidence
```

SVM and LSTM can optionally record local MLflow runs when `requirements-mlops.txt` is installed. Training code drops invalid rows, uses a stratified split, fixes random seeds, and saves preprocessing artifacts with the trained model.

The source data is the Kaggle [Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health/data) dataset. Review its provenance and usage terms before redistributing or using it outside this project.

## Limitations

- The source dataset combines text from multiple public datasets and may contain annotation, platform, demographic, and collection bias.
- The seven labels mix conditions, states, and a broad `Normal` category; they should not be interpreted as a clinical taxonomy.
- The validation split is fixed. There is no external, temporal, demographic, or cross-platform validation set.
- Model scores are not calibrated probabilities.
- Short, sarcastic, multilingual, indirect, or adversarial text can be misclassified.
- Class imbalance remains substantial, especially for `Personality disorder` and `Stress`.
- Phrase-based safety checks can miss indirect risk language and can also produce false positives.
- The in-process rate limiter, SQLite feedback store, and aggregate telemetry are suitable for a single-instance demonstration, not a horizontally scaled deployment.

See [MODEL_CARD.md](MODEL_CARD.md) for model scope and [SECURITY.md](SECURITY.md) for deployment controls and privacy assumptions.

## Maintainer

**Nayana** — [github.com/nayana3333](https://github.com/nayana3333)

Contributions and technically specific issue reports are welcome through the [ContextSense repository](https://github.com/nayana3333/Context_Sense).
