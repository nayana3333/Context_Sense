<div align="center">
  <img src="docs/images/logo.svg" width="76" alt="ContextSense logo">
  <h1>ContextSense</h1>
  <p><b>Mental-health text classification with SVM, LSTM, BERT and a transparent, calibrated ensemble that knows when not to answer.</b></p>
  <p>
    <a href="https://github.com/nayana3333/Context_Sense/actions/workflows/ci.yml"><img src="https://github.com/nayana3333/Context_Sense/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.11 and 3.12">
    <img src="https://img.shields.io/badge/Flask-3.1-2D211D?logo=flask&logoColor=white" alt="Flask 3.1">
    <img src="https://img.shields.io/badge/PyTorch-2.13-AD4F35?logo=pytorch&logoColor=white" alt="PyTorch 2.13">
    <img src="https://img.shields.io/badge/tests-177-3a2924" alt="177 tests">
    <img src="https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker ready">
    <img src="https://img.shields.io/badge/Render-blueprint-46E3B7?logo=render&logoColor=white" alt="Render blueprint">
  </p>
  <p>
    <a href="#interface"><b>Interface</b></a> &nbsp;·&nbsp;
    <a href="#at-a-glance"><b>At a glance</b></a> &nbsp;·&nbsp;
    <a href="#evaluation"><b>Evaluation</b></a> &nbsp;·&nbsp;
    <a href="#system-architecture">Architecture</a> &nbsp;·&nbsp;
    <a href="#local-setup">Run it</a> &nbsp;·&nbsp;
    <a href="#api">API</a> &nbsp;·&nbsp;
    <a href="MODEL_CARD.md">Model card</a> &nbsp;·&nbsp;
    <a href="DEPLOYMENT.md">Deployment guide</a> &nbsp;·&nbsp;
    <a href="#limitations">Limitations</a>
  </p>
  <sub>Python · NLP · scikit-learn · PyTorch · Transformers · Flask · Docker · built by Nayana S</sub>
</div>

<br>

ContextSense is an end-to-end NLP system that compares three model families on one seven-class text-classification task and serves them behind a versioned API and a small web app. It combines reproducible evaluation, calibrated confidence, abstention on weak input, token-level explanations, batch processing and an independent safety check in one repository.

It is built for engineering evaluation and education. Labels are dataset categories, not clinical findings, and outputs must not be used for diagnosis, treatment, crisis triage, or decisions affecting a person's rights or access to services.

**Repository:** [github.com/nayana3333/Context_Sense](https://github.com/nayana3333/Context_Sense) · **Maintainer:** [Nayana](https://github.com/nayana3333)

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
- [Deployment](#deployment)
- [Testing and verification](#testing-and-verification)
- [Docker](#docker)
- [Training](#training)
- [Limitations](#limitations)
- [Built with](#built-with)

## Interface

![ContextSense classifier workspace](docs/images/workspace.png)

<table>
  <tr>
    <td width="50%"><img src="docs/images/model-comparison.png" alt="Side-by-side SVM, LSTM, and BERT comparison" /></td>
    <td width="50%"><img src="docs/images/evaluation.png" alt="Validation metrics and error analysis" /></td>
  </tr>
  <tr>
    <td><strong>Model comparison</strong><br />The same statement runs through SVM, LSTM and BERT, with scores, alternatives, explanations and runtime shown side by side.</td>
    <td><strong>Evaluation</strong><br />Saved validation predictions drive the metrics table, confidence intervals, calibration, class balance and common-error analysis.</td>
  </tr>
</table>

## At a glance

| Area | Implementation |
|---|---|
| Task | Seven-class English text classification |
| Dataset | 53,043 labelled statements (52,681 usable after dropping rows with no text) |
| Models | TF-IDF + LinearSVC, PyTorch LSTM, fine-tuned BERT, and the ContextSense ensemble of the three |
| Best single model | BERT: 0.8228 accuracy, 0.8044 macro-F1 on its own validation split |
| Serving | Flask API, Waitress, Docker, health checks, Render Blueprint |
| Interfaces | Single prediction, three-model comparison, batch CSV workflow, evaluation report |
| Explainability | TF-IDF feature contribution (SVM); gradient x input token saliency (LSTM, BERT) |
| Calibration | Per-model temperature scaling; ECE measured on rows not used to fit it |
| Robustness | Unicode normalization, negation handling, Hinglish cues, unsupported-language detection, abstention |
| Quality controls | 177 tests, Ruff, dependency audit, GitHub Actions |

## Evaluation

Macro-F1 is the primary comparison metric because the classes are imbalanced (the largest validation class has about 4,900 samples, the smallest 323 to 370). Each model is scored on its own saved validation split:

| Model | Samples | Accuracy | Macro precision | Macro recall | Macro-F1 | Weighted-F1 | Cohen's κ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BERT** | 15,913 | **0.8228** | **0.7972** | **0.8143** | **0.8044** | **0.8229** | **0.7698** |
| SVM | 15,805 | 0.7699 | 0.7244 | 0.7386 | 0.7306 | 0.7688 | 0.7008 |
| LSTM | 15,805 | 0.7548 | 0.7131 | 0.7000 | 0.7057 | 0.7562 | 0.6799 |

95% Wilson accuracy intervals: BERT 0.8168 to 0.8287, SVM 0.7633 to 0.7764, LSTM 0.7481 to 0.7615.

The three validation sets are not identical, so a like-for-like comparison uses the 4,697 rows that appear in all of them:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| BERT | 0.8244 | 0.8104 |
| SVM | 0.7716 | 0.7260 |
| LSTM | 0.7622 | 0.7101 |

On that common subset all three models agree on 68.2% of rows (SVM and BERT agree on 78.7%).

### Calibrated confidence

Raw model scores are not trustworthy as confidences, so `calibrate.py` fits one temperature per model on half of the validation rows and reports expected calibration error (ECE) on the other, untouched half. Temperature scaling divides every score by the same constant, so it never changes which label wins; accuracy and macro-F1 are unaffected.

| Model | Temperature | ECE before | ECE after |
|---|---:|---:|---:|
| SVM | 0.5 | 0.2461 | 0.0241 |
| LSTM | 3.9 | 0.1971 | 0.0227 |
| BERT | 2.5 | 0.1498 | 0.0485 |

### Evaluation integrity

- SVM and LSTM use a stratified 70/30 split (seed 42) of the cleaned rows. `evaluate.py` reproduces that split from the seed and checks each prediction file's true labels against the dataset row by row, failing loudly on any mismatch.
- The shipped BERT weights come from an earlier training run whose log reported 0.8360 accuracy. Re-scoring those exact weights gives 0.8228, so the benchmark was regenerated from the shipped weights and that lower, reproducible figure is what is reported. Its split is reconstructed from the training seed and cannot be independently verified. Retraining with `bert.py` (shared split, recorded row ids) makes it fully verifiable.
- `calibrate.py` refuses to proceed if the re-computed scores reproduce less than 99.5% of the saved predictions.

### A found-and-fixed correctness bug

LSTM accuracy measured in batches looked healthy, but single-statement accuracy, which is how every API request is scored, was far lower. `nn.LSTM` has no notion of padding, so trailing pad timesteps contaminated the final hidden state whenever a short statement shared a batch with a longer one. The forward pass now uses `pack_padded_sequence`, scores are identical whether a statement is classified alone or in a batch (covered by a test), and the model was retrained.

Everything above is regenerated by:

```bash
python evaluate.py     # metrics, per-class reports, confusion matrices, agreement
python calibrate.py    # temperatures and ECE
```

```text
preds/val_predictions_{svm,lstm,bert}.csv
reports/evaluation_summary.json
reports/classification_report_{svm,lstm,bert}.csv
reports/confusion_matrix_{svm,lstm,bert}.csv
reports/calibration_{svm,lstm,bert}.json
reports/agreement.json
```

## System architecture

```mermaid
flowchart LR
    UI[Web app] --> API[Flask API v1]
    CLIENT[API client] --> API

    API --> VALIDATE[Validation, auth,<br/>rate limiting, request IDs]
    VALIDATE --> TEXT[Text normalization<br/>and language check]
    TEXT --> REGISTRY[Lazy model registry]

    REGISTRY --> SVM[TF-IDF + LinearSVC]
    REGISTRY --> LSTM[PyTorch LSTM]
    REGISTRY --> BERT[Fine-tuned BERT]
    SVM --> ENSEMBLE[ContextSense ensemble<br/>+ short-text guardrail]
    LSTM --> ENSEMBLE
    BERT --> ENSEMBLE

    TEXT --> UNDERSTAND[Theme and input-quality analysis]
    API --> SAFETY[Independent safety check]
    API --> TELEMETRY[Aggregate telemetry and drift]
    API --> FEEDBACK[Structured feedback]
    API -. explicit opt-in .-> OPENROUTER[OpenRouter response layer]

    ENSEMBLE --> UNCERTAINTY[Calibration and abstention]
    UNCERTAINTY --> RESPONSE[Prediction response]
    UNDERSTAND --> RESPONSE
    SAFETY --> RESPONSE
```

The registry reports artifact and runtime state separately. Models load lazily (or at start-up via `PRELOAD_MODELS`), so the SVM path keeps working when a neural artifact or dependency is unavailable, and `ENABLED_MODELS` lets a small deployment serve only what fits in memory.

## What the system supports

### Inference workflows

- **Analyze:** pick a model and inspect its label, calibrated score, alternatives, extracted themes and explanation. SVM explains with TF-IDF contributions; LSTM and BERT with gradient x input token saliency, computed in a separate grad-enabled pass so the fast `inference_mode` path stays fast.
- **Compare:** send one statement to SVM, LSTM and BERT and see agreement, disagreement, score gaps and which models were skipped and why.
- **Batch:** classify up to 32 statements from pasted text, TXT or CSV and export a spreadsheet-safe CSV. Invalid rows are reported by index instead of failing the whole batch.
- **Evaluation:** metrics, per-class precision/recall/F1, confidence intervals, class balance, common errors, confusion matrices, calibration and model agreement.

### Decision and uncertainty handling

Raw SVM, LSTM and BERT outputs stay available as independent results. The default `contextsense` policy averages the available models' probability vectors and applies a narrow correction for very short statements only when an explicit cue is present; the response names the policy, the constituent predictions and any correction applied.

Weak input does not get a confident label. A statement comes back as `needs_clarification` when it is a single word, a link with no personal content, an explicit request for something else ("what is the weather"), repetitive noise, or in an unsupported script or language (non-Latin scripts, and Spanish, French, German, Portuguese or Italian written in Latin letters). Ordinary everyday sentences with no mental-health vocabulary are the Normal class, so they are classified rather than rejected.

The confidence band comes from the calibrated ensemble score, not from rules. On the 4,697 held-out rows shared by all three models the ensemble is right 92.5% of the time at a score of 0.65 or more, 66% between 0.45 and 0.65, and 48% below 0.45. So `high` is 0.65 and above, `medium` is 0.45 to 0.65, and below 0.45 the label is withheld. The band steps down once when the models disagree or the text contains negation, because accuracy is lower in both cases at the same score. A label is also withheld when its only lexical support is negated ("I don't feel anxious anymore"), since bag-of-words style models read the negated cue as evidence for the label.

Measured on the same held-out rows: the system answers 85% of them, 85.2% correct on those it answers (83.1% overall); the answered rows split into `high` 92.9% (58% of rows), `medium` 71.2% (23%) and `low` 59.2% (5%). The underlying model prediction is preserved in the response either way (`decision.model_prediction_preserved`).

### Text handling

Input is NFKC-normalized, curly quotes are folded, negation is handled for cue matching ("not happy" is not a wellbeing cue), common Hinglish phrases are recognised, and non-Latin scripts are reported as unsupported rather than silently misclassified. Cue matching is whole-word and inflection-aware ("overwhelmed" matches "overwhelm", "fined" does not match "fine").

### Privacy and safety boundaries

| Boundary | Behaviour |
|---|---|
| Submitted text | Never stored in telemetry, feedback records or logs |
| Conversation context | Derived labels and themes only, kept for 30 minutes, deletable on request |
| Feedback | Stores request ID, rating, reason code and optional corrected label |
| Safety check | Independent phrase matcher that adds support information and never changes the classifier result |
| OpenRouter | Disabled by default; text is sent only after explicit per-request opt-in |
| Access logs | Method, path, status and duration only; no query string or body |

Safety phrase matching cannot determine intent or imminent danger. It is a support mechanism, not a crisis-assessment model.

## Engineering decisions

| Decision | Reason |
|---|---|
| Fixed seed and verified splits | Evaluation can be reproduced and checked against the dataset |
| Saved predictions | Metrics regenerate without re-running expensive inference |
| Macro-F1 as the lead metric | Prevents the largest classes from dominating the comparison |
| Head-to-head on the common rows | Models validated on different splits are compared fairly |
| Temperature scaling, not retraining | Makes confidence honest without touching the decision boundary or the benchmark |
| ECE reported on held-out rows | The calibration figure is not graded on the data that fitted it |
| `pack_padded_sequence` for the LSTM | The final hidden state depends only on a statement's real tokens |
| Gradient x input explanations | One method works for both LSTM and BERT without architecture-specific tooling |
| Model output separate from product policy | Keeps results inspectable and the benchmark honest |
| Independent safety metadata | Support logic can never silently alter a prediction |
| Lazy loading and `ENABLED_MODELS` | Cheap start-up, isolated failures, and a deployable low-memory configuration |
| Strict CSP, no inline script or style | The front end works under `script-src 'self'`; assets are cache-busted by content hash |
| Git LFS for model weights | Keeps the 438 MB BERT file out of normal Git storage |
| Non-root container, health checks | Smaller blast radius and platform-friendly readiness |

## Repository layout

```text
Context_Sense/
├── app.py                      # Application factory, routes, middleware
├── wsgi.py                     # Waitress / WSGI entry point
├── mental_health/              # Registry, text handling, safety, calibration, telemetry, training utilities
├── templates/                  # base layout, workspace, evaluation, 404
├── static/                     # CSS, browser-side workflows, favicon, openapi.yaml
├── tests/                      # API, contract, robustness, frontend, evaluation-pipeline and model tests
├── configs/training.json       # Shared training configuration
├── results/                    # Versioned model bundles (weights in Git LFS)
├── preds/                      # Saved validation predictions
├── reports/                    # Evaluation, calibration and agreement reports
├── docs/images/                # README screenshots and logo
├── data.csv                    # Source dataset used for training and evaluation
├── evaluate.py                 # Reproducible evaluation entry point
├── calibrate.py                # Temperature scaling and ECE reports
├── svm.py / lstm.py / bert.py  # Model training entry points
├── Dockerfile / docker-compose.yml
├── render.yaml                 # Render Blueprint
├── DEPLOYMENT.md               # Render deployment guide
├── MODEL_CARD.md / SECURITY.md
├── requirements.txt            # Runtime
├── requirements-train.txt      # Retraining and reports
├── requirements-dev.txt        # Tests and linting
└── .github/workflows/ci.yml
```

## Local setup

### Requirements

- Python 3.11 or 3.12
- Git LFS
- About 1.5 GB of free RAM to run all three models (SVM alone needs about 0.2 GB)

Clone the repository and download the model weights:

```bash
git clone https://github.com/nayana3333/Context_Sense.git
cd Context_Sense
git lfs install
git lfs pull
```

Create an environment and install the runtime dependencies. The requirements file pulls the CPU-only PyTorch build.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:PORT = "5001"
python app.py
```

macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
PORT=5001 python app.py
```

Open [http://127.0.0.1:5001](http://127.0.0.1:5001).

## API

Endpoints live under `/api/v1`; the full contract is in [`static/openapi.yaml`](static/openapi.yaml) and is also served at `/api/v1/openapi.yaml`. `/healthz` is a small readiness probe for container platforms (200 when at least one model is ready, 503 otherwise).

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/healthz` | Readiness check |
| `GET` | `/api/v1/health` | Service, model artifact and runtime status |
| `GET` | `/api/v1/models` | Model registry metadata and which models are enabled |
| `GET` | `/api/v1/metrics` | Validation summary |
| `GET` | `/api/v1/evaluation` | Per-class reports, matrices, calibration, audit data and agreement |
| `GET` | `/api/v1/monitoring` | Aggregate latency, usage, errors, feedback and drift indicator |
| `POST` | `/api/v1/predict` | Single prediction |
| `POST` | `/api/v1/predict/batch` | Batch prediction, maximum 32 statements |
| `POST` | `/api/v1/compare` | Run SVM, LSTM and BERT on the same statement |
| `POST` | `/api/v1/conversations` | Create derived-only short-lived context |
| `GET` / `DELETE` | `/api/v1/conversations/{id}` | Read or delete conversation context |
| `POST` | `/api/v1/feedback` | Store structured feedback for a request |

Errors share one shape, `{"error": {"code", "message", "field"}}`, with the right status: `401` bad key, `404` unknown model or route, `413` body over 256 KiB, `422` invalid input, `429` rate limited (with `Retry-After`), `503` model disabled or unavailable.

Example request:

```bash
curl -X POST http://127.0.0.1:5001/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"statement":"I feel anxious and cannot stop worrying.","model":"svm"}'
```

Abridged response:

```json
{
  "model": "SVM",
  "model_version": "svm-v2",
  "label": "Anxiety",
  "confidence": 0.8937,
  "confidence_type": "temperature-scaled softmax-normalized decision score (T=0.5, fit to minimize validation ECE; still not a clinical probability)",
  "top_predictions": [
    {"label": "Anxiety", "score": 0.8937},
    {"label": "Suicidal", "score": 0.0743},
    {"label": "Depression", "score": 0.0252}
  ],
  "explanation": {
    "method": "TF-IDF feature contribution",
    "top_terms": [
      {"term": "anxious", "contribution": 1.6386},
      {"term": "worrying", "contribution": 1.0947}
    ]
  },
  "uncertainty": {"confidence_band": "high", "abstained": false, "top_two_margin": 0.8194},
  "decision": {
    "status": "prediction_available",
    "presented_label": "Anxiety",
    "model_prediction_preserved": "Anxiety"
  },
  "safety": {"high_risk_language": false},
  "request_id": "c7bf10a59cdb4e1ab72aa162c31c44fe"
}
```

The full response also carries `class_scores`, the `understanding` block, `latency_ms` and assistant/conversation state. LSTM and BERT return the same `explanation` shape using token saliency.

## Configuration

The app reads environment variables directly (it does not load a `.env` file); `.env.example` lists every one.

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `5000` | HTTP port |
| `LOG_LEVEL` | `INFO` | Application log level |
| `ENABLED_MODELS` | `svm,lstm,bert` | Models this deployment may serve |
| `PRELOAD_MODELS` | `svm` | Models loaded at start-up; the rest load on first use |
| `TRUST_PROXY_HOPS` | `0` | Reverse proxies in front of the app, so the real client IP is used for rate limiting |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-client fixed-window request limit |
| `CONTEXTSENSE_API_KEY` | unset | Requires `X-API-Key` on `/api/*` (this also blocks the bundled UI) |
| `MONITORING_API_KEY` | unset | Bearer token required for `/api/v1/monitoring` |
| `FEEDBACK_DB` | `instance/feedback.sqlite3` | SQLite feedback store |
| `OPENROUTER_API_KEY` | unset | Enables the optional response layer |
| `OPENROUTER_MODEL` | `openrouter/auto` | Requested OpenRouter model or route |
| `OPENROUTER_TIMEOUT_SECONDS` | `20` | Provider timeout |
| `PUBLIC_BASE_URL` | local URL | Origin used for provider attribution |

Never commit an API key. Use an environment variable or managed secret store and rotate any credential that has appeared in chat, logs, screenshots or source control.

### Optional OpenRouter response layer

Local classification is the default path. When `OPENROUTER_API_KEY` is set, a user may explicitly opt in to sending the current statement to OpenRouter for supportive wording. The generated reply follows a validated JSON schema, cannot change the local classification or safety result, reports usage to aggregate telemetry, and falls back to the local result on any authentication, credit, rate-limit, network, timeout or schema failure.

## Deployment

The repository ships a Render Blueprint (`render.yaml`) and a step-by-step guide in [DEPLOYMENT.md](DEPLOYMENT.md): plan sizing from measured memory (SVM about 0.16 GB, all three models about 1.15 GB), Git LFS caveats, environment variables, post-deploy checks and troubleshooting.

## Testing and verification

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pip_audit -r requirements.txt
pytest --cov=mental_health --cov=app --cov-report=term-missing
python evaluate.py
```

The 177 tests cover request validation, API contracts and error shapes, real model inference, model provenance, batch limits, abstention, text normalization and negation, conversation and feedback privacy, safety separation, OpenRouter fallback, rate limiting, the evaluation pipeline (split reproduction and row-id validation), calibration math, and the front-end contract (no inline script, referenced assets exist, strict CSP).

## Docker

```bash
docker compose up --build
```

The image installs CPU-only PyTorch, runs Waitress as a non-root user, exposes `/healthz` as its health check, keeps feedback data in a named volume, and the Compose file applies a 2 GB memory limit. The app is then at [http://127.0.0.1:5001](http://127.0.0.1:5001).

## Training

Install the training extras, then run the scripts. Shared parameters live in `configs/training.json`.

```bash
pip install -r requirements-train.txt
python svm.py
python lstm.py
python bert.py
python evaluate.py
python calibrate.py
```

Training drops rows without text, uses a stratified split, fixes random seeds, and saves preprocessing artifacts with each model. SVM and LSTM can record local MLflow runs if `mlflow` is installed.

The source data is the Kaggle [Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health/data) dataset. Review its provenance and usage terms before redistributing or using it outside this project.

## Limitations

- The dataset combines text from several public sources and may carry annotation, platform, demographic and collection bias.
- The seven labels mix conditions, states and a broad `Normal` category; they are not a clinical taxonomy.
- Validation is a fixed in-distribution split. There is no external, temporal, demographic or cross-platform test set.
- The BERT benchmark is regenerated from the shipped weights, and its split is reconstructed rather than verified (see Evaluation integrity).
- Calibrated scores track how often a model is right at that confidence on this data; they are not clinical probabilities.
- Short, sarcastic, multilingual, indirect or adversarial text can be misclassified. Only English and common Hinglish are supported.
- Class imbalance remains substantial, especially for `Personality disorder` and `Stress`.
- Phrase-based safety checks can miss indirect risk language and can also produce false positives.
- The in-process rate limiter, SQLite feedback store and telemetry suit a single-instance deployment, not a horizontally scaled one.

See [MODEL_CARD.md](MODEL_CARD.md) for model scope and [SECURITY.md](SECURITY.md) for deployment controls and privacy assumptions.

## Built with

| What | Used for |
|---|---|
| Kaggle [Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health/data) (53,043 statements, 7 classes) | Training and evaluation data |
| scikit-learn (TF-IDF, LinearSVC), NumPy, pandas | SVM baseline, splits, metrics |
| PyTorch | LSTM classifier with packed sequences, gradient x input saliency |
| Hugging Face Transformers, Accelerate (`bert-base-uncased`) | Fine-tuned BERT |
| Temperature scaling, expected calibration error | Calibrated confidence, measured on rows not used to fit it |
| Flask, Waitress | Versioned REST API and production server |
| Jinja templates, vanilla JavaScript, strict Content-Security-Policy | Web app with no framework and no inline scripts |
| OpenAPI 3 | API contract in `static/openapi.yaml`, served by the app itself |
| SQLite | Structured feedback store that never keeps input text |
| OpenRouter (optional) | Plain-language response layer with a local fallback |
| Docker, Docker Compose, Render Blueprint, Git LFS | Packaging, deployment and model-weight storage |
| pytest, pytest-cov, Ruff, pip-audit | Tests, lint and dependency audit |
| GitHub Actions | CI: tests and Docker build on every push |
| MLflow (optional) | Local experiment tracking for training runs |

Methods drawn from published work: BERT (Devlin et al., 2019), temperature scaling (Guo et al., 2017), expected calibration error (Naeini et al., 2015).

## Maintainer

**Nayana**: [github.com/nayana3333](https://github.com/nayana3333). Issues are welcome through the [repository](https://github.com/nayana3333/Context_Sense).
