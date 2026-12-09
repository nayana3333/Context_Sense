# Deploying to Render

ContextSense is a single stateless web service (Flask + Waitress) that loads its model files from the
repository at start-up. There is no database to provision. `render.yaml` in the repo root describes the
service as a Render Blueprint, so the whole setup is one "New → Blueprint" click once you decide to deploy.

> Nothing here has been deployed yet. This guide is the checklist for when you do.

## 1. Pick a plan (memory decides)

Peak memory measured on CPU, one process, after one real prediction per enabled model:

| `ENABLED_MODELS`   | Peak RSS  | Render plan that fits                       |
|--------------------|-----------|---------------------------------------------|
| `svm`              | ~0.16 GB  | Free or Starter (512 MB)                    |
| `svm,lstm`         | ~0.63 GB  | Standard (2 GB) – PyTorch alone is ~0.4 GB  |
| `svm,lstm,bert`    | ~1.15 GB  | Standard (2 GB)                             |

`render.yaml` defaults to the full ensemble on **Standard (about $25/month)**. For a cheaper demo, change
`plan: starter`, set `ENABLED_MODELS=svm` and `PRELOAD_MODELS=svm`. The app handles this cleanly: the UI
marks the other models "benchmark only", the ensemble runs as SVM plus its short-text guardrails, and a
request for a disabled model returns `503` with an explanatory message.

Free-tier services spin down after 15 minutes idle and cold-start on the next visit. Paid plans do not.
Check Render's pricing page before you commit; plan names and prices change.

## 2. Before you push

```bash
git lfs ls-files          # results/BERT/model.safetensors and results/LSTM/lstm_model.pt must be listed
pytest                    # full suite
ruff check .
docker build -t contextsense .   # optional: proves the image builds from a clean checkout
```

**Git LFS bandwidth.** The BERT weights (~438 MB) live in Git LFS, and Render downloads them on every
build. GitHub's free LFS allowance is 1 GiB of download bandwidth per month on older accounts and 10 GiB on
newer ones (see Settings → Billing → Git LFS Data). On a 1 GiB account that is only two builds a month, and
once it is exceeded without a payment method the pulls fail. That is why `autoDeploy` is `false` in
`render.yaml`: deploy deliberately, not on every push. If you outgrow this, move the weights to a model
host (for example the Hugging Face Hub) and download them at build time.

## 3. Deploy

1. Push the repository to GitHub (with LFS objects).
2. Render dashboard → **New → Blueprint** → select the repository. Render reads `render.yaml`.
3. When prompted, leave `PUBLIC_BASE_URL` empty for now. `MONITORING_API_KEY` is generated for you.
4. Wait for the build (several minutes: CPU PyTorch and transformers install, then the model load).
5. Copy the service URL, set `PUBLIC_BASE_URL` to it in **Environment**, and let the service restart.

The Python version comes from `.python-version` (3.12). The pinned `torch` and `transformers` need
Python below 3.13, and Render's current default is newer than that, so do not delete the file.

## 4. Verify

```bash
URL=https://<your-service>.onrender.com
curl -s  $URL/healthz                                   # {"status":"ok"} once the app is serving
curl -s  $URL/api/v1/health | python -m json.tool       # every enabled model: "loaded"
curl -s  $URL/api/v1/predict -H 'Content-Type: application/json' \
     -d '{"statement": "I have been feeling very anxious about my exams.", "model": "contextsense"}'
curl -s  $URL/api/v1/monitoring -H "Authorization: Bearer <MONITORING_API_KEY>"
```

Then open the site and walk through the main workspace, Compare, Batch and Evaluation pages.

## 5. Environment variables

| Variable                | Default / Render value | Purpose |
|-------------------------|------------------------|---------|
| `PORT`                  | set by Render          | Port Waitress binds to. |
| `ENABLED_MODELS`        | `svm,lstm,bert`        | Models this deployment may load. |
| `PRELOAD_MODELS`        | `svm` (Render: all)    | Loaded at start-up; the rest load on first use. |
| `TRUST_PROXY_HOPS`      | `0` (Render: `1`)      | Read the client IP from `X-Forwarded-For`. Without it every visitor shares one rate-limit bucket behind Render's proxy. |
| `RATE_LIMIT_PER_MINUTE` | `60`                   | Per-client limit on `/api/*`. |
| `MONITORING_API_KEY`    | generated              | Bearer token for `/api/v1/monitoring`. Unset means that endpoint is open. |
| `CONTEXTSENSE_API_KEY`  | unset                  | If set, every `/api/*` call needs an `X-API-Key` header. **This also blocks the bundled web UI**, so leave it unset on a public demo. |
| `OPENROUTER_API_KEY`    | unset                  | Optional LLM reply layer, opt-in per request. Set a spend limit on the key. |
| `PUBLIC_BASE_URL`       | `http://127.0.0.1:5000`| Public origin used in provider attribution. |
| `FEEDBACK_DB`           | `instance/feedback.sqlite3` | SQLite file for feedback ratings. |
| `LOG_LEVEL`             | `INFO`                 | Log verbosity. |

## 6. Things to know

- **Feedback storage is ephemeral.** The SQLite file lives on the instance disk, which Render wipes on each
  deploy and restart. For durable feedback attach a persistent disk and point `FEEDBACK_DB` at it, or move
  the store to Postgres.
- **Run one instance.** The rate limiter, conversation memory and telemetry are in-process. Scaling out
  needs a shared store such as Redis first.
- **No user text is persisted.** Telemetry and feedback hold labels, ratings and request IDs only.
- **Cold start.** Preloading BERT adds tens of seconds to boot. Render keeps the previous version
  serving until `/healthz` passes, so a deploy does not drop traffic.

## 7. Troubleshooting

| Symptom | Likely cause and fix |
|---------|----------------------|
| `/api/v1/health` shows a model as unavailable with "Git LFS pointer" | LFS objects were not fetched. Confirm the files were pushed with LFS, check your LFS bandwidth quota, redeploy. |
| Service restarts, log shows `Killed` or "Out of memory" | The plan is too small for `ENABLED_MODELS`. Use the table in section 1. |
| Build fails resolving `torch==2.13.0` | Python version is wrong. Make sure `.python-version` is deployed and no `PYTHON_VERSION` variable overrides it. |
| Every client gets `429` quickly | `TRUST_PROXY_HOPS` is `0` behind the proxy. Set it to `1`. |
| UI shows "unauthorized" | `CONTEXTSENSE_API_KEY` is set. Remove it for a public demo. |

## Running the same image locally

```bash
docker compose up --build      # http://localhost:5001
```
