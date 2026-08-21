# Security and Privacy

## Built-in controls

- 64 KiB request-body limit, 5,000-character statement limit, and 32-item batch limit.
- JSON schema-style validation and generic internal-error responses.
- `nosniff`, frame denial, no-referrer, no-store, restrictive CSP, and browser permissions policy headers.
- Aggregate telemetry that never receives submitted text.
- Optional API-key enforcement through `CONTEXTSENSE_API_KEY` and a fixed-window per-client rate limit.
- Short-lived conversation memory stores derived themes and labels only; raw statements are never retained.
- SQLite feedback stores request IDs, ratings, reason codes, and optional corrected labels—never input text.
- OpenRouter generation is disabled unless `OPENROUTER_API_KEY` is set and requires explicit per-request opt-in. Opted-in statements are transmitted to OpenRouter and the routed model; review their privacy and retention terms before public use.
- Non-root Docker runtime and health checking.
- Constant-time API-key comparison and hashed rate-limit identities.
- Per-request correlation IDs, rate-limit response metadata, and a key-independent `/healthz` readiness route.
- Separate cache policies for sensitive API responses, HTML, and static assets.
- Cross-origin isolation headers and HSTS on HTTPS responses.

## Before public deployment

Put the service behind TLS and a managed gateway, set `CONTEXTSENSE_API_KEY`, use managed secret storage, replace the single-instance limiter with a Redis/gateway limiter when horizontally scaling, add dependency scanning, centralized redacted logs, abuse monitoring, backups, and an incident-response process. Restrict `/api/v1/monitoring` to operators. Validate all crisis resources for the deployment region.

Do not send user text to third-party analytics, tracing, or experiment systems without explicit informed consent and an appropriate legal basis.

Never commit `OPENROUTER_API_KEY`. Store it in an environment variable or managed secret store, apply a spending limit in OpenRouter, and rotate it immediately if it is pasted into chat, logs, screenshots, or source code. Set `PUBLIC_BASE_URL` to the deployed HTTPS origin so provider attribution does not use a localhost value.
