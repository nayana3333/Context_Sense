# Security and Privacy

## Built-in controls

- Input limits: 256 KiB request body, 5,000 characters per statement, 32 statements per batch. Oversize bodies return `413`, invalid input `422`; internal errors never leak details.
- Response headers: `nosniff`, frame denial, no-referrer, a strict Content-Security-Policy (`script-src 'self'; style-src 'self'`, no inline script or style), a permissions policy, cross-origin isolation headers, and HSTS on HTTPS responses.
- Separate cache policies for sensitive API responses (`no-store`), HTML and static assets (content-hash versioned).
- Optional API-key enforcement through `CONTEXTSENSE_API_KEY` (constant-time comparison), a separate bearer token for `/api/v1/monitoring` through `MONITORING_API_KEY`, and a fixed-window per-client rate limit keyed on a hashed identity. `TRUST_PROXY_HOPS` makes the limiter see the real client IP behind a load balancer.
- Per-request correlation IDs (client-supplied IDs are validated), rate-limit metadata on responses, and a key-independent `/healthz` readiness route.
- Access logs hold method, path, status and duration only: no query string, no body.
- Aggregate telemetry never receives submitted text.
- Short-lived conversation memory stores derived themes and labels only; raw statements are never retained.
- SQLite feedback stores request IDs, ratings, reason codes and optional corrected labels, never input text.
- OpenRouter generation is disabled unless `OPENROUTER_API_KEY` is set and requires explicit per-request opt-in. Opted-in statements are transmitted to OpenRouter and the routed model; review their privacy and retention terms before public use.
- The browser UI escapes every model- or user-derived value before inserting markup, and CSV export neutralizes spreadsheet formula injection.
- Non-root Docker runtime with a health check; model loading is offline (`local_files_only`), so the app makes no outbound calls except the opt-in OpenRouter one.

## Before a public deployment

- Terminate TLS at the platform (Render does this) and set `TRUST_PROXY_HOPS=1`.
- Set `MONITORING_API_KEY`; without it `/api/v1/monitoring` is open. `render.yaml` generates one.
- Leave `CONTEXTSENSE_API_KEY` unset for a public demo, because it also blocks the bundled web UI. Use it for private API deployments.
- The limiter, conversation store and telemetry live in process memory. Run a single instance, or move them to Redis or a gateway before scaling out.
- Feedback in SQLite is lost when the instance disk is ephemeral; attach a persistent disk or use a managed database if it must survive deploys.
- Add dependency scanning (CI runs `pip-audit`), centralized redacted logs, abuse monitoring, backups and an incident-response process as the audience grows.
- Validate all crisis resources for the deployment region.

Do not send user text to third-party analytics, tracing or experiment systems without explicit informed consent and an appropriate legal basis.

Never commit `OPENROUTER_API_KEY`. Store it in an environment variable or managed secret store, apply a spending limit in OpenRouter, and rotate it immediately if it is pasted into chat, logs, screenshots or source code. Set `PUBLIC_BASE_URL` to the deployed HTTPS origin so provider attribution does not use a localhost value.
