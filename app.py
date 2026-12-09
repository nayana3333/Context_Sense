"""Flask entry point for the mental-health text classification service."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import sqlite3
import time
import uuid

from flask import Flask, g, jsonify, redirect, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from mental_health.assistant import AssistantError, OpenRouterAssistant
from mental_health.conversation import ConversationStore
from mental_health.errors import ApiError, ModelUnavailableError, ValidationError
from mental_health.evaluation_data import load_evaluation_data
from mental_health.feedback import FeedbackStore, RequestLedger
from mental_health.rate_limit import RateLimiter
from mental_health.registry import COMPONENT_MODELS, ModelRegistry
from mental_health.safety import assess_safety
from mental_health.telemetry import Telemetry
from mental_health.understanding import analyze_text, model_uncertainty

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVICE_VERSION = "3.1.0"
ACCESS_LOG = logging.getLogger("contextsense.access")
# Accept a caller-supplied correlation id only if it is short and boring; otherwise generate one.
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _env_number(name: str, default: float, cast=int, *, minimum: float = 0) -> float:
    """Read a numeric environment variable, failing fast with a clear message if it is invalid."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        value = cast(raw)
    except ValueError as exc:
        raise RuntimeError(f"Environment variable {name}={raw!r} must be a number.") from exc
    if value < minimum:
        raise RuntimeError(f"Environment variable {name}={raw!r} must be >= {minimum}.")
    return value


def _env_list(name: str, default: str) -> list[str]:
    return [item.strip().lower() for item in os.getenv(name, default).split(",") if item.strip()]


def _load_site_facts() -> dict:
    """Headline numbers for the page, read from the same report evaluate.py writes."""
    facts = {"dataset_rows": 53_043, "classes": 7}
    try:
        with open(os.path.join(BASE_DIR, "reports", "evaluation_summary.json"), encoding="utf-8") as handle:
            summary = json.load(handle)
        facts["dataset_rows"] = summary.get("usable_rows") or summary.get("dataset_rows") or facts["dataset_rows"]
        facts["classes"] = len(summary.get("labels", [])) or facts["classes"]
    except (OSError, ValueError):
        pass
    return facts


def _asset_version() -> str:
    """Short content hash of everything in static/, used as the ?v= cache-busting token.

    Hashing the files (rather than hand-editing "?v=ui-3") means browsers refetch a stylesheet or script
    exactly when it changed, and never when it did not.
    """
    static_dir = os.path.join(BASE_DIR, "static")
    digest = hashlib.sha1(usedforsecurity=False)
    for name in sorted(os.listdir(static_dir)):
        path = os.path.join(static_dir, name)
        if os.path.isfile(path):
            digest.update(name.encode())
            with open(path, "rb") as handle:
                digest.update(handle.read())
    return digest.hexdigest()[:10]


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=256 * 1024,  # 32 statements x 5,000 characters, plus JSON overhead
        MAX_TEXT_LENGTH=5_000,
        MAX_BATCH_SIZE=32,
        FEEDBACK_DB=os.getenv("FEEDBACK_DB", os.path.join(BASE_DIR, "instance", "feedback.sqlite3")),
        RATE_LIMIT=_env_number("RATE_LIMIT_PER_MINUTE", 60, minimum=1),
        API_KEY=os.getenv("CONTEXTSENSE_API_KEY"),
        MONITORING_KEY=os.getenv("MONITORING_API_KEY"),
        TRUST_PROXY_HOPS=_env_number("TRUST_PROXY_HOPS", 0, minimum=0),
        ENABLED_MODELS=_env_list("ENABLED_MODELS", ",".join(COMPONENT_MODELS)),
        PRELOAD_MODELS=_env_list("PRELOAD_MODELS", "svm"),
        CONVERSATION_TTL_SECONDS=1800,
        OPENROUTER_API_KEY=os.getenv("OPENROUTER_API_KEY"),
        OPENROUTER_MODEL=os.getenv("OPENROUTER_MODEL", "openrouter/auto"),
        OPENROUTER_TIMEOUT_SECONDS=_env_number("OPENROUTER_TIMEOUT_SECONDS", 20.0, float, minimum=1),
        PUBLIC_BASE_URL=os.getenv("PUBLIC_BASE_URL", "http://127.0.0.1:5000"),
        OPENROUTER_TRANSPORT=None,
    )
    if config:
        app.config.update(config)

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    log = logging.getLogger(__name__)

    hops = app.config["TRUST_PROXY_HOPS"]
    if hops:
        # Behind a load balancer (Render, Fly, Heroku...) the TCP peer is the proxy, not the visitor.
        # Without this every visitor would share one rate-limit bucket.
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=hops, x_proto=hops, x_host=hops)

    registry = ModelRegistry(BASE_DIR, enabled=app.config["ENABLED_MODELS"])
    for model_name in app.config["PRELOAD_MODELS"]:
        if model_name not in registry.enabled:
            continue
        try:
            registry.warmup(model_name)
        except ApiError as exc:
            log.warning("Model warmup failed for %s: %s", model_name, exc)
    telemetry = Telemetry()
    conversations = ConversationStore(ttl_seconds=app.config["CONVERSATION_TTL_SECONDS"])
    feedback = FeedbackStore(app.config["FEEDBACK_DB"])
    ledger = RequestLedger()
    limiter = RateLimiter(limit=app.config["RATE_LIMIT"])
    assistant = OpenRouterAssistant(
        app.config.get("OPENROUTER_API_KEY"),
        model=app.config["OPENROUTER_MODEL"],
        timeout=app.config["OPENROUTER_TIMEOUT_SECONDS"],
        public_url=app.config["PUBLIC_BASE_URL"],
        transport=app.config.get("OPENROUTER_TRANSPORT"),
    )
    site_facts = _load_site_facts()
    asset_version = _asset_version()

    @app.context_processor
    def inject_template_globals():
        return {"asset_version": asset_version, "service_version": SERVICE_VERSION}

    app.extensions["model_registry"] = registry
    app.extensions["telemetry"] = telemetry
    app.extensions["conversations"] = conversations
    app.extensions["feedback"] = feedback
    app.extensions["assistant"] = assistant
    app.extensions["rate_limiter"] = limiter

    def error_response(code: str, message: str, status: int):
        return jsonify({"error": {"code": code, "message": message}}), status

    @app.before_request
    def protect_api():
        incoming = request.headers.get("X-Request-ID", "")
        g.request_id = incoming if _SAFE_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        g.started = time.perf_counter()
        g.rate_limit = None
        if not request.path.startswith("/api/") or request.method == "OPTIONS":
            return None
        configured_key = app.config.get("API_KEY")
        provided_key = request.headers.get("X-API-Key")
        if configured_key and (
            not provided_key or not hmac.compare_digest(str(provided_key), str(configured_key))
        ):
            return error_response("unauthorized", "A valid X-API-Key header is required.", 401)
        monitoring_key = app.config.get("MONITORING_KEY")
        if monitoring_key and request.path == "/api/v1/monitoring":
            bearer = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not bearer or not hmac.compare_digest(bearer, str(monitoring_key)):
                return error_response("unauthorized", "Operator credentials are required for monitoring.", 401)
        identity = (
            hashlib.sha256(provided_key.encode("utf-8")).hexdigest()
            if provided_key
            else request.remote_addr or "local"
        )
        rate = limiter.check(identity)
        g.rate_limit = rate
        if not rate["allowed"]:
            response, status = error_response("rate_limited", "Too many requests. Try again shortly.", 429)
            response.status_code = status
            response.headers["Retry-After"] = str(rate["reset_seconds"])
            return response
        return None

    @app.after_request
    def add_security_headers(response):
        request_id = getattr(g, "request_id", uuid.uuid4().hex)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; "
            "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        )
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "public, max-age=3600"
        elif request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        else:
            response.headers["Cache-Control"] = "no-cache"
        if request.is_secure or request.headers.get("X-Forwarded-Proto", "").lower() == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        rate = getattr(g, "rate_limit", None)
        if rate:
            response.headers["X-RateLimit-Limit"] = str(app.config["RATE_LIMIT"])
            response.headers["X-RateLimit-Remaining"] = str(rate["remaining"])
            response.headers["X-RateLimit-Reset"] = str(rate["reset_seconds"])
        if request.path not in ("/healthz",) and not request.path.startswith("/static/"):
            # Method, path, status and timing only: never the query string, headers or body.
            ACCESS_LOG.info(
                "request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
                request_id,
                request.method,
                request.path,
                response.status_code,
                (time.perf_counter() - getattr(g, "started", time.perf_counter())) * 1000,
            )
        return response

    @app.errorhandler(ApiError)
    def handle_api_error(error: ApiError):
        return jsonify(error.to_dict()), error.status_code

    @app.errorhandler(413)
    def payload_too_large(_error):
        error = ValidationError("Request body is too large.", code="payload_too_large")
        return jsonify(error.to_dict()), 413

    @app.errorhandler(HTTPException)
    def handle_http_error(error: HTTPException):
        wants_page = (
            error.code == 404
            and not request.path.startswith(("/api/", "/static/"))
            # Browsers name text/html explicitly; API clients sending "*/*" (curl, fetch) keep getting JSON.
            and "text/html" in request.headers.get("Accept", "")
        )
        if wants_page:
            return render_template("404.html"), 404
        return error_response(error.name.lower().replace(" ", "_"), error.description, error.code)

    @app.errorhandler(Exception)
    def handle_unexpected_error(error: Exception):
        app.logger.exception("Unhandled request error request_id=%s", getattr(g, "request_id", "-"), exc_info=error)
        return error_response("internal_error", "An unexpected error occurred.", 500)

    def parse_statement(payload: object, *, row: int | None = None) -> str:
        prefix = f"Row {row}: " if row is not None else ""
        field = f"statements[{row - 1}]" if row is not None else "statement"
        if not isinstance(payload, dict):
            raise ValidationError("A JSON object is required.", code="invalid_json")
        statement = payload.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            raise ValidationError(f"{prefix}'statement' must be a non-empty string.", field=field)
        statement = statement.replace("\x00", "").strip()
        if len(statement) > app.config["MAX_TEXT_LENGTH"]:
            raise ValidationError(
                f"{prefix}'statement' must contain at most {app.config['MAX_TEXT_LENGTH']} characters.",
                field=field,
            )
        return statement

    def parse_model(payload: dict, default: str = "contextsense") -> str:
        model = payload.get("model", default)
        if not isinstance(model, str):
            raise ValidationError("'model' must be a string.", field="model")
        return model.strip().lower()

    def predict_one(
        statement: str,
        model_name: str,
        session_id: str | None = None,
        use_assistant: bool = False,
        request_id: str | None = None,
    ) -> dict:
        started = time.perf_counter()
        try:
            understanding = analyze_text(statement)
            normalized_text = understanding["normalization"]["normalized_text"]
            inference_text = normalized_text or statement
            result = registry.predict(model_name, inference_text)
            result["safety"] = assess_safety(statement)
            result["understanding"] = understanding
            result["uncertainty"] = model_uncertainty(result, understanding)
            result["decision"] = {
                "status": "needs_clarification" if result["uncertainty"]["abstained"] else "prediction_available",
                "presented_label": None if result["uncertainty"]["abstained"] else result["label"],
                "model_prediction_preserved": result["label"],
            }
            result["disclaimer"] = "Educational output only; this is not a diagnosis or medical advice."
            result["request_id"] = request_id or uuid.uuid4().hex
            if use_assistant:
                if result["safety"]["high_risk_language"]:
                    result["assistant"] = {
                        "status": "safety_fallback",
                        "summary": "The local safety policy detected language that may indicate immediate risk.",
                        "supportive_response": "You deserve immediate support from a person who can help keep you safe right now.",
                        "suggested_next_steps": [
                            result["safety"]["action"],
                            *[
                                f"Contact {resource['name']}: {resource['contact']}"
                                for resource in result["safety"].get("resources", [])
                            ],
                        ][:3],
                        "model": "Local deterministic safety policy",
                        "disclaimer": "This cannot assess immediate danger or replace emergency support.",
                    }
                else:
                    assistant_started = time.perf_counter()
                    try:
                        result["assistant"] = assistant.generate(
                            statement,
                            result,
                            conversations.get(session_id or ""),
                            session_id,
                        )
                        telemetry.record_assistant(
                            (time.perf_counter() - assistant_started) * 1000,
                            success=True,
                            usage=result["assistant"].get("usage"),
                        )
                    except AssistantError as exc:
                        result["assistant"] = {
                            "status": "unavailable",
                            "message": str(exc),
                            "fallback": "Local classification and deterministic safety assessment remain available.",
                        }
                        telemetry.record_assistant((time.perf_counter() - assistant_started) * 1000, success=False)
            else:
                result["assistant"] = {"status": "not_requested"}
            result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            result["conversation"] = conversations.add_turn(session_id or "", result)
            telemetry.record(
                model_name,
                result["label"],
                result["latency_ms"],
                success=True,
                language=understanding["language"]["name"],
                confidence_band=result["uncertainty"]["confidence_band"],
                abstained=result["uncertainty"]["abstained"],
                out_of_domain=understanding["input_quality"]["out_of_domain"],
            )
            ledger.remember(result["request_id"])
            return result
        except Exception:
            telemetry.record(model_name, None, (time.perf_counter() - started) * 1000, success=False)
            raise

    @app.get("/")
    def index():
        return render_template("index.html", facts=site_facts, best=registry.benchmarks()[0])

    @app.get("/healthz")
    def readiness():
        models = registry.statuses()
        ready = any(item["available"] for item in models)
        return jsonify({"status": "ok" if ready else "degraded"}), 200 if ready else 503

    @app.get("/evaluation")
    def evaluation():
        return render_template("evaluation.html")

    @app.get("/compare")
    def compare():
        return redirect("/?mode=compare", code=302)

    @app.get("/batch")
    def batch():
        return redirect("/?mode=batch", code=302)

    @app.get("/favicon.ico")
    def favicon():
        return redirect("/static/favicon.svg", code=301)

    @app.get("/api/v1/health")
    def health():
        models = registry.statuses()
        return jsonify(
            {
                "status": "healthy" if any(item["available"] for item in models) else "degraded",
                "service": "contextsense-classifier",
                "version": SERVICE_VERSION,
                "models": models,
                "assistant": assistant.status(),
                "capabilities": [
                    "structured_understanding",
                    "uncertainty_and_abstention",
                    "negation_awareness",
                    "hinglish_normalization",
                    "derived_only_conversation_memory",
                    "text_free_feedback",
                    "rate_limiting",
                    "opt_in_openrouter_assistant",
                ],
            }
        )

    @app.get("/api/v1/models")
    def models():
        return jsonify({"models": registry.statuses()})

    @app.get("/api/v1/metrics")
    def metrics():
        return jsonify({"models": registry.benchmarks()})

    @app.get("/api/v1/evaluation")
    def evaluation_data():
        return jsonify(load_evaluation_data(BASE_DIR))

    @app.get("/api/v1/monitoring")
    def monitoring():
        return jsonify({**telemetry.snapshot(), "feedback": feedback.summary()})

    @app.post("/api/v1/conversations")
    def create_conversation():
        return jsonify(conversations.create()), 201

    @app.get("/api/v1/conversations/<session_id>")
    def get_conversation(session_id: str):
        summary = conversations.get(session_id)
        if summary is None:
            return error_response("conversation_not_found", "Conversation is missing or expired.", 404)
        return jsonify(summary)

    @app.delete("/api/v1/conversations/<session_id>")
    def delete_conversation(session_id: str):
        if conversations.delete(session_id):
            return "", 204
        return error_response("conversation_not_found", "Conversation is missing or expired.", 404)

    @app.post("/api/v1/feedback")
    def submit_feedback():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("request_id"), str):
            raise ValidationError("'request_id' must be provided.", field="request_id")
        if not _SAFE_REQUEST_ID.match(payload["request_id"]):
            raise ValidationError("'request_id' is not a valid request identifier.", field="request_id")
        if not isinstance(payload.get("helpful"), bool):
            raise ValidationError("'helpful' must be true or false.", field="helpful")
        try:
            feedback.validate(payload.get("corrected_label"), payload.get("reason_code"))
        except ValueError as exc:
            raise ValidationError(str(exc), field="feedback") from exc
        if payload["request_id"] not in ledger:
            return error_response(
                "unknown_request", "Feedback can only be given for a recent prediction made by this service.", 404
            )
        try:
            saved = feedback.record(
                payload["request_id"], payload["helpful"], payload.get("corrected_label"), payload.get("reason_code")
            )
        except sqlite3.IntegrityError:
            return error_response("duplicate_feedback", "Feedback already exists for this request.", 409)
        return jsonify(saved), 201

    @app.get("/api/v1/openapi.yaml")
    def openapi_spec():
        return send_from_directory(os.path.join(BASE_DIR, "static"), "openapi.yaml", mimetype="application/yaml")

    @app.post("/api/v1/predict")
    def api_predict():
        payload = request.get_json(silent=True)
        statement = parse_statement(payload)
        model_name = parse_model(payload)
        session_id = payload.get("session_id")
        if session_id is not None and (not isinstance(session_id, str) or len(session_id) > 64):
            raise ValidationError("'session_id' must be a string of at most 64 characters.", field="session_id")
        use_assistant = payload.get("use_assistant", False)
        if not isinstance(use_assistant, bool):
            raise ValidationError("'use_assistant' must be true or false.", field="use_assistant")
        return jsonify(predict_one(statement, model_name, session_id, use_assistant, request_id=g.request_id))

    @app.post("/api/v1/predict/batch")
    def api_predict_batch():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("statements"), list):
            raise ValidationError("'statements' must be a JSON array.", field="statements")
        statements = payload["statements"]
        if not statements or len(statements) > app.config["MAX_BATCH_SIZE"]:
            raise ValidationError(
                f"Batch size must be between 1 and {app.config['MAX_BATCH_SIZE']}.", field="statements"
            )
        model_name = parse_model(payload)
        # Validate every row before running any model, so a bad row 30 fails fast instead of after 29 predictions.
        parsed = [parse_statement({"statement": item}, row=index) for index, item in enumerate(statements, start=1)]
        results = [predict_one(statement, model_name) for statement in parsed]
        label_distribution: dict[str, int] = {}
        presented = [item for item in results if not item["uncertainty"]["abstained"]]
        for result in presented:
            label_distribution[result["label"]] = label_distribution.get(result["label"], 0) + 1
        return jsonify(
            {
                "count": len(results),
                "model": results[0]["model"],
                "summary": {
                    "label_distribution": label_distribution,
                    "average_confidence": round(sum(item["confidence"] for item in presented) / len(presented), 4)
                    if presented
                    else None,
                    "average_latency_ms": round(sum(item["latency_ms"] for item in results) / len(results), 2),
                    "abstained": len(results) - len(presented),
                    "high_risk_flags": sum(item["safety"]["high_risk_language"] for item in results),
                },
                "results": results,
            }
        )

    @app.post("/api/v1/compare")
    def api_compare():
        payload = request.get_json(silent=True)
        statement = parse_statement(payload)
        started = time.perf_counter()
        results = []
        failures = []
        for model_name in COMPONENT_MODELS:
            try:
                result = predict_one(statement, model_name)
            except ModelUnavailableError as exc:
                failures.append({"model": model_name.upper(), "reason": exc.message})
                continue
            results.append(
                {
                    "model": result["model"],
                    "model_version": result["model_version"],
                    "label": result["label"],
                    "confidence": result["confidence"],
                    "confidence_type": result["confidence_type"],
                    "top_predictions": result["top_predictions"],
                    "explanation": result["explanation"],
                    "uncertainty": result["uncertainty"],
                    "latency_ms": result["latency_ms"],
                }
            )

        if not results:
            return error_response("models_unavailable", "No comparison model is available.", 503)

        label_counts: dict[str, int] = {}
        for result in results:
            label_counts[result["label"]] = label_counts.get(result["label"], 0) + 1
        consensus_label, consensus_count = max(label_counts.items(), key=lambda item: item[1])
        return jsonify(
            {
                "statement_length": len(statement),
                "models_compared": len(results),
                "results": results,
                "failures": failures,
                "agreement": {
                    "unanimous": consensus_count == len(results) and len(results) > 1,
                    "consensus_label": consensus_label,
                    "matching_models": consensus_count,
                    "total_models": len(results),
                },
                "safety": assess_safety(statement),
                "total_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "disclaimer": "Educational model comparison only; these outputs are not diagnoses or medical advice.",
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    if os.getenv("FLASK_DEBUG") == "1":
        app.run(host="127.0.0.1", port=port, debug=True)
    else:
        # Same production server as the container, so local behaviour matches deployed behaviour.
        from waitress import serve

        logging.getLogger(__name__).info("Serving on http://127.0.0.1:%s (Waitress)", port)
        serve(app, host="0.0.0.0", port=port, threads=4)
