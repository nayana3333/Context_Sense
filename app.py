"""Flask entry point for the mental-health text classification service."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import sqlite3
import time
import uuid

from flask import Flask, g, jsonify, redirect, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

from mental_health.assistant import AssistantError, OpenRouterAssistant
from mental_health.conversation import ConversationStore
from mental_health.errors import ApiError, ValidationError
from mental_health.evaluation_data import load_evaluation_data
from mental_health.feedback import FeedbackStore
from mental_health.rate_limit import RateLimiter
from mental_health.registry import ModelRegistry
from mental_health.safety import assess_safety
from mental_health.telemetry import Telemetry
from mental_health.understanding import analyze_text, model_uncertainty

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=64 * 1024,
        MAX_TEXT_LENGTH=5_000,
        MAX_BATCH_SIZE=32,
        JSON_SORT_KEYS=False,
        FEEDBACK_DB=os.getenv("FEEDBACK_DB", os.path.join(BASE_DIR, "instance", "feedback.sqlite3")),
        RATE_LIMIT=int(os.getenv("RATE_LIMIT_PER_MINUTE", "60")),
        API_KEY=os.getenv("CONTEXTSENSE_API_KEY"),
        CONVERSATION_TTL_SECONDS=1800,
        OPENROUTER_API_KEY=os.getenv("OPENROUTER_API_KEY"),
        OPENROUTER_MODEL=os.getenv("OPENROUTER_MODEL", "openrouter/auto"),
        OPENROUTER_TIMEOUT_SECONDS=float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "20")),
        PUBLIC_BASE_URL=os.getenv("PUBLIC_BASE_URL", "http://127.0.0.1:5001"),
        OPENROUTER_TRANSPORT=None,
    )
    if config:
        app.config.update(config)

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    registry = ModelRegistry(BASE_DIR)
    for model_name in filter(None, os.getenv("PRELOAD_MODELS", "svm").lower().split(",")):
        try:
            registry.warmup(model_name.strip())
        except ApiError as exc:
            logging.getLogger(__name__).warning("Model warmup failed for %s: %s", model_name, exc)
    telemetry = Telemetry()
    conversations = ConversationStore(ttl_seconds=app.config["CONVERSATION_TTL_SECONDS"])
    feedback = FeedbackStore(app.config["FEEDBACK_DB"])
    limiter = RateLimiter(limit=app.config["RATE_LIMIT"])
    assistant = OpenRouterAssistant(
        app.config.get("OPENROUTER_API_KEY"),
        model=app.config["OPENROUTER_MODEL"],
        timeout=app.config["OPENROUTER_TIMEOUT_SECONDS"],
        public_url=app.config["PUBLIC_BASE_URL"],
        transport=app.config.get("OPENROUTER_TRANSPORT"),
    )
    app.extensions["model_registry"] = registry
    app.extensions["telemetry"] = telemetry
    app.extensions["conversations"] = conversations
    app.extensions["feedback"] = feedback
    app.extensions["assistant"] = assistant

    @app.before_request
    def protect_api():
        g.request_id = uuid.uuid4().hex
        g.rate_limit = None
        if not request.path.startswith("/api/") or request.method == "OPTIONS":
            return None
        configured_key = app.config.get("API_KEY")
        provided_key = request.headers.get("X-API-Key")
        if configured_key and (
            not provided_key or not hmac.compare_digest(str(provided_key), str(configured_key))
        ):
            return jsonify({"error": {"code": "unauthorized", "message": "A valid X-API-Key header is required."}}), 401
        identity = (
            hashlib.sha256(provided_key.encode("utf-8")).hexdigest()
            if provided_key
            else request.remote_addr or "local"
        )
        rate = limiter.check(identity)
        g.rate_limit = rate
        if not rate["allowed"]:
            response = jsonify({"error": {"code": "rate_limited", "message": "Too many requests. Try again shortly."}})
            response.status_code = 429
            response.headers["Retry-After"] = str(rate["reset_seconds"])
            return response
        return None

    @app.after_request
    def add_security_headers(response):
        response.headers["X-Request-ID"] = getattr(g, "request_id", uuid.uuid4().hex)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:"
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
        return response

    @app.errorhandler(ApiError)
    def handle_api_error(error: ApiError):
        return jsonify(error.to_dict()), error.status_code

    @app.errorhandler(413)
    def payload_too_large(_error):
        error = ValidationError("Request body is too large.", code="payload_too_large")
        return jsonify(error.to_dict()), error.status_code

    @app.errorhandler(HTTPException)
    def handle_http_error(error: HTTPException):
        return jsonify({"error": {"code": error.name.lower().replace(" ", "_"), "message": error.description}}), error.code

    @app.errorhandler(Exception)
    def handle_unexpected_error(error: Exception):
        app.logger.exception("Unhandled request error", exc_info=error)
        return jsonify({"error": {"code": "internal_error", "message": "An unexpected error occurred."}}), 500

    def parse_statement(payload: object) -> str:
        if not isinstance(payload, dict):
            raise ValidationError("A JSON object is required.", code="invalid_json")
        statement = payload.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            raise ValidationError("'statement' must be a non-empty string.", field="statement")
        statement = statement.strip()
        if len(statement) > app.config["MAX_TEXT_LENGTH"]:
            raise ValidationError(
                f"'statement' must contain at most {app.config['MAX_TEXT_LENGTH']} characters.",
                field="statement",
            )
        return statement

    def predict_one(
        statement: str,
        model_name: str,
        session_id: str | None = None,
        use_assistant: bool = False,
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
            result["request_id"] = uuid.uuid4().hex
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
            return result
        except Exception:
            telemetry.record(model_name, None, (time.perf_counter() - started) * 1000, success=False)
            raise

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/healthz")
    def readiness():
        models = registry.statuses()
        ready = any(item["available"] for item in models)
        return jsonify({"status": "ok" if ready else "degraded"}), 200 if ready else 503

    @app.get("/dashboard")
    def dashboard():
        return redirect("/", code=302)

    @app.get("/evaluation")
    def evaluation():
        return render_template("evaluation.html")

    @app.get("/compare")
    def compare():
        return redirect("/?mode=compare", code=302)

    @app.get("/batch")
    def batch():
        return redirect("/?mode=batch", code=302)

    @app.get("/api/v1/health")
    def health():
        models = registry.statuses()
        return jsonify(
            {
                "status": "healthy" if any(item["available"] for item in models) else "degraded",
                "service": "contextsense-classifier",
                "version": "3.0.0",
                "models": models,
                "assistant": assistant.status(),
                "capabilities": [
                    "structured_understanding",
                    "uncertainty_and_abstention",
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
            return jsonify({"error": {"code": "conversation_not_found", "message": "Conversation is missing or expired."}}), 404
        return jsonify(summary)

    @app.delete("/api/v1/conversations/<session_id>")
    def delete_conversation(session_id: str):
        return ("", 204) if conversations.delete(session_id) else (
            jsonify({"error": {"code": "conversation_not_found", "message": "Conversation is missing or expired."}}),
            404,
        )

    @app.post("/api/v1/feedback")
    def submit_feedback():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("request_id"), str):
            raise ValidationError("'request_id' must be provided.", field="request_id")
        if not isinstance(payload.get("helpful"), bool):
            raise ValidationError("'helpful' must be true or false.", field="helpful")
        try:
            saved = feedback.record(
                payload["request_id"], payload["helpful"], payload.get("corrected_label"), payload.get("reason_code")
            )
        except ValueError as exc:
            raise ValidationError(str(exc), field="feedback") from exc
        except sqlite3.IntegrityError:
            return jsonify({"error": {"code": "duplicate_feedback", "message": "Feedback already exists for this request."}}), 409
        return jsonify(saved), 201

    @app.get("/api/v1/openapi.yaml")
    def openapi_spec():
        return send_from_directory(os.path.join(BASE_DIR, "static"), "openapi.yaml", mimetype="application/yaml")

    @app.post("/api/v1/predict")
    def api_predict():
        payload = request.get_json(silent=True)
        statement = parse_statement(payload)
        model_name = str(payload.get("model", "contextsense")).lower()
        session_id = payload.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            raise ValidationError("'session_id' must be a string.", field="session_id")
        use_assistant = payload.get("use_assistant", False)
        if not isinstance(use_assistant, bool):
            raise ValidationError("'use_assistant' must be true or false.", field="use_assistant")
        return jsonify(predict_one(statement, model_name, session_id, use_assistant))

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
        model_name = str(payload.get("model", "contextsense")).lower()
        results = [predict_one(parse_statement({"statement": item}), model_name) for item in statements]
        label_distribution: dict[str, int] = {}
        for result in results:
            label_distribution[result["label"]] = label_distribution.get(result["label"], 0) + 1
        return jsonify(
            {
                "count": len(results),
                "model": results[0]["model"],
                "summary": {
                    "label_distribution": label_distribution,
                    "average_confidence": round(sum(item["confidence"] for item in results) / len(results), 4),
                    "average_latency_ms": round(sum(item["latency_ms"] for item in results) / len(results), 2),
                    "abstained": sum(item["uncertainty"]["abstained"] for item in results),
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
        for model_name in ("svm", "lstm", "bert"):
            try:
                result = predict_one(statement, model_name)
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
            except ApiError as exc:
                failures.append({"model": model_name.upper(), "reason": exc.message})

        if not results:
            return jsonify({"error": {"code": "models_unavailable", "message": "No comparison model is available."}}), 503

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
                "total_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "disclaimer": "Educational model comparison only; these outputs are not diagnoses or medical advice.",
            }
        )

    # Compatibility route for the original frontend and existing consumers.
    @app.post("/predict")
    def legacy_predict():
        payload = request.get_json(silent=True)
        statement = parse_statement(payload)
        model_name = str(payload.get("model", "contextsense")).lower()
        return jsonify(predict_one(statement, model_name))

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("FLASK_DEBUG") == "1")
