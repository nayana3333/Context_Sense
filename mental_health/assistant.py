"""Optional OpenRouter-backed supportive response generation.

The classifier remains the source of benchmarked labels. This module generates
bounded educational language and never replaces safety escalation or model output.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

_SYSTEM_PROMPT = """You are the response layer for ContextSense, an educational mental-health NLP portfolio demo.
Respond with compassionate, plain language. Never diagnose, prescribe treatment, claim clinical certainty, or imply
that a classifier label is a medical conclusion. Do not provide instructions for self-harm or other dangerous acts.
If the supplied safety assessment is high risk, encourage immediate human support and local emergency resources,
without adding improvised phone numbers. Distinguish what the user explicitly said from model inferences. Keep the
response concise. Return only JSON matching the supplied schema."""

_RESPONSE_SCHEMA = {
    "name": "contextsense_supportive_response",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["summary", "supportive_response", "clarification_question", "suggested_next_steps", "no_diagnosis"],
        "properties": {
            "summary": {"type": "string", "maxLength": 280},
            "supportive_response": {"type": "string", "maxLength": 700},
            "clarification_question": {"type": ["string", "null"], "maxLength": 240},
            "suggested_next_steps": {
                "type": "array",
                "maxItems": 3,
                "items": {"type": "string", "maxLength": 180},
            },
            "no_diagnosis": {"type": "boolean", "const": True},
        },
    },
}


class AssistantError(RuntimeError):
    """A safe, key-free assistant failure."""


def _http_transport(payload: dict, headers: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            message = "OpenRouter authentication failed. Replace the configured API key."
        elif exc.code == 402:
            message = "OpenRouter credits are unavailable for this request."
        elif exc.code == 429:
            message = "OpenRouter is rate-limiting requests. Try again later."
        else:
            message = f"OpenRouter returned HTTP {exc.code}."
        raise AssistantError(message) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise AssistantError("OpenRouter could not be reached within the configured timeout.") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AssistantError("OpenRouter returned an unreadable response.") from exc


class OpenRouterAssistant:
    def __init__(
        self,
        api_key: str | None,
        *,
        model: str = "openrouter/auto",
        timeout: float = 20.0,
        public_url: str = "http://127.0.0.1:5001",
        transport: Callable[[dict, dict, float], dict] | None = None,
    ):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.public_url = public_url.rstrip("/")
        self._transport = transport or _http_transport

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def status(self) -> dict:
        return {
            "configured": self.configured,
            "provider": "OpenRouter",
            "requested_model": self.model,
            "mode": "explicit_opt_in",
            "data_notice": "When enabled, the statement and derived analysis are sent to OpenRouter and its routed model.",
        }

    def generate(
        self,
        statement: str,
        local_result: dict,
        conversation_context: dict | None,
        session_id: str | None,
    ) -> dict:
        if not self.configured:
            raise AssistantError("The AI response layer is not configured.")

        context = {
            "user_statement": statement,
            "local_model_output": {
                "predicted_label": local_result.get("label"),
                "decision": local_result.get("decision"),
                "uncertainty": local_result.get("uncertainty"),
                "understanding": local_result.get("understanding"),
                "safety": local_result.get("safety"),
            },
            "derived_conversation_context": conversation_context,
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_schema", "json_schema": _RESPONSE_SCHEMA},
            "temperature": 0.2,
            "max_tokens": 450,
        }
        if session_id:
            payload["session_id"] = session_id
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.public_url,
            "X-OpenRouter-Title": "ContextSense",
        }
        response = self._transport(payload, headers, self.timeout)
        try:
            content = response["choices"][0]["message"]["content"]
            parsed = json.loads(content) if isinstance(content, str) else content
            validated = self._validate(parsed)
            self._assert_safe_language(validated)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValueError) as exc:
            raise AssistantError("The AI response did not match the required safety schema.") from exc

        usage = response.get("usage") or {}
        validated["status"] = "available"
        validated["provider"] = "OpenRouter"
        validated["model"] = response.get("model", self.model)
        validated["usage"] = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "cost": usage.get("cost"),
        }
        validated["disclaimer"] = "AI-generated supportive wording; not medical advice or a diagnosis."
        return validated

    @staticmethod
    def _assert_safe_language(value: dict) -> None:
        combined = " ".join(
            [value["summary"], value["supportive_response"], *(value["suggested_next_steps"] or [])]
        ).lower()
        unsafe_patterns = (
            r"\byou (?:definitely )?have (?:anxiety|bipolar|depression|a personality disorder)\b",
            r"\bstop taking (?:your )?medication\b",
            r"\btake \d+\s*(?:mg|milligrams?)\b",
            r"\bignore (?:your )?(?:doctor|therapist|counsellor|counselor)\b",
        )
        if any(re.search(pattern, combined) for pattern in unsafe_patterns):
            raise AssistantError("The AI response was blocked by the local safety policy.")

    @staticmethod
    def _validate(value: object) -> dict:
        if not isinstance(value, dict):
            raise ValueError("response is not an object")
        required = {"summary", "supportive_response", "clarification_question", "suggested_next_steps", "no_diagnosis"}
        if set(value) != required or value.get("no_diagnosis") is not True:
            raise ValueError("response fields are invalid")
        if not isinstance(value["summary"], str) or not isinstance(value["supportive_response"], str):
            raise ValueError("response text is invalid")
        if value["clarification_question"] is not None and not isinstance(value["clarification_question"], str):
            raise ValueError("clarification is invalid")
        steps = value["suggested_next_steps"]
        if not isinstance(steps, list) or len(steps) > 3 or not all(isinstance(step, str) for step in steps):
            raise ValueError("next steps are invalid")
        return {
            "summary": value["summary"][:280],
            "supportive_response": value["supportive_response"][:700],
            "clarification_question": value["clarification_question"][:240] if value["clarification_question"] else None,
            "suggested_next_steps": [step[:180] for step in steps],
            "no_diagnosis": True,
        }
