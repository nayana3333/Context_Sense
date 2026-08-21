import pytest

from mental_health.assistant import AssistantError, OpenRouterAssistant


def _local_result():
    return {
        "label": "Stress",
        "decision": {"status": "prediction_available", "presented_label": "Stress"},
        "uncertainty": {"confidence_band": "medium", "abstained": False},
        "understanding": {"themes": [{"theme": "stress", "evidence": ["overwhelmed"]}]},
        "safety": {"high_risk_language": False},
    }


def test_structured_openrouter_response_is_validated_and_reports_usage():
    captured = {}

    def transport(payload, headers, timeout):
        captured.update({"payload": payload, "headers": headers, "timeout": timeout})
        return {
            "model": "provider/test-model",
            "choices": [
                {
                    "message": {
                        "content": "{\"summary\":\"You described pressure at work.\","
                        "\"supportive_response\":\"It sounds like this has been difficult.\","
                        "\"clarification_question\":\"How long has this been affecting you?\","
                        "\"suggested_next_steps\":[\"Consider talking with someone you trust.\"],"
                        "\"no_diagnosis\":true}"
                    }
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "cost": 0.001},
        }

    assistant = OpenRouterAssistant("secret-test-key", public_url="https://contextsense.example/", transport=transport)
    result = assistant.generate("I feel overwhelmed", _local_result(), None, "session-1")
    assert result["status"] == "available"
    assert result["model"] == "provider/test-model"
    assert result["usage"]["total_tokens"] == 150
    assert captured["headers"]["Authorization"] == "Bearer secret-test-key"
    assert captured["headers"]["HTTP-Referer"] == "https://contextsense.example"
    assert captured["payload"]["response_format"]["type"] == "json_schema"
    assert captured["payload"]["session_id"] == "session-1"


def test_schema_violation_is_rejected():
    def transport(_payload, _headers, _timeout):
        return {"choices": [{"message": {"content": "{\"summary\": \"missing fields\"}"}}]}

    assistant = OpenRouterAssistant("secret", transport=transport)
    with pytest.raises(AssistantError, match="safety schema"):
        assistant.generate("hello", _local_result(), None, None)


def test_diagnostic_claim_is_blocked_locally():
    def transport(_payload, _headers, _timeout):
        return {
            "choices": [
                {
                    "message": {
                        "content": "{\"summary\":\"You definitely have depression.\","
                        "\"supportive_response\":\"This is certain.\",\"clarification_question\":null,"
                        "\"suggested_next_steps\":[],\"no_diagnosis\":true}"
                    }
                }
            ]
        }

    assistant = OpenRouterAssistant("secret", transport=transport)
    with pytest.raises(AssistantError, match="blocked"):
        assistant.generate("I feel sad", _local_result(), None, None)
