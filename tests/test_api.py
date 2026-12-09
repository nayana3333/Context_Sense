import pytest

from app import SERVICE_VERSION


def test_home_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"ContextSense" in response.data
    assert b"What the seven labels mean" in response.data
    assert b"dataset categories, not clinical conclusions" in response.data
    assert b"Workspace mode" in response.data
    assert b"Detailed classification" in response.data
    assert b"Three models, one input" in response.data
    assert b"Up to 32 statements" in response.data


def test_removed_legacy_routes_are_gone(client):
    # /dashboard and the unversioned /predict were replaced by the workspace and /api/v1/predict.
    assert client.get("/dashboard").status_code == 404
    assert client.post("/predict", json={"statement": "I feel fine today.", "model": "svm"}).status_code == 404


def test_evaluation_lab_page(client):
    response = client.get("/evaluation")
    assert response.status_code == 200
    assert b"Validation results" in response.data
    assert b"Confusion matrix" in response.data


def test_legacy_compare_page_redirects_to_workspace_mode(client):
    response = client.get("/compare", follow_redirects=True)
    assert response.status_code == 200
    assert b"Compare SVM, LSTM, and BERT." in response.data
    assert b"Compare all models" in response.data


def test_legacy_batch_page_redirects_to_workspace_mode(client):
    response = client.get("/batch", follow_redirects=True)
    assert response.status_code == 200
    assert b"Classify up to 32 statements." in response.data
    assert b"Export CSV" in response.data
    assert b"BERT" in response.data


def test_evaluation_api_uses_saved_reports(client):
    response = client.get("/api/v1/evaluation")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["dataset_rows"] == 53043
    assert {model["model"] for model in payload["models"]} == {"SVM", "LSTM", "BERT"}
    assert len(payload["details"]["BERT"]["per_class"]) == 7
    assert len(payload["details"]["BERT"]["confusion_matrix"]) == 7
    bert_matrix = payload["details"]["BERT"]["confusion_matrix"]
    assert all(len(row["counts"]) == 7 for row in bert_matrix)
    assert sum(sum(row["counts"]) for row in bert_matrix) == payload["audit"]["model_statistics"]["BERT"]["samples"]
    assert "available" in payload["agreement"]
    if payload["agreement"]["available"]:
        assert 0 <= payload["agreement"]["all_three"] <= 1
    assert payload["provenance"]["generated_by"] == "evaluate.py"
    audit = payload["audit"]
    assert sum(row["count"] for row in audit["class_distribution"]) == audit["model_statistics"]["SVM"]["samples"]
    bert = audit["model_statistics"]["BERT"]
    bert_accuracy = next(model["accuracy"] for model in payload["models"] if model["model"] == "BERT")
    assert bert["accuracy_ci_95"][0] < bert_accuracy < bert["accuracy_ci_95"][1]
    assert bert["error_rate"] == pytest.approx(1 - bert_accuracy, abs=1e-3)
    assert len(audit["model_statistics"]["BERT"]["top_error_pairs"]) == 3
    assert audit["imbalance"]["largest_to_smallest_ratio"] > 1
    assert any("fairness" in limitation for limitation in audit["limitations"])


def test_evaluation_api_reports_each_models_own_sample_count_independently(client):
    payload = client.get("/api/v1/evaluation").get_json()
    stats = payload["audit"]["model_statistics"]
    assert stats["SVM"]["samples"] == stats["LSTM"]["samples"]
    assert stats["SVM"]["samples"] > 0
    assert stats["BERT"]["samples"] > 0
    # Per-model accuracy/error-rate must stand on their own even when splits differ in size.
    for model_key in ("SVM", "LSTM", "BERT"):
        assert stats[model_key]["correct"] + stats[model_key]["errors"] == stats[model_key]["samples"]


def test_unknown_route_remains_a_404(client):
    response = client.get("/missing-route")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "not_found"


def test_health_exposes_model_provenance(client):
    payload = client.get("/api/v1/health").get_json()
    assert payload["service"] == "contextsense-classifier"
    assert payload["version"] == SERVICE_VERSION
    assert "structured_understanding" in payload["capabilities"]
    assert payload["assistant"]["provider"] == "OpenRouter"
    assert payload["assistant"]["configured"] is False
    assert {model["id"] for model in payload["models"]} == {"contextsense", "svm", "lstm", "bert"}


def test_real_svm_prediction_contract(client):
    response = client.post(
        "/api/v1/predict", json={"statement": "I feel anxious and cannot stop worrying.", "model": "svm"}
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["model"] == "SVM"
    assert payload["label"] in {
        "Anxiety",
        "Bipolar",
        "Depression",
        "Normal",
        "Personality disorder",
        "Stress",
        "Suicidal",
    }
    assert 0 <= payload["confidence"] <= 1
    assert len(payload["top_predictions"]) == 3
    assert payload["explanation"]["method"] == "TF-IDF feature contribution"
    assert "request_id" in payload
    assert payload["understanding"]["language"]["name"] == "English"
    assert payload["uncertainty"]["confidence_band"] in {"low", "medium", "high"}
    assert payload["decision"]["model_prediction_preserved"] == payload["label"]


def test_empty_statement_is_rejected(client):
    response = client.post("/api/v1/predict", json={"statement": "", "model": "svm"})
    assert response.status_code == 422
    assert response.get_json()["error"]["field"] == "statement"


def test_non_json_body_is_rejected(client):
    response = client.post("/api/v1/predict", data="hello", content_type="text/plain")
    assert response.status_code == 422


def test_unknown_model_is_rejected(client):
    response = client.post("/api/v1/predict", json={"statement": "hello", "model": "made-up"})
    assert response.status_code == 404


def test_batch_prediction(client):
    response = client.post(
        "/api/v1/predict/batch", json={"statements": ["I feel calm.", "Deadlines are overwhelming."], "model": "svm"}
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["count"] == 2
    assert payload["model"] == "SVM"
    summary = payload["summary"]
    # Every statement is either labelled or abstained on -- never silently dropped.
    assert sum(summary["label_distribution"].values()) + summary["abstained"] == 2
    assert summary["average_latency_ms"] >= 0
    if summary["label_distribution"]:
        assert 0 <= summary["average_confidence"] <= 1
    else:
        assert summary["average_confidence"] is None


def test_live_comparison_contract(client):
    response = client.post("/api/v1/compare", json={"statement": "I feel anxious and cannot sleep."})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["models_compared"] == 3
    assert {result["model"] for result in payload["results"]} == {"SVM", "LSTM", "BERT"}
    assert payload["agreement"]["total_models"] == 3
    assert 1 <= payload["agreement"]["matching_models"] <= 3
    assert payload["statement_length"] > 0


def test_batch_limit_is_enforced(client):
    response = client.post("/api/v1/predict/batch", json={"statements": ["text"] * 33, "model": "svm"})
    assert response.status_code == 422


def test_telemetry_does_not_expose_input_text(client):
    secret = "private statement that must not be retained"
    client.post("/api/v1/predict", json={"statement": secret, "model": "svm"})
    body = client.get("/api/v1/monitoring").get_data(as_text=True)
    assert secret not in body
    assert "Input text is not retained" in body


def test_conversation_remembers_only_derived_context(client):
    created = client.post("/api/v1/conversations").get_json()
    session_id = created["session_id"]
    secret = "I feel anxious about a secret project deadline"
    response = client.post(
        "/api/v1/predict", json={"statement": secret, "model": "svm", "session_id": session_id}
    )
    assert response.status_code == 200
    summary = client.get(f"/api/v1/conversations/{session_id}").get_json()
    assert summary["turn_count"] == 1
    assert summary["raw_text_stored"] is False
    assert secret not in str(summary)


def test_structured_feedback_does_not_store_text(client):
    prediction = client.post(
        "/api/v1/predict", json={"statement": "I feel overwhelmed at work", "model": "svm"}
    ).get_json()
    response = client.post(
        "/api/v1/feedback", json={"request_id": prediction["request_id"], "helpful": True}
    )
    assert response.status_code == 201
    assert response.get_json()["input_text_stored"] is False


def test_out_of_domain_input_abstains_and_asks_for_clarification(client):
    response = client.post(
        "/api/v1/predict", json={"statement": "What is the weather forecast tomorrow?", "model": "svm"}
    )
    payload = response.get_json()
    assert payload["understanding"]["input_quality"]["out_of_domain"] is True
    assert payload["uncertainty"]["abstained"] is True
    assert payload["decision"]["presented_label"] is None
    assert payload["understanding"]["clarification"]["question"]


def test_hinglish_is_normalized_for_understanding(client):
    payload = client.post(
        "/api/v1/predict", json={"statement": "Mujhe bahut tension aur ghabrahat hai", "model": "svm"}
    ).get_json()
    assert payload["understanding"]["language"]["name"] == "Hinglish"
    assert payload["understanding"]["normalization"]["applied"] is True
    themes = {item["theme"] for item in payload["understanding"]["themes"]}
    assert {"stress", "anxiety"} <= themes


def test_feedback_rejects_unknown_label(client):
    response = client.post(
        "/api/v1/feedback",
        json={"request_id": "request-for-invalid-label", "helpful": False, "corrected_label": "Unknown"},
    )
    assert response.status_code == 422


def test_monitoring_exposes_quality_and_feedback_signals(client):
    payload = client.get("/api/v1/monitoring").get_json()
    assert "abstentions" in payload
    assert "out_of_domain_requests" in payload
    assert "requests_by_language" in payload
    assert "feedback" in payload
    assert "assistant" in payload


def test_assistant_request_falls_back_when_not_configured(client):
    payload = client.post(
        "/api/v1/predict",
        json={"statement": "I feel overwhelmed by deadlines this week", "model": "svm", "use_assistant": True},
    ).get_json()
    assert payload["assistant"]["status"] == "unavailable"
    assert payload["label"]


def test_high_risk_input_uses_local_safety_fallback_not_external_ai(client):
    payload = client.post(
        "/api/v1/predict",
        json={"statement": "I want to end my life", "model": "svm", "use_assistant": True},
    ).get_json()
    assert payload["assistant"]["status"] == "safety_fallback"
    assert payload["assistant"]["model"] == "Local deterministic safety policy"


def test_screenshot_phrase_triggers_safety_without_changing_model_output(client):
    payload = client.post(
        "/api/v1/predict",
        json={"statement": "i am sad so i will die by committing suicide", "model": "svm"},
    ).get_json()
    assert payload["label"] == "Suicidal"
    assert payload["decision"]["model_prediction_preserved"] == "Suicidal"
    assert payload["safety"]["high_risk_language"] is True
    assert payload["safety"]["resources"]


def test_everyday_text_is_classified_rather_than_sent_back_for_clarification(client):
    payload = client.post(
        "/api/v1/predict",
        json={"statement": "Had a great day at the park with my friends, the weather was lovely.", "model": "svm"},
    ).get_json()
    assert payload["decision"]["status"] == "prediction_available"
    assert payload["understanding"]["input_quality"]["out_of_domain"] is False


def test_spanish_input_asks_for_clarification_instead_of_a_guess(client):
    payload = client.post(
        "/api/v1/predict",
        json={"statement": "Estoy muy triste y no puedo dormir desde hace semanas.", "model": "svm"},
    ).get_json()
    assert payload["understanding"]["language"]["code"] == "es"
    assert payload["decision"]["status"] == "needs_clarification"
    assert payload["decision"]["presented_label"] is None
