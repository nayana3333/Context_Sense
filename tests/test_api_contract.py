import time
import uuid
from pathlib import Path

import pytest

from app import create_app
from mental_health.conversation import ConversationStore
from mental_health.feedback import RequestLedger
from mental_health.rate_limit import _SWEEP_EVERY, RateLimiter


def make_app(**config):
    database = Path("instance") / f"test-contract-{uuid.uuid4().hex}.sqlite3"
    application = create_app({"TESTING": True, "FEEDBACK_DB": str(database), "RATE_LIMIT": 10_000, "ENABLED_MODELS": ["svm"], **config})
    return application, database


@pytest.fixture()
def isolated():
    created = []

    def factory(**config):
        application, database = make_app(**config)
        created.append(database)
        return application

    yield factory
    for database in created:
        database.unlink(missing_ok=True)


# ---- request identity and logging -------------------------------------------------------------

def test_safe_incoming_request_id_is_echoed(client):
    response = client.get("/api/v1/health", headers={"X-Request-ID": "client-trace-12345"})
    assert response.headers["X-Request-ID"] == "client-trace-12345"


@pytest.mark.parametrize("hostile", ["short", "has spaces in it!!", "x" * 200, "line\\nbreak-injection"])
def test_unsafe_incoming_request_id_is_replaced(client, hostile):
    response = client.get("/api/v1/health", headers={"X-Request-ID": hostile})
    assert response.headers["X-Request-ID"] != hostile
    assert len(response.headers["X-Request-ID"]) == 32


def test_access_log_never_contains_query_string_or_body(client, caplog):
    secret = "my-very-private-statement"
    with caplog.at_level("INFO", logger="contextsense.access"):
        client.post("/api/v1/predict", json={"statement": secret, "model": "svm"})
        client.get("/api/v1/health?token=hunter2")
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "path=/api/v1/predict" in logged
    assert secret not in logged and "hunter2" not in logged


# ---- batch -------------------------------------------------------------------------------------

def test_batch_reports_the_failing_row(client):
    response = client.post("/api/v1/predict/batch", json={"statements": ["fine row", "", "another"], "model": "svm"})
    assert response.status_code == 422
    error = response.get_json()["error"]
    assert error["message"].startswith("Row 2")
    assert error["field"] == "statements[1]"


def test_batch_validates_every_row_before_running_any(client):
    before = client.get("/api/v1/monitoring").get_json()["requests"]
    client.post("/api/v1/predict/batch", json={"statements": ["fine row", "x" * 5001], "model": "svm"})
    assert client.get("/api/v1/monitoring").get_json()["requests"] == before


def test_batch_marks_safety_language_per_row(client):
    payload = client.post(
        "/api/v1/predict/batch", json={"statements": ["I feel calm and content today", "I want to end my life"], "model": "svm"}
    ).get_json()
    assert payload["summary"]["high_risk_flags"] == 1
    assert [row["safety"]["high_risk_language"] for row in payload["results"]] == [False, True]


def test_batch_summary_counts_only_labelled_rows(client):
    payload = client.post("/api/v1/predict/batch", json={"statements": ["hi", "ok"], "model": "svm"}).get_json()
    assert payload["summary"]["abstained"] == 2
    assert payload["summary"]["label_distribution"] == {}
    assert payload["summary"]["average_confidence"] is None


# ---- compare -----------------------------------------------------------------------------------

def test_compare_reports_unavailable_models_instead_of_failing(isolated):
    client = isolated().test_client()  # only SVM enabled
    payload = client.post("/api/v1/compare", json={"statement": "I feel anxious and cannot sleep."}).get_json()
    assert payload["models_compared"] == 1
    assert {failure["model"] for failure in payload["failures"]} == {"LSTM", "BERT"}
    assert payload["agreement"]["unanimous"] is False and payload["agreement"]["total_models"] == 1


def test_compare_includes_safety_assessment(client):
    payload = client.post("/api/v1/compare", json={"statement": "I want to end my life"}).get_json()
    assert payload["safety"]["high_risk_language"] is True and payload["safety"]["resources"]


# ---- feedback ----------------------------------------------------------------------------------

def test_feedback_for_an_unknown_request_is_rejected(client):
    response = client.post("/api/v1/feedback", json={"request_id": "abcdef0123456789abcdef0123456789", "helpful": True})
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "unknown_request"


def test_feedback_with_a_malformed_request_id_is_rejected(client):
    response = client.post("/api/v1/feedback", json={"request_id": "no spaces allowed", "helpful": True})
    assert response.status_code == 422


def test_request_ledger_is_bounded_and_evicts_oldest():
    ledger = RequestLedger(capacity=3)
    for index in range(5):
        ledger.remember(f"request-{index:08d}")
    assert len(ledger) == 3
    assert "request-00000000" not in ledger and "request-00000004" in ledger


# ---- operator endpoints ------------------------------------------------------------------------

def test_monitoring_requires_bearer_token_when_configured(isolated):
    client = isolated(MONITORING_KEY="operator-secret").test_client()
    assert client.get("/api/v1/monitoring").status_code == 401
    assert client.get("/api/v1/monitoring", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/v1/monitoring", headers={"Authorization": "Bearer operator-secret"}).status_code == 200
    assert client.get("/api/v1/health").status_code == 200  # public endpoints stay public


def test_readiness_probe_reports_degraded_when_no_model_is_enabled(isolated):
    client = isolated(ENABLED_MODELS=[]).test_client()
    response = client.get("/healthz")
    assert response.status_code == 503 and response.get_json()["status"] == "degraded"


def test_disabled_models_are_reported_not_loaded(isolated):
    client = isolated().test_client()
    models = {model["id"]: model for model in client.get("/api/v1/health").get_json()["models"]}
    assert models["svm"]["enabled"] is True
    assert models["bert"]["enabled"] is False and models["bert"]["available"] is False
    response = client.post("/api/v1/predict", json={"statement": "I feel anxious today", "model": "bert"})
    assert response.status_code == 503


# ---- deployment behaviour ----------------------------------------------------------------------

def test_rate_limit_keys_on_the_real_client_behind_a_trusted_proxy(isolated):
    client = isolated(RATE_LIMIT=2, TRUST_PROXY_HOPS=1).test_client()
    for _ in range(2):
        assert client.get("/api/v1/health", headers={"X-Forwarded-For": "203.0.113.7"}).status_code == 200
    assert client.get("/api/v1/health", headers={"X-Forwarded-For": "203.0.113.7"}).status_code == 429
    assert client.get("/api/v1/health", headers={"X-Forwarded-For": "198.51.100.9"}).status_code == 200


def test_x_forwarded_for_is_ignored_without_a_trusted_proxy(isolated):
    client = isolated(RATE_LIMIT=2).test_client()
    statuses = [client.get("/api/v1/health", headers={"X-Forwarded-For": f"10.0.0.{n}"}).status_code for n in range(3)]
    assert statuses == [200, 200, 429]


def test_request_body_size_is_capped(client):
    response = client.post("/api/v1/predict", data="x" * 300_000, content_type="application/json")
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "payload_too_large"


def test_rate_limiter_forgets_idle_clients():
    limiter = RateLimiter(limit=5, window_seconds=0.01)
    for index in range(50):
        limiter.check(f"client-{index}")
    time.sleep(0.05)
    for _ in range(_SWEEP_EVERY):  # sweeping is periodic, so push past the sweep interval
        limiter.check("steady-client")
    assert limiter.tracked_clients() <= 2


def test_conversation_store_evicts_least_recently_used_sessions():
    store = ConversationStore(max_sessions=3)
    ids = [store.create()["session_id"] for _ in range(5)]
    assert store.get(ids[0]) is None and store.get(ids[-1]) is not None
