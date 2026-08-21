import uuid
from pathlib import Path

from app import create_app
from mental_health.rate_limit import RateLimiter


def test_api_key_can_protect_api_routes():
    database = Path("instance") / f"test-auth-{uuid.uuid4().hex}.sqlite3"
    app = create_app({"TESTING": True, "API_KEY": "test-secret", "FEEDBACK_DB": str(database)})
    try:
        client = app.test_client()
        assert client.get("/api/v1/health").status_code == 401
        assert client.get("/api/v1/health", headers={"X-API-Key": "test-secret"}).status_code == 200
        assert client.get("/healthz").status_code == 200
        assert client.get("/").status_code == 200
    finally:
        database.unlink(missing_ok=True)


def test_rate_limiter_enforces_per_identity_limit():
    limiter = RateLimiter(limit=2, window_seconds=60)
    assert limiter.check("client-a")["allowed"] is True
    assert limiter.check("client-a")["allowed"] is True
    assert limiter.check("client-a")["allowed"] is False
    assert limiter.check("client-b")["allowed"] is True


def test_security_cache_and_rate_headers(client):
    api_response = client.get("/api/v1/health")
    assert api_response.headers["Cache-Control"] == "no-store"
    assert api_response.headers["Content-Security-Policy"].startswith("default-src 'self'")
    assert api_response.headers["Cross-Origin-Opener-Policy"] == "same-origin"
    assert api_response.headers["Cross-Origin-Resource-Policy"] == "same-origin"
    assert len(api_response.headers["X-Request-ID"]) == 32
    assert int(api_response.headers["X-RateLimit-Remaining"]) >= 0

    static_response = client.get("/static/style.css")
    assert static_response.headers["Cache-Control"] == "public, max-age=3600"


def test_https_response_enables_hsts(client):
    response = client.get("/", headers={"X-Forwarded-Proto": "https"})
    assert response.headers["Strict-Transport-Security"] == "max-age=31536000; includeSubDomains"
