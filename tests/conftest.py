import uuid
from pathlib import Path

import pytest

from app import create_app


@pytest.fixture(scope="session")
def app():
    database = Path("instance") / f"test-feedback-{uuid.uuid4().hex}.sqlite3"
    application = create_app({"TESTING": True, "FEEDBACK_DB": str(database), "RATE_LIMIT": 10_000})
    yield application
    database.unlink(missing_ok=True)


@pytest.fixture()
def client(app):
    return app.test_client()
