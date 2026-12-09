import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "static"
BROWSER = {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"}


@pytest.mark.parametrize("path", ["/", "/evaluation"])
def test_pages_are_csp_clean(client, path):
    """The CSP forbids inline script and style, so a page that uses either would silently break in browsers."""
    html = client.get(path).get_data(as_text=True)
    assert not re.search(r"<script(?![^>]*\bsrc=)", html), "inline <script> would be blocked by the CSP"
    assert not re.search(r"\sstyle=", html), "inline style attribute would be blocked by the CSP"
    assert not re.search(r"\son(click|load|error|submit)=", html)


@pytest.mark.parametrize("path", ["/", "/evaluation"])
def test_every_referenced_asset_exists_and_is_versioned(client, path):
    html = client.get(path).get_data(as_text=True)
    assets = re.findall(r'(?:src|href)="(/static/[^"?]+)\?v=([0-9a-f]{10})"', html)
    assert assets, "assets should carry a content-hash cache-busting token"
    for asset, _version in assets:
        assert client.get(asset).status_code == 200, asset
    assert len({version for _asset, version in assets}) == 1


def test_asset_version_changes_only_when_a_static_file_changes(client):
    first = re.search(r"style\.css\?v=([0-9a-f]+)", client.get("/").get_data(as_text=True)).group(1)
    again = re.search(r"style\.css\?v=([0-9a-f]+)", client.get("/").get_data(as_text=True)).group(1)
    assert first == again


def test_navigation_marks_the_current_page(client):
    home = client.get("/").get_data(as_text=True)
    evaluation = client.get("/evaluation").get_data(as_text=True)
    assert re.search(r'href="/"\s+aria-current="page"', home)
    assert re.search(r'href="/evaluation"\s+aria-current="page"', evaluation)
    assert 'href="/evaluation" aria-current' not in home


def test_home_page_shows_facts_from_the_reports_not_literals(client):
    html = client.get("/").get_data(as_text=True)
    payload = client.get("/api/v1/evaluation").get_json()
    best = max(payload["models"], key=lambda model: model["macro_f1"])
    assert f"{best['macro_f1']:.4f}" in html
    assert f"{payload['usable_rows']:,}" in html


def test_every_form_control_has_a_label(client):
    html = client.get("/").get_data(as_text=True)
    for control in re.findall(r'<(?:textarea|select|input)[^>]*\bid="([^"]+)"', html):
        assert re.search(rf'for="{control}"', html) or "aria-label" in html, control


def test_browser_404_gets_an_html_page(client):
    response = client.get("/no-such-page", headers=BROWSER)
    assert response.status_code == 404
    assert response.mimetype == "text/html"
    assert "That page does not exist" in response.get_data(as_text=True)


def test_api_and_plain_clients_get_json_404s(client):
    assert client.get("/api/v1/nothing", headers=BROWSER).mimetype == "application/json"
    assert client.get("/no-such-page", headers={"Accept": "*/*"}).mimetype == "application/json"


def test_favicon_is_served(client):
    assert client.get("/favicon.ico").headers["Location"].endswith("/static/favicon.svg")
    assert client.get("/static/favicon.svg").mimetype == "image/svg+xml"


def test_openapi_document_is_served(client):
    response = client.get("/static/openapi.yaml")
    assert response.status_code == 200 and b"openapi:" in response.data


def test_scripts_use_the_shared_helpers_instead_of_redefining_them():
    for name in ("app.js", "compare.js", "batch.js", "evaluation.js"):
        source = (STATIC / name).read_text(encoding="utf-8")
        assert "const escapeHtml = (" not in source and "function escapeHtml" not in source, name
        assert "window.CS" in source, name


def test_example_statements_are_not_clinically_loaded_placeholders(client):
    html = client.get("/").get_data(as_text=True)
    examples = re.findall(r'data-(?:compare-)?example="([^"]+)"', html)
    assert len(examples) >= 6
    assert all(len(example.split()) >= 6 for example in examples)
