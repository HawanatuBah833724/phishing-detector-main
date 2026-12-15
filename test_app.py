"""Smoke tests for the PhishGuard web app (no network access required)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as phishguard  # noqa: E402


@pytest.fixture()
def client():
    phishguard.app.config["TESTING"] = True
    return phishguard.app.test_client()


def test_index_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"PhishGuard" in response.data


def test_health_check(client):
    assert client.get("/healthz").get_json() == {"status": "ok"}


def test_security_headers_present(client):
    headers = client.get("/").headers
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]


@pytest.mark.parametrize("payload", [{}, {"url": ""}, {"url": "   "}])
def test_scan_rejects_empty_url(client, payload):
    response = client.post("/api/scan", json=payload)
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_scan_rejects_overlong_url(client):
    response = client.post("/api/scan", json={"url": "http://a.com/" + "x" * 3000})
    assert response.status_code == 400


def test_scan_returns_expected_shape(client):
    response = client.post("/api/scan", json={"url": "https://github.com/anthropics"})
    assert response.status_code == 200
    body = response.get_json()
    assert body["label"] in {"legitimate", "phishing"}
    assert body["probability_legitimate"] + body["probability_phishing"] == pytest.approx(100, abs=0.1)
    assert body["signals"], "signal breakdown should not be empty"


def test_typosquat_is_flagged(client):
    body = client.post("/api/scan", json={"url": "http://paypa1-secure-login.com/verify"}).get_json()
    assert body["label"] == "phishing"


LONG_LEGITIMATE_URLS = [
    "https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/resources/messages.py",
    "https://en.wikipedia.org/wiki/Phishing_(computer_security)#History_of_phishing_attacks",
    "https://www.amazon.com/Apple-iPhone-15-Pro-128GB/dp/B0CHX1W1XY/ref=sr_1_3?crid=2X3&keywords=iphone+15&qid=1700000000&sr=8-3",
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLFgquLnL59alCl_2TQvOiD5Vgm1hCaGSI&index=2&t=43s",
    "https://docs.python.org/3/library/urllib.parse.html#urllib.parse.urlparse",
    "https://www.nytimes.com/2023/11/20/technology/openai-sam-altman-microsoft-employees-ai-board-exodus.html",
]


@pytest.mark.parametrize("url", LONG_LEGITIMATE_URLS)
def test_long_legitimate_urls_are_not_flagged(client, url):
    """Regression: a long path or query string must not make a trusted site look like phishing."""
    body = client.post("/api/scan", json={"url": url}).get_json()
    assert body["label"] == "legitimate"
    assert body["probability_phishing"] < 50


def test_long_phishing_url_is_still_flagged(client):
    url = "http://secure-paypa1-login.com/signin/verify/account/update?session=3f9a8b7c6d5e4f&redirect=https%3A%2F%2Fpaypal.com"
    assert client.post("/api/scan", json={"url": url}).get_json()["label"] == "phishing"


@pytest.mark.parametrize("text", ["hello", "asdf asdf", "12345", "javascript:alert(1)", "mailto:a@b.com", "http://", "http://999.1.1.1"])
def test_invalid_input_is_rejected_with_clear_message(client, text):
    for endpoint in ("/api/scan", "/api/enrich"):
        response = client.post(endpoint, json={"url": text})
        body = response.get_json()
        assert response.status_code == 400
        assert body["code"] == "invalid_url"
        assert "valid URL" in body["error"]


@pytest.mark.parametrize("text", ["example.com", "https://example.com/a?b=1", "http://185.234.12.9:8080/login"])
def test_valid_forms_are_accepted(client, text):
    assert client.post("/api/scan", json={"url": text}).status_code == 200


@pytest.mark.parametrize("text", [
    "http://127.0.0.1:5000", "127.0.0.1:5000", "http://localhost:5000/login", "localhost",
    "http://192.168.10.5:8080/login", "http://10.0.0.8", "http://172.16.4.2/admin", "http://169.254.1.1", "http://0.0.0.0",
])
def test_local_addresses_get_a_clear_message(client, text):
    for endpoint in ("/api/scan", "/api/enrich"):
        response = client.post(endpoint, json={"url": text})
        body = response.get_json()
        assert response.status_code == 400
        assert body["code"] == "local_address"
        assert "local address" in body["error"]


def test_public_ip_addresses_are_still_scanned(client):
    assert client.post("/api/scan", json={"url": "http://185.234.12.9/login"}).status_code == 200
