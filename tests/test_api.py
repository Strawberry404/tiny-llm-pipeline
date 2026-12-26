"""HTTP layer of Stage 7 (status codes and body shape). The model call is replaced by a fake."""
import json

import pytest

pytest.importorskip("httpx")              # needed by fastapi's TestClient
from fastapi.testclient import TestClient  # noqa: E402

from Stage7 import app as app_module, extractor  # noqa: E402

client = TestClient(app_module.app)
GOOD = {"name": "Amina Alaoui", "role": "nurse", "city": "Rabat"}


def fake_extract(result):
    return lambda text, settings=None, session=None: result


def test_extract_ok(monkeypatch):
    monkeypatch.setattr(extractor, "extract",
                        fake_extract({"fields": GOOD, "missing": [], "valid": True, "attempts": 1}))
    r = client.post("/extract", json={"text": "Amina Alaoui is a nurse in Rabat."})
    assert r.status_code == 200
    assert r.json() == {**GOOD, "valid": True, "attempts": 1}


def test_extract_incomplete_is_422_with_partial_fields(monkeypatch):
    partial = {"name": "Amina Alaoui", "role": "nurse"}
    monkeypatch.setattr(extractor, "extract",
                        fake_extract({"fields": partial, "missing": ["city"], "valid": False, "attempts": 2}))
    r = client.post("/extract", json={"text": "x"})
    assert r.status_code == 422
    assert r.json() == {"name": "Amina Alaoui", "role": "nurse", "city": None,
                        "valid": False, "attempts": 2}


@pytest.mark.parametrize("error, status", [(extractor.UpstreamError("down"), 502),
                                           (extractor.UpstreamTimeout("slow"), 504)])
def test_upstream_errors(monkeypatch, error, status):
    def boom(*a, **k):
        raise error
    monkeypatch.setattr(extractor, "extract", boom)
    assert client.post("/extract", json={"text": "x"}).status_code == status


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": 5}, {"text": "x" * 4001}])
def test_bad_requests_are_rejected_before_the_model(monkeypatch, body):
    monkeypatch.setattr(extractor, "extract", lambda *a, **k: pytest.fail("model must not be called"))
    assert client.post("/extract", json=body).status_code == 422


def test_health_reports_upstream(monkeypatch):
    monkeypatch.setattr(extractor, "upstream_up", lambda settings, session=None: True)
    assert client.get("/health").json() == {"status": "ok", "upstream": "up"}
    monkeypatch.setattr(extractor, "upstream_up", lambda settings, session=None: False)
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "upstream": "down"}
    json.dumps(r.json())
