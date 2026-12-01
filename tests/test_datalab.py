"""Datalab adapter: what it sends to /api/v1/extract."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from omni_extract_bench import harness
from omni_extract_bench.harness.providers import datalab as dl

SCHEMA = {"type": "object", "properties": {"total": {"type": "number"}}}


def sent_forms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict) -> list[dict]:
    """The form fields of each /api/v1/extract upload one extraction made with `options`."""
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("DATALAB_API_KEY", "dl-test")
    forms: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/v1/extract":
            body = request.read().decode("latin-1")
            forms.append({name: name in body for name in ("skip_cache", "page_schema", "extraction_mode")}
                         | {"skip_cache_true": 'name="skip_cache"\r\n\r\ntrue' in body})
            return httpx.Response(200, json={"request_id": "r1"})
        if request.url.path == "/api/v1/extract/r1":
            return httpx.Response(200, json={"status": "complete", "extraction_schema_json": {"total": 1},
                                             "cost_breakdown": {"final_cost_cents": 1.0}})
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(dl.httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    harness.system("datalab", options).extract(pdf, SCHEMA, timeout=60.0)
    return forms


def test_the_cache_is_used_unless_skip_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    [form] = sent_forms(tmp_path, monkeypatch, {})
    assert form["page_schema"] and form["extraction_mode"] and not form["skip_cache"]


def test_skip_cache_sends_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    [form] = sent_forms(tmp_path, monkeypatch, {"skip_cache": True})
    assert form["skip_cache_true"]
