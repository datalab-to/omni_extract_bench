"""Offline unit tests for the LlamaExtract v2 provider (`omni_extract_bench.harness.providers.llamaextract`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omni_extract_bench.harness.providers import llamaextract as le

SCHEMA = {"type": "object", "properties": {"total": {"type": "number"}}}


def test_llamaextract_v2_payload_and_usage_credits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "llx-test")
    monkeypatch.setattr(le, "_USAGE_SLEEP_S", 0)

    seen: list[tuple[str, str, dict | None]] = []

    def fake_req(method: str, url: str, key: str, headers=None, data=None):
        body = json.loads(data.decode()) if data and (headers or {}).get("Content-Type") == "application/json" else None
        seen.append((method, url, body))
        if url.endswith("/api/v1/projects"):
            return [{"id": "proj-1"}]
        if url.endswith("/api/v1/beta/files"):
            return {"id": "file-1"}
        if method == "POST" and "/api/v2/extract" in url:
            return {"id": "ext-1"}
        if method == "GET" and "expand=extract_metadata,usage,configuration" in url:
            return {
                "id": "ext-1",
                "status": "COMPLETED",
                "extract_result": {"total": 42},
                "configuration": {"version": "2.6.5"},
                "usage": {"credits": None},
            }
        if method == "GET" and "expand=usage" in url:
            return {"id": "ext-1", "usage": {"credits": 25.0, "extract_credits": 15.0, "parse_credits": 10.0}}
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(le, "_req", fake_req)

    adapter = le.LlamaExtract(
        tier="agentic",
        version="2.6.5",
        parse_tier="agentic",
        cite_sources=True,
        advanced_citations=True,
        confidence_scores=True,
        poll_interval=0,
    )
    call = adapter.extract(pdf, SCHEMA, timeout=60.0)
    post_body = next(b for m, u, b in seen if m == "POST" and "/api/v2/extract" in u)
    assert post_body == {
        "file_input": "file-1",
        "configuration": {
            "tier": "agentic",
            "extraction_target": "per_doc",
            "data_schema": SCHEMA,
            "version": "2.6.5",
            "parse_tier": "agentic",
            "cite_sources": True,
            "advanced_citations": True,
            "confidence_scores": True,
        },
    }
    assert call.cost.credits == 25.0
    assert call.cost.source == "usage.credits"
    assert call.raw["usage"]["extract_credits"] == 15.0
    assert adapter.read(call.raw, None) == {"total": 42}


def test_llamaextract_v2_validation_and_turbo() -> None:
    # Default configuration omits optional v2 fields cleanly.
    default_cfg = le.LlamaExtract()._configuration(SCHEMA)
    assert default_cfg == {"tier": "agentic_plus", "extraction_target": "per_doc", "data_schema": SCHEMA}

    # Max effort is valid on agentic_plus and rejected on other tiers.
    max_cfg = le.LlamaExtract(tier="agentic_plus", effort="max")._configuration(SCHEMA)
    assert max_cfg["effort"] == "max"
    with pytest.raises(ValueError, match="requires tier='agentic_plus'"):
        le.LlamaExtract(tier="agentic", effort="max")

    # Turbo rejects parse_tier and advanced_citations (when cite_sources is enabled).
    turbo_cfg = le.LlamaExtract(tier="turbo", cite_sources=True, advanced_citations=False)._configuration(SCHEMA)
    assert turbo_cfg == {"tier": "turbo", "extraction_target": "per_doc", "data_schema": SCHEMA, "cite_sources": True}
    with pytest.raises(ValueError, match="parse_tier is not supported"):
        le.LlamaExtract(tier="turbo", parse_tier="agentic")
    with pytest.raises(ValueError, match="advanced_citations is not supported"):
        le.LlamaExtract(tier="turbo", cite_sources=True, advanced_citations=True)
