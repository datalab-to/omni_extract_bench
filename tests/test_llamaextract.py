"""Offline unit tests for the LlamaExtract v2 provider (`omni_extract_bench.harness.providers.llamaextract`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from omni_bench_core import errors
from omni_extract_bench import harness
from omni_extract_bench.harness.providers import llamaextract as le

SCHEMA = {"type": "object", "properties": {"total": {"type": "number"}}}


def test_llamaextract_v2_payload_lightweight_polling_and_partial_usage_settlement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "llx-test")
    monkeypatch.setattr(le, "_USAGE_SLEEP_S", 0)

    seen: list[tuple[str, str, dict | None, float]] = []
    poll_count = 0
    usage_polls = 0

    def fake_req(method: str, url: str, key: str, headers=None, data=None, timeout=120.0):
        nonlocal poll_count, usage_polls
        body = json.loads(data.decode()) if data and (headers or {}).get("Content-Type") == "application/json" else None
        seen.append((method, url, body, timeout))
        if url.endswith("/api/v1/projects"):
            return [{"id": "proj-1"}]
        if url.endswith("/api/v1/beta/files"):
            return {"id": "file-1"}
        if method == "POST" and "/api/v2/extract" in url:
            return {"id": "ext-1"}
        if method == "GET" and "expand=" not in url:
            poll_count += 1
            if poll_count == 1:
                return {"id": "ext-1", "status": "PENDING"}
            return {"id": "ext-1", "status": "COMPLETED", "extract_result": {"total": 42}}
        if method == "GET" and le._EXPAND_QUERY in url:
            # Parse settled first, extract_credits still null -> must trigger _settle_usage re-poll.
            return {
                "id": "ext-1",
                "status": "COMPLETED",
                "extract_result": {"total": 42},
                "configuration": {"version": "2.6.5"},
                "usage": {"credits": 10.0, "extract_credits": None, "parse_credits": 10.0},
            }
        if method == "GET" and "expand=usage" in url:
            usage_polls += 1
            if usage_polls == 1:
                raise errors.SystemFailed("HTTP 503", status=503)
            return {"id": "ext-1", "usage": {"credits": 25.0, "extract_credits": 15.0, "parse_credits": 10.0}}
        raise AssertionError(f"unexpected request: {method} {url}")

    monkeypatch.setattr(le, "_req", fake_req)

    adapter = le.LlamaExtract(
        tier="agentic",
        version="2.6.5",
        parse_tier="fast",
        cite_sources=True,
        advanced_citations=True,
        confidence_scores=True,
        poll_interval=0,
    )
    call = adapter.extract(pdf, SCHEMA, timeout=60.0)
    post_body = next(b for m, u, b, _ in seen if m == "POST" and "/api/v2/extract" in u)
    assert post_body == {
        "file_input": "file-1",
        "configuration": {
            "tier": "agentic",
            "extraction_target": "per_doc",
            "data_schema": SCHEMA,
            "version": "2.6.5",
            "parse_tier": "fast",
            "cite_sources": True,
            "advanced_citations": True,
            "confidence_scores": True,
        },
    }
    # In-progress polls did not request expand=configuration; expanded GET ran once with repeated params.
    expanded_gets = [u for m, u, _, _ in seen if m == "GET" and le._EXPAND_QUERY in u]
    assert len(expanded_gets) == 1
    assert poll_count == 2 and usage_polls == 2
    assert call.cost.credits == 25.0
    assert call.cost.source == "usage.credits"
    assert call.raw["usage"]["extract_credits"] == 15.0
    assert adapter.read(call.raw, None) == {"total": 42}


def test_llamaextract_already_settled_malformed_usage_low_budget_and_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "llx-test")
    monkeypatch.setattr(le, "_USAGE_SLEEP_S", 0)

    # 1. Already settled on expanded GET -> 0 extra expand=usage calls.
    calls: list[str] = []

    def settled_req(method: str, url: str, key: str, headers=None, data=None, timeout=120.0):
        calls.append(url)
        if url.endswith("/api/v1/projects"):
            return [{"id": "p"}]
        if url.endswith("/api/v1/beta/files"):
            return {"id": "f"}
        if method == "POST":
            return {"id": "e1"}
        if le._EXPAND_QUERY in url:
            return {"id": "e1", "status": "COMPLETED", "extract_result": {"total": 1}, "usage": {"credits": 15.0, "extract_credits": 10.0}}
        return {"id": "e1", "status": "COMPLETED", "extract_result": {"total": 1}}

    monkeypatch.setattr(le, "_req", settled_req)
    got = le.LlamaExtract(tier="agentic", poll_interval=0).extract(pdf, SCHEMA, timeout=60.0)
    assert got.cost.credits == 15.0 and got.cost.source == "usage.credits"
    assert not any(u.endswith("expand=usage") for u in calls)

    # 2. Malformed usage (non-dict or nan/bool credits) never discards extraction and never sets bogus source.
    def bad_usage_req(method: str, url: str, key: str, headers=None, data=None, timeout=120.0):
        if url.endswith("/api/v1/projects"):
            return [{"id": "p"}]
        if url.endswith("/api/v1/beta/files"):
            return {"id": "f"}
        if method == "POST":
            return {"id": "e2"}
        if le._EXPAND_QUERY in url:
            return {"id": "e2", "status": "COMPLETED", "extract_result": {"total": 2}, "usage": {"credits": float("nan")}}
        if "expand=usage" in url:
            return {"id": "e2", "usage": "not-a-dict"}
        return {"id": "e2", "status": "COMPLETED", "extract_result": {"total": 2}}

    monkeypatch.setattr(le, "_req", bad_usage_req)
    got2 = le.LlamaExtract(tier="agentic", poll_interval=0).extract(pdf, SCHEMA, timeout=60.0)
    assert got2.cost.credits is None and got2.cost.source is None
    assert le.LlamaExtract().read(got2.raw, None) == {"total": 2}

    # 3. Low remaining budget skips expanded/usage polls so a completed extraction never times out.
    low_calls: list[str] = []

    def low_budget_req(method: str, url: str, key: str, headers=None, data=None, timeout=120.0):
        low_calls.append(url)
        if url.endswith("/api/v1/projects"):
            return [{"id": "p"}]
        if url.endswith("/api/v1/beta/files"):
            return {"id": "f"}
        if method == "POST":
            return {"id": "e3"}
        return {"id": "e3", "status": "COMPLETED", "extract_result": {"total": 3}}

    monkeypatch.setattr(le, "_req", low_budget_req)
    got3 = le.LlamaExtract(tier="agentic", poll_interval=0).extract(pdf, SCHEMA, timeout=3.0)
    assert got3.cost.credits is None and le.LlamaExtract().read(got3.raw, None) == {"total": 3}
    assert not any("expand=" in u for u in low_calls)

    # 4. FAILED job raises SystemFailed without fetching expanded metadata/usage.
    fail_calls: list[str] = []

    def failed_req(method: str, url: str, key: str, headers=None, data=None, timeout=120.0):
        fail_calls.append(url)
        if url.endswith("/api/v1/projects"):
            return [{"id": "p"}]
        if url.endswith("/api/v1/beta/files"):
            return {"id": "f"}
        if method == "POST":
            return {"id": "e4"}
        return {"id": "e4", "status": "FAILED", "error_message": "bad pdf"}

    monkeypatch.setattr(le, "_req", failed_req)
    with pytest.raises(errors.SystemFailed, match="LlamaExtract FAILED: bad pdf"):
        le.LlamaExtract(tier="agentic", poll_interval=0).extract(pdf, SCHEMA, timeout=60.0)
    assert not any("expand=" in u for u in fail_calls)


def test_llamaextract_v2_validation_turbo_and_registry() -> None:
    # Default configuration enables citations matching the published benchmark runs.
    default_cfg = le.LlamaExtract()._configuration(SCHEMA)
    assert default_cfg == {
        "tier": "agentic_plus",
        "extraction_target": "per_doc",
        "data_schema": SCHEMA,
        "cite_sources": True,
        "advanced_citations": True,
    }

    # Registry builds LlamaExtract cleanly with the new options.
    inst = harness.system(
        "llamaextract",
        {"tier": "agentic", "cite_sources": True, "advanced_citations": True, "parse_tier": "fast"},
    )
    assert isinstance(inst, le.LlamaExtract) and inst.advanced_citations is True and inst.parse_tier == "fast"

    # Max effort is valid on agentic_plus and rejected on other tiers.
    max_cfg = le.LlamaExtract(tier="agentic_plus", effort="max")._configuration(SCHEMA)
    assert max_cfg["effort"] == "max"
    with pytest.raises(ValueError, match="requires tier='agentic_plus'"):
        le.LlamaExtract(tier="agentic", effort="max")

    # Turbo works with cite_sources=True and advanced_citations=False, rejects parse_tier and advanced_citations.
    turbo_cfg = le.LlamaExtract(tier="turbo", cite_sources=True, advanced_citations=False)._configuration(SCHEMA)
    assert turbo_cfg == {"tier": "turbo", "extraction_target": "per_doc", "data_schema": SCHEMA, "cite_sources": True}
    with pytest.raises(ValueError, match="parse_tier is not supported"):
        le.LlamaExtract(tier="turbo", advanced_citations=False, parse_tier="agentic")
    with pytest.raises(ValueError, match="advanced_citations is not supported"):
        le.LlamaExtract(tier="turbo", cite_sources=True, advanced_citations=True)
    with pytest.raises(ValueError, match="requires cite_sources=True"):
        le.LlamaExtract(tier="agentic", cite_sources=False, advanced_citations=True)

    # Cite sources without advanced_citations on non-turbo sends advanced_citations=False explicitly.
    basic_cit = le.LlamaExtract(tier="agentic", cite_sources=True, advanced_citations=False)._configuration(SCHEMA)
    assert basic_cit["cite_sources"] is True and basic_cit["advanced_citations"] is False

    # Invalid values rejected at config time.
    with pytest.raises(ValueError, match="tier must be"):
        le.LlamaExtract(tier="invalid")
    with pytest.raises(ValueError, match="effort must be"):
        le.LlamaExtract(effort="high")
    with pytest.raises(ValueError, match="parse_tier must be"):
        le.LlamaExtract(parse_tier="turbo")
    with pytest.raises(ValueError, match="version must be"):
        le.LlamaExtract(version="   ")
