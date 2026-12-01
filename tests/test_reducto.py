"""Offline unit tests for the Reducto provider (`omni_extract_bench.harness.providers.reducto`)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from omni_bench_core import errors
from omni_extract_bench import harness
from omni_extract_bench.harness.providers import reducto as rd

SCHEMA = {"type": "object", "properties": {"total": {"type": "number"}}}


def test_reducto_extract_and_deep_extract_payloads_and_per_page_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("REDUCTO_API_KEY", "rd-test")

    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/upload":
            return httpx.Response(200, json={"file_id": "reducto://f1.pdf"})
        if request.url.path == "/extract_async":
            import json

            seen_payloads.append(json.loads(request.content))
            return httpx.Response(200, json={"job_id": f"job-{len(seen_payloads)}"})
        if request.url.path == "/job/job-1":
            return httpx.Response(
                200,
                json={
                    "status": "Completed",
                    "result": {
                        "duration": 11.5,
                        "usage": {
                            "num_pages": 10,
                            "credits": None,
                            "usage_breakdown": {"extract_model": "Extract", "tier": "Default", "extract_pages": 10, "charts": 1},
                        },
                        "result": {"total": {"value": 42, "citations": [{"page": 1}]}},
                    },
                },
            )
        if request.url.path == "/job/job-2":
            return httpx.Response(
                200,
                json={
                    "status": "Completed",
                    "result": {
                        "duration": 97.1,
                        "usage": {
                            "num_pages": 10,
                            "credits": None,
                            "usage_breakdown": {"extract_model": "Deep Extract", "tier": "Default", "extract_pages": 10, "charts": 0},
                        },
                        "result": [{"total": {"value": 42, "citations": [{"page": 1}]}}],
                    },
                },
            )
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(rd.httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handler)))

    # 1. Standard Extract v4 + r-1 + citation_model v2
    std = rd.Reducto(deep_extract=False, parse_model="r-1", citations=True, citation_model="v2", poll_interval=0)
    c1 = std.extract(pdf, SCHEMA, timeout=60.0)
    assert seen_payloads[0] == {
        "async": {"priority": False},
        "input": "reducto://f1.pdf",
        "parsing": {"settings": {"model": "r-1"}},
        "instructions": {"schema": SCHEMA},
        "settings": {
            "deep_extract": False,
            "citations": {"enabled": True, "numerical_confidence": True, "parent_block": "bbox_only"},
            "alpha": {"citation_model": "v2"},
        },
    }
    # 10 pages * $0.02 + 1 chart * $0.06 = $0.26
    assert c1.cost.usd == 0.26 and c1.cost.credits is None and c1.cost.source == "usage_breakdown list prices"
    assert c1.raw["latency_s"] == 11.5
    assert std.read(c1.raw, None) == {"total": {"value": 42, "citations": [{"page": 1}]}}

    # 2. Deep Extract v4 + r-1 + citation_model v2
    deep = rd.Reducto(
        deep_extract=True, deep_extract_model="v4", parse_model="r-1", citations=True, citation_model="v2", poll_interval=0
    )
    c2 = deep.extract(pdf, SCHEMA, timeout=60.0)
    assert seen_payloads[1]["settings"] == {
        "deep_extract": True,
        "citations": {"enabled": True, "numerical_confidence": True, "parent_block": "bbox_only"},
        "alpha": {"deep_extract_model": "v4", "citation_model": "v2"},
    }
    # 10 pages * $0.04 = $0.40
    assert c2.cost.usd == 0.40 and c2.cost.source == "usage_breakdown list prices"
    assert c2.raw["latency_s"] == 97.1
    assert deep.read(c2.raw, None) == {"total": {"value": 42, "citations": [{"page": 1}]}}


def test_reducto_legacy_credits_url_result_failed_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("REDUCTO_API_KEY", "rd-test")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/upload":
            return httpx.Response(200, json={"file_id": "reducto://f2.pdf"})
        if request.url.path == "/extract_async":
            return httpx.Response(200, json={"job_id": "job-url"})
        if request.url.path == "/job/job-url":
            return httpx.Response(
                200,
                json={
                    "status": "Completed",
                    "result": {
                        "duration": 5.0,
                        "usage": {"credits": 15.0},
                        "result": {"type": "url", "url": "https://cdn.reducto.ai/offloaded.json"},
                    },
                },
            )
        if str(request.url) == "https://cdn.reducto.ai/offloaded.json":
            return httpx.Response(200, json={"total": 99})
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(rd.httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handler)))

    inst = harness.system("reducto", {"parse_model": "legacy", "agentic_table_mode": "max", "poll_interval": 0})
    call = inst.extract(pdf, SCHEMA, timeout=60.0)
    assert call.cost.credits == 15.0 and call.cost.source == "usage.credits"
    assert inst.read(call.raw, None) == {"total": 99}

    # Cost helper rejects non-finite / bool credits cleanly.
    bad_cost = rd._cost_from_usage({"credits": float("nan")})
    assert bad_cost.credits is None and bad_cost.usd is None and bad_cost.source is None

    # Validation checks.
    with pytest.raises(ValueError, match="deep_extract_model requires deep_extract=True"):
        rd.Reducto(deep_extract=False, deep_extract_model="v4")
    with pytest.raises(ValueError, match="citation_model requires citations=True"):
        rd.Reducto(citations=False, citation_model="v2")
    with pytest.raises(ValueError, match="agentic_table_mode only applies to parse_model='legacy'"):
        rd.Reducto(parse_model="r-1", agentic_table_mode="max")
    with pytest.raises(ValueError, match="parse_model must be"):
        rd.Reducto(parse_model="r-2")
    with pytest.raises(errors.SystemFailed, match="no extraction"):
        inst.read({"result": {"result": []}}, None)
