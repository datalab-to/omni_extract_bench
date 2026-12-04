"""Offline unit tests for the Reducto provider (`omni_extract_bench.harness.providers.reducto`)."""

from __future__ import annotations

import json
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
                            "credits": 0,  # usage_breakdown must take precedence over credits=0
                            "usage_breakdown": {
                                "extract_model": "Extract",
                                "tier": "Default",
                                "extract_pages": 10,
                                "charts": 1,
                                "ocr_pages": 5,
                                "prompted_blocks": 2,
                            },
                        },
                        "result": {"total": {"value": 42, "citations": [{"page": 1}]}},
                    },
                },
            )
        if request.url.path == "/job/job-2":
            return httpx.Response(
                200,
                json={
                    "state": "Completed",
                    "duration": 97.1,
                    "result": {
                        "usage": {
                            "num_pages": 10,
                            "credits": None,
                            "usage_breakdown": {"extract_model": "Deep Extract", "tier": "Default", "extract_pages": 10, "charts": 0},
                        },
                        # Multi-pass list where pass 0 has an empty cited field that must not shadow pass 1.
                        "result": [
                            {"total": {"value": None, "citations": []}},
                            {"total": {"value": 42, "citations": [{"page": 1}]}},
                        ],
                    },
                },
            )
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(rd.httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handler)))

    # 1. Standard Extract v4 + r-1 + citation_model v2 (default bbox_only)
    std = rd.Reducto(deep_extract=False, deep_extract_model="", parse_model="r-1", citations=True, citation_model="v2", poll_interval=0)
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
    # 10p * $0.02 + 1 chart * $0.06 + 5 ocr * $0.001 + 2 prompted * $0.005 = $0.275
    assert c1.cost.usd == 0.275 and c1.cost.credits is None and c1.cost.source == "usage_breakdown list prices"
    assert c1.raw["latency_s"] == 11.5
    assert std.read(c1.raw, None) == {"total": 42}
    # Raw record keeps the full citations intact.
    assert c1.raw["result"]["result"]["total"]["citations"] == [{"page": 1}]

    # 2. Deep Extract v4 + r-1 + citation_model v2 + explicit parent_block="full" + system_prompt
    deep = rd.Reducto(
        deep_extract=True,
        deep_extract_model="v4",
        parse_model="r-1",
        citations=True,
        citation_model="v2",
        citation_parent_block="full",
        system_prompt="Be exact.",
        poll_interval=0,
    )
    c2 = deep.extract(pdf, SCHEMA, timeout=60.0)
    assert seen_payloads[1]["instructions"] == {"schema": SCHEMA, "system_prompt": "Be exact."}
    assert seen_payloads[1]["settings"] == {
        "deep_extract": True,
        "citations": {"enabled": True, "numerical_confidence": True, "parent_block": "full"},
        "alpha": {"deep_extract_model": "v4", "citation_model": "v2"},
    }
    assert c2.cost.usd == 0.40 and c2.cost.source == "usage_breakdown list prices"
    assert c2.raw["latency_s"] == 97.1
    assert deep.read(c2.raw, None) == {"total": 42}


def test_reducto_legacy_payload_url_results_and_false_positive_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("REDUCTO_API_KEY", "rd-test")

    seen_payloads: list[dict] = []
    mode = {"case": "nested_url"}
    cdn_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal cdn_calls
        if request.url.path == "/upload":
            return httpx.Response(200, json={"file_id": "reducto://f2.pdf"})
        if request.url.path == "/extract_async":
            seen_payloads.append(json.loads(request.content))
            return httpx.Response(200, json={"job_id": f"job-{mode['case']}"})
        if request.url.path == "/jobs":
            assert request.url.params.get("exclude_configs") == "true"
            return httpx.Response(200, json={"jobs": [{"job_id": "job-outer_url_list", "duration": 7.2}]})
        if request.url.path == "/job/job-nested_url":
            return httpx.Response(
                200,
                json={
                    "status": "Completed",
                    "result": {
                        "duration": 5.0,
                        "usage": {"credits": 15.0},
                        "result": {"type": "url", "url": "https://cdn.reducto.ai/offloaded.json", "result_id": "r1"},
                    },
                },
            )
        if request.url.path == "/job/job-outer_url_list":
            return httpx.Response(
                200,
                json={"status": "Completed", "result": {"type": "url", "url": "https://cdn.reducto.ai/list.json"}},
            )
        if request.url.path == "/job/job-doc_with_url_field":
            # Extracted document data that happens to have type="url" and url="..." plus extra fields must NOT be fetched.
            return httpx.Response(
                200,
                json={
                    "status": "Completed",
                    "result": {
                        "duration": 2.0,
                        "usage": "not-a-dict",  # malformed usage must not discard extraction
                        "result": {"type": "url", "url": "not even a url", "title": "Webhook spec"},
                    },
                },
            )
        if request.url.path == "/job/job-cdn_401":
            return httpx.Response(
                200,
                json={
                    "status": "Completed",
                    "result": {
                        "usage": {"credits": 12.0},
                        "result": {"type": "url", "url": "https://cdn.reducto.ai/expired.json"},
                    },
                },
            )
        if request.url.path == "/job/job-failed":
            return httpx.Response(200, json={"status": "Failed", "reason": "corrupt pdf"})
        if str(request.url) == "https://cdn.reducto.ai/offloaded.json":
            cdn_calls += 1
            return httpx.Response(200, json={"total": 99})
        if str(request.url) == "https://cdn.reducto.ai/list.json":
            return httpx.Response(200, json=[{"total": 55}])
        if str(request.url) == "https://cdn.reducto.ai/expired.json":
            return httpx.Response(401, text="expired presigned url")
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(rd.httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handler)))

    # 1. Legacy parse + agentic_table_mode + nested UrlResult
    inst = harness.system("reducto", {"parse_model": "legacy", "agentic_table_mode": "max", "poll_interval": 0})
    call = inst.extract(pdf, SCHEMA, timeout=60.0)
    assert seen_payloads[0]["parsing"] == {
        "settings": {"model": "legacy"},
        "enhance": {"agentic": [{"scope": "table", "mode": "max"}]},
    }
    assert call.cost.credits == 15.0 and call.cost.source == "usage.credits"
    assert inst.read(call.raw, None) == {"total": 99}

    # 2. Outer UrlResult returning a JSON list + /jobs duration fallback with exclude_configs=true
    mode["case"] = "outer_url_list"
    call2 = inst.extract(pdf, SCHEMA, timeout=60.0)
    assert call2.raw["latency_s"] == 7.2
    assert inst.read(call2.raw, None) == {"total": 55}

    # 3. Document payload containing type="url" + extra field + malformed usage is NOT fetched or discarded
    mode["case"] = "doc_with_url_field"
    before = cdn_calls
    call3 = inst.extract(pdf, SCHEMA, timeout=60.0)
    assert cdn_calls == before
    assert call3.cost.usd is None and call3.cost.credits is None
    assert inst.read(call3.raw, None) == {"type": "url", "url": "not even a url", "title": "Webhook spec"}

    # 4. CDN 401 on presigned URL fails row with status=None (no account PermissionError!) and preserves paid cost.
    mode["case"] = "cdn_401"
    with pytest.raises(errors.SystemFailed, match="result URL HTTP 401") as exc_info:
        inst.extract(pdf, SCHEMA, timeout=60.0)
    assert exc_info.value.status is None and exc_info.value.cost is not None and exc_info.value.cost.credits == 12.0

    # 5. Failed job raises SystemFailed with job id.
    mode["case"] = "failed"
    with pytest.raises(errors.SystemFailed, match=r"reducto Failed \(job job-failed\)"):
        inst.extract(pdf, SCHEMA, timeout=60.0)


def test_reducto_cost_edge_cases_and_validation() -> None:
    # Batch discount applies to Extract, NOT Deep Extract.
    assert rd._cost_from_usage({"usage_breakdown": {"extract_model": "Extract", "tier": "Batch", "extract_pages": 10}}).usd == 0.16
    assert rd._cost_from_usage({"usage_breakdown": {"extract_model": "Deep Extract", "tier": "Batch", "extract_pages": 10}}).usd == 0.40
    # Unrecognized extract_model is not silently priced as $0.02/p.
    unknown = rd._cost_from_usage({"usage_breakdown": {"extract_model": "Spreadsheet Agent", "extract_pages": 10}})
    assert unknown.usd is None and unknown.credits is None and unknown.source is None
    # Non-finite / bool / negative credits rejected cleanly.
    for bad in (float("nan"), float("inf"), True, -5.0):
        c = rd._cost_from_usage({"credits": bad})
        assert c.credits is None and c.usd is None and c.source is None

    # Validation checks.
    with pytest.raises(ValueError, match="deep_extract_model requires deep_extract=True"):
        rd.Reducto(deep_extract=False, deep_extract_model="v4")
    with pytest.raises(ValueError, match="deep_extract_model must be"):
        rd.Reducto(deep_extract=True, deep_extract_model="v2")
    with pytest.raises(ValueError, match="citation_model requires citations=True"):
        rd.Reducto(citations=False, citation_model="v2")
    with pytest.raises(ValueError, match="citation_model must be"):
        rd.Reducto(citations=True, citation_model="v9")
    with pytest.raises(ValueError, match="citation_parent_block requires citations=True"):
        rd.Reducto(citations=False, citation_model="", citation_parent_block="full")
    with pytest.raises(ValueError, match="citation_parent_block must be"):
        rd.Reducto(citations=True, citation_parent_block="none")
    with pytest.raises(ValueError, match="agentic_table_mode only applies to parse_model='legacy'"):
        rd.Reducto(parse_model="r-1", agentic_table_mode="max")
    with pytest.raises(ValueError, match="agentic_table_mode must be"):
        rd.Reducto(parse_model="legacy", agentic_table_mode="ultra")
    with pytest.raises(ValueError, match="parse_model must be"):
        rd.Reducto(parse_model="r-2")
    with pytest.raises(errors.SystemFailed, match="no extraction"):
        rd.Reducto().read({"result": {"result": []}}, None)
