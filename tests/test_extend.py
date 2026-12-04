"""Offline unit tests for the Extend provider (`omni_extract_bench.harness.providers.extend`)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from omni_bench_core import errors
from omni_extract_bench.harness.providers import extend as ex

SCHEMA = {"type": "object", "properties": {"id__": {"type": ["string", "null"]}}}


def test_extend_operator_and_performance_payloads_and_credits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("EXTEND_API_KEY", "ex-test")
    monkeypatch.delenv("EXTEND_WORKSPACE_ID", raising=False)

    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/files/upload":
            return httpx.Response(200, json={"file": {"id": "file_1"}})
        if request.url.path == "/extract_runs":
            seen_payloads.append(json.loads(request.content))
            return httpx.Response(200, json={"extractRun": {"id": f"exr_{len(seen_payloads)}"}})
        if request.url.path == "/extract_runs/exr_1":
            return httpx.Response(
                200,
                json={
                    "status": "PROCESSED",
                    "usage": {"credits": 10, "totalCredits": 12},
                    "output": {
                        "value": {"id__": "INV-1"},
                        "metadata": {"id__": {"citations": [{"page": {"number": 1}}]}},
                    },
                },
            )
        if request.url.path == "/extract_runs/exr_2":
            return httpx.Response(
                200,
                json={
                    "status": "PROCESSED",
                    "usage": {"credits": 8, "totalCredits": None},
                    "output": {"value": {"id__": "INV-2"}},
                },
            )
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(ex.httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handler)))

    # 1. Operator (agentic) with citations enabled and parse_performance 2.5.0: arrayStrategy is omitted.
    op = ex.Extend(
        base_processor="extraction_operator",
        citations=True,
        parse_engine="parse_performance",
        parse_engine_version="2.5.0",
        poll_interval=0,
    )
    c1 = op.extract(pdf, SCHEMA, timeout=60.0)
    assert seen_payloads[0] == {
        "file": {"id": "file_1"},
        "config": {
            "schema": SCHEMA,
            "baseProcessor": "extraction_operator",
            "advancedOptions": {
                "citationsEnabled": True,
            },
            "parseConfig": {
                "engine": "parse_performance",
                "engineVersion": "2.5.0",
            },
        },
    }
    assert c1.cost.credits == 12.0 and c1.cost.source == "usage.totalCredits"
    assert op.read(c1.raw, None) == {"id": "INV-1"}
    assert c1.raw["output"]["metadata"]["id__"]["citations"] == [{"page": {"number": 1}}]

    # 2. Performance with array_strategy and citations + array_citation_strategy; falls back to usage.credits.
    perf = ex.Extend(
        base_processor="extraction_performance",
        base_version="4.6.0",
        citations=True,
        citation_mode="word",
        array_citation_strategy="property",
        parse_engine="",
        parse_engine_version="",
        poll_interval=0,
    )
    c2 = perf.extract(pdf, SCHEMA, timeout=60.0)
    assert seen_payloads[1] == {
        "file": {"id": "file_1"},
        "config": {
            "schema": SCHEMA,
            "baseProcessor": "extraction_performance",
            "baseVersion": "4.6.0",
            "advancedOptions": {
                "arrayStrategy": {"type": "large_array_max_context"},
                "citationsEnabled": True,
                "citationMode": "word",
                "arrayCitationStrategy": "property",
            },
        },
    }
    assert c2.cost.credits == 8.0 and c2.cost.source == "usage.credits"
    assert perf.read(c2.raw, None) == {"id": "INV-2"}


def test_extend_read_rejects_failed_status() -> None:
    ext = ex.Extend()
    with pytest.raises(errors.SystemFailed, match="run finished FAILED"):
        ext.read({"status": "FAILED", "output": {"value": {"partial": 1}}}, None)


def test_extend_out_of_credits_raises_402(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setenv("EXTEND_API_KEY", "ex-test")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/files/upload":
            return httpx.Response(200, json={"file": {"id": "file_1"}})
        if request.url.path == "/extract_runs":
            return httpx.Response(200, json={"extractRun": {"id": "exr_ooc"}})
        if request.url.path == "/extract_runs/exr_ooc":
            return httpx.Response(
                200,
                json={"status": "FAILED", "failureReason": "OUT_OF_CREDITS", "failureMessage": "No credits"},
            )
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    real_client = httpx.Client
    monkeypatch.setattr(ex.httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(handler)))

    with pytest.raises(errors.SystemFailed) as exc_info:
        ex.Extend(poll_interval=0).extract(pdf, SCHEMA, timeout=60.0)
    assert exc_info.value.status == 402


def test_extend_strict_dialect_preserves_item_descriptions_and_enums() -> None:
    schema = {
        "type": "object",
        "properties": {
            "shipments": {
                "type": "array",
                "description": "Register rows.",
                "items": {
                    "type": "object",
                    "description": "List each shipment once.",
                    "properties": {"code": {"type": "string"}},
                },
            },
            "addresses": {
                "type": "array",
                "description": "Named lots.",
                "items": {"type": "string", "description": "Street address as printed."},
            },
            "symbols": {
                "type": "array",
                "items": {"type": "string", "enum": ["solid", "dashed", None]},
            },
        },
    }
    strict = ex.to_strict_dialect(schema)
    assert strict["properties"]["shipments"]["items"]["description"] == "List each shipment once."
    assert strict["properties"]["addresses"]["items"] == {"type": "string"}
    assert strict["properties"]["addresses"]["description"] == "Named lots. Street address as printed."
    assert strict["properties"]["symbols"]["items"] == {"type": "string", "enum": ["solid", "dashed"]}


def test_extend_validation() -> None:
    with pytest.raises(ValueError, match="base_processor"):
        ex.Extend(base_processor="bogus")
    with pytest.raises(ValueError, match="array_strategy"):
        ex.Extend(array_strategy="bogus")
    with pytest.raises(ValueError, match="parse_engine"):
        ex.Extend(parse_engine="bogus")
    with pytest.raises(ValueError, match="parse_engine_version requires parse_engine"):
        ex.Extend(parse_engine="", parse_engine_version="2.5.0")
    with pytest.raises(ValueError, match="citation_mode requires citations=True"):
        ex.Extend(citations=False, citation_mode="line")
    with pytest.raises(ValueError, match="array_citation_strategy requires citations=True"):
        ex.Extend(citations=False, array_citation_strategy="item")
    with pytest.raises(ValueError, match="poll_interval"):
        ex.Extend(poll_interval=-1)
