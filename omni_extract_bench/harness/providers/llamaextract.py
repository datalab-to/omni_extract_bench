#!/usr/bin/env python3
"""LlamaExtract (LlamaCloud): uploads the PDF's bytes (never a URL, so no source domain reaches the
vendor), submits a v2 extraction job at its highest tier, `agentic_plus`, and polls it. Auth:
LLAMA_CLOUD_API_KEY.

    oeb init llamaextract > config.yaml
    oeb run --config config.yaml

Adapted from longextract_bench (MIT, (c) 2026 Micro1); see providers/LICENSE-micro1."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

from omni_bench_core import adapter, errors

from ...scorers import field_matching
from .. import contract
from .. import schema as SCHEMA

BASE = "https://api.cloud.llamaindex.ai"
TIER = "agentic_plus"
TIERS = ("cost_effective", "agentic", "agentic_plus", "turbo")
PARSE_TIERS = ("", "fast", "cost_effective", "agentic", "agentic_plus")
EFFORTS = ("", "max")
_TERMINAL = {"SUCCESS", "COMPLETED", "FAILED", "ERROR", "CANCELLED"}
_USAGE_RETRIES = 2
_USAGE_SLEEP_S = 2
_USAGE_HEADROOM_S = 5.0
_EXPAND_QUERY = "expand=extract_metadata&expand=usage&expand=configuration"


JSON_TYPE_NAMES = {str: "string", bool: "boolean", int: "integer", float: "number"}


def enum_type(members: list):
    """The `type` an enum needs: each member's type, `"null"` included, so a nullable enum stays nullable
    (`["MILD", null]` is `["string", "null"]`)."""
    names = sorted({JSON_TYPE_NAMES[type(m)] for m in members
                    if m is not None and type(m) in JSON_TYPE_NAMES})
    if not names:
        names = ["string"]
    if None in members:
        names.append("null")
    return names[0] if len(names) == 1 else names


def to_typed_enum_dialect(node):
    """The schema reshaped for a vendor that requires every enum to declare a type: the type is inferred
    from the members, `null` included, so the field stays as nullable as declared. Unions are recursed
    into, and an `additionalProperties` schema becomes `true` (the map stays open; only the per-value
    constraint is lost)."""
    if isinstance(node, list):
        return [to_typed_enum_dialect(x) for x in node]
    if not isinstance(node, dict):
        return node

    out = dict(node)
    for comb in ("anyOf", "oneOf", "allOf"):
        if isinstance(out.get(comb), list):
            out[comb] = [to_typed_enum_dialect(b) for b in out[comb]]

    if "enum" in out and "type" not in out:
        out["type"] = enum_type(out["enum"])

    if isinstance(out.get("additionalProperties"), dict):
        out["additionalProperties"] = True

    if isinstance(out.get("properties"), dict):
        out["properties"] = {k: to_typed_enum_dialect(v) for k, v in out["properties"].items()}
    if isinstance(out.get("items"), dict):
        out["items"] = to_typed_enum_dialect(out["items"])
    return out


def drop_schema_metadata(node):
    """The schema without `$`-prefixed annotations (`$schema`, `$id`, `$comment`), which validators reject."""
    if isinstance(node, list):
        return [drop_schema_metadata(x) for x in node]
    if not isinstance(node, dict):
        return node
    return {k: drop_schema_metadata(v) for k, v in node.items() if not k.startswith("$")}


def _req(
    method: str,
    url: str,
    key: str,
    headers: dict | None = None,
    data: bytes | None = None,
    timeout: float = 120.0,
) -> dict | list:
    h = {"Authorization": f"Bearer {key}", **(headers or {})}
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            with adapter.reading(f"the answer to {method} {url.split('?')[0]}"):
                return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            body = "<body unavailable>"
        raise errors.SystemFailed(f"HTTP {exc.code} {method} {url.split('?')[0]}: {body}",
                                  status=exc.code, body=body) from exc
    except OSError as exc:   # a URLError, or a timeout reading the answer
        raise contract.unreachable(f"{method} {url.split('?')[0]}", exc) from exc


def _project_id(key: str) -> str:
    projs = _req("GET", f"{BASE}/api/v1/projects", key)
    with adapter.reading("the project's id"):
        if isinstance(projs, list) and projs:
            return projs[0]["id"]
        return (projs.get("projects") or [{}])[0].get("id")


def _upload(pdf: Path, key: str) -> str:
    boundary = "----llamaextract" + str(int(time.time()))
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="document.pdf"\r\nContent-Type: application/pdf\r\n\r\n'.encode()
        + pdf.read_bytes()
        + f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\n'
        f"extract\r\n--{boundary}--\r\n".encode()
    )
    up = _req(
        "POST",
        f"{BASE}/api/v1/beta/files",
        key,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        data=body,
    )
    with adapter.reading("the uploaded file's id"):
        return up["id"]


def _dt(v: object) -> datetime | None:
    if isinstance(v, datetime):
        return v
    if isinstance(v, str):
        return datetime.fromisoformat(v.replace("Z", "+00:00"))
    return None


def _finite_credits(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _usage_settled(usage: dict, *, expect_extract_credits: bool) -> bool:
    if _finite_credits(usage.get("credits")) is None:
        return False
    if expect_extract_credits and _finite_credits(usage.get("extract_credits")) is None:
        return False
    return True


def _settle_usage(job_id: str, project_id: str, key: str, body: dict, deadline, *, expect_extract_credits: bool) -> dict:
    """Read `usage` from `body`, re-polling briefly if LlamaCloud hasn't settled `usage.credits` (and
    `extract_credits`) yet. Never raises or overruns `deadline`: billing metadata must not discard a completed
    extraction."""
    raw_usage = body.get("usage")
    usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
    if _usage_settled(usage, expect_extract_credits=expect_extract_credits):
        return usage
    for _ in range(_USAGE_RETRIES):
        if deadline.remaining() <= _USAGE_SLEEP_S + _USAGE_HEADROOM_S:
            break
        time.sleep(_USAGE_SLEEP_S)
        req_timeout = min(10.0, max(1.0, deadline.remaining() - 1.0))
        try:
            polled = _req("GET", f"{BASE}/api/v2/extract/{job_id}?project_id={project_id}&expand=usage", key, timeout=req_timeout)
            with adapter.reading("the job's cost"):
                cand_raw = polled.get("usage") if isinstance(polled, dict) else None
                cand = dict(cand_raw) if isinstance(cand_raw, dict) else {}
            if cand:
                usage = cand
            if _usage_settled(usage, expect_extract_credits=expect_extract_credits):
                return usage
        except Exception:  # noqa: BLE001 -- billing metadata never discards a completed extraction
            continue
    return usage


@dataclasses.dataclass(frozen=True)
class LlamaExtract(contract.Extractor):
    """LlamaExtract's v2 stateless extraction (`POST /api/v2/extract`)."""

    name: ClassVar[str] = "llamaextract"
    keys: ClassVar[tuple[str, ...]] = ("LLAMA_CLOUD_API_KEY",)
    workers: ClassVar[int] = 3
    tier: str = dataclasses.field(
        default=TIER,
        metadata={"choices": list(TIERS),
                  "help": "extraction tier: cost_effective, agentic, agentic_plus or turbo"})
    effort: str = dataclasses.field(
        default="",
        metadata={"choices": list(EFFORTS),
                  "help": "extraction effort: '' (tier default) or 'max' (agentic_plus only)"})
    version: str = dataclasses.field(
        default="",
        metadata={"help": "extract version selector (e.g. 'latest', '2.6', '2026-11-30'); '' for API default"})
    parse_tier: str = dataclasses.field(
        default="",
        metadata={"choices": list(PARSE_TIERS),
                  "help": "override the underlying v2 parse tier (fast, cost_effective, agentic, agentic_plus); '' for default"})
    cite_sources: bool = dataclasses.field(
        default=False,
        metadata={"help": "enable per-field source citations in extract_metadata"})
    advanced_citations: bool = dataclasses.field(
        default=False,
        metadata={"help": "granular bounding-box citations (requires cite_sources=True; not valid on turbo)"})
    confidence_scores: bool = dataclasses.field(
        default=False,
        metadata={"help": "enable per-field confidence scores in extract_metadata"})
    poll_interval: int = 5

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {', '.join(TIERS)}; not {self.tier!r}")
        if self.effort not in EFFORTS:
            raise ValueError(f"effort must be '' or 'max'; not {self.effort!r}")
        if self.effort == "max" and self.tier != "agentic_plus":
            raise ValueError(f"effort='max' requires tier='agentic_plus'; not tier={self.tier!r}")
        if not isinstance(self.version, str) or (self.version and not self.version.strip()):
            raise ValueError(f"version must be '' or a non-blank version selector; not {self.version!r}")
        if self.parse_tier not in PARSE_TIERS:
            raise ValueError(f"parse_tier must be '' or one of {', '.join(PARSE_TIERS[1:])}; not {self.parse_tier!r}")
        if self.parse_tier and self.tier == "turbo":
            raise ValueError("parse_tier is not supported with tier='turbo'")
        if self.advanced_citations and not self.cite_sources:
            raise ValueError("advanced_citations requires cite_sources=True")
        if self.tier == "turbo" and self.advanced_citations:
            raise ValueError("advanced_citations is not supported with tier='turbo'")

    def missing_keys(self) -> list[str]:
        """LLAMAPARSE_API_KEY, the key's older name, stands in for LLAMA_CLOUD_API_KEY."""
        return [] if os.environ.get("LLAMAPARSE_API_KEY") else super().missing_keys()

    def prepare_schema(self, schema: dict) -> dict:
        """The schema the v2 API accepts: `$ref`s inlined, `$` metadata dropped, enums typed and
        `additionalProperties` a boolean (`to_typed_enum_dialect`). What the schema declares nullable is
        sent nullable."""
        return to_typed_enum_dialect(
            drop_schema_metadata(field_matching.resolve_refs(schema, max_depth=SCHEMA.MAX_REF_DEPTH)))

    def _configuration(self, schema: dict) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "tier": self.tier,
            "extraction_target": "per_doc",
            "data_schema": schema,
        }
        if self.effort:
            cfg["effort"] = self.effort
        if self.version:
            cfg["version"] = self.version.strip()
        if self.parse_tier:
            cfg["parse_tier"] = self.parse_tier
        if self.cite_sources:
            cfg["cite_sources"] = True
            if self.tier != "turbo":
                cfg["advanced_citations"] = self.advanced_citations
        if self.confidence_scores:
            cfg["confidence_scores"] = True
        return cfg

    def extract(self, pdf: Path, schema: dict, *, timeout: float) -> adapter.Call:
        """Uploads, submits a v2 extract job, polls until terminal, then fetches metadata and billed credits."""
        deadline = adapter.Budget(timeout)
        key = os.environ.get("LLAMA_CLOUD_API_KEY") or os.environ["LLAMAPARSE_API_KEY"]

        project_id = _project_id(key)
        file_id = _upload(pdf, key)
        job = _req("POST", f"{BASE}/api/v2/extract?project_id={project_id}", key,
                   headers={"Content-Type": "application/json"},
                   data=json.dumps({
                       "file_input": file_id,
                       "configuration": self._configuration(schema),
                   }).encode())
        with adapter.reading("the job's id"):
            job_id = job.get("id") or job.get("job_id")

        polls = 0
        retry = adapter.PollRetry(deadline)
        while True:
            deadline.check(f"job {job_id} was still running server-side after {polls} polls")
            try:
                body = _req(
                    "GET",
                    f"{BASE}/api/v2/extract/{job_id}?project_id={project_id}",
                    key,
                )
            except errors.SystemFailed as exc:
                if retry.again(exc.status):
                    continue
                raise
            retry.reset()
            polls += 1
            with adapter.reading("the job's status"):
                status = body.get("status")
            if status in _TERMINAL:
                break
            time.sleep(self.poll_interval)

        with adapter.reading("the job's outcome and timing"):
            message = body.get("error_message")
            start, end = _dt(body.get("created_at")), _dt(body.get("updated_at"))
        if status in ("FAILED", "ERROR", "CANCELLED"):
            raise errors.SystemFailed(f"LlamaExtract {status}: {message}", status=200)

        # Fetch expanded metadata/usage/configuration once on completion (avoiding 150 KB schema echoes every poll).
        if deadline.remaining() > _USAGE_HEADROOM_S:
            try:
                expanded = _req(
                    "GET",
                    f"{BASE}/api/v2/extract/{job_id}?project_id={project_id}&{_EXPAND_QUERY}",
                    key,
                    timeout=min(30.0, max(1.0, deadline.remaining() - 1.0)),
                )
                if isinstance(expanded, dict) and (expanded.get("extract_result") or expanded.get("data") or expanded.get("result")):
                    body = expanded
            except Exception:  # noqa: BLE001 -- keep the completed extraction if expanded metadata fetch fails
                pass

        usage = _settle_usage(job_id, project_id, key, body, deadline, expect_extract_credits=self.tier != "turbo")
        credits = _finite_credits(usage.get("credits"))
        return adapter.Call(
            raw={**body, "usage": usage, "tier": self.tier,
                 "server_latency_s": round((end - start).total_seconds(), 2) if start and end else None},
            cost=adapter.Cost(
                credits=credits,
                source="usage.credits" if credits is not None else None,
            ),
            job_id=job_id,
        )

    def read(self, raw: Any, q: contract.Question) -> dict:
        """The extraction in `extract_result`, `data` or `result`, whichever the job came back with."""
        r = raw if isinstance(raw, dict) else {}
        return contract.extraction(r.get("extract_result") or r.get("data") or r.get("result"))
