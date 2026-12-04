"""Extend: upload, submit an extract run with the schema inline, and poll it. Extend validates schemas
strictly, so `prepare_schema` restates the schema in its dialect (`to_strict_dialect`) and aliases the
names it reserves (`RESERVED`); `read` restores them. Auth: EXTEND_API_KEY, and EXTEND_WORKSPACE_ID when
the key reaches several workspaces."""
from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from pathlib import Path
from typing import Any, ClassVar

import httpx
from omni_bench_core import adapter, errors

from ...scorers import field_matching
from .. import contract
from .. import schema as SCHEMA

BASE = "https://api.extend.ai"
API_VERSION = "2026-02-09"

BASE_PROCESSORS = ("extraction_performance", "extraction_light", "extraction_operator")
PARSE_ENGINES = ("", "parse_performance", "parse_light", "parse_auto")
ARRAY_STRATEGIES = ("", "large_array_heuristics", "large_array_max_context", "large_array_overlap_context")
CITATION_MODES = ("", "line", "word", "block")
ARRAY_CITATION_STRATEGIES = ("", "item", "property")
ARRAY_STRATEGY = "large_array_max_context"
POLL_S = 5
DEFAULT_TIMEOUT_S = 1800.0
TERMINAL = {"PROCESSED", "COMPLETED", "FAILED", "CANCELLED", "ERROR"}
_FAILED_STATUSES = {"FAILED", "CANCELLED", "ERROR"}


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) and val >= 0 else None


def headers(key: str, api_version: str = API_VERSION) -> dict:
    h = {"Authorization": f"Bearer {key}", "x-extend-api-version": api_version}
    ws = os.environ.get("EXTEND_WORKSPACE_ID")
    if ws:
        h["x-extend-workspace-id"] = ws
    return h


def upload(c: httpx.Client, pdf: Path, base_url: str = BASE) -> str:
    r = c.post(f"{base_url}/files/upload",
               files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}, timeout=300)
    if r.status_code >= 400:
        raise errors.SystemFailed(f"upload HTTP {r.status_code}: {r.text}", status=r.status_code, body=r.text)
    with adapter.reading("the uploaded file's id"):
        b = r.json()
        fid = (b.get("file") or {}).get("id") or b.get("id")
    if not fid:
        raise errors.SystemFailed(f"upload: no file id in {r.text}", status=r.status_code, body=r.text)
    return fid


def build_config(
    schema: dict,
    *,
    base_processor: str = "extraction_performance",
    base_version: str = "",
    array_strategy: str = ARRAY_STRATEGY,
    citations: bool = False,
    citation_mode: str = "",
    array_citation_strategy: str = "",
    parse_engine: str = "",
    parse_engine_version: str = "",
) -> dict[str, Any]:
    """Build the inline `config` payload for `POST /extract_runs`."""
    config: dict[str, Any] = {
        "schema": schema,
        "baseProcessor": base_processor,
    }
    if base_version:
        config["baseVersion"] = base_version

    advanced: dict[str, Any] = {}
    # Note: extraction_operator manages array strategies itself and ignores arrayStrategy at runtime.
    if array_strategy and base_processor != "extraction_operator":
        advanced["arrayStrategy"] = {"type": array_strategy}
    if citations:
        advanced["citationsEnabled"] = True
        if citation_mode:
            advanced["citationMode"] = citation_mode
        if array_citation_strategy:
            advanced["arrayCitationStrategy"] = array_citation_strategy
    if advanced:
        config["advancedOptions"] = advanced

    if parse_engine or parse_engine_version:
        parse_cfg: dict[str, Any] = {}
        if parse_engine:
            parse_cfg["engine"] = parse_engine
        if parse_engine_version:
            parse_cfg["engineVersion"] = parse_engine_version
        config["parseConfig"] = parse_cfg

    return config


def submit(
    c: httpx.Client,
    file_id: str,
    schema: dict,
    base_url: str = BASE,
    array_strategy: str = ARRAY_STRATEGY,
    *,
    base_processor: str = "extraction_performance",
    base_version: str = "",
    citations: bool = False,
    citation_mode: str = "",
    array_citation_strategy: str = "",
    parse_engine: str = "",
    parse_engine_version: str = "",
) -> str:
    """Submits an extract run with the schema and processor options inline in `config`."""
    body = {
        "file": {"id": file_id},
        "config": build_config(
            schema,
            base_processor=base_processor,
            base_version=base_version,
            array_strategy=array_strategy,
            citations=citations,
            citation_mode=citation_mode,
            array_citation_strategy=array_citation_strategy,
            parse_engine=parse_engine,
            parse_engine_version=parse_engine_version,
        ),
    }
    r = c.post(f"{base_url}/extract_runs", json=body, timeout=120)
    if r.status_code >= 400:
        raise errors.SystemFailed(f"extract_runs HTTP {r.status_code}: {r.text}", status=r.status_code,
                                  body=r.text)
    with adapter.reading("the run's id"):
        b = r.json()
        run = b.get("extractRun") or b.get("processorRun") or b.get("run") or b
        rid = run.get("id")
    if not rid:
        raise errors.SystemFailed(f"extract_runs: no run id in {r.text}", status=r.status_code, body=r.text)
    return rid


def poll(c: httpx.Client, run_id: str, deadline, base_url: str = BASE, poll_interval: int = POLL_S) -> dict:
    polls = 0
    retry = adapter.PollRetry(deadline)
    while True:
        deadline.check(f"run {run_id} was still processing after {polls} polls")
        try:
            r = c.get(f"{base_url}/extract_runs/{run_id}", timeout=min(60.0, max(1.0, deadline.remaining())))
        except httpx.TransportError as exc:
            if retry.again():
                continue
            raise contract.unreachable("polling failed", exc) from exc
        if r.status_code >= 400:
            if retry.again(r.status_code):
                continue
            raise errors.SystemFailed(f"poll HTTP {r.status_code}: {r.text}",
                                      status=r.status_code, body=r.text)
        retry.reset()
        polls += 1
        with adapter.reading("the run's status"):
            b = r.json()
            run = b.get("extractRun") or b.get("processorRun") or b.get("run") or b
            st = str(run.get("status", "")).upper()
        if st in TERMINAL:
            return run
        time.sleep(min(poll_interval, max(0.0, deadline.remaining())))


def extraction_of(run: dict):
    """The extracted data from `output.value`, the documented shape, and the path it came from; other
    shapes aren't guessed at, so a wrong one fails rather than being scored."""
    output = run.get("output")
    if isinstance(output, dict):
        value = output.get("value", output)
        if isinstance(value, dict) and value:
            return value, "output.value"
    return None, None


@dataclasses.dataclass(frozen=True)
class Extend(contract.Extractor):
    """Extend's extract runs (`POST /extract_runs`), supporting `extraction_performance`,
    `extraction_light`, and agentic `extraction_operator`, plus optional spatial citations."""

    name: ClassVar[str] = "extend"
    keys: ClassVar[tuple[str, ...]] = ("EXTEND_API_KEY",)
    workers: ClassVar[int] = 5
    base_processor: str = dataclasses.field(
        default="extraction_operator",
        metadata={"choices": list(BASE_PROCESSORS),
                  "help": "base processor: extraction_operator (agentic), extraction_performance, or extraction_light"})
    base_version: str = dataclasses.field(
        default="",
        metadata={"help": "optional processor version pin (empty for latest stable)"})
    citations: bool = dataclasses.field(
        default=True,
        metadata={"help": "enable spatial citations in output.metadata (kept in raw)"})
    citation_mode: str = dataclasses.field(
        default="",
        metadata={"choices": list(CITATION_MODES),
                  "help": "citation granularity when citations=True: '' (default line), line, word, or block"})
    array_citation_strategy: str = dataclasses.field(
        default="",
        metadata={"choices": list(ARRAY_CITATION_STRATEGIES),
                  "help": "array citation granularity when citations=True: '' (default), item, or property"})
    array_strategy: str = dataclasses.field(
        default=ARRAY_STRATEGY,
        metadata={"choices": list(ARRAY_STRATEGIES),
                  "help": "large-array strategy for non-operator processors (omitted for extraction_operator)"})
    parse_engine: str = dataclasses.field(
        default="parse_performance",
        metadata={"choices": list(PARSE_ENGINES),
                  "help": "optional parseConfig.engine override: '', parse_performance, parse_light, or parse_auto"})
    parse_engine_version: str = dataclasses.field(
        default="2.5.0",
        metadata={"help": "optional parseConfig.engineVersion pin (requires parse_engine, e.g. '2.5.0')"})
    poll_interval: int = POLL_S
    api_version: str = API_VERSION
    base_url: str = BASE

    def __post_init__(self) -> None:
        if self.base_processor not in BASE_PROCESSORS:
            raise ValueError(
                f"base_processor must be one of {', '.join(BASE_PROCESSORS)}; not {self.base_processor!r}"
            )
        if self.array_strategy not in ARRAY_STRATEGIES:
            raise ValueError(
                f"array_strategy must be one of {', '.join(repr(s) for s in ARRAY_STRATEGIES)}; "
                f"not {self.array_strategy!r}"
            )
        if self.citation_mode not in CITATION_MODES:
            raise ValueError(
                f"citation_mode must be one of {', '.join(repr(s) for s in CITATION_MODES)}; "
                f"not {self.citation_mode!r}"
            )
        if self.array_citation_strategy not in ARRAY_CITATION_STRATEGIES:
            raise ValueError(
                f"array_citation_strategy must be one of "
                f"{', '.join(repr(s) for s in ARRAY_CITATION_STRATEGIES)}; "
                f"not {self.array_citation_strategy!r}"
            )
        if self.parse_engine not in PARSE_ENGINES:
            raise ValueError(
                f"parse_engine must be one of {', '.join(repr(s) for s in PARSE_ENGINES)}; "
                f"not {self.parse_engine!r}"
            )
        if self.parse_engine_version and not self.parse_engine:
            raise ValueError("parse_engine_version requires parse_engine")
        if self.citation_mode and not self.citations:
            raise ValueError("citation_mode requires citations=True")
        if self.array_citation_strategy and not self.citations:
            raise ValueError("array_citation_strategy requires citations=True")
        if self.poll_interval < 0:
            raise ValueError(f"poll_interval must be >= 0; not {self.poll_interval!r}")

    def prepare_schema(self, schema: dict) -> dict:
        """The schema Extend is sent: reserved names aliased, `$ref`s inlined, strict dialect."""
        return to_strict_dialect(
            field_matching.resolve_refs(rename_reserved(schema), max_depth=SCHEMA.MAX_REF_DEPTH))

    def extract(self, pdf: Path, schema: dict, *, timeout: float) -> adapter.Call:
        """Uploads, submits a run and polls it. Extend reports credits per run, not dollars."""
        key = os.environ["EXTEND_API_KEY"]

        deadline = adapter.Budget(timeout)
        with httpx.Client(headers=headers(key, self.api_version), timeout=120) as c:
            try:
                file_id = upload(c, pdf, self.base_url)
                run_id = submit(
                    c,
                    file_id,
                    schema,
                    self.base_url,
                    self.array_strategy,
                    base_processor=self.base_processor,
                    base_version=self.base_version,
                    citations=self.citations,
                    citation_mode=self.citation_mode,
                    array_citation_strategy=self.array_citation_strategy,
                    parse_engine=self.parse_engine,
                    parse_engine_version=self.parse_engine_version,
                )
            except httpx.TransportError as exc:
                raise contract.unreachable("submitting the document", exc) from exc
            run = poll(c, run_id, deadline, self.base_url, self.poll_interval)
        with adapter.reading("the run's outcome and cost"):
            status = str(run.get("status", "")).upper()
            failure_reason = str(run.get("failureReason") or "").upper()
            failure_message = run.get("failureMessage")
            usage = run.get("usage") or {}
            total_credits = _finite_number(usage.get("totalCredits"))
            raw_credits = _finite_number(usage.get("credits"))
            if total_credits is not None:
                credits, source = total_credits, "usage.totalCredits"
            elif raw_credits is not None:
                credits, source = raw_credits, "usage.credits"
            else:
                credits, source = None, None
        if status in _FAILED_STATUSES and failure_reason == "OUT_OF_CREDITS":
            raise errors.SystemFailed(
                f"Extend out of credits: {failure_message or run}",
                status=402,
            )
        return adapter.Call(raw=run,
                            cost=adapter.Cost(credits=credits, source=source),
                            job_id=run_id)

    def read(self, raw: Any, q: contract.Question) -> dict:
        """The extraction in `output.value`, with the reserved names restored."""
        status = str(raw.get("status", "")).upper() if isinstance(raw, dict) else "?"
        if status in _FAILED_STATUSES:
            raise errors.SystemFailed(f"run finished {status}: {json.dumps(raw)}")
        payload, _ = extraction_of(raw if isinstance(raw, dict) else {})
        found = restore_reserved(payload)
        if not isinstance(found, dict) or not found:
            raise errors.SystemFailed(f"run finished {status} with no extraction: {json.dumps(raw)}")
        return found


#: Extend reserves `id`. `rename_reserved` (in `prepare_schema`) and `restore_reserved` (in
#: `read`) both read this mapping; drop one and drop the other.
RESERVED = {"id": "id__"}


def rename_reserved(node):
    if isinstance(node, list):
        return [rename_reserved(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k == "properties" and isinstance(v, dict):
            out[k] = {RESERVED.get(pk, pk): rename_reserved(pv) for pk, pv in v.items()}
        elif k == "required" and isinstance(v, list):
            out[k] = [RESERVED.get(x, x) for x in v]
        else:
            out[k] = rename_reserved(v)
    return out


STRICT_ALLOWED_KEYS = ("type", "enum", "properties", "items", "required", "description")


def collapse_nullable_union(node):
    """`anyOf: [{...}, {"type": "null"}]` reduced to its non-null branch, merging siblings, since Extend
    wants a type; `to_strict_dialect` puts the nullability back in Extend's form."""
    if not isinstance(node, dict):
        return node
    for branch_key in ("anyOf", "oneOf", "allOf"):
        branches = [b for b in (node.get(branch_key) or []) if isinstance(b, dict)]
        if not branches:
            continue
        pick = next((b for b in branches if b.get("type") != "null"), None)
        if pick is not None:
            merged = {k: v for k, v in node.items()
                      if k not in ("anyOf", "oneOf", "allOf")}
            for k, v in pick.items():
                merged.setdefault(k, v)
            return merged
    return node


def to_strict_dialect(node, in_items=False, allowed=STRICT_ALLOWED_KEYS):
    """The schema reshaped for a vendor that validates strictly. The rules differ by position:

    - keys: an allowlist (`STRICT_ALLOWED_KEYS`);
    - properties: nullable (`["string", "null"]`), with `null` among an enum's members; and
    - array items: a bare type, since a nullable union is rejected there."""
    if isinstance(node, list):
        return [to_strict_dialect(x, in_items, allowed) for x in node]
    if not isinstance(node, dict):
        return node

    if "type" not in node and "enum" not in node:
        collapsed = collapse_nullable_union(node)
        if collapsed is not node:
            return to_strict_dialect(collapsed, in_items, allowed)

    out = {}
    for key in allowed:
        if key not in node:
            continue
        value = node[key]
        if key == "properties" and isinstance(value, dict):
            out[key] = {k: to_strict_dialect(v, False, allowed) for k, v in value.items()}
        elif key == "items":
            out[key] = to_strict_dialect(value, True, allowed)
        else:
            out[key] = value

    if isinstance(node.get("items"), dict) and isinstance(out.get("items"), dict):
        # Note: Extend rejects `description` on scalar array items; fold any non-duplicate instruction into the parent array.
        item_desc = node["items"].get("description")
        if isinstance(item_desc, str) and item_desc.strip() and "description" not in out["items"]:
            parent_desc = out.get("description") or ""
            if item_desc.strip() not in parent_desc:
                out["description"] = f"{parent_desc} {item_desc.strip()}".strip()

    declared = out.get("type")
    if isinstance(declared, list):
        out["type"] = next((t for t in declared if t != "null"), None)
    if "type" not in out and "enum" not in out and out.get("properties"):
        out["type"] = "object"

    if in_items:
        enum_vals = [v for v in out["enum"] if isinstance(v, str)] if isinstance(out.get("enum"), list) else None
        if isinstance(out.get("type"), str) and out["type"] in (
                "string", "number", "integer", "boolean"):
            if enum_vals:
                return {"type": out["type"], "enum": enum_vals}
            return {"type": out["type"]}
        if enum_vals and "type" not in out:
            return {"type": "string", "enum": enum_vals}
        return {k: v for k, v in out.items()
                if k in ("type", "properties", "items", "required", "description")}

    if isinstance(out.get("type"), str) and out["type"] in (
            "string", "number", "integer", "boolean"):
        out["type"] = [out["type"], "null"]
    if isinstance(out.get("enum"), list) and None not in out["enum"]:
        out["enum"] = list(out["enum"]) + [None]
    return out


def restore_reserved(obj):
    back = {v: k for k, v in RESERVED.items()}
    if isinstance(obj, list):
        return [restore_reserved(x) for x in obj]
    if isinstance(obj, dict):
        return {back.get(k, k): restore_reserved(v) for k, v in obj.items()}
    return obj

