#!/usr/bin/env python3
"""Reducto: uploads the PDF, submits an /extract_async job and polls it. Supports both standard Extract (v4)
and Deep Extract (v3/v4), parse model selection (r-1, r-1-mini, legacy), citations (v1/v2), and both per-product
page billing (`usage.usage_breakdown`) and legacy credit billing (`usage.credits`). Auth: REDUCTO_API_KEY.

    oeb init reducto > config.yaml
    oeb run --config config.yaml

Adapted from longextract_bench (MIT, (c) 2026 Micro1); see providers/LICENSE-micro1."""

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

from ...scorers.field_matching import documents
from .. import contract, responses

BASE_URL = "https://platform.reducto.ai"
PARSE_MODELS = ("r-1", "r-1-mini", "legacy")
DEEP_EXTRACT_MODELS = ("", "v3", "v4")
CITATION_MODELS = ("", "v1", "v2")
CITATION_PARENT_BLOCKS = ("", "bbox_only", "full")
AGENTIC_TABLE_MODES = ("", "default", "max")
_TERMINAL = {"Completed", "Failed", "Error", "Cancelled"}
_URL_RESULT_KEYS = frozenset({"type", "url", "result_id"})
_ENVELOPE_KEYS = frozenset({"usage", "job_id", "response_type", "duration", "studio_link"})
_JOBS_PAGE = 200

# Reducto list prices effective 2026-09-01 (USD per unit) for per-product accounts (`usage.usage_breakdown`).
_EXTRACT_USD_PER_PAGE = 0.02
_DEEP_EXTRACT_USD_PER_PAGE = 0.04
_CHART_USD = 0.06
_OCR_PAGE_USD = 0.001
_PROMPTED_BLOCK_USD = 0.005


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) and val >= 0 else None


def _cost_from_usage(usage: dict[str, Any]) -> adapter.Cost:
    """Build `adapter.Cost` from per-product `usage.usage_breakdown` (checked first per Reducto's migration
    guide) or legacy `usage.credits`."""
    breakdown = usage.get("usage_breakdown")
    if isinstance(breakdown, dict):
        pages = _finite_number(breakdown.get("extract_pages"))
        model = str(breakdown.get("extract_model") or "")
        if pages is not None and (model == "Extract" or model.startswith("Deep Extract")):
            is_deep = model.startswith("Deep Extract")
            rate = _DEEP_EXTRACT_USD_PER_PAGE if is_deep else _EXTRACT_USD_PER_PAGE
            if not is_deep and str(breakdown.get("tier") or "") == "Batch":
                rate *= 0.8
            charts = _finite_number(breakdown.get("charts")) or 0.0
            ocr_pages = _finite_number(breakdown.get("ocr_pages")) or 0.0
            prompted = _finite_number(breakdown.get("prompted_blocks")) or 0.0
            usd = round(
                pages * rate + charts * _CHART_USD + ocr_pages * _OCR_PAGE_USD + prompted * _PROMPTED_BLOCK_USD,
                6,
            )
            return adapter.Cost(usd=usd, source="usage_breakdown list prices")
    if (credits := _finite_number(usage.get("credits"))) is not None:
        return adapter.Cost(credits=credits, source="usage.credits")
    return adapter.Cost()


def _server_duration(client: httpx.Client, api_key: str, job_id: str, deadline) -> float | None:
    """The job's server-side processing seconds, from the /jobs listing, or None. Never raises or overruns
    `deadline`: the extraction is already paid for, so a cosmetic field must not discard it."""
    if deadline.remaining() <= 5.0:
        return None
    try:
        r = client.get(
            f"{BASE_URL}/jobs",
            headers={"Authorization": f"Bearer {api_key}"},
            params={"limit": _JOBS_PAGE, "exclude_configs": "true"},
            timeout=min(15.0, max(1.0, deadline.remaining() - 1.0)),
        )
        r.raise_for_status()
        with adapter.reading("the job's duration"):
            for j in r.json().get("jobs", []):
                if j.get("job_id") == job_id:
                    return j.get("duration")
    except Exception:            # noqa: BLE001 -- a recorded nicety, never the extraction
        return None
    return None


def _upload(client: httpx.Client, api_key: str, pdf: Path) -> str:
    r = client.post(
        f"{BASE_URL}/upload",
        headers={"Authorization": f"Bearer {api_key}"},
        files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")},
        timeout=300,
    )
    r.raise_for_status()
    with adapter.reading("the uploaded file's id"):
        file_id = r.json().get("file_id")
    if not file_id:
        raise errors.SystemFailed(f"upload {pdf.name}: no file_id: {r.text}", status=r.status_code, body=r.text)
    return file_id


def _build_payload(
    input_ref: str,
    schema: dict,
    *,
    system_prompt: str = "",
    deep_extract: bool = True,
    deep_extract_model: str = "",
    parse_model: str = "r-1",
    agentic_table_mode: str = "",
    citations: bool = False,
    citation_model: str = "",
    citation_parent_block: str = "",
) -> dict:
    instructions: dict[str, object] = {"schema": schema}
    if system_prompt:
        instructions["system_prompt"] = system_prompt

    if parse_model == "legacy":
        parsing: dict[str, object] = {"settings": {"model": "legacy"}}
        if agentic_table_mode:
            parsing["enhance"] = {"agentic": [{"scope": "table", "mode": agentic_table_mode}]}
    else:
        parsing = {"settings": {"model": parse_model}}

    citations_cfg: dict[str, object] = {"enabled": citations}
    if citations:
        citations_cfg["numerical_confidence"] = True
        citations_cfg["parent_block"] = citation_parent_block or "bbox_only"

    alpha: dict[str, str] = {}
    if deep_extract and deep_extract_model:
        alpha["deep_extract_model"] = deep_extract_model
    if citations and citation_model:
        alpha["citation_model"] = citation_model

    settings: dict[str, object] = {
        "deep_extract": deep_extract,
        "citations": citations_cfg,
    }
    if alpha:
        settings["alpha"] = alpha

    return {
        "async": {"priority": False},
        "input": input_ref,
        "parsing": parsing,
        "instructions": instructions,
        "settings": settings,
    }


def _submit(client: httpx.Client, api_key: str, payload: dict) -> str:
    r = client.post(
        f"{BASE_URL}/extract_async",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=120,
    )
    if r.status_code >= 400:
        raise errors.SystemFailed(f"extract_async HTTP {r.status_code}: {r.text}", status=r.status_code,
                                  body=r.text)
    with adapter.reading("the job's id"):
        job_id = r.json().get("job_id")
    if not job_id:
        raise errors.SystemFailed(f"extract_async: no job_id: {r.text}", status=r.status_code, body=r.text)
    return job_id


def _poll(client: httpx.Client, api_key: str, job_id: str, interval: int,
          deadline) -> dict:
    polls = 0
    retry = adapter.PollRetry(deadline)
    while True:
        deadline.check(f"job {job_id} was still running server-side after {polls} polls")
        try:
            r = client.get(
                f"{BASE_URL}/job/{job_id}",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=min(60.0, max(1.0, deadline.remaining())),
            )
            r.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if retry.again(exc.response.status_code):
                continue
            raise errors.SystemFailed(f"poll HTTP {exc.response.status_code}: "
                                      f"{exc.response.text}",
                                      status=exc.response.status_code,
                                      body=exc.response.text) from exc
        except httpx.TransportError as exc:
            if retry.again():
                continue
            raise contract.unreachable("polling failed", exc) from exc
        retry.reset()
        polls += 1
        with adapter.reading("the job's status"):
            body = r.json()
            status = body.get("status") or body.get("state") or ""
            done = status in _TERMINAL or body.get("result") is not None
        if done:
            return body
        time.sleep(min(interval, max(0.0, deadline.remaining())))


def _is_url_result(obj: Any) -> bool:
    """True only for Reducto's `UrlResult` shape (`{type: 'url', url: 'https://...', [result_id]}`),
    avoiding false positives on extracted document objects that happen to have `type` and `url` fields."""
    if not isinstance(obj, dict) or obj.get("type") != "url":
        return False
    url = obj.get("url")
    return isinstance(url, str) and url.startswith(("http://", "https://")) and set(obj) <= _URL_RESULT_KEYS


def _fetch_url_result(client: httpx.Client, body: dict, deadline, *, job_id: str, cost: adapter.Cost) -> dict:
    """If Reducto offloaded a large extraction to a presigned URL (`UrlResult`), fetch the JSON inline with
    retries so `read()` stays pure and a transient CDN error never re-submits a paid job."""
    with adapter.reading("the job's result url"):
        resp = body.get("result")
        url = None
        nested = False
        if _is_url_result(resp):
            url = resp["url"]
        elif isinstance(resp, dict) and _is_url_result(resp.get("result")):
            url = resp["result"]["url"]
            nested = True
    if not url:
        return body

    retry = adapter.PollRetry(deadline)
    while True:
        deadline.check(f"fetching offloaded result for job {job_id}")
        try:
            r = client.get(
                url,
                timeout=min(120.0, max(1.0, deadline.remaining())),
                follow_redirects=True,
            )
            r.raise_for_status()
            with adapter.reading("the offloaded result json"):
                fetched = r.json()
            break
        except httpx.HTTPStatusError as exc:
            if retry.again(exc.response.status_code):
                continue
            # Non-transient (status=None): never re-submit an already-paid job or abort the run on CDN 401.
            raise errors.SystemFailed(
                f"job {job_id} result URL HTTP {exc.response.status_code}: {exc.response.text[:300]}",
                cost=cost,
            ) from exc
        except httpx.TransportError as exc:
            if retry.again():
                continue
            raise errors.SystemFailed(f"job {job_id} result URL transport error: {exc}", cost=cost) from exc
        except httpx.InvalidURL as exc:
            raise errors.SystemFailed(f"job {job_id} invalid result URL: {exc}", cost=cost) from exc

    if nested:
        return {**body, "result": {**body["result"], "result": fetched}}
    if isinstance(fetched, dict) and (_ENVELOPE_KEYS & set(fetched)):
        return {**body, "result": fetched}
    return {**body, "result": {"result": fetched}}


@dataclasses.dataclass(frozen=True)
class Reducto(contract.Extractor):
    """Reducto's async extraction (`/extract_async`): standard Extract (`v4`) or Deep Extract (`v3`/`v4`),
    with `r-1` / `r-1-mini` / `legacy` parsing and optional `v1`/`v2` citations."""

    name: ClassVar[str] = "reducto"
    keys: ClassVar[tuple[str, ...]] = ("REDUCTO_API_KEY",)
    workers: ClassVar[int] = 3
    deep_extract: bool = dataclasses.field(
        default=True,
        metadata={"help": "True: Deep Extract ($40/1k pages); False: standard Extract v4 ($20/1k pages)"})
    deep_extract_model: str = dataclasses.field(
        default="v3",
        metadata={"choices": list(DEEP_EXTRACT_MODELS),
                  "help": "Deep Extract model pin: '' (server default), 'v3' or 'v4' (requires deep_extract=True)"})
    parse_model: str = dataclasses.field(
        default="r-1",
        metadata={"choices": list(PARSE_MODELS),
                  "help": "underlying Parse model: r-1 (default Dec 7 2026), r-1-mini, or legacy"})
    citations: bool = dataclasses.field(
        default=True,
        metadata={"help": "enable per-field citations (kept in raw; unwrapped in read())"})
    citation_model: str = dataclasses.field(
        default="v2",
        metadata={"choices": list(CITATION_MODELS),
                  "help": "citation model pin: '' (server default), 'v1' or 'v2' (requires citations=True)"})
    citation_parent_block: str = dataclasses.field(
        default="bbox_only",
        metadata={"choices": list(CITATION_PARENT_BLOCKS),
                  "help": "parentBlock mode when citations=True: '' (defaults to bbox_only), bbox_only or full"})
    system_prompt: str = dataclasses.field(
        default="", metadata={"help": "extra system prompt; empty so the schema drives it"})
    agentic_table_mode: str = dataclasses.field(
        default="",
        metadata={"choices": list(AGENTIC_TABLE_MODES),
                  "help": "legacy Parse agentic table enrichment ('default' or 'max'; requires parse_model='legacy')"})
    poll_interval: int = 5

    def __post_init__(self) -> None:
        if self.parse_model not in PARSE_MODELS:
            raise ValueError(f"parse_model must be one of {', '.join(PARSE_MODELS)}; not {self.parse_model!r}")
        if self.deep_extract_model not in DEEP_EXTRACT_MODELS:
            raise ValueError(f"deep_extract_model must be '' or one of v3, v4; not {self.deep_extract_model!r}")
        if self.deep_extract_model and not self.deep_extract:
            raise ValueError("deep_extract_model requires deep_extract=True")
        if self.citation_model not in CITATION_MODELS:
            raise ValueError(f"citation_model must be '' or one of v1, v2; not {self.citation_model!r}")
        if self.citation_model and not self.citations:
            raise ValueError("citation_model requires citations=True")
        if self.citation_parent_block not in CITATION_PARENT_BLOCKS:
            raise ValueError(f"citation_parent_block must be '', bbox_only or full; not {self.citation_parent_block!r}")
        if self.citation_parent_block and not self.citations:
            raise ValueError("citation_parent_block requires citations=True")
        if self.agentic_table_mode not in AGENTIC_TABLE_MODES:
            raise ValueError(f"agentic_table_mode must be '' or one of default, max; not {self.agentic_table_mode!r}")
        if self.agentic_table_mode and self.parse_model != "legacy":
            raise ValueError(f"agentic_table_mode only applies to parse_model='legacy'; not {self.parse_model!r}")

    def extract(self, pdf: Path, schema: dict, *, timeout: float) -> adapter.Call:
        """Uploads, submits an async extract, and polls it."""
        key = os.environ["REDUCTO_API_KEY"]

        deadline = adapter.Budget(timeout)
        with httpx.Client() as client:
            try:
                file_id = _upload(client, key, pdf)
                job_id = _submit(
                    client,
                    key,
                    _build_payload(
                        file_id,
                        schema,
                        system_prompt=self.system_prompt,
                        deep_extract=self.deep_extract,
                        deep_extract_model=self.deep_extract_model,
                        parse_model=self.parse_model,
                        agentic_table_mode=self.agentic_table_mode,
                        citations=self.citations,
                        citation_model=self.citation_model,
                        citation_parent_block=self.citation_parent_block,
                    ),
                )
            except httpx.HTTPStatusError as exc:
                raise errors.SystemFailed(f"HTTP {exc.response.status_code}: {exc.response.text}",
                                          status=exc.response.status_code, body=exc.response.text) from exc
            except httpx.TransportError as exc:
                raise contract.unreachable("submitting the document", exc) from exc
            body = _poll(client, key, job_id, self.poll_interval, deadline)
            with adapter.reading("the job's status"):
                status = body.get("status") or body.get("state") or "?"
            if status != "Completed":
                raise errors.SystemFailed(f"reducto {status} (job {job_id}): {json.dumps(body)}", status=200)

            result_obj = body.get("result") if isinstance(body.get("result"), dict) else {}
            raw_usage = result_obj.get("usage")
            usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
            cost = _cost_from_usage(usage)

            body = _fetch_url_result(client, body, deadline, job_id=job_id, cost=cost)
            # Re-read usage/duration if outer result URL returned a full ExtractResponse envelope.
            result_obj = body.get("result") if isinstance(body.get("result"), dict) else {}
            raw_usage = result_obj.get("usage")
            if isinstance(raw_usage, dict) and raw_usage:
                cost = _cost_from_usage(raw_usage)
            latency_s = body.get("duration") if body.get("duration") is not None else result_obj.get("duration")
            if latency_s is None:
                latency_s = _server_duration(client, key, job_id, deadline)

        return adapter.Call(raw={**body, "latency_s": latency_s}, cost=cost, job_id=job_id)

    def read(self, raw: Any, q: contract.Question) -> dict:
        """The extraction in `result.result`, with `{value, citations}` envelopes unwrapped before merging
        multi-pass lists (`responses.as_object`) so empty cited fields in pass 0 never shadow later passes."""
        with adapter.reading("the job's result"):
            resp = raw.get("result") if isinstance(raw, dict) else None
            payload = resp.get("result", resp) if isinstance(resp, dict) else resp
            found = responses.as_object(documents.unwrap(payload))
        if found is None:
            raise errors.SystemFailed(f"completed with no extraction: {json.dumps(raw)}")
        return found
