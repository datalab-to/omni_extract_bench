"""Field matching over a dataset:

- `FieldMatching`: the scorer a run is graded with, scoring each document with `compare.score`;
- `gold` and `check`: each document's gold, read and checked; and
- `summarize` and `metrics`: a whole scores.jsonl, or a set of lines, as one summary.

It is the one module of the package that imports omni-bench-core; the rest is the comparison, on its
own."""
from __future__ import annotations

import collections
import dataclasses
import functools
import json
import os
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from omni_bench_core import adapter, errors, scorer

from ... import data
from . import compare, documents, matchers, pairing


class Gold(NamedTuple):
    """What a prediction is compared against: the gold extraction, and the schema both were asked against."""

    extraction: dict
    schema: dict


@dataclasses.dataclass(frozen=True)
class FieldMatching(scorer.Scorer[data.Doc, Gold, dict[str, Any]]):
    """Field matching as an omni-bench-core scorer.

    A document's result is `compare.score`'s numbers, and its details one verdict per address, each with
    its document's `doc_id` and `suite`. A failed document scores as an empty extraction: 0, every gold field
    unfound. The summary is `metrics` over every document, overall and per suite, with accuracy as the
    headline. Scoring large arrays is slow (one public document takes about two minutes), so documents are
    scored in a pool of processes and each score is cached."""

    name: ClassVar[str] = "field_matching"
    headline: ClassVar[str] = "accuracy"
    workers: ClassVar[int] = min(8, os.cpu_count() or 1)
    cache: ClassVar[bool] = True

    def gold(self, row: data.Doc) -> Gold:
        return Gold(gold(row), row.schema)

    def prediction(self, output: Any) -> dict[str, Any]:
        """The extraction; `errors.SystemFailed` when it isn't a JSON object, so the document fails."""
        if not isinstance(output, dict):
            raise errors.SystemFailed(f"the prediction isn't a JSON object; it holds a JSON "
                                      f"{'null' if output is None else type(output).__name__}")
        return output

    def score(self, pred: dict[str, Any], gold: Gold) -> scorer.Score:
        got = compare.score(pred, gold.extraction, gold.schema, verdicts=True)
        return scorer.Score(got, [v._asdict() for v in got.pop("verdicts")])

    def score_failure(self, gold: Gold) -> scorer.Score:
        """An empty extraction's score: every gold field unfound, and accuracy, precision, recall and f1 0, an
        empty gold's too."""
        got = compare.score(None, gold.extraction, gold.schema, verdicts=True)
        return scorer.Score(got, [v._asdict() for v in got.pop("verdicts")])

    def row_fields(self, row: data.Doc) -> dict[str, Any]:
        """The suite, which the summary groups by, and the document's stats, to slice scores.jsonl by."""
        return {"suite": row.suite, **row.stats}

    def detail_fields(self, row: data.Doc) -> dict[str, Any]:
        """Each verdict's document, so a run's verdicts can be sliced together, by suite or by address."""
        return {"doc_id": row.doc_id, "suite": row.suite}

    def summarize(self, lines: Sequence[scorer.Line]) -> scorer.Summary:
        """`metrics` of every document, overall and per suite."""
        by_suite: dict[str, list[dict]] = collections.defaultdict(list)
        for x in lines:
            by_suite[x["row"]["suite"]].append(x)
        m = metrics(lines)
        return {**m, "per_suite": {s: {"rows": len(v), **metrics(v)} for s, v in sorted(by_suite.items())}}


FUZZY_METRICS = ("ratio", "token_sort_ratio", "token_set_ratio", "partial_ratio", "WRatio", "QRatio")


@functools.lru_cache(maxsize=16)
def _rapidfuzz_scorer(metric: str):
    try:
        from rapidfuzz import fuzz, process
    except ImportError:
        if metric == "ratio":
            return None, None
        raise ImportError(
            f"fuzzy metric {metric!r} requires rapidfuzz; install it with "
            "`pip install 'omni-extract-bench[fuzzy]'` or use metric='ratio'"
        ) from None
    return getattr(fuzz, metric), process


@dataclasses.dataclass(frozen=True)
class _RapidFuzzPair:
    metric: str

    def __call__(self, a: str, b: str) -> float:
        fn, _ = _rapidfuzz_scorer(self.metric)
        if fn is None:
            return matchers._default_sim(a, b)
        return float(fn(a, b)) / 100.0


@dataclasses.dataclass(frozen=True)
class _FuzzyColumnMatrix:
    metric: str
    threshold: float
    text_only: bool = True
    same_digits: bool = True
    min_length: int = 10
    rtol: float = 0.0

    def __call__(self, u_p: Sequence[Any], u_g: Sequence[Any]):
        import numpy as np

        n, m = len(u_p), len(u_g)
        out = np.zeros((n, m), dtype=np.float64)

        def eligible(vals: Sequence[Any]) -> dict[tuple[str, ...], list[tuple[int, str]]]:
            groups: dict[tuple[str, ...], list[tuple[int, str]]] = collections.defaultdict(list)
            for idx, v in enumerate(vals):
                if self.text_only and not matchers.is_text(v):
                    continue
                norm = matchers._default_norm(v)
                if self.min_length and len(norm) < self.min_length:
                    continue
                key = matchers.digit_runs(norm) if self.same_digits else ()
                groups[key].append((idx, norm))
            return groups

        p_groups = eligible(u_p)
        g_groups = eligible(u_g)
        shared_keys = set(p_groups) & set(g_groups)
        if shared_keys:
            fn, process = _rapidfuzz_scorer(self.metric)
            for key in shared_keys:
                p_items, g_items = p_groups[key], g_groups[key]
                p_idx = [i for i, _ in p_items]
                g_idx = [j for j, _ in g_items]
                ps = [s for _, s in p_items]
                gs = [s for _, s in g_items]
                if fn is not None and process is not None:
                    sub = process.cdist(ps, gs, scorer=fn, score_cutoff=self.threshold * 100.0, dtype=np.float32)
                    sub = np.asarray(sub, dtype=np.float64) / 100.0
                else:
                    sub = np.empty((len(ps), len(gs)), dtype=np.float64)
                    for ii, a in enumerate(ps):
                        for jj, b in enumerate(gs):
                            sub[ii, jj] = matchers._default_sim(a, b)
                out[np.ix_(p_idx, g_idx)] = sub
        if self.rtol > 0.0:
            p_nums = [(i, d) for i, v in enumerate(u_p) if (d := matchers._parse_number(v)) is not None]
            g_nums = [(j, d) for j, v in enumerate(u_g) if (d := matchers._parse_number(v)) is not None]
            if p_nums and g_nums:
                p_i = np.array([i for i, _ in p_nums], dtype=np.int32)
                g_j = np.array([j for j, _ in g_nums], dtype=np.int32)
                p_f = np.array([float(d) for _, d in p_nums], dtype=np.float64)[:, None]
                g_f = np.array([float(d) for _, d in g_nums], dtype=np.float64)[None, :]
                ok = np.abs(p_f - g_f) <= self.rtol * np.abs(g_f)
                out[np.ix_(p_i, g_j)] = np.where(ok, 1.0, out[np.ix_(p_i, g_j)])
        return out


@dataclasses.dataclass(frozen=True)
class FuzzyMatching(FieldMatching):
    """Field matching with binary fuzzy string similarity (uses `rapidfuzz` when installed, else stdlib
    `difflib` for `metric='ratio'`).

    Default precision guards keep identifiers and numbers exact so edit distance does not produce false
    positives:
    - `text_only=True`: excludes numbers, dates, times, and single-token alphanumeric codes (VINs, patent
      numbers, invoice IDs);
    - `same_digits=True`: requires embedded numeric runs to match (ignoring leading integer zeros and
      trailing fractional zeros); and
    - `min_length=10`: short strings stay exact so 1-char edits (like `Backing` vs `Packing`) don't match.

    Set `rtol > 0` to also allow relative numeric tolerance, `align='exact'` to keep canonical row
    alignment while using fuzzy leaf scoring, and `min_align_weight` to decouple the row-pairing cutoff
    from `threshold`."""

    name: ClassVar[str] = "fuzzy_matching"
    threshold: float = 0.85
    metric: str = "ratio"
    align: str = "fuzzy"
    text_only: bool = True
    same_digits: bool = True
    min_length: int = 10
    rtol: float = 0.0
    min_align_weight: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold!r}")
        if self.metric not in FUZZY_METRICS:
            raise ValueError(f"metric must be one of {FUZZY_METRICS}, got {self.metric!r}")
        if self.align not in ("fuzzy", "exact"):
            raise ValueError(f"align must be 'fuzzy' or 'exact', got {self.align!r}")
        if self.min_length < 0:
            raise ValueError(f"min_length must be non-negative, got {self.min_length!r}")
        if self.rtol < 0.0:
            raise ValueError(f"rtol must be non-negative, got {self.rtol!r}")
        if self.min_align_weight is not None and self.min_align_weight < 0.0:
            raise ValueError(f"min_align_weight must be non-negative, got {self.min_align_weight!r}")
        # Validate optional dependency eagerly before launching workers.
        _rapidfuzz_scorer(self.metric)

    def matcher(self) -> matchers.Matcher:
        """The composed binary leaf matcher for this configuration."""
        parts: list[matchers.Matcher] = [matchers.exact]
        if self.rtol > 0.0:
            parts.append(matchers.numeric(rtol=self.rtol))
        parts.append(matchers.fuzzy(
            self.threshold,
            score_fn=_RapidFuzzPair(self.metric),
            text_only=self.text_only,
            same_digits=self.same_digits,
            min_length=self.min_length,
        ))
        return matchers.any_of(*parts)

    def aligner(self) -> pairing.Pairer:
        """The row aligner for this configuration."""
        if self.align == "exact":
            return pairing.pair_exact
        mat = _FuzzyColumnMatrix(self.metric, self.threshold, self.text_only,
                                 self.same_digits, self.min_length, self.rtol)
        col = pairing.column_sim(mat, threshold=self.threshold, exact_shortcut=True)
        cutoff = self.threshold if self.min_align_weight is None else self.min_align_weight
        return pairing.pair_pipeline(pairing.union(pairing.exact_weights, col), min_weight=cutoff)

    def score(self, pred: dict[str, Any], gold: Gold) -> scorer.Score:
        got = compare.score(pred, gold.extraction, gold.schema, verdicts=True,
                            matcher=self.matcher(), aligner=self.aligner())
        return scorer.Score(got, [v._asdict() for v in got.pop("verdicts")])


DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "openai/gpt-6-luna"
DEFAULT_EMBED_MODEL = "openai/text-embedding-3-small"

DEFAULT_RUBRIC = """\
You are grading a document extraction system. For each item, decide whether `pred` conveys the exact same \
factual answer as `gold` for the given `field` and optional `description`.

Rules (in priority order):
1. Field description is the source of truth: read `description` first. If it specifies a language, format, \
unit, precision, rounding, or inclusion/exclusion rule, enforce it strictly.
2. Same factual content -> `match: true`:
   - Cosmetic differences: formatting, punctuation, whitespace, capitalisation, LaTeX notation \
(`\\tanh^{-1} \\frac{1}{2}` == `\\tanh^{-1}\\left(\\frac12\\right)`), or equivalent dates/times \
(`Monday, January 12, 2026` == `2026-01-12`, `15/11/50` == `15/11/1950`).
   - Standard abbreviations, expansions, or unit spellings (`Lethbridge, AB` == `Lethbridge, Alberta`; \
`IBM` == `International Business Machines`).
   - Benign 1-character OCR noise in long prose that does not alter meaning, a proper name, a number, or a code.
   - An accurate translation of `gold` into another language, ONLY when `description` does not specify a language.
3. Different factual content -> `match: false`:
   - Any different number, sign, unit, date, time, entity, or name initial.
   - Any difference in an identifier or code (VIN, patent number, GSTIN, invoice/account/part number).
   - Garbled OCR that corrupts words or tokens (`GOA PIST` != `GOA PIKT`).
4. Dropped or added qualifiers/scope -> `match: false`:
   - Omitting or adding a meaningful qualifier, dosage, grade level, constraint, or review note is ALWAYS \
`match: false`. Never return `match: true` if your own reason notes that a meaningful detail was omitted or added.
   - A field described as a "summary" may shorten wording, but must never drop a factual constraint (such as \
a timeframe, scope, dosage, or condition).
   - For multi-step answers (such as derivations or marking schemes): require every step when `description` \
asks for detailed, step-wise, or verbatim output; otherwise match when the key claims, steps, and final \
results agree.

Worked examples:
- gold="Lethbridge, Alberta", pred="Lethbridge, AB" -> match=true ("standard province abbreviation")
- gold="Monday, January 12, 2026", pred="2026-01-12" -> match=true ("same calendar date")
- gold="Đã thanh toán", pred="Paid", description="" -> match=true ("accurate translation, no language rule")
- gold="Đã thanh toán", pred="Paid", description="Keep original Vietnamese text" -> match=false ("violates description language rule")
- gold="GRADE XI MATHEMATICS", pred="MATHEMATICS" -> match=false ("drops Grade XI qualifier")
- gold="US-2015/0374545-A1", pred="US-2015/0374645-A1" -> match=false ("different patent identifier")

Keep `reason` concise (3 to 10 words). Return JSON matching the schema with one verdict per input `id`."""

_JUDGE_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "match": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "match", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

_CLIENT_LOCK = threading.Lock()
_CLIENTS: dict[tuple[str, str], Any] = {}
_EMBED_LOCK = threading.Lock()
_EMBED_CACHE: dict[tuple[str, str, str], Any] = {}
_MAX_EMBED_CACHE = 50_000


def _api_key(base_url: str) -> str:
    if "openrouter.ai" in base_url:
        key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    else:
        key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise PermissionError(
            "LLMMatching requires OPENROUTER_API_KEY (or OPENAI_API_KEY) in the environment"
        )
    return key


def _openai_client(base_url: str, timeout: float):
    try:
        import openai
    except ImportError:
        raise ImportError(
            "LLMMatching requires the `openai` package; install it with "
            "`pip install 'omni-extract-bench[harness]'` or `pip install openai`"
        ) from None
    key = _api_key(base_url)
    cache_key = (base_url, key)
    with _CLIENT_LOCK:
        client = _CLIENTS.get(cache_key)
        if client is None:
            client = openai.OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=timeout)
            _CLIENTS[cache_key] = client
    return client


def _usage_cost(resp: Any, base_url: str) -> adapter.Cost:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return adapter.Cost()
    t_in = getattr(usage, "prompt_tokens", None)
    t_out = getattr(usage, "completion_tokens", None)
    extra_map = getattr(usage, "model_extra", None) or {}
    raw_cost = getattr(usage, "cost", None)
    if raw_cost is None and isinstance(extra_map, dict):
        raw_cost = extra_map.get("cost")
    details = getattr(usage, "cost_details", None)
    if details is None and isinstance(extra_map, dict):
        details = extra_map.get("cost_details")
    upstream = (details.get("upstream_inference_cost") if isinstance(details, dict)
                else getattr(details, "upstream_inference_cost", None))
    is_byok = getattr(usage, "is_byok", None)
    if is_byok is None and isinstance(extra_map, dict):
        is_byok = extra_map.get("is_byok")
    source = "openrouter" if "openrouter.ai" in base_url else "provider"
    if isinstance(upstream, (int, float)) and not isinstance(upstream, bool) and (is_byok or not raw_cost):
        raw_cost = upstream
        source = "openrouter_byok"
    extra = {k: int(v) for k, v in (("tokens_in", t_in), ("tokens_out", t_out)) if isinstance(v, int)}
    return adapter.Cost.reported(raw_cost, source, **extra)


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return s


def _parse_verdicts_json(text: str, count: int) -> list[matchers.Decision]:
    data_obj = json.loads(_strip_code_fence(text))
    if not isinstance(data_obj, dict) or not isinstance(data_obj.get("verdicts"), list):
        raise ValueError("LLM judge response missing 'verdicts' list")
    by_id: dict[int, matchers.Decision] = {}
    for item in data_obj["verdicts"]:
        if not isinstance(item, dict):
            raise ValueError(f"verdict entry must be an object, got {item!r}")
        idx = item.get("id")
        ok = item.get("match")
        reason = item.get("reason", "")
        if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < count:
            raise ValueError(f"invalid verdict id {idx!r} for batch of {count}")
        if not isinstance(ok, bool):
            raise ValueError(f"verdict {idx} 'match' must be a boolean, got {ok!r}")
        by_id[idx] = matchers.Decision(ok, str(reason).strip() if reason else "")
    missing = [i for i in range(count) if i not in by_id]
    if missing:
        raise ValueError(f"LLM judge omitted verdict ids {missing[:5]}")
    return [by_id[i] for i in range(count)]


def _raise_system_failed(exc: Exception) -> None:
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    body_str = body if isinstance(body, str) else (json.dumps(body) if body is not None else None)
    if status is None and type(exc).__name__ in ("APITimeoutError", "TimeoutError"):
        raise errors.SystemFailed(str(exc), status=408) from exc
    if status is None and type(exc).__name__ == "APIConnectionError":
        raise errors.SystemFailed(str(exc), status=503) from exc
    raise errors.SystemFailed(str(exc), status=status, body=body_str) from exc


@dataclasses.dataclass(frozen=True)
class LLMJudge(adapter.Adapter[Sequence[dict[str, Any]]]):
    """OpenAI-compatible binary leaf-judge adapter (OpenRouter by default), called via `scorer.ask` so
    omni-bench-core handles pre-flight key checks, retries, and real token/USD cost accounting.

    Pass a custom `rubric` (system prompt) and `model`, or subclass `adapter.Adapter` to bring your own judge."""

    name: ClassVar[str] = "llm_judge"
    keys: ClassVar[tuple[str, ...]] = ("OPENROUTER_API_KEY",)
    backoff: ClassVar[tuple[float, ...]] = (2.0, 5.0, 15.0)

    model: str = DEFAULT_LLM_MODEL
    rubric: str = DEFAULT_RUBRIC
    base_url: str = DEFAULT_LLM_BASE_URL
    reasoning_effort: str | None = "low"

    def missing_keys(self) -> list[str]:
        return [] if os.environ.get("OPENAI_API_KEY") else super().missing_keys()

    def call(self, items: Sequence[dict[str, Any]], *, timeout: float) -> adapter.Call:
        client = _openai_client(self.base_url, timeout)
        req: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": self.rubric},
                {"role": "user", "content": json.dumps(list(items), ensure_ascii=False)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "leaf_verdicts", "strict": True, "schema": _JUDGE_RESPONSE_SCHEMA},
            },
            "timeout": timeout,
        }
        if self.reasoning_effort and "openrouter.ai" in self.base_url:
            req["extra_body"] = {"reasoning": {"effort": self.reasoning_effort}}
        try:
            resp = client.chat.completions.create(**req)
        except Exception as exc:
            _raise_system_failed(exc)
        content = resp.choices[0].message.content if resp.choices else None
        if not content:
            raise errors.SystemFailed("LLM judge returned empty content", status=502)
        try:
            decs = _parse_verdicts_json(content, len(items))
        except ValueError as exc:
            raise errors.SystemFailed(str(exc), status=502) from exc
        raw = [{"match": d.ok, "reason": d.note} for d in decs]
        return adapter.Call(raw=raw, cost=_usage_cost(resp, self.base_url))


@dataclasses.dataclass(frozen=True)
class RowEmbedder(adapter.Adapter[Sequence[str]]):
    """OpenAI-compatible embedding adapter (OpenRouter by default), called via `scorer.ask` with cost tracking."""

    name: ClassVar[str] = "row_embedder"
    keys: ClassVar[tuple[str, ...]] = ("OPENROUTER_API_KEY",)
    backoff: ClassVar[tuple[float, ...]] = (2.0, 5.0, 15.0)

    model: str = DEFAULT_EMBED_MODEL
    base_url: str = DEFAULT_LLM_BASE_URL

    def missing_keys(self) -> list[str]:
        return [] if os.environ.get("OPENAI_API_KEY") else super().missing_keys()

    def call(self, texts: Sequence[str], *, timeout: float) -> adapter.Call:
        client = _openai_client(self.base_url, timeout)
        chunk = [t[:8000] if t else " " for t in texts]
        try:
            resp = client.embeddings.create(model=self.model, input=chunk, timeout=timeout)
        except Exception as exc:
            _raise_system_failed(exc)
        ordered = sorted(resp.data, key=lambda d: d.index)
        if len(ordered) != len(chunk):
            raise errors.SystemFailed(f"embedder returned {len(ordered)} vectors for {len(chunk)} inputs", status=502)
        return adapter.Call(raw=[list(d.embedding) for d in ordered], cost=_usage_cost(resp, self.base_url))


class _CostLedger:
    """Thread-safe accumulator of judge and embedder call counts, tokens, and billed USD for one document."""

    __slots__ = ("_lock", "judge_usd", "judge_usd_known", "judge_tokens_in", "judge_tokens_out", "judge_calls",
                 "embed_usd", "embed_usd_known", "embed_tokens_in", "embed_calls")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.judge_usd = 0.0
        self.judge_usd_known = False
        self.judge_tokens_in = 0
        self.judge_tokens_out = 0
        self.judge_calls = 0
        self.embed_usd = 0.0
        self.embed_usd_known = False
        self.embed_tokens_in = 0
        self.embed_calls = 0

    def record_judge(self, cost: dict[str, Any]) -> None:
        with self._lock:
            self.judge_calls += 1
            if isinstance(u := cost.get("usd"), (int, float)):
                self.judge_usd += float(u)
                self.judge_usd_known = True
            if isinstance(ti := cost.get("tokens_in"), int): self.judge_tokens_in += ti
            if isinstance(to := cost.get("tokens_out"), int): self.judge_tokens_out += to

    def record_embed(self, cost: dict[str, Any]) -> None:
        with self._lock:
            self.embed_calls += 1
            if isinstance(u := cost.get("usd"), (int, float)):
                self.embed_usd += float(u)
                self.embed_usd_known = True
            if isinstance(ti := cost.get("tokens_in"), int): self.embed_tokens_in += ti

    def as_dict(self) -> dict[str, Any]:
        return {
            "judge_usd": round(self.judge_usd, 6) if (self.judge_usd_known or not self.judge_calls) else None,
            "judge_tokens_in": self.judge_tokens_in,
            "judge_tokens_out": self.judge_tokens_out,
            "judge_calls": self.judge_calls,
            "embed_usd": round(self.embed_usd, 6) if (self.embed_usd_known or not self.embed_calls) else None,
            "embed_tokens_in": self.embed_tokens_in,
            "embed_calls": self.embed_calls,
        }


def _zero_cost_fields() -> dict[str, Any]:
    return _CostLedger().as_dict()


def _ask_judge(judge_adapter: adapter.Adapter, timeout: float,
               ledger: _CostLedger | None = None) -> matchers.Matcher:
    def _run_batch(pairs: Sequence[matchers.LeafPair]) -> list[matchers.Decision]:
        if not pairs:
            return []
        items = []
        for idx, p in enumerate(pairs):
            entry: dict[str, Any] = {
                "id": idx,
                "field": documents.format_node(documents.node_key(p.address)),
                "gold": p.gold,
                "pred": p.pred,
            }
            desc = " > ".join(p.context) if p.context else p.description
            if desc:
                entry["description"] = desc
            items.append(entry)
        rec = scorer.ask(judge_adapter, items, timeout=timeout)
        if ledger is not None:
            ledger.record_judge(rec.get("cost") or {})
        out = rec["output"]
        if not isinstance(out, list) or len(out) != len(pairs):
            raise errors.Unscored(f"judge {judge_adapter.name} returned malformed output for batch of {len(pairs)}")
        return [matchers.Decision(bool(x["match"]), str(x.get("reason") or "")) for x in out]

    return _run_batch


def _ask_embedder(embed_adapter: RowEmbedder, timeout: float, batch_size: int = 128,
                  ledger: _CostLedger | None = None):
    def _embed(texts: Sequence[str]):
        import numpy as np

        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        out: list[Any] = [None] * len(texts)
        miss_idx: list[int] = []
        miss_texts: list[str] = []
        with _EMBED_LOCK:
            for i, t in enumerate(texts):
                vec = _EMBED_CACHE.get((embed_adapter.base_url, embed_adapter.model, t))
                if vec is not None:
                    out[i] = vec
                else:
                    miss_idx.append(i)
                    miss_texts.append(t)

        if miss_texts:
            fetched: list[Any] = []
            for start in range(0, len(miss_texts), batch_size):
                chunk = miss_texts[start:start + batch_size]
                rec = scorer.ask(embed_adapter, chunk, timeout=timeout)
                if ledger is not None:
                    ledger.record_embed(rec.get("cost") or {})
                fetched.extend(np.asarray(v, dtype=np.float32) for v in rec["output"])
            with _EMBED_LOCK:
                if len(_EMBED_CACHE) + len(miss_texts) > _MAX_EMBED_CACHE:
                    _EMBED_CACHE.clear()
                for i, t, vec in zip(miss_idx, miss_texts, fetched, strict=True):
                    _EMBED_CACHE[(embed_adapter.base_url, embed_adapter.model, t)] = vec
                    out[i] = vec
        return np.vstack(out)

    return _embed


@dataclasses.dataclass(frozen=True)
class LLMMatching(FieldMatching):
    """Field matching with an LLM binary leaf judge (via `omni_bench_core.scorer.ask`) and a hybrid exact +
    dense-vector row aligner (`openai/text-embedding-3-small`).

    - Slot in any model and prompt via `model` and `rubric` (default: `DEFAULT_RUBRIC`, where each field's
      schema `description` is the source of truth), or pass a custom `adapter.Adapter` via `judge=...`;
    - Exact canonical matches (`values.canon_key`) short-circuit before calling the LLM;
    - Identical rows are peeled in `O(N + M)` before calling the embedder;
    - `align='embed'` (default) aligns remaining rows via `exact_weights + top_k_embed` (`O(N + M)` embed
      calls, zero LLM calls during alignment), then judges non-exact aligned leaves with the LLM and un-pairs
      any unordered row where every leaf failed (`drop_zero_match_rows=True`);
    - `align='embed_llm'` additionally refines uncertain candidate rows with the LLM judge via
      `lock_confident`, sharing a per-document cache so final scoring never pays twice; and
    - `align='exact'` keeps canonical row alignment and uses the LLM judge on aligned leaves only."""

    name: ClassVar[str] = "llm_matching"
    pool: ClassVar[str] = "thread"
    workers: ClassVar[int] = 16
    cache: ClassVar[bool] = True

    model: str = DEFAULT_LLM_MODEL
    rubric: str = DEFAULT_RUBRIC
    base_url: str = DEFAULT_LLM_BASE_URL
    embed_model: str | None = DEFAULT_EMBED_MODEL
    align: str = "embed"
    top_k: int = 15
    embed_threshold: float = 0.55
    batch_size: int = 20
    batch_workers: int = 4
    reasoning_effort: str | None = "low"
    timeout: float = 120.0
    judge: adapter.Adapter | None = None

    def __post_init__(self) -> None:
        if self.align not in ("embed", "embed_llm", "exact"):
            raise ValueError(f"align must be 'embed', 'embed_llm', or 'exact', got {self.align!r}")
        if self.align != "exact" and not self.embed_model:
            raise ValueError(f"align={self.align!r} requires embed_model; pass embed_model or use align='exact'")
        if self.top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {self.top_k!r}")
        if not 0.0 <= self.embed_threshold <= 1.0:
            raise ValueError(f"embed_threshold must be in [0, 1], got {self.embed_threshold!r}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size!r}")
        if self.batch_workers < 1:
            raise ValueError(f"batch_workers must be at least 1, got {self.batch_workers!r}")

    def judge_adapter(self) -> adapter.Adapter:
        """The judge adapter: the caller's custom `judge`, or `LLMJudge` configured from this scorer's fields."""
        if self.judge is not None:
            return self.judge
        return LLMJudge(
            model=self.model,
            rubric=self.rubric,
            base_url=self.base_url,
            reasoning_effort=self.reasoning_effort,
        )

    def embedder_adapter(self) -> RowEmbedder:
        """The row-embedding adapter used by `align='embed'` and `align='embed_llm'`."""
        assert self.embed_model is not None
        return RowEmbedder(model=self.embed_model, base_url=self.base_url)

    def matcher(self, *, cache: dict | None = None, _ledger: _CostLedger | None = None) -> matchers.Matcher:
        """Exact canonical short-circuit followed by deduplicated, concurrently batched LLM judging."""
        ask = _ask_judge(self.judge_adapter(), self.timeout, ledger=_ledger)
        batched_judge = matchers.batched(ask, self.batch_size, max_workers=self.batch_workers)
        return matchers.any_of(matchers.exact, matchers.dedup(batched_judge, cache=cache))

    def aligner(self, *, cache: dict | None = None, _ledger: _CostLedger | None = None) -> pairing.Pairer:
        """Row aligner: exact, hybrid exact+vector (`embed`), or hybrid with margin-based LLM refinement
        (`embed_llm`, sharing `cache` with `matcher`)."""
        if self.align == "exact":
            return pairing.pair_exact
        embed_fn = _ask_embedder(self.embedder_adapter(), self.timeout, ledger=_ledger)
        hybrid = pairing.add(
            pairing.exact_weights,
            pairing.top_k_embed(embed_fn, k=self.top_k, threshold=self.embed_threshold),
        )
        if self.align == "embed":
            return pairing.pair_pipeline(hybrid, min_weight=self.embed_threshold)
        m = self.matcher(cache=cache, _ledger=_ledger)
        stage = pairing.lock_confident(
            fast=hybrid,
            slow=pairing.leaf_weights(m),
            margin=0.25,
            top_k=3,
            min_fast=self.embed_threshold,
            min_slow=1.0,
        )
        return pairing.pair_pipeline(stage)

    def score(self, pred: dict[str, Any], gold: Gold) -> scorer.Score:
        if missing := self.judge_adapter().missing_keys():
            raise PermissionError(f"{self.name} requires {', '.join(missing)} in the environment")
        ledger = _CostLedger()
        doc_cache: dict = {}
        got = compare.score(
            pred,
            gold.extraction,
            gold.schema,
            verdicts=True,
            matcher=self.matcher(cache=doc_cache, _ledger=ledger),
            aligner=self.aligner(cache=doc_cache, _ledger=ledger),
        )
        verdicts = [v._asdict() for v in got.pop("verdicts")]
        return scorer.Score({**got, **ledger.as_dict()}, verdicts)

    def score_failure(self, gold: Gold) -> scorer.Score:
        got = compare.score(None, gold.extraction, gold.schema, verdicts=True)
        verdicts = [v._asdict() for v in got.pop("verdicts")]
        return scorer.Score({**got, **_zero_cost_fields()}, verdicts)

    def summarize(self, lines: Sequence[scorer.Line]) -> scorer.Summary:
        base = super().summarize(lines)
        def sum_usd(key: str, calls_key: str) -> float | None:
            if not any(int(x.get(calls_key) or 0) for x in lines):
                return 0.0
            vals = [float(x[key]) for x in lines if isinstance(x.get(key), (int, float))]
            return round(sum(vals), 6) if vals else None
        return {
            **base,
            "judge_usd": sum_usd("judge_usd", "judge_calls"),
            "judge_tokens_in": sum(int(x.get("judge_tokens_in") or 0) for x in lines),
            "judge_tokens_out": sum(int(x.get("judge_tokens_out") or 0) for x in lines),
            "judge_calls": sum(int(x.get("judge_calls") or 0) for x in lines),
            "embed_usd": sum_usd("embed_usd", "embed_calls"),
            "embed_tokens_in": sum(int(x.get("embed_tokens_in") or 0) for x in lines),
            "embed_calls": sum(int(x.get("embed_calls") or 0) for x in lines),
        }


def gold(doc: Any) -> dict:
    """A document's gold extraction, from its gold file (`doc.gt_path`); a `ValueError` naming the document
    when it can't be read or isn't a JSON object."""
    try:
        g = json.loads(Path(doc.gt_path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{doc.doc_id}: its gold {doc.gt_path} can't be read: {exc}") from None
    if isinstance(g, dict): return g
    kind = "null" if g is None else type(g).__name__
    raise ValueError(f"{doc.doc_id}: its gold {doc.gt_path} is a JSON {kind}; it must be a JSON object, the "
                     "extraction")


def check(docs: Iterable[Any]) -> None:
    """Raises a `ValueError` naming the first document of `docs` whose gold can't be read or isn't a JSON
    object; what `oeb check` runs. Checking a gold against its schema would mean scoring it, so that is
    left to grading."""
    if hasattr(docs, "gt_path"):
        raise TypeError("check takes the documents, an iterable of them; for one, pass [doc]")
    for d in docs: gold(d)


ERRORS = ("misread", "unfound", "fabricated", "invented_item", "invented_field")


def summarize(lines: Iterable[dict]) -> dict:
    """A whole scores.jsonl (one line per document, a failed one scored by `score_failure`, each with its suite
    under `row`) as one summary, as grading makes it: `FieldMatching.summarize`."""
    lines = list(lines)
    if not lines:
        raise ValueError("summarize takes at least one score line; there is nothing to summarize")
    if bad := next((x for x in lines if not isinstance(x, dict) or "suite" not in x.get("row", {})
                    or "accuracy" not in x), None):
        raise ValueError(f"summarize takes score lines, each with its numbers and its document's suite under row, "
                         f"as scores.jsonl holds; got {bad!r:.120}. score()'s result is one line's numbers, "
                         "without its suite")
    return FieldMatching().summarize(lines)


def metrics(lines: Sequence[dict]) -> dict:
    """The mean accuracy, precision and recall of a non-empty set of lines, and the mean rate of each kind of
    error (`ERRORS`)."""
    def mean(of) -> float:
        return sum(of(x) for x in lines) / len(lines)

    return {
        "accuracy": mean(lambda x: x["accuracy"]),
        "precision": mean(lambda x: x["precision"]),
        "recall": mean(lambda x: x["recall"]),
        **{f"{e}_rate": mean(lambda x, e=e: x[e] / x["total"] if x["total"] else 0.0) for e in ERRORS},
    }
