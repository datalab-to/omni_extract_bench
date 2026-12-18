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
import random
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from omni_bench_core import errors, scorer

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

_JUDGE_SYSTEM_PROMPT = """\
You are grading a document extraction system. For each item, decide whether `pred` conveys the exact same \
factual answer as `gold` for the given `field` (and optional `description`).

Rules:
- Return `match: true` when `pred` and `gold` state the same fact, differing only in formatting, \
punctuation, whitespace, capitalisation, benign OCR noise, standard abbreviations/expansions (e.g. \
"IBM" vs "International Business Machines", "Corp." vs "Corporation"), or equivalent wording/units.
- Return `match: false` when a number, date, time, identifier/code (VIN, patent, invoice, tax ID), \
entity, sign, or important qualifier/scope differs or is dropped, or when `pred` is wrong or hallucinated.
- Use `description` when present to judge what the field asks for.
- Keep `reason` very short (3 to 10 words).

Return JSON matching the schema with one verdict per input `id`."""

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


def _is_auth_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    return status in (401, 402, 403)


def _is_transient_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in (408, 409, 429) or (isinstance(status, int) and status >= 500):
        return True
    name = type(exc).__name__
    return name in ("APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError", "TimeoutError")


def _parse_verdicts_json(text: str, count: int) -> list[matchers.Decision]:
    data_obj = json.loads(text)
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


@dataclasses.dataclass(frozen=True)
class _OpenRouterJudge:
    model: str
    base_url: str = DEFAULT_LLM_BASE_URL
    reasoning_effort: str | None = "low"
    timeout: float = 120.0
    attempts: int = 3

    def __call__(self, pairs: Sequence[matchers.LeafPair]) -> list[matchers.Decision]:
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
            if p.description:
                entry["description"] = p.description
            items.append(entry)
        client = _openai_client(self.base_url, self.timeout)
        extra_body: dict[str, Any] = {}
        if self.reasoning_effort and "openrouter.ai" in self.base_url:
            extra_body["reasoning"] = {"effort": self.reasoning_effort}
        req: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "leaf_verdicts", "strict": True, "schema": _JUDGE_RESPONSE_SCHEMA},
            },
            "timeout": self.timeout,
        }
        if extra_body:
            req["extra_body"] = extra_body

        last_exc: Exception | None = None
        for attempt in range(self.attempts):
            try:
                resp = client.chat.completions.create(**req)
                content = resp.choices[0].message.content if resp.choices else None
                if not content:
                    raise ValueError("LLM judge returned empty content")
                return _parse_verdicts_json(content, len(pairs))
            except Exception as exc:
                if _is_auth_error(exc):
                    raise PermissionError(f"LLM judge auth/billing error: {exc}") from None
                last_exc = exc
                if attempt + 1 < self.attempts and (_is_transient_error(exc) or isinstance(exc, ValueError)):
                    time.sleep(min(20.0, (1.5 ** attempt) + random.random()))
                    continue
                break
        raise errors.Unscored(f"LLM judge ({self.model}) failed after {self.attempts} attempts: {last_exc}")


@dataclasses.dataclass(frozen=True)
class _OpenRouterEmbedder:
    model: str
    base_url: str = DEFAULT_LLM_BASE_URL
    timeout: float = 120.0
    attempts: int = 3
    batch_size: int = 128

    def __call__(self, texts: Sequence[str]):
        import numpy as np

        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        out: list[Any] = [None] * len(texts)
        miss_idx: list[int] = []
        miss_texts: list[str] = []
        with _EMBED_LOCK:
            for i, t in enumerate(texts):
                vec = _EMBED_CACHE.get((self.base_url, self.model, t))
                if vec is not None:
                    out[i] = vec
                else:
                    miss_idx.append(i)
                    miss_texts.append(t)

        if miss_texts:
            client = _openai_client(self.base_url, self.timeout)
            fetched: list[Any] = []
            for start in range(0, len(miss_texts), self.batch_size):
                chunk = [t[:8000] if t else " " for t in miss_texts[start:start + self.batch_size]]
                last_exc: Exception | None = None
                for attempt in range(self.attempts):
                    try:
                        resp = client.embeddings.create(model=self.model, input=chunk, timeout=self.timeout)
                        ordered = sorted(resp.data, key=lambda d: d.index)
                        if len(ordered) != len(chunk):
                            raise ValueError(f"embedder returned {len(ordered)} vectors for {len(chunk)} inputs")
                        fetched.extend(np.asarray(d.embedding, dtype=np.float32) for d in ordered)
                        last_exc = None
                        break
                    except Exception as exc:
                        if _is_auth_error(exc):
                            raise PermissionError(f"embedder auth/billing error: {exc}") from None
                        last_exc = exc
                        if attempt + 1 < self.attempts and _is_transient_error(exc):
                            time.sleep(min(20.0, (1.5 ** attempt) + random.random()))
                            continue
                        break
                if last_exc is not None:
                    raise errors.Unscored(f"embedder ({self.model}) failed: {last_exc}")
            with _EMBED_LOCK:
                if len(_EMBED_CACHE) + len(miss_texts) > _MAX_EMBED_CACHE:
                    _EMBED_CACHE.clear()
                for i, t, vec in zip(miss_idx, miss_texts, fetched, strict=True):
                    _EMBED_CACHE[(self.base_url, self.model, t)] = vec
                    out[i] = vec
        return np.vstack(out)


@dataclasses.dataclass(frozen=True)
class LLMMatching(FieldMatching):
    """Field matching with an LLM binary leaf judge (default: `openai/gpt-6-luna` via OpenRouter) and a
    hybrid exact + dense-vector row aligner (`openai/text-embedding-3-small`).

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
    base_url: str = DEFAULT_LLM_BASE_URL
    embed_model: str | None = DEFAULT_EMBED_MODEL
    align: str = "embed"
    top_k: int = 15
    embed_threshold: float = 0.55
    batch_size: int = 20
    batch_workers: int = 4
    reasoning_effort: str | None = "low"
    timeout: float = 120.0
    attempts: int = 3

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
        if self.attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {self.attempts!r}")

    def matcher(self, *, cache: dict | None = None) -> matchers.Matcher:
        """Exact canonical short-circuit followed by deduplicated, concurrently batched LLM judging."""
        judge = _OpenRouterJudge(
            model=self.model,
            base_url=self.base_url,
            reasoning_effort=self.reasoning_effort,
            timeout=self.timeout,
            attempts=self.attempts,
        )
        batched_judge = matchers.batched(judge, self.batch_size, max_workers=self.batch_workers)
        return matchers.any_of(matchers.exact, matchers.dedup(batched_judge, cache=cache))

    def aligner(self, *, cache: dict | None = None) -> pairing.Pairer:
        """Row aligner: exact, hybrid exact+vector (`embed`), or hybrid with margin-based LLM refinement
        (`embed_llm`, sharing `cache` with `matcher`)."""
        if self.align == "exact":
            return pairing.pair_exact
        assert self.embed_model is not None
        embedder = _OpenRouterEmbedder(
            model=self.embed_model,
            base_url=self.base_url,
            timeout=self.timeout,
            attempts=self.attempts,
        )
        hybrid = pairing.add(
            pairing.exact_weights,
            pairing.top_k_embed(embedder, k=self.top_k, threshold=self.embed_threshold),
        )
        if self.align == "embed":
            return pairing.pair_pipeline(hybrid, min_weight=self.embed_threshold)
        m = self.matcher(cache=cache)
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
        _api_key(self.base_url)
        doc_cache: dict = {}
        got = compare.score(
            pred,
            gold.extraction,
            gold.schema,
            verdicts=True,
            matcher=self.matcher(cache=doc_cache),
            aligner=self.aligner(cache=doc_cache),
        )
        return scorer.Score(got, [v._asdict() for v in got.pop("verdicts")])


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
