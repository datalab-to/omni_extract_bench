"""Field matching over a dataset:

- `FieldMatching`: the reference exact scorer (`compare.score`), zero models, deterministic;
- `FuzzyMatching`: opt-in binary fuzzy string scorer backed by `rapidfuzz` with identifier/digit guards;
- `LLMMatching`: opt-in binary LLM judge (`LLMJudge`, slottable `rubric` and `model`, via `scorer.ask`) with
  hybrid exact + dense-vector row alignment (`RowEmbedder`);
- `gold` and `check`: each document's gold, read and checked; and
- `summarize` and `metrics`: a whole scores.jsonl, or a set of lines, as one summary.

It is the one module of the package that imports omni-bench-core (and optional `rapidfuzz`/`openai`);
the rest is the comparison, on its own."""
from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import functools
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from omni_bench_core import adapter, errors, scorer

from ... import data
from . import compare, documents, matchers, matching, pairing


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

    def matcher(self) -> matchers.Matcher:
        return matchers.exact

    def aligner(self) -> pairing.Pairer:
        return pairing.pair_exact

    def score_document(self, pred: dict[str, Any] | None, gold_doc: dict[str, Any], schema: dict[str, Any],
                       *, order_matters: bool | Iterable[str] = (), verdicts: bool = False) -> dict[str, Any]:
        """Scores one document pair; shared by `Scorer.score` and `oeb score`."""
        return compare.score(pred, gold_doc, schema, order_matters=order_matters, verdicts=verdicts,
                             matcher=self.matcher(), aligner=self.aligner())

    def score(self, pred: dict[str, Any], gold: Gold) -> scorer.Score:
        got = self.score_document(pred, gold.extraction, gold.schema, verdicts=True)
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
def _rapidfuzz(metric: str):
    try:
        from rapidfuzz import fuzz, process
    except ImportError:
        raise ImportError(
            "FuzzyMatching requires `rapidfuzz` for deterministic, reproducible scores; "
            "install it with `pip install 'omni-extract-bench[fuzzy]'`"
        ) from None
    return getattr(fuzz, metric), process


@dataclasses.dataclass(frozen=True)
class FuzzyMatching(FieldMatching):
    """Field matching with binary fuzzy string similarity backed by `rapidfuzz` (`pip install
    'omni-extract-bench[fuzzy]'`).

    Default precision guards keep identifiers and numbers exact so edit distance does not produce false
    positives:
    - `text_only=True`: excludes numbers, dates, times, and single-token alphanumeric codes (VINs, patent
      numbers, invoice IDs);
    - `same_digits=True`: requires embedded numeric runs to match (ignoring leading integer zeros and
      trailing fractional zeros); and
    - `min_length=10`: short strings stay exact so 1-char edits (like `Backing` vs `Packing`) don't match.

    In `align='fuzzy'` mode, fuzzy column weights are binary (`1.0` where a pair passes the leaf matcher,
    `0.0` otherwise), so row weights stay exact integer leaf-match counts."""

    name: ClassVar[str] = "fuzzy_matching"
    threshold: float = 0.85
    metric: str = "ratio"
    align: str = "fuzzy"
    text_only: bool = True
    same_digits: bool = True
    min_length: int = 10

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold!r}")
        if self.metric not in FUZZY_METRICS:
            raise ValueError(f"metric must be one of {FUZZY_METRICS}, got {self.metric!r}")
        if self.align not in ("fuzzy", "exact"):
            raise ValueError(f"align must be 'fuzzy' or 'exact', got {self.align!r}")
        if self.min_length < 0:
            raise ValueError(f"min_length must be non-negative, got {self.min_length!r}")
        _rapidfuzz(self.metric)

    def matcher(self) -> matchers.Matcher:
        fn, _ = _rapidfuzz(self.metric)
        return matchers.any_of(
            matchers.exact,
            matchers.fuzzy(
                self.threshold,
                score_fn=lambda a, b: float(fn(a, b)) / 100.0,
                text_only=self.text_only,
                same_digits=self.same_digits,
                min_length=self.min_length,
            ),
        )

    def aligner(self) -> pairing.Pairer:
        if self.align == "exact":
            return pairing.pair_exact
        fn, process = _rapidfuzz(self.metric)
        cutoff = self.threshold * 100.0

        def _matrix(u_p: Sequence[Any], u_g: Sequence[Any]):
            import numpy as np

            out = np.zeros((len(u_p), len(u_g)), dtype=np.float64)

            def grouped(vals: Sequence[Any]) -> dict[tuple[str, ...], list[tuple[int, str]]]:
                by_key: dict[tuple[str, ...], list[tuple[int, str]]] = collections.defaultdict(list)
                for idx, v in enumerate(vals):
                    norm = matchers.fuzzy_eligible(v, text_only=self.text_only, min_length=self.min_length)
                    if norm is None:
                        continue
                    key = matchers.digit_runs(norm) if self.same_digits else ()
                    by_key[key].append((idx, norm))
                return by_key

            pg, gg = grouped(u_p), grouped(u_g)
            for key in set(pg) & set(gg):
                pi, ps = [i for i, _ in pg[key]], [s for _, s in pg[key]]
                gj, gs = [j for j, _ in gg[key]], [s for _, s in gg[key]]
                scores = np.asarray(process.cdist(ps, gs, scorer=fn, score_cutoff=cutoff, dtype=np.float64))
                out[np.ix_(pi, gj)] = (scores >= cutoff).astype(np.float64)
            return out

        return pairing.pair_pipeline(pairing.add(pairing.exact_weights, pairing.column_sim(_matrix, skip_exact=True)))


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
   - Cosmetic differences: formatting, punctuation, whitespace, capitalisation, equivalent notation (such as \
LaTeX `\\tanh^{-1} \\frac{1}{2}` == `\\tanh^{-1}\\left(\\frac12\\right)`), or equivalent dates/times \
(`Monday, January 12, 2026` == `2026-01-12`, `15/11/50` == `15/11/1950`).
   - Standard abbreviations, expansions, or unit spellings (`Lethbridge, AB` == `Lethbridge, Alberta`; \
`IBM` == `International Business Machines`).
   - Benign 1-character OCR noise in long prose that does not alter meaning, a proper name, a number, or a code.
   - An accurate translation of `gold` into another language, ONLY when `description` does not specify a language.
   - For a field asking for a final answer or value (whose `description` does not ask for derivation or \
working), match when the final answer is identical even if one side also includes intermediate steps.
3. Different factual content -> `match: false`:
   - Any different number, sign, unit, date, time, entity, or name initial.
   - Any difference in an identifier or code, including a changed character or a dropped/added prefix or \
suffix (VIN, patent number, GSTIN, invoice/account/part code).
   - Garbled OCR that corrupts words or tokens (`GOA PIST` != `GOA PIKT`).
4. Dropped or added qualifiers/scope -> `match: false`:
   - Omitting or adding a meaningful qualifier, dosage, grade level, constraint, or review note is ALWAYS \
`match: false`. Unless Rule 2 applies, never return `match: true` if your own reason notes that a meaningful \
detail was omitted or added.
   - A field described as a "summary" may shorten wording, but must never drop a factual constraint (such as \
a timeframe, scope, dosage, or condition).
   - Restating or clarifying the same point in prose is `match: true`, while adding new substantive facts, \
claims, or scope that `gold` did not state is `match: false` (especially on short atomic fields such as \
status, outcome, label, or name).
   - For multi-step fields whose `description` asks for detailed, step-wise, or verbatim criteria, require \
every substantive step and result/mark allocation to be present, while allowing paraphrased wording or \
equivalent notation.

Worked examples:
- gold="Lethbridge, Alberta", pred="Lethbridge, AB" -> match=true ("standard province abbreviation")
- gold="Monday, January 12, 2026", pred="2026-01-12" -> match=true ("same calendar date")
- gold="Đã thanh toán", pred="Paid", description="" -> match=true ("accurate translation, no language rule")
- gold="Đã thanh toán", pred="Paid", description="Keep original Vietnamese text" -> match=false ("violates description language rule")
- gold="2 + 2 = 4", pred="4", description="Final answer" -> match=true ("same final answer; working not required")
- gold="GRADE XI MATHEMATICS", pred="MATHEMATICS" -> match=false ("drops Grade XI qualifier")
- gold="Upheld", pred="Grievance upheld; dismissal vacated as void ab initio", description="Outcome" -> match=false ("adds substantive claims to atomic field")
- gold="F-1079", pred="1079" -> match=false ("drops identifier prefix")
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


@functools.cache
def _cached_openai_client(base_url: str, key: str):
    import openai

    return openai.OpenAI(api_key=key, base_url=base_url, max_retries=0)


def _openai_client(base_url: str):
    try:
        import openai  # noqa: F401
    except ImportError:
        raise ImportError(
            "LLMMatching requires the `openai` package; install it with "
            "`pip install 'omni-extract-bench[harness]'` or `pip install openai`"
        ) from None
    return _cached_openai_client(base_url, _api_key(base_url))


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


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
    if _is_num(upstream) and (is_byok or not raw_cost):
        raw_cost = upstream
        source = "openrouter_byok"
    extra = {k: int(v) for k, v in (("tokens_in", t_in), ("tokens_out", t_out)) if _is_int(v)}
    return adapter.Cost.reported(raw_cost, source, **extra)


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return s


def _parse_verdicts_json(text: str, count: int) -> list[dict[str, Any]]:
    data_obj = json.loads(_strip_code_fence(text))
    if not isinstance(data_obj, dict) or not isinstance(data_obj.get("verdicts"), list):
        raise ValueError("LLM judge response missing 'verdicts' list")
    by_id: dict[int, dict[str, Any]] = {}
    for item in data_obj["verdicts"]:
        if not isinstance(item, dict):
            raise ValueError(f"verdict entry must be an object, got {item!r}")
        idx, ok, reason = item.get("id"), item.get("match"), item.get("reason", "")
        if not _is_int(idx) or not 0 <= idx < count:
            raise ValueError(f"invalid verdict id {idx!r} for batch of {count}")
        if idx in by_id:
            raise ValueError(f"LLM judge returned duplicate verdict id {idx}")
        if not isinstance(ok, bool):
            raise ValueError(f"verdict {idx} 'match' must be a boolean, got {ok!r}")
        by_id[idx] = {"match": ok, "reason": str(reason).strip() if reason else ""}
    missing = [i for i in range(count) if i not in by_id]
    if missing:
        raise ValueError(f"LLM judge omitted verdict ids {missing[:5]}")
    return [by_id[i] for i in range(count)]


def _raise_api_error(exc: Exception) -> None:
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    body_str = body if isinstance(body, str) else (json.dumps(body) if body is not None else None)
    if status is None and isinstance(exc, TimeoutError):
        raise errors.SystemFailed(str(exc), status=408) from exc
    if status is None and isinstance(exc, OSError):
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
        import openai

        client = _openai_client(self.base_url)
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
        if "openrouter.ai" in self.base_url:
            extra_body: dict[str, Any] = {"usage": {"include": True}}
            if self.reasoning_effort:
                extra_body["reasoning"] = {"effort": self.reasoning_effort}
            req["extra_body"] = extra_body
        try:
            resp = client.chat.completions.create(**req)
        except (openai.APIError, TimeoutError, OSError) as exc:
            _raise_api_error(exc)
        cost = _usage_cost(resp, self.base_url)
        with adapter.reading("LLM judge response"):
            content = resp.choices[0].message.content if resp.choices else None
        if not content:
            raise errors.SystemFailed("LLM judge returned empty content", status=502, cost=cost)
        try:
            verdicts = _parse_verdicts_json(content, len(items))
        except ValueError as exc:
            raise errors.SystemFailed(str(exc), status=502, cost=cost) from exc
        return adapter.Call(raw=verdicts, cost=cost)


_EMBED_MAX_CHARS = 4000
_EMBED_BATCH_ITEMS = 128
_EMBED_BATCH_CHARS = 100_000
_EMBED_TRUNCATE_CAPS = (_EMBED_MAX_CHARS, 1500, 500)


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
        import openai

        client = _openai_client(self.base_url)
        resp = None
        chunk: list[str] = []
        for idx, cap in enumerate(_EMBED_TRUNCATE_CAPS):
            chunk = [(s[:cap] if (s := t.strip()) else " ") for t in texts]
            try:
                resp = client.embeddings.create(model=self.model, input=chunk, timeout=timeout)
                break
            except (openai.APIError, TimeoutError, OSError) as exc:
                # Note: dense CJK/LaTeX/symbol rows can exceed 8,192 tokens even below 4,000 chars; shrink and retry.
                if getattr(exc, "status_code", None) == 400 and idx + 1 < len(_EMBED_TRUNCATE_CAPS):
                    continue
                _raise_api_error(exc)
        assert resp is not None
        cost = _usage_cost(resp, self.base_url)
        with adapter.reading("embedder response"):
            ordered = sorted(resp.data, key=lambda d: d.index)
            vecs = [list(d.embedding) for d in ordered]
        if len(vecs) != len(chunk):
            raise errors.SystemFailed(f"embedder returned {len(vecs)} vectors for {len(chunk)} inputs",
                                      status=502, cost=cost)
        return adapter.Call(raw=vecs, cost=cost)


def _cost_from_record(rec: dict[str, Any]) -> adapter.Cost:
    c = rec.get("cost") or {}
    return adapter.Cost(
        usd=c.get("usd") if _is_num(c.get("usd")) else None,
        source=c.get("source"),
        tokens_in=c.get("tokens_in") if _is_int(c.get("tokens_in")) else None,
        tokens_out=c.get("tokens_out") if _is_int(c.get("tokens_out")) else None,
    )


def _cost_fields(judge_costs: Sequence[adapter.Cost], embed_costs: Sequence[adapter.Cost]) -> dict[str, Any]:
    jt = adapter.Cost.total(judge_costs)
    et = adapter.Cost.total(embed_costs)
    j_usd = 0.0 if not judge_costs else (jt.usd if all(c.usd is not None for c in judge_costs) else None)
    e_usd = 0.0 if not embed_costs else (et.usd if all(c.usd is not None for c in embed_costs) else None)
    return {
        "judge_usd": j_usd,
        "judge_tokens_in": jt.tokens_in or 0,
        "judge_tokens_out": jt.tokens_out or 0,
        "judge_calls": len(judge_costs),
        "embed_usd": e_usd,
        "embed_tokens_in": et.tokens_in or 0,
        "embed_calls": len(embed_costs),
    }


def _ask_judge(judge_adapter: adapter.Adapter, timeout: float,
               costs: list[adapter.Cost]) -> matchers.Matcher:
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
            if p.descriptions:
                entry["description"] = " > ".join(p.descriptions)
            items.append(entry)
        rec = scorer.ask(judge_adapter, items, timeout=timeout)
        costs.append(_cost_from_record(rec))
        out = rec["output"]
        if (not isinstance(out, list) or len(out) != len(pairs)
                or not all(isinstance(x, dict) and isinstance(x.get("match"), bool) for x in out)):
            raise errors.Unscored(f"judge {judge_adapter.name} returned malformed output for batch of {len(pairs)}")
        return [matchers.Decision(x["match"], str(x.get("reason") or "")) for x in out]

    return _run_batch


def _embed_chunks(texts: Sequence[str], max_items: int = _EMBED_BATCH_ITEMS,
                  max_chars: int = _EMBED_BATCH_CHARS) -> list[list[str]]:
    """Splits `texts` into batches bounded by both item count and total characters (preventing 300k-token
    batch HTTP 400s when many long rows are embedded together)."""
    chunks: list[list[str]] = []
    cur: list[str] = []
    chars = 0
    for t in texts:
        n = min(len(t), _EMBED_MAX_CHARS) or 1
        if cur and (len(cur) >= max_items or chars + n > max_chars):
            chunks.append(cur)
            cur, chars = [], 0
        cur.append(t)
        chars += n
    if cur:
        chunks.append(cur)
    return chunks


def _ask_embedder(embed_adapter: RowEmbedder, timeout: float,
                  costs: list[adapter.Cost], batch_size: int = _EMBED_BATCH_ITEMS):
    def _embed(texts: Sequence[str]):
        import numpy as np

        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        fetched: list[Any] = []
        for chunk in _embed_chunks(texts, max_items=batch_size):
            rec = scorer.ask(embed_adapter, chunk, timeout=timeout)
            costs.append(_cost_from_record(rec))
            fetched.extend(np.asarray(v, dtype=np.float32) for v in rec["output"])
        return np.vstack(fetched)

    return _embed


_SELECTOR_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "selected": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "cid": {"type": ["integer", "null"]},
                    "second_cid": {"type": ["integer", "null"]},
                    "reason": {"type": "string"},
                },
                "required": ["id", "cid", "second_cid", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["selected"],
    "additionalProperties": False,
}


def _selector_prompt(rubric: str) -> str:
    return (
        "You are aligning extracted rows against ground truth candidate rows from the same document.\n"
        "For each item, compare `pred_row` against the numbered `candidates` and choose which candidate "
        "would earn the most matching fields under the grading rubric below (breaking ties by the same "
        "underlying entity or record).\n\n"
        "Rules:\n"
        "- Return `cid`: the integer `cid` of the best matching candidate, or `null` if no candidate "
        "shares any meaningful matching field with `pred_row` under the rubric.\n"
        "- Optionally return `second_cid`: a distinct runner-up `cid` ONLY if it is also a plausible match, "
        "otherwise `null`.\n"
        "- Contrast the candidates directly: small differences in IDs, numbers, dates, qualifiers, or "
        "language rules in the rubric decide which candidate matches best.\n"
        "- Keep `reason` concise (3 to 10 words).\n\n"
        "Grading rubric:\n"
        f"{rubric}"
    )


def _parse_selector_json(text: str, cand_counts: Sequence[int]) -> list[dict[str, Any]]:
    data_obj = json.loads(_strip_code_fence(text))
    if not isinstance(data_obj, dict) or not isinstance(data_obj.get("selected"), list):
        raise ValueError("row selector response missing 'selected' list")
    by_id: dict[int, dict[str, Any]] = {}
    for item in data_obj["selected"]:
        if not isinstance(item, dict):
            raise ValueError(f"selector entry must be an object, got {item!r}")
        idx = item.get("id")
        if not _is_int(idx) or not 0 <= idx < len(cand_counts):
            raise ValueError(f"invalid selector id {idx!r} for batch of {len(cand_counts)}")
        if idx in by_id:
            raise ValueError(f"row selector returned duplicate id {idx}")
        limit = cand_counts[idx]
        cid, second = item.get("cid"), item.get("second_cid")
        if cid is not None and (not _is_int(cid) or not 0 <= cid < limit):
            raise ValueError(f"selector item {idx} returned invalid cid {cid!r} for {limit} candidates")
        if second is not None and (not _is_int(second) or not 0 <= second < limit):
            raise ValueError(f"selector item {idx} returned invalid second_cid {second!r} for {limit} candidates")
        if second is not None and second == cid:
            second = None
        by_id[idx] = {"cid": cid, "second_cid": second, "reason": str(item.get("reason") or "").strip()}
    missing = [i for i in range(len(cand_counts)) if i not in by_id]
    if missing:
        raise ValueError(f"row selector omitted ids {missing[:5]}")
    return [by_id[i] for i in range(len(cand_counts))]


@dataclasses.dataclass(frozen=True)
class RowSelector(adapter.Adapter[Sequence[dict[str, Any]]]):
    """ComEM-style listwise row selector informed by the user's leaf `rubric`, called via `scorer.ask`."""

    name: ClassVar[str] = "row_selector"
    keys: ClassVar[tuple[str, ...]] = ("OPENROUTER_API_KEY",)
    backoff: ClassVar[tuple[float, ...]] = (2.0, 5.0, 15.0)

    model: str = DEFAULT_LLM_MODEL
    rubric: str = DEFAULT_RUBRIC
    base_url: str = DEFAULT_LLM_BASE_URL
    reasoning_effort: str | None = "low"

    def missing_keys(self) -> list[str]:
        return [] if os.environ.get("OPENAI_API_KEY") else super().missing_keys()

    def call(self, items: Sequence[dict[str, Any]], *, timeout: float) -> adapter.Call:
        import openai

        client = _openai_client(self.base_url)
        req: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _selector_prompt(self.rubric)},
                {"role": "user", "content": json.dumps(list(items), ensure_ascii=False)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "row_selection", "strict": True, "schema": _SELECTOR_RESPONSE_SCHEMA},
            },
            "timeout": timeout,
        }
        if "openrouter.ai" in self.base_url:
            extra_body: dict[str, Any] = {"usage": {"include": True}}
            if self.reasoning_effort:
                extra_body["reasoning"] = {"effort": self.reasoning_effort}
            req["extra_body"] = extra_body
        try:
            resp = client.chat.completions.create(**req)
        except (openai.APIError, TimeoutError, OSError) as exc:
            _raise_api_error(exc)
        cost = _usage_cost(resp, self.base_url)
        with adapter.reading("row selector response"):
            content = resp.choices[0].message.content if resp.choices else None
        if not content:
            raise errors.SystemFailed("row selector returned empty content", status=502, cost=cost)
        try:
            selected = _parse_selector_json(content, [len(it["candidates"]) for it in items])
        except ValueError as exc:
            raise errors.SystemFailed(str(exc), status=502, cost=cost) from exc
        return adapter.Call(raw=selected, cost=cost)


def _runner_up(W, idx: int, exclude: int) -> float:
    s, e = W.indptr[idx], W.indptr[idx + 1]
    if s == e:
        return 0.0
    cols = W.indices[s:e]
    vals = W.data[s:e]
    other = vals[cols != exclude]
    return float(other.max()) if len(other) else 0.0


def _comem_select_pairer(
    embed_fn,
    selector_adapter: RowSelector,
    *,
    top_k: int,
    embed_threshold: float,
    select_k: int,
    select_margin: float,
    select_batch_size: int,
    batch_workers: int,
    timeout: float,
    judge_costs: list[adapter.Cost],
    schema_nodes: dict[documents.Address, dict[str, Any]],
) -> pairing.Pairer:
    """Selective ComEM pairer: locks mutually confident `exact + embed` pairs, then asks `RowSelector`
    (with the user's `rubric` and column descriptions) to pick from top-`select_k` candidates ONLY for
    unmatched or low-margin rows, resolving collisions with exact integer Hungarian."""
    ser = lambda r: pairing.serialize_row(r, max_chars=_EMBED_MAX_CHARS)

    def _ask_chunk(chunk: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        rec = scorer.ask(selector_adapter, list(chunk), timeout=timeout)
        judge_costs.append(_cost_from_record(rec))
        return rec["output"]

    def _pair(pred: dict[Any, pairing.Row], gold: dict[Any, pairing.Row]) -> tuple[list[tuple[Any, Any]], list[int]]:
        import numpy as np
        import scipy.sparse as sp

        if not pred or not gold:
            return [], []
        peeled, rem_p, rem_g = pairing.peel_exact_rows(pred, gold)
        if not rem_p or not rem_g:
            return peeled, []

        pi = sorted(rem_p, key=lambda i: (rem_p[i].key, pairing.serialize_row(rem_p[i])))
        gi = sorted(rem_g, key=lambda j: (rem_g[j].key, pairing.serialize_row(rem_g[j])))
        p_rows = [rem_p[i] for i in pi]
        g_rows = [rem_g[j] for j in gi]
        n, m = len(p_rows), len(g_rows)
        inexact: list[int] = []

        W_exact = pairing.exact_weights(p_rows, g_rows, None, inexact)
        W_emb = pairing.top_k_embed(embed_fn, k=top_k, threshold=0.0, serialize=ser)(p_rows, g_rows, None, inexact)
        W_emb_cut = W_emb.copy()
        if embed_threshold > 0.0 and W_emb_cut.nnz:
            W_emb_cut.data[W_emb_cut.data < embed_threshold] = 0.0
            W_emb_cut.eliminate_zeros()
        W_fast = (W_exact + W_emb_cut).tocsr()
        W_cand = (W_exact + W_emb).tocsr()

        init_pairs, _, _ = matching.sparse_pairs(list(range(n)), list(range(m)), W_fast)
        Wc_fast = W_fast.tocsc()
        locked: list[tuple[int, int]] = []
        locked_p: set[int] = set()
        locked_g: set[int] = set()
        for i, j in init_pairs:
            w = float(W_fast[i, j])
            if (w - _runner_up(W_fast, i, j) > select_margin) and (w - _runner_up(Wc_fast, j, i) > select_margin):
                locked.append((i, j))
                locked_p.add(i)
                locked_g.add(j)

        free_p = [i for i in range(n) if i not in locked_p]
        free_g = [j for j in range(m) if j not in locked_g]
        locked_out = [(pi[i], gi[j]) for i, j in locked]
        if not free_p or not free_g:
            return peeled + locked_out, inexact

        # Collect column descriptions once for this array so the selector sees field semantics too.
        col_descs: dict[str, str] = {}
        sample_row = p_rows[free_p[0]]
        if sample_row.address:
            for a in sorted(sample_row.named, key=documents.show):
                full = sample_row.address + a
                ds = documents.descriptions(full, schema_nodes)
                if ds:
                    col_descs[documents.show(a) if a else "<item>"] = " > ".join(ds)

        free_g_set = set(free_g)
        g_pos = {j: pos for pos, j in enumerate(free_g)}
        p_txt = {i: pairing.serialize_row(p_rows[i], max_chars=1500) for i in free_p}
        g_txt = {j: pairing.serialize_row(g_rows[j], max_chars=1500) for j in free_g}

        queries: list[dict[str, Any]] = []
        query_meta: list[tuple[int, list[int]]] = []  # (local free_p idx, [global gold j per cid])
        for fp_idx, i in enumerate(free_p):
            s, e = W_cand.indptr[i], W_cand.indptr[i + 1]
            scored = sorted(
                ((float(W_cand.data[k]), int(W_cand.indices[k])) for k in range(s, e)
                 if int(W_cand.indices[k]) in free_g_set),
                reverse=True,
            )
            cands = [j for _, j in scored[:select_k]]
            if len(free_g) <= select_k and len(cands) < len(free_g):
                seen_c = set(cands)
                cands.extend(j for j in free_g if j not in seen_c)
            if not cands:
                continue
            item: dict[str, Any] = {
                "id": 0,
                "pred_row": p_txt[i],
                "candidates": [{"cid": cid, "gold_row": g_txt[j]} for cid, j in enumerate(cands)],
            }
            if col_descs:
                item["field_descriptions"] = col_descs
            queries.append(item)
            query_meta.append((fp_idx, cands))

        if not queries:
            return peeled + locked_out, inexact

        chunks: list[list[dict[str, Any]]] = []
        for start in range(0, len(queries), select_batch_size):
            batch = []
            for local_id, q in enumerate(queries[start:start + select_batch_size]):
                batch.append({**q, "id": local_id})
            chunks.append(batch)

        if len(chunks) == 1 or batch_workers <= 1:
            results = [r for ch in chunks for r in _ask_chunk(ch)]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(batch_workers, len(chunks))) as pool:
                results = [r for res in pool.map(_ask_chunk, chunks) for r in res]

        rows_i: list[int] = []
        cols_j: list[int] = []
        vals_w: list[float] = []
        for (fp_idx, cands), res in zip(query_meta, results, strict=True):
            cid, second = res["cid"], res["second_cid"]
            if cid is not None:
                rows_i.append(fp_idx); cols_j.append(g_pos[cands[cid]]); vals_w.append(2.0)
            if second is not None:
                rows_i.append(fp_idx); cols_j.append(g_pos[cands[second]]); vals_w.append(1.0)

        W_sel = sp.csr_matrix((vals_w, (rows_i, cols_j)), shape=(len(free_p), len(free_g)), dtype=np.float64)
        sel_pairs, _, _ = matching.sparse_pairs([pi[i] for i in free_p], [gi[j] for j in free_g], W_sel)
        if len(free_g) > select_k:
            inexact.append(max(n, m))
        return peeled + locked_out + sel_pairs, inexact

    return _pair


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
      any unordered row where every leaf failed;
    - `align='select'` locks mutually confident `exact + embed` pairs and invokes a rubric-aware ComEM
      listwise selector (`RowSelector`) only on unmatched or low-margin rows; and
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
    select_k: int = 5
    select_margin: float = 0.25
    select_batch_size: int = 8
    leaf_batch_size: int = 20
    batch_workers: int = 4
    reasoning_effort: str | None = "low"
    timeout: float = 120.0
    judge: adapter.Adapter | None = None

    def __post_init__(self) -> None:
        if self.align not in ("embed", "select", "exact"):
            raise ValueError(f"align must be 'embed', 'select', or 'exact', got {self.align!r}")
        if self.align != "exact" and not self.embed_model:
            raise ValueError(f"align={self.align!r} requires embed_model; pass embed_model or use align='exact'")
        if self.top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {self.top_k!r}")
        if self.select_k < 1:
            raise ValueError(f"select_k must be at least 1, got {self.select_k!r}")
        if self.select_margin < 0.0:
            raise ValueError(f"select_margin must be non-negative, got {self.select_margin!r}")
        if self.select_batch_size < 1:
            raise ValueError(f"select_batch_size must be at least 1, got {self.select_batch_size!r}")
        if not 0.0 <= self.embed_threshold <= 1.0:
            raise ValueError(f"embed_threshold must be in [0, 1], got {self.embed_threshold!r}")
        if self.leaf_batch_size < 1:
            raise ValueError(f"leaf_batch_size must be at least 1, got {self.leaf_batch_size!r}")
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

    def selector_adapter(self) -> RowSelector:
        """The ComEM listwise selector adapter used by `align='select'`, sharing the user's `rubric`."""
        return RowSelector(
            model=self.model,
            rubric=self.rubric,
            base_url=self.base_url,
            reasoning_effort=self.reasoning_effort,
        )

    def embedder_adapter(self) -> RowEmbedder:
        assert self.embed_model is not None
        return RowEmbedder(model=self.embed_model, base_url=self.base_url)

    def _check_keys(self) -> None:
        missing = list(self.judge_adapter().missing_keys())
        if self.align != "exact":
            missing += [k for k in self.embedder_adapter().missing_keys() if k not in missing]
        if self.align == "select":
            missing += [k for k in self.selector_adapter().missing_keys() if k not in missing]
        if missing:
            raise PermissionError(f"{self.name} requires {', '.join(missing)} in the environment")

    def matcher(self, *, _costs: list[adapter.Cost] | None = None) -> matchers.Matcher:
        costs = _costs if _costs is not None else []
        ask = _ask_judge(self.judge_adapter(), self.timeout, costs)
        return matchers.any_of(
            matchers.exact,
            matchers.dedup(matchers.batched(ask, self.leaf_batch_size, max_workers=self.batch_workers)),
        )

    def aligner(self, *, _costs: list[adapter.Cost] | None = None,
                _judge_costs: list[adapter.Cost] | None = None,
                _schema_nodes: dict[documents.Address, dict[str, Any]] | None = None) -> pairing.Pairer:
        if self.align == "exact":
            return pairing.pair_exact
        costs = _costs if _costs is not None else []
        embed_fn = _ask_embedder(self.embedder_adapter(), self.timeout, costs)
        if self.align == "select":
            j_costs = _judge_costs if _judge_costs is not None else []
            return _comem_select_pairer(
                embed_fn,
                self.selector_adapter(),
                top_k=self.top_k,
                embed_threshold=self.embed_threshold,
                select_k=self.select_k,
                select_margin=self.select_margin,
                select_batch_size=self.select_batch_size,
                batch_workers=self.batch_workers,
                timeout=self.timeout,
                judge_costs=j_costs,
                schema_nodes=_schema_nodes or {},
            )
        hybrid = pairing.add(
            pairing.exact_weights,
            pairing.top_k_embed(
                embed_fn,
                k=self.top_k,
                threshold=self.embed_threshold,
                serialize=lambda r: pairing.serialize_row(r, max_chars=_EMBED_MAX_CHARS),
            ),
        )
        return pairing.pair_pipeline(hybrid)

    def score_document(self, pred: dict[str, Any] | None, gold_doc: dict[str, Any], schema: dict[str, Any],
                       *, order_matters: bool | Iterable[str] = (), verdicts: bool = False) -> dict[str, Any]:
        self._check_keys()
        judge_costs: list[adapter.Cost] = []
        embed_costs: list[adapter.Cost] = []
        schema_nodes = (documents.schema_map(documents.resolve_refs(schema))
                        if self.align == "select" and isinstance(schema, dict) else {})
        got = compare.score(
            pred, gold_doc, schema, order_matters=order_matters, verdicts=verdicts,
            matcher=self.matcher(_costs=judge_costs),
            aligner=self.aligner(_costs=embed_costs, _judge_costs=judge_costs, _schema_nodes=schema_nodes),
        )
        return {**got, **_cost_fields(judge_costs, embed_costs)}

    def score_failure(self, gold: Gold) -> scorer.Score:
        got = compare.score(None, gold.extraction, gold.schema, verdicts=True)
        verdicts = [v._asdict() for v in got.pop("verdicts")]
        return scorer.Score({**got, **_cost_fields([], [])}, verdicts)

    def summarize(self, lines: Sequence[scorer.Line]) -> scorer.Summary:
        base = super().summarize(lines)

        def total_usd(key: str, calls_key: str) -> float | None:
            active = [x for x in lines if int(x.get(calls_key) or 0) > 0]
            if not active:
                return 0.0
            if any(not _is_num(x.get(key)) for x in active):
                return None
            return round(sum(float(x[key]) for x in active), 6)

        return {
            **base,
            "judge_usd": total_usd("judge_usd", "judge_calls"),
            "judge_tokens_in": sum(int(x.get("judge_tokens_in") or 0) for x in lines),
            "judge_tokens_out": sum(int(x.get("judge_tokens_out") or 0) for x in lines),
            "judge_calls": sum(int(x.get("judge_calls") or 0) for x in lines),
            "embed_usd": total_usd("embed_usd", "embed_calls"),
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
