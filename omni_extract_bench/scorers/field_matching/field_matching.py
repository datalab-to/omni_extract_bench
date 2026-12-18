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

DEFAULT_ROW_RUBRIC = """\
You are aligning extracted table rows against ground truth rows from the same document. For each item, \
decide whether `pred_row` and `gold_row` refer to the SAME underlying record, entity, line item, or entry \
in the source document.

Rules:
- Return `match: true` when both rows clearly represent the same underlying record (same person, company, \
line item, product, or event), even if some fields contain OCR typos, abbreviations, formatting differences, \
paraphrases, or one or two misread/omitted fields.
- Return `match: false` when they represent different records or entities (for example different names, \
different account/invoice/part numbers, or different items), even if they share boilerplate columns such as \
currency, country, status, or category.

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
        chunk = [t[:8000] if t else " " for t in texts]
        try:
            resp = client.embeddings.create(model=self.model, input=chunk, timeout=timeout)
        except (openai.APIError, TimeoutError, OSError) as exc:
            _raise_api_error(exc)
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


def _ask_embedder(embed_adapter: RowEmbedder, timeout: float,
                  costs: list[adapter.Cost], batch_size: int = 128):
    def _embed(texts: Sequence[str]):
        import numpy as np

        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        fetched: list[Any] = []
        for start in range(0, len(texts), batch_size):
            rec = scorer.ask(embed_adapter, list(texts[start:start + batch_size]), timeout=timeout)
            costs.append(_cost_from_record(rec))
            fetched.extend(np.asarray(v, dtype=np.float32) for v in rec["output"])
        return np.vstack(fetched)

    return _embed


def _leaf_edge_scorer(matcher: matchers.Matcher, schema_nodes: dict[documents.Address, dict[str, Any]]):
    """Option A: prices candidate `(i, j)` edges by exact + LLM matching leaf count, sharing `matcher`'s cache."""
    def _score(pred_rows: Sequence[pairing.Row], gold_rows: Sequence[pairing.Row],
               rs, cs) -> list[float]:
        leaf_pairs: list[matchers.LeafPair] = []
        edge_pos: list[int] = []
        counts = [0.0] * len(rs)
        scale = 1 + sum(pairing._leaf_count(r) for r in pred_rows)
        for k, (i, j) in enumerate(zip(rs.tolist(), cs.tolist(), strict=True)):
            pr, gr = pairing._raw(pred_rows[i]), pairing._raw(gold_rows[j])
            small, big = (pr, gr) if len(pr) <= len(gr) else (gr, pr)
            for a in small:
                if a not in big:
                    continue
                full = pred_rows[i].address + a
                nk = documents.node_key(full)
                leaf_pairs.append(matchers.LeafPair(
                    full, pr[a], gr[a],
                    schema_nodes.get(nk, matchers.EMPTY_SCHEMA),
                    documents.descriptions(full, schema_nodes),
                ))
                edge_pos.append(k)
            for path in set(pred_rows[i].arrays) & set(gold_rows[j].arrays):
                for _a, _b, mt, _sh in pairing._best_pairing(pred_rows[i].arrays[path], gold_rows[j].arrays[path], scale):
                    counts[k] += float(mt)
        if leaf_pairs:
            for k, dec in zip(edge_pos, matchers.run(matcher, leaf_pairs), strict=True):
                if dec.ok:
                    counts[k] += 1.0
        return counts

    return _score


def _row_edge_scorer(row_judge: adapter.Adapter, timeout: float, batch_size: int, batch_workers: int,
                     costs: list[adapter.Cost]):
    """Option B: asks a row-level LLM judge whether each candidate `(pred_row, gold_row)` is the same record."""
    def _ask_chunk(chunk: Sequence[tuple[str, str]]) -> list[bool]:
        items = [{"id": idx, "pred_row": p, "gold_row": g} for idx, (p, g) in enumerate(chunk)]
        rec = scorer.ask(row_judge, items, timeout=timeout)
        costs.append(_cost_from_record(rec))
        out = rec["output"]
        if (not isinstance(out, list) or len(out) != len(chunk)
                or not all(isinstance(x, dict) and isinstance(x.get("match"), bool) for x in out)):
            raise errors.Unscored(f"row judge {row_judge.name} returned malformed output for batch of {len(chunk)}")
        return [x["match"] for x in out]

    def _score(pred_rows: Sequence[pairing.Row], gold_rows: Sequence[pairing.Row],
               rs, cs) -> list[float]:
        p_txt = [pairing.serialize_row(r) for r in pred_rows]
        g_txt = [pairing.serialize_row(r) for r in gold_rows]
        uniq: list[tuple[str, str]] = []
        u_idx: dict[tuple[str, str], int] = {}
        edge_uid: list[int] = []
        for i, j in zip(rs.tolist(), cs.tolist(), strict=True):
            pair = (p_txt[i], g_txt[j])
            u = u_idx.get(pair)
            if u is None:
                u = u_idx[pair] = len(uniq)
                uniq.append(pair)
            edge_uid.append(u)
        chunks = [uniq[s:s + batch_size] for s in range(0, len(uniq), batch_size)]
        if len(chunks) == 1 or batch_workers <= 1:
            verdicts = [ok for ch in chunks for ok in _ask_chunk(ch)]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(batch_workers, len(chunks))) as pool:
                verdicts = [ok for res in pool.map(_ask_chunk, chunks) for ok in res]
        out_w: list[float] = []
        for (i, j), uid in zip(zip(rs.tolist(), cs.tolist(), strict=True), edge_uid, strict=True):
            if not verdicts[uid]:
                out_w.append(0.0)
                continue
            pn, gn = pred_rows[i].named, gold_rows[j].named
            exact_hits = sum(1 for a, v in pn.items() if gn.get(a) == v)
            out_w.append(1.0 + float(exact_hits))
        return out_w

    return _score


@dataclasses.dataclass(frozen=True)
class LLMMatching(FieldMatching):
    """Field matching with an LLM binary leaf judge (via `omni_bench_core.scorer.ask`) and a hybrid exact +
    dense-vector row aligner (`openai/text-embedding-3-small`).

    - Slot in any model and prompt via `model` and `rubric` (default: `DEFAULT_RUBRIC`, where each field's
      schema `description` is the source of truth), or pass a custom `adapter.Adapter` via `judge=...`;
    - Exact canonical matches (`values.canon_key`) short-circuit before calling the LLM;
    - Identical rows are peeled in `O(N + M)` before calling the embedder;
    - `align='embed'` (default): `exact_weights + top_k_embed` -> Hungarian -> LLM leaf judge;
    - `align='embed_leaf'`: `exact_weights + top_k_embed` -> `top_k(refine_k)` -> leaf LLM scores candidate
      edges (sharing a per-document cache with final leaf scoring) -> exact integer Hungarian;
    - `align='embed_row'`: `exact_weights + top_k_embed` -> `top_k(refine_k)` -> row LLM (`row_rubric`)
      decides same-row pairs -> exact integer Hungarian -> LLM leaf judge; and
    - `align='exact'`: canonical row alignment -> LLM leaf judge."""

    name: ClassVar[str] = "llm_matching"
    pool: ClassVar[str] = "thread"
    workers: ClassVar[int] = 16
    cache: ClassVar[bool] = True

    model: str = DEFAULT_LLM_MODEL
    rubric: str = DEFAULT_RUBRIC
    row_rubric: str = DEFAULT_ROW_RUBRIC
    base_url: str = DEFAULT_LLM_BASE_URL
    embed_model: str | None = DEFAULT_EMBED_MODEL
    align: str = "embed"
    top_k: int = 15
    refine_k: int = 3
    embed_threshold: float = 0.55
    leaf_batch_size: int = 20
    batch_workers: int = 4
    reasoning_effort: str | None = "low"
    timeout: float = 120.0
    judge: adapter.Adapter | None = None

    def __post_init__(self) -> None:
        if self.align not in ("embed", "embed_leaf", "embed_row", "exact"):
            raise ValueError(f"align must be 'embed', 'embed_leaf', 'embed_row', or 'exact', got {self.align!r}")
        if self.align != "exact" and not self.embed_model:
            raise ValueError(f"align={self.align!r} requires embed_model; pass embed_model or use align='exact'")
        if self.top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {self.top_k!r}")
        if self.refine_k < 1:
            raise ValueError(f"refine_k must be at least 1, got {self.refine_k!r}")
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

    def row_judge_adapter(self) -> adapter.Adapter:
        """The row-level judge adapter used by `align='embed_row'`."""
        return LLMJudge(
            model=self.model,
            rubric=self.row_rubric,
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
        if self.align == "embed_row":
            missing += [k for k in self.row_judge_adapter().missing_keys() if k not in missing]
        if missing:
            raise PermissionError(f"{self.name} requires {', '.join(missing)} in the environment")

    def matcher(self, *, _costs: list[adapter.Cost] | None = None,
                _cache: dict | None = None) -> matchers.Matcher:
        costs = _costs if _costs is not None else []
        ask = _ask_judge(self.judge_adapter(), self.timeout, costs)
        return matchers.any_of(
            matchers.exact,
            matchers.dedup(matchers.batched(ask, self.leaf_batch_size, max_workers=self.batch_workers), cache=_cache),
        )

    def aligner(self, *, _costs: list[adapter.Cost] | None = None,
                _judge_costs: list[adapter.Cost] | None = None,
                _cache: dict | None = None,
                _schema_nodes: dict[documents.Address, dict[str, Any]] | None = None) -> pairing.Pairer:
        if self.align == "exact":
            return pairing.pair_exact
        costs = _costs if _costs is not None else []
        embed_fn = _ask_embedder(self.embedder_adapter(), self.timeout, costs)
        hybrid = pairing.add(
            pairing.exact_weights,
            pairing.top_k_embed(embed_fn, k=self.top_k, threshold=self.embed_threshold),
        )
        if self.align == "embed":
            return pairing.pair_pipeline(hybrid)
        if self.align == "embed_leaf":
            m = self.matcher(_costs=_judge_costs, _cache=_cache)
            return pairing.pair_pipeline(
                hybrid,
                pairing.top_k(self.refine_k),
                pairing.score_edges(_leaf_edge_scorer(m, _schema_nodes or {})),
            )
        j_costs = _judge_costs if _judge_costs is not None else []
        return pairing.pair_pipeline(
            hybrid,
            pairing.top_k(self.refine_k),
            pairing.score_edges(_row_edge_scorer(
                self.row_judge_adapter(), self.timeout, self.leaf_batch_size, self.batch_workers, j_costs,
            )),
        )

    def score_document(self, pred: dict[str, Any] | None, gold_doc: dict[str, Any], schema: dict[str, Any],
                       *, order_matters: bool | Iterable[str] = (), verdicts: bool = False) -> dict[str, Any]:
        self._check_keys()
        judge_costs: list[adapter.Cost] = []
        embed_costs: list[adapter.Cost] = []
        doc_cache: dict = {}
        schema_nodes = (documents.schema_map(documents.resolve_refs(schema))
                        if self.align == "embed_leaf" and isinstance(schema, dict) else {})
        got = compare.score(
            pred, gold_doc, schema, order_matters=order_matters, verdicts=verdicts,
            matcher=self.matcher(_costs=judge_costs, _cache=doc_cache),
            aligner=self.aligner(_costs=embed_costs, _judge_costs=judge_costs,
                                 _cache=doc_cache, _schema_nodes=schema_nodes),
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
