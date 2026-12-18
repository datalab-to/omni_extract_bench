"""Field matching over a dataset:

- `FieldMatching`: the scorer a run is graded with, scoring each document with `compare.score`;
- `gold` and `check`: each document's gold, read and checked; and
- `summarize` and `metrics`: a whole scores.jsonl, or a set of lines, as one summary.

It is the one module of the package that imports omni-bench-core; the rest is the comparison, on its
own."""
from __future__ import annotations

import collections
import dataclasses
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from omni_bench_core import errors, scorer

from ... import data
from . import compare, matchers, pairing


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
    rtol: float = 0.0

    def __call__(self, u_p: Sequence[Any], u_g: Sequence[Any]):
        import numpy as np

        n, m = len(u_p), len(u_g)
        out = np.zeros((n, m), dtype=np.float64)
        p_idx = [i for i, v in enumerate(u_p) if not self.text_only or matchers.is_text(v)]
        g_idx = [j for j, v in enumerate(u_g) if not self.text_only or matchers.is_text(v)]
        if p_idx and g_idx:
            ps = [matchers._default_norm(u_p[i]) for i in p_idx]
            gs = [matchers._default_norm(u_g[j]) for j in g_idx]
            fn, process = _rapidfuzz_scorer(self.metric)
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

    By default (`text_only=True`), numbers, dates, times, and digit-only identifiers stay exact so dates
    and amounts never false-match by edit distance. Set `rtol > 0` to also allow relative numeric
    tolerance, and `align='exact'` to keep canonical row alignment while using fuzzy leaf scoring."""

    name: ClassVar[str] = "fuzzy_matching"
    threshold: float = 0.85
    metric: str = "ratio"
    align: str = "fuzzy"
    text_only: bool = True
    rtol: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold!r}")
        if self.metric not in FUZZY_METRICS:
            raise ValueError(f"metric must be one of {FUZZY_METRICS}, got {self.metric!r}")
        if self.align not in ("fuzzy", "exact"):
            raise ValueError(f"align must be 'fuzzy' or 'exact', got {self.align!r}")
        if self.rtol < 0.0:
            raise ValueError(f"rtol must be non-negative, got {self.rtol!r}")
        # Validate optional dependency eagerly before launching workers.
        _rapidfuzz_scorer(self.metric)

    def matcher(self) -> matchers.Matcher:
        """The composed binary leaf matcher for this configuration."""
        parts: list[matchers.Matcher] = [matchers.exact]
        if self.rtol > 0.0:
            parts.append(matchers.numeric(rtol=self.rtol))
        parts.append(matchers.fuzzy(self.threshold, score_fn=_RapidFuzzPair(self.metric), text_only=self.text_only))
        return matchers.any_of(*parts)

    def aligner(self) -> pairing.Pairer:
        """The row aligner for this configuration."""
        if self.align == "exact":
            return pairing.pair_exact
        mat = _FuzzyColumnMatrix(self.metric, self.threshold, self.text_only, self.rtol)
        col = pairing.column_sim(mat, threshold=self.threshold, exact_shortcut=True)
        return pairing.pair_pipeline(pairing.union(pairing.exact_weights, col), min_weight=self.threshold)

    def score(self, pred: dict[str, Any], gold: Gold) -> scorer.Score:
        got = compare.score(pred, gold.extraction, gold.schema, verdicts=True,
                            matcher=self.matcher(), aligner=self.aligner())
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
