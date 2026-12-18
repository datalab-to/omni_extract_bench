"""Leaf matchers: binary predicates over batches of aligned `(pred, gold)` value pairs.

A matcher is a callable `Sequence[LeafPair] -> Sequence[bool | Decision]`. Every decision is binary so the
six score buckets stay exact integers; `Decision(ok, note)` optionally attaches a reason for `Verdict.note`.
Batching lets fuzzy matchers vectorise and LLM judges batch and run concurrently.

Combinators:
- `any_of(*ms)`: short-circuit OR (accept fast, escalate misses);
- `dedup(m)`: collapse identical `(field, pred, gold)` pairs before calling `m`; and
- `batched(m, batch_size, max_workers=1)`: chunk a batch and optionally evaluate chunks concurrently."""
from __future__ import annotations

import concurrent.futures
import difflib
import re
from collections.abc import Callable, Hashable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from . import documents, recognise, values
from .documents import Address

EMPTY_SCHEMA: Mapping[str, Any] = MappingProxyType({})
_NUM_RUN = re.compile(r"\d+(?:\.\d+)?")


class LeafPair(NamedTuple):
    """One aligned pair of scalar values, with the address, schema node, and ancestor-to-leaf descriptions."""

    address: Address
    pred: Any
    gold: Any
    schema: Mapping[str, Any] = EMPTY_SCHEMA
    descriptions: tuple[str, ...] = ()


class Decision(NamedTuple):
    """One binary leaf judgement, with an optional note recorded on `Verdict.note`."""

    ok: bool
    note: str = ""

    def __bool__(self) -> bool:
        return self.ok


Matcher = Callable[[Sequence[LeafPair]], Sequence[bool | np.bool_ | Decision]]


def decide(raw: bool | np.bool_ | Decision) -> Decision:
    """Coerces a matcher output to a `Decision`, refusing non-boolean scores so partial credit can't sneak in."""
    if isinstance(raw, Decision):
        if isinstance(raw.ok, np.bool_):
            return Decision(bool(raw.ok), raw.note)
        if not isinstance(raw.ok, bool):
            raise TypeError(f"Decision.ok must be a bool, got {type(raw.ok).__name__} ({raw.ok!r})")
        return raw
    if isinstance(raw, (bool, np.bool_)):
        return Decision(bool(raw))
    raise TypeError(
        f"leaf matcher must return bool or Decision, got {type(raw).__name__} ({raw!r}); "
        "snap continuous similarity scores to a boolean threshold"
    )


def run(matcher: Matcher, pairs: Sequence[LeafPair]) -> list[Decision]:
    """Evaluates `matcher` on `pairs`, validating that it returns one binary decision per pair."""
    if not pairs:
        return []
    got = list(matcher(pairs))
    if len(got) != len(pairs):
        raise ValueError(
            f"leaf matcher returned {len(got)} decisions for {len(pairs)} pairs; "
            "a matcher must return one decision per input pair, in order"
        )
    return [decide(x) for x in got]


def exact(pairs: Sequence[LeafPair]) -> list[bool]:
    """Canonical equality via `values.canon_key`: the default field-matching rule.

    >>> exact([LeafPair((('k', 'a'),), '$1,200.00', 1200), LeafPair((('k', 'b'),), 'cat', 'dog')])
    [True, False]
    """
    return [values.canon_key(p.pred) == values.canon_key(p.gold) for p in pairs]


def digit_runs(s: str) -> tuple[str, ...]:
    """Every numeric run in `s`, with leading integer zeros and trailing fractional zeros folded so
    `19° 03.485' S` matches `19° 3.485' S` while `0.05` stays distinct from `0.5` and `1200 °C` from `1100 °C`."""
    out: list[str] = []
    for raw in _NUM_RUN.findall(s):
        whole, dot, frac = raw.partition(".")
        whole = whole.lstrip("0") or "0"
        if dot:
            frac = frac.rstrip("0")
            out.append(f"{whole}.{frac}" if frac else whole)
        else:
            out.append(whole)
    return tuple(out)


def is_text(v: Any) -> bool:
    """True when `v` is free-form text safe to fuzzy-match by string similarity.

    Excludes non-strings, strings with no letters, recognised numbers/dates/times, and single-token
    alphanumeric codes (no whitespace, mixing letters and digits, such as VINs, patent numbers, GSTINs,
    invoice IDs, or part codes)."""
    if not isinstance(v, str) or not any(c.isalpha() for c in v):
        return False
    stripped = v.strip()
    if any(c.isdigit() for c in stripped) and not any(c.isspace() for c in stripped):
        return False
    return recognise._asdecimal(v) is None and not recognise._asdate(v) and not recognise._astime(v)


def normalize_text(v: Any) -> str:
    """Lowercased, whitespace-collapsed string form used by fuzzy similarity."""
    return " ".join(str(v).strip().lower().split())


def fuzzy_eligible(v: Any, *, text_only: bool, min_length: int) -> str | None:
    """Normalised text if `v` passes the fuzzy guards, else None."""
    if text_only and not is_text(v):
        return None
    norm = normalize_text(v)
    return None if (min_length and len(norm) < min_length) else norm


def _default_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def fuzzy(threshold: float = 0.85, *,
          score_fn: Callable[[str, str], float] | None = None,
          text_only: bool = False,
          same_digits: bool = False,
          min_length: int = 0) -> Matcher:
    """String similarity snapped to binary at `threshold` in `[0, 1]`.

    Defaults to stdlib `difflib.SequenceMatcher.ratio`; pass a `score_fn` (such as RapidFuzz) for speed
    and consistency. Precision guards: `text_only` excludes numbers/dates/times/alphanumeric codes,
    `same_digits` requires equal `digit_runs`, and `min_length` keeps short strings exact.

    >>> m = fuzzy(0.8)
    >>> [bool(d) for d in m([LeafPair((('k', 'n'),), 'Acme Corp', 'Acme Corps'),
    ...                      LeafPair((('k', 'n'),), 'Acme', 'Beta')])]
    [True, False]
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
    if min_length < 0:
        raise ValueError(f"min_length must be non-negative, got {min_length!r}")
    sim = score_fn or _default_sim

    def _match(pairs: Sequence[LeafPair]) -> list[Decision]:
        out: list[Decision] = []
        for p in pairs:
            a = fuzzy_eligible(p.pred, text_only=text_only, min_length=min_length)
            b = fuzzy_eligible(p.gold, text_only=text_only, min_length=min_length)
            if a is None or b is None or (same_digits and digit_runs(a) != digit_runs(b)):
                out.append(Decision(False))
                continue
            s = float(sim(a, b))
            out.append(Decision(s >= threshold, f"sim={s:.3f}"))
        return out

    return _match


def any_of(*matchers: Matcher) -> Matcher:
    """Short-circuit OR over matchers: runs each matcher only on pairs the earlier matchers rejected.

    >>> m = any_of(exact, fuzzy(0.8))
    >>> [bool(d) for d in m([LeafPair((('k', 'x'),), '10', 10),
    ...                      LeafPair((('k', 'n'),), 'Acme Corp', 'Acme Corps')])]
    [True, True]
    """
    if not matchers:
        raise ValueError("any_of requires at least one matcher")

    def _match(pairs: Sequence[LeafPair]) -> list[Decision]:
        if not pairs:
            return []
        out: list[Decision] = [Decision(False)] * len(pairs)
        todo = list(range(len(pairs)))
        for m in matchers:
            if not todo:
                break
            res = run(m, [pairs[i] for i in todo])
            nxt: list[int] = []
            for idx, dec in zip(todo, res, strict=True):
                out[idx] = dec
                if not dec.ok:
                    nxt.append(idx)
            todo = nxt
        return out

    return _match


def _freeze(v: Any) -> Hashable:
    if isinstance(v, (str, int, float, bool, type(None))):
        return (type(v).__name__, v)
    try:
        hash(v)
        return (type(v).__name__, v)
    except TypeError:
        return (type(v).__name__, repr(v))


def _default_cache_key(p: LeafPair) -> Hashable:
    return (documents.node_key(p.address), _freeze(p.pred), _freeze(p.gold))


def dedup(matcher: Matcher, *, cache: dict[Hashable, Decision] | None = None,
          key: Callable[[LeafPair], Hashable] | None = None) -> Matcher:
    """Deduplicates identical pairs before calling `matcher`.

    Pass a shared `cache` dict to reuse decisions across calls (for example between candidate-edge scoring
    in `align='embed_leaf'` and final leaf scoring); with `cache=None`, deduplicates within one call."""
    key_fn = key or _default_cache_key

    def _match(pairs: Sequence[LeafPair]) -> list[Decision]:
        if not pairs:
            return []
        store = cache if cache is not None else {}
        keys = [key_fn(p) for p in pairs]
        miss_keys: list[Hashable] = []
        miss_pairs: list[LeafPair] = []
        seen: set[Hashable] = set()
        for k, p in zip(keys, pairs, strict=True):
            if k not in store and k not in seen:
                seen.add(k)
                miss_keys.append(k)
                miss_pairs.append(p)
        if miss_pairs:
            for k, dec in zip(miss_keys, run(matcher, miss_pairs), strict=True):
                store[k] = dec
        return [store[k] for k in keys]

    return _match


def batched(matcher: Matcher, batch_size: int, *, max_workers: int = 1) -> Matcher:
    """Chunks `pairs` into slices of `batch_size` and runs `matcher` sequentially (`max_workers=1`) or
    concurrently across a thread pool (`max_workers > 1`), preserving input order."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size!r}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be at least 1, got {max_workers!r}")

    def _match(pairs: Sequence[LeafPair]) -> list[Decision]:
        if not pairs:
            return []
        chunks = [pairs[s:s + batch_size] for s in range(0, len(pairs), batch_size)]
        if len(chunks) == 1 or max_workers <= 1:
            out: list[Decision] = []
            for chunk in chunks:
                out.extend(run(matcher, chunk))
            return out
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(chunks))) as pool:
            results = list(pool.map(lambda c: run(matcher, c), chunks))
        return [dec for res in results for dec in res]

    return _match
