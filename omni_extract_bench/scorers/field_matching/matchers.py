"""Leaf matchers: binary predicates over batches of aligned `(pred, gold)` value pairs, composed with boolean
combinators.

A matcher is a callable `Sequence[LeafPair] -> Sequence[bool | Decision]`. Every decision is binary so the
six score buckets stay exact integers; `Decision(ok, note)` optionally attaches a reason for `Verdict.note`.
Batching lets fuzzy matchers vectorise and LLM judges batch and run concurrently.

Combinators:
- `any_of(*ms)`: short-circuit OR (accept fast, escalate misses);
- `all_of(*ms)`: short-circuit AND (reject fast, escalate hits);
- `route(key_fn, table, default)`: partition a batch by type, path or schema `evaluation_config`;
- `dedup(m, cache=...)`: collapse identical pairs before calling `m` (thread-safe, optional shared cache); and
- `batched(m, batch_size, max_workers=1)`: chunk a batch and optionally evaluate chunks concurrently."""
from __future__ import annotations

import concurrent.futures
import dataclasses
import difflib
import re
import threading
from collections.abc import Callable, Hashable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from . import documents, recognise, values
from .documents import Address

EMPTY_SCHEMA: Mapping[str, Any] = MappingProxyType({})
_NUM_RUN = re.compile(r"\d+(?:\.\d+)?")


class LeafPair(NamedTuple):
    """One aligned pair of scalar values, with the address, schema node, and ancestor descriptions where they sit."""

    address: Address
    pred: Any
    gold: Any
    schema: Mapping[str, Any] = EMPTY_SCHEMA
    context: tuple[str, ...] = ()

    @property
    def description(self) -> str:
        """The field's schema description, or empty string if the schema has none."""
        d = self.schema.get("description")
        return d if isinstance(d, str) else ""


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


def _parse_number(v: Any) -> Decimal | None:
    if isinstance(v, bool) or v is None:
        return None
    d = recognise._asdecimal(v)
    if d is not None:
        return d
    body, sign = recognise._sign_normalize(str(v))
    body = body.replace(",", "").replace("$", "").replace("%", "").replace(" ", "")
    if not body or values._ZERO_PADDED.match(body):
        return None
    try:
        d = Decimal(("-" if sign < 0 else "") + body)
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    return d


@dataclasses.dataclass(frozen=True)
class _Numeric:
    rtol: float = 0.0
    atol: float = 0.0

    def __call__(self, pairs: Sequence[LeafPair]) -> list[Decision]:
        d_rtol, d_atol = Decimal(str(self.rtol)), Decimal(str(self.atol))
        out: list[Decision] = []
        for p in pairs:
            a, b = _parse_number(p.pred), _parse_number(p.gold)
            if a is None or b is None:
                out.append(Decision(False))
                continue
            diff = abs(a - b)
            ok = diff <= d_atol + d_rtol * abs(b)
            out.append(Decision(ok, f"diff={diff:g}" if diff else ""))
        return out


def numeric(*, rtol: float = 0.0, atol: float = 0.0) -> Matcher:
    """Binary numeric tolerance: matches when both sides parse as finite decimals (sharing `recognise` /
    `values` number conventions, so zero-padded IDs stay non-numeric) and `|pred - gold| <= atol + rtol * |gold|`.

    >>> m = numeric(rtol=0.01)
    >>> [bool(d) for d in m([LeafPair((('k', 'x'),), 100.5, 100), LeafPair((('k', 'x'),), 105, 100)])]
    [True, False]
    """
    if rtol < 0 or atol < 0:
        raise ValueError(f"rtol and atol must be non-negative, got rtol={rtol!r}, atol={atol!r}")
    return _Numeric(rtol=rtol, atol=atol)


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


def _default_norm(v: Any) -> str:
    return " ".join(str(v).strip().lower().split())


def _default_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


@dataclasses.dataclass(frozen=True)
class _Fuzzy:
    threshold: float = 0.85
    score_fn: Callable[[str, str], float] | None = None
    normalize: Callable[[Any], str] | None = None
    text_only: bool = False
    same_digits: bool = False
    min_length: int = 0

    def __call__(self, pairs: Sequence[LeafPair]) -> list[Decision]:
        sim = self.score_fn or _default_sim
        norm = self.normalize or _default_norm
        out: list[Decision] = []
        for p in pairs:
            if self.text_only and not (is_text(p.pred) and is_text(p.gold)):
                out.append(Decision(False))
                continue
            a, b = norm(p.pred), norm(p.gold)
            if self.min_length and min(len(a), len(b)) < self.min_length:
                out.append(Decision(False))
                continue
            if self.same_digits and digit_runs(a) != digit_runs(b):
                out.append(Decision(False))
                continue
            s = float(sim(a, b))
            out.append(Decision(s >= self.threshold, f"sim={s:.3f}"))
        return out


def fuzzy(threshold: float = 0.85, *,
          score_fn: Callable[[str, str], float] | None = None,
          normalize: Callable[[Any], str] | None = None,
          text_only: bool = False,
          same_digits: bool = False,
          min_length: int = 0) -> Matcher:
    """String similarity snapped to binary at `threshold` in `[0, 1]`.

    Defaults to stdlib `difflib.SequenceMatcher.ratio` over lowercased whitespace-collapsed text; pass
    a faster `score_fn` (for example `lambda a, b: rapidfuzz.fuzz.ratio(a, b) / 100.0`) for speed.

    Optional precision guards for structured extraction:
    - `text_only=True`: numbers, dates, times, and single-token alphanumeric codes return `False`;
    - `same_digits=True`: embedded numeric runs (`digit_runs`) must agree on both sides; and
    - `min_length`: normalised strings shorter than `min_length` return `False` so 1-char edits on short
      words (like `Backing` vs `Packing`) stay exact.

    >>> m = fuzzy(0.8)
    >>> [bool(d) for d in m([LeafPair((('k', 'n'),), 'Acme Corp', 'Acme Corps'),
    ...                      LeafPair((('k', 'n'),), 'Acme', 'Beta')])]
    [True, False]
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
    if min_length < 0:
        raise ValueError(f"min_length must be non-negative, got {min_length!r}")
    return _Fuzzy(threshold=threshold, score_fn=score_fn, normalize=normalize,
                  text_only=text_only, same_digits=same_digits, min_length=min_length)


@dataclasses.dataclass(frozen=True)
class _Batched:
    matcher: Matcher
    batch_size: int
    max_workers: int = 1

    def __call__(self, pairs: Sequence[LeafPair]) -> list[Decision]:
        if not pairs:
            return []
        chunks = [pairs[s:s + self.batch_size] for s in range(0, len(pairs), self.batch_size)]
        if len(chunks) == 1 or self.max_workers <= 1:
            out: list[Decision] = []
            for chunk in chunks:
                out.extend(run(self.matcher, chunk))
            return out
        workers = min(self.max_workers, len(chunks))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda c: run(self.matcher, c), chunks))
        out = []
        for res in results:
            out.extend(res)
        return out


def batched(matcher: Matcher, batch_size: int, *, max_workers: int = 1) -> Matcher:
    """Chunks `pairs` into slices of `batch_size` and runs `matcher` sequentially (`max_workers=1`) or
    concurrently across a thread pool (`max_workers > 1`), preserving input order."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size!r}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be at least 1, got {max_workers!r}")
    return _Batched(matcher=matcher, batch_size=batch_size, max_workers=max_workers)


@dataclasses.dataclass(frozen=True)
class _AnyOf:
    matchers: tuple[Matcher, ...]

    def __call__(self, pairs: Sequence[LeafPair]) -> list[Decision]:
        if not pairs:
            return []
        out: list[Decision] = [Decision(False)] * len(pairs)
        todo = list(range(len(pairs)))
        for m in self.matchers:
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


def any_of(*matchers: Matcher) -> Matcher:
    """Short-circuit OR over matchers: runs each matcher only on pairs the earlier matchers rejected.

    >>> m = any_of(exact, numeric(atol=1))
    >>> [bool(d) for d in m([LeafPair((('k', 'x'),), '10', 10), LeafPair((('k', 'x'),), 11, 10)])]
    [True, True]
    """
    if not matchers:
        raise ValueError("any_of requires at least one matcher")
    return _AnyOf(tuple(matchers))


@dataclasses.dataclass(frozen=True)
class _AllOf:
    matchers: tuple[Matcher, ...]

    def __call__(self, pairs: Sequence[LeafPair]) -> list[Decision]:
        if not pairs:
            return []
        out: list[Decision] = [Decision(True)] * len(pairs)
        todo = list(range(len(pairs)))
        for m in self.matchers:
            if not todo:
                break
            res = run(m, [pairs[i] for i in todo])
            nxt: list[int] = []
            for idx, dec in zip(todo, res, strict=True):
                out[idx] = dec
                if dec.ok:
                    nxt.append(idx)
            todo = nxt
        return out


def all_of(*matchers: Matcher) -> Matcher:
    """Short-circuit AND over matchers: runs each matcher only on pairs the earlier matchers accepted.

    >>> m = all_of(fuzzy(0.5), numeric(atol=1))
    >>> [bool(d) for d in m([LeafPair((('k', 'x'),), 100, 101), LeafPair((('k', 'x'),), 'abc', 'abd')])]
    [True, False]
    """
    if not matchers:
        raise ValueError("all_of requires at least one matcher")
    return _AllOf(tuple(matchers))


@dataclasses.dataclass(frozen=True)
class _Route:
    key_fn: Callable[[LeafPair], Hashable]
    table: Mapping[Hashable, Matcher]
    default: Matcher = exact

    def __call__(self, pairs: Sequence[LeafPair]) -> list[Decision]:
        if not pairs:
            return []
        buckets: dict[Hashable, list[int]] = {}
        for i, p in enumerate(pairs):
            buckets.setdefault(self.key_fn(p), []).append(i)
        out: list[Decision] = [Decision(False)] * len(pairs)
        for k, idxs in buckets.items():
            m = self.table.get(k, self.default)
            res = run(m, [pairs[i] for i in idxs])
            for i, dec in zip(idxs, res, strict=True):
                out[i] = dec
        return out


def route(key_fn: Callable[[LeafPair], Hashable],
          table: Mapping[Hashable, Matcher],
          default: Matcher = exact) -> Matcher:
    """Partitions `pairs` by `key_fn`, dispatches each bucket to `table[key]` (or `default`), and
    reassembles decisions in input order."""
    return _Route(key_fn=key_fn, table=dict(table), default=default)


def _freeze(v: Any) -> Hashable:
    if isinstance(v, (str, int, float, bool, type(None))):
        return (type(v).__name__, v)
    try:
        hash(v)
        return (type(v).__name__, v)
    except TypeError:
        return (type(v).__name__, repr(v))


def _default_cache_key(p: LeafPair) -> Hashable:
    return (
        documents.node_key(p.address),
        p.description,
        p.context,
        _freeze(p.schema.get("evaluation_config")),
        _freeze(p.pred),
        _freeze(p.gold),
    )


class _Dedup:
    """Deduplicates identical pairs before calling `matcher`, thread-safely when sharing a cache."""

    __slots__ = ("matcher", "cache", "key", "_lock")

    def __init__(self, matcher: Matcher, cache: dict[Hashable, Decision] | None,
                 key: Callable[[LeafPair], Hashable] | None):
        self.matcher = matcher
        self.cache = cache
        self.key = key
        self._lock = threading.Lock()

    def __getstate__(self):
        return (self.matcher, self.cache, self.key)

    def __setstate__(self, state):
        self.matcher, self.cache, self.key = state
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"_Dedup(matcher={self.matcher!r}, shared_cache={self.cache is not None})"

    def __call__(self, pairs: Sequence[LeafPair]) -> list[Decision]:
        if not pairs:
            return []
        key_fn = self.key or _default_cache_key
        keys = [key_fn(p) for p in pairs]
        if self.cache is None:
            store: dict[Hashable, Decision] = {}
            miss_keys, miss_pairs = _collect_misses(keys, pairs, store)
            if miss_pairs:
                for k, dec in zip(miss_keys, run(self.matcher, miss_pairs), strict=True):
                    store[k] = dec
            return [store[k] for k in keys]

        with self._lock:
            miss_keys, miss_pairs = _collect_misses(keys, pairs, self.cache)
        if miss_pairs:
            decs = run(self.matcher, miss_pairs)
            with self._lock:
                for k, dec in zip(miss_keys, decs, strict=True):
                    self.cache[k] = dec
        with self._lock:
            return [self.cache[k] for k in keys]


def _collect_misses(
    keys: Sequence[Hashable], pairs: Sequence[LeafPair], store: Mapping[Hashable, Decision],
) -> tuple[list[Hashable], list[LeafPair]]:
    miss_keys: list[Hashable] = []
    miss_pairs: list[LeafPair] = []
    seen: set[Hashable] = set()
    for k, p in zip(keys, pairs, strict=True):
        if k not in store and k not in seen:
            seen.add(k)
            miss_keys.append(k)
            miss_pairs.append(p)
    return miss_keys, miss_pairs


def dedup(matcher: Matcher, *,
          cache: dict[Hashable, Decision] | None = None,
          key: Callable[[LeafPair], Hashable] | None = None) -> Matcher:
    """Deduplicates identical pairs before calling `matcher`.

    The default key includes the field path, schema description, and `evaluation_config` alongside the two
    values so a cache shared across documents with different schemas cannot collide. Pass a shared `cache`
    dict to reuse decisions across alignment and final scoring; with `cache=None`, deduplicates within each
    call without holding state."""
    return _Dedup(matcher=matcher, cache=cache, key=key)


def by_schema_type(pair: LeafPair) -> str | None:
    """The pair's JSON Schema `type` (picking the non-null branch for `["string", "null"]`), or None."""
    t = pair.schema.get("type")
    if isinstance(t, list):
        return next((x for x in t if x != "null"), None)
    return t if isinstance(t, str) else None


def by_path(pair: LeafPair) -> str:
    """The pair's schema path as a person writes it, e.g. `holdings[*].issuer`."""
    return documents.format_node(documents.node_key(pair.address))


@dataclasses.dataclass(frozen=True)
class _EvalConfigKey:
    field: str | None = None

    def __call__(self, pair: LeafPair) -> Any:
        cfg = pair.schema.get("evaluation_config")
        if self.field is None:
            return cfg if not isinstance(cfg, dict) else cfg.get("matcher")
        return cfg.get(self.field) if isinstance(cfg, dict) else None


def by_eval_config(field: str | None = None) -> Callable[[LeafPair], Any]:
    """Reads `schema["evaluation_config"]`: returns string values directly (such as `"integer_exact"` or
    `"array_llm"`), or `cfg.get(field or "matcher")` when `evaluation_config` is a dict."""
    return _EvalConfigKey(field=field)
