"""Pairing rows: which predicted row goes with which gold row, so every value has the same address on both
sides.

- `align`: renumbers the prediction's rows to match the gold's, outside in by array depth;
- `pair_exact`: the default exact-equality pairer (sparse `P @ G.T`, recursive for nested arrays); and
- `pair_pipeline`: composable alignment for fuzzy, embedding, cross-encoder, and LLM matchers:
  exact-row peeling -> chained sparse-weight stages -> sparse Hungarian solve."""
from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from itertools import chain
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp

from . import matchers
from . import matching as OM
from . import values
from .documents import INDEX, KEY, Address, Leaves, _find_arrays, descriptions, node_key
from .documents import flatten, show  # noqa: F401 -- the examples in the docstrings use them


class Row(NamedTuple):
    """One element of an array, split by how its values are reached.

    - `named`: canonicalised values reached by key (`issuer`), which the schema names the same on both
      sides, so they compare by lookup;
    - `arrays`: nested arrays, whose elements are reached by position, so they must be paired first
      (`_worth_if_paired`); and
    - `raw`: the original un-canonicalised values for `named`, used by fuzzy, embedding and LLM aligners.

    An array the caller calls `ordered` goes in `named` with its indices, since its positions already
    mean the same thing on both sides."""

    named: Leaves
    arrays: dict[Address, dict[Hashable, "Row"]]
    key: tuple = ()
    raw: Leaves | None = None

    def is_object(self) -> bool:
        """True if the element is an object (has named children), not a plain value or an array. Only
        objects count as rows for `recall` and `precision`."""
        return (any(a and a[0][0] == KEY for a in self.named)
                or any(a and a[0][0] == KEY for a in self.arrays))

    @classmethod
    def at(cls, leaves: Leaves, address: Address, ordered: frozenset) -> "Row":
        """The row at `address`, with each value sorted into `named` or `arrays` and canonicalised once
        here."""
        named: Leaves = {}
        raw: Leaves = {}
        grouped: dict[Address, dict[Hashable, Leaves]] = {}
        for a, v in leaves.items():
            cut = next((i for i, s in enumerate(a) if s[0] == INDEX), None)
            if cut is None or (ordered and node_key(address + a[:cut]) in ordered):
                named[a] = values.canon_key(v)
                raw[a] = v
            else:
                grouped.setdefault(a[:cut], {}).setdefault(a[cut][1], {})[a[cut + 1:]] = v
        arrays = {array_path: {i: cls.at(sub, address + array_path + ((INDEX, i),), ordered)
                               for i, sub in rows.items()}
                  for array_path, rows in grouped.items()}
        return cls(named, arrays, _content_key(named, arrays), raw)


def _raw(row: Row) -> Leaves:
    return row.raw if row.raw is not None else row.named


def _content_key(named: Leaves, arrays: dict) -> tuple:
    """What the row contains, as a sortable key read off content, never position, so renumbering rows can't
    change it. Nested arrays contribute their elements' sorted keys; an `ordered` array is in `named`
    with its indices."""
    def addr(a: Address) -> tuple:
        return tuple((kind, str(name)) for kind, name in a)

    return (tuple(sorted((addr(a), str(v)) for a, v in named.items())),
            tuple(sorted((addr(path), tuple(sorted(r.key for r in kids.values())))
                         for path, kids in arrays.items())))


def _extract_rows_at(leaves: Leaves, prefix: Address, ordered: frozenset) -> dict[Hashable, Row]:
    """The elements of the array at `prefix`, keyed by the document's own indices.

    >>> leaves = flatten({"r": [{"name": "Cloud", "q": [1.5, 2.5]}]})
    >>> rows = _extract_rows_at(leaves, ((KEY, "r"),), frozenset())
    >>> {show(a): v for a, v in rows[0].named.items()}
    {'name': 'cloud'}
    >>> {show(a): sorted(g) for a, g in rows[0].arrays.items()}
    {'q': [0, 1]}
    """
    d = len(prefix)
    grouped: dict[Hashable, Leaves] = {}
    for a, v in leaves.items():
        if len(a) > d and a[:d] == prefix and a[d][0] == INDEX:
            grouped.setdefault(a[d][1], {})[a[d + 1:]] = v
    return {i: Row.at(sub, prefix + ((INDEX, i),), ordered) for i, sub in grouped.items()}


def _worth_if_paired(pred: Row, gold: Row, scale: int,
                    inexact: list | None = None) -> tuple[int, int]:
    """What pairing two rows is worth: `(matched, shared)`.

    - `matched`: how many values would agree; and
    - `shared`: how many addresses both rows have, agreeing or not. It breaks ties, since the score
      divides by the addresses either document uses.

    It is exact: named values are a lookup, and each nested array adds its own best pairing, which can
    be added up because JSON is a tree (nested arrays don't affect each other).

    >>> as_row = lambda d: _extract_rows_at(flatten({"r": [d]}), ((KEY, "r"),), frozenset())[0]
    >>> _worth_if_paired(as_row({"issuer": "Acme", "value": 999.0}),
    ...        as_row({"issuer": "Acme", "value": 125.0}), 99)
    (1, 2)
    """
    matched = shared = 0
    small, big = ((pred.named, gold.named) if len(pred.named) <= len(gold.named)
                  else (gold.named, pred.named))
    for a, v in small.items():
        if a in big:
            shared += 1
            matched += big[a] == v
    for array_path in set(pred.arrays) | set(gold.arrays):
        for _i, _j, m, sh in _best_pairing(pred.arrays.get(array_path, {}),
                                           gold.arrays.get(array_path, {}), scale, inexact):
            matched += m
            shared += sh
    return matched, shared


def _positive_pair_bound(pred: dict, gold: dict) -> int | None:
    """Roughly how many row pairs can be worth anything, for the exact-vs-greedy choice."""
    n, m = len(pred), len(gold)
    if not n or not m:
        return None
    if min(n, m) > OM.MAX_EXACT or n * m <= OM.MAX_CELLS or n * m > OM.MAX_CELLS_DENSE:
        return None
    counts: dict = {}
    for row in pred.values():
        for item in row.named.items():
            counts.setdefault(item, [0, 0])[0] += 1
    for row in gold.values():
        for item in row.named.items():
            counts.setdefault(item, [0, 0])[1] += 1
    return min(sum(p * g for p, g in counts.values()), n * m)


MIN_VECTOR_CELLS = 16 * 16

MAX_VECTOR_CELLS = 64 * 10**6


def _pair_weights(pred: dict[Hashable, Row], gold: dict[Hashable, Row],
                  pi: list, gi: list, scale: int, inexact: list | None):
    """Every pair's weight at once, as two sparse matrix products, or None to price pairs one at a time.

    The numbers are the same as `_worth_if_paired`'s, not an approximation. Pairs where either row has a
    nested array are still priced by `_worth_if_paired`, since they need a recursive pairing. Returns
    None when the block is too small to be worth it, too large to hold, or holds a value that can't be
    hashed."""
    n, m = len(pi), len(gi)
    if n * m < MIN_VECTOR_CELLS:
        return None

    import numpy as np
    import scipy.sparse as sp

    values: dict = {}
    addresses: dict = {}

    def columns(keys, rows):
        """Column indices per row, for the (address, value) and address vocabularies."""
        vptr, vidx, aptr, aidx = [0], [], [0], []
        for k in keys:
            for a, v in rows[k].named.items():
                item = (a, v)
                j = values.get(item)
                if j is None:
                    j = values[item] = len(values)
                vidx.append(j)
                j = addresses.get(a)
                if j is None:
                    j = addresses[a] = len(addresses)
                aidx.append(j)
            vptr.append(len(vidx))
            aptr.append(len(aidx))
        return (vptr, vidx), (aptr, aidx)

    try:
        pv, pa = columns(pi, pred)
        gv, ga = columns(gi, gold)
    except TypeError:
        return None

    def csr(built, rows, width):
        ptr, idx = built
        return sp.csr_matrix((np.ones(len(idx), np.int32), np.array(idx, np.int32),
                              np.array(ptr, np.int64)), shape=(rows, width))

    matched_sp = (csr(pv, n, len(values)) @ csr(gv, m, len(values)).T).tocsr()
    shared_sp = (csr(pa, n, len(addresses)) @ csr(ga, m, len(addresses)).T).tocsr()
    matched_sp.eliminate_zeros()

    deep_p = {i: {a for a, sub in pred[k].arrays.items() if sub} for i, k in enumerate(pi)}
    deep_g = {j: {a for a, sub in gold[k].arrays.items() if sub} for j, k in enumerate(gi)}
    shared_paths = set().union(*deep_p.values()) & set().union(*deep_g.values()) \
        if deep_p and deep_g else set()

    if n * m > MAX_VECTOR_CELLS:
        if shared_paths:
            return None
        mask = matched_sp.copy()
        mask.data[:] = 1
        return (matched_sp * scale + shared_sp.multiply(mask)).tocsr()

    weights = matched_sp.toarray()
    shared = shared_sp.toarray()
    nonzero = weights != 0
    weights = weights.astype(np.float64)
    weights *= scale
    weights += shared
    weights[~nonzero] = 0.0
    del shared, nonzero

    if shared_paths:
        left = [i for i, paths in deep_p.items() if paths & shared_paths]
        right = [j for j, paths in deep_g.items() if paths & shared_paths]
        for i in left:
            for j in right:
                mt, sh = _worth_if_paired(pred[pi[i]], gold[gi[j]], scale, inexact)
                weights[i, j] = mt * scale + sh if mt else 0
    return weights


def _best_pairing(pred: dict[Hashable, Row], gold: dict[Hashable, Row], scale: int,
                inexact: list | None = None) -> list[tuple[Hashable, Hashable, int, int]]:
    """Which predicted rows go with which gold rows: one `(predicted index, gold index, matched, shared)`
    per pair.

    A pair is kept only if at least one value matches. A kept row's wrong fields score as wrong; a row
    that isn't kept is charged twice, as a gold row not found and as a row invented, so neither omission
    nor invention is free."""
    if not pred or not gold:
        return []

    def cost(i, j):
        matched, shared = _worth_if_paired(pred[i], gold[j], scale, inexact)
        return matched * scale + shared if matched else 0

    pi = sorted(pred, key=lambda i: pred[i].key)
    gi = sorted(gold, key=lambda j: gold[j].key)
    weights = _pair_weights(pred, gold, pi, gi, scale, inexact)
    pairs, _up, _ug, exact = OM.match_rows(pi, gi, cost, _positive_pair_bound(pred, gold),
                                           weights)
    if not exact and inexact is not None:
        inexact.append(max(len(pi), len(gi)))
    out = []
    for i, j in pairs:
        matched, shared = _worth_if_paired(pred[i], gold[j], scale, inexact)
        if matched:
            out.append((i, j, matched, shared))
    return out


class AlignContext(NamedTuple):
    """Where an array sits in the document and its schema map, passed to every pairer and stage."""

    prefix: Address = ()
    schema: Mapping[Address, dict[str, Any]] = matchers.EMPTY_SCHEMA
    pred_ids: tuple[Hashable, ...] = ()


Pairer = Callable[[dict[Hashable, Row], dict[Hashable, Row], AlignContext],
                  tuple[list[tuple[Hashable, Hashable]], bool]]
Stage = Callable[[Sequence[Row], Sequence[Row], sp.csr_matrix | None, AlignContext], sp.csr_matrix]


def _leaf_count(row: Row) -> int:
    return len(row.named) + sum(_leaf_count(c) for sub in row.arrays.values() for c in sub.values())


def pair_exact(pred: dict[Hashable, Row], gold: dict[Hashable, Row],
               ctx: AlignContext = AlignContext()) -> tuple[list[tuple[Hashable, Hashable]], bool]:
    """The default exact-equality pairer: sparse `P @ G.T` for flat arrays, recursive for nested ones."""
    scale = 1 + sum(_leaf_count(r) for r in pred.values())
    inexact: list[int] = []
    pairs = _best_pairing(pred, gold, scale, inexact)
    return [(i, j) for i, j, _, _ in pairs], not inexact


def serialize_row(row: Row) -> str:
    """Deterministic text representation of a row for embeddings and cross-encoders, independent of row
    position. Includes nested array content.

    >>> r = _extract_rows_at(flatten({"t": ["alpha"]}), ((KEY, "t"),), frozenset())[0]
    >>> serialize_row(r)
    'alpha'
    >>> r2 = _extract_rows_at(flatten({"r": [{"b": 2, "a": "x"}]}), ((KEY, "r"),), frozenset())[0]
    >>> serialize_row(r2)
    'a: x | b: 2'
    """
    raw = _raw(row)
    if not row.arrays and len(raw) == 1 and () in raw:
        return str(raw[()])
    parts: list[str] = []
    for a in sorted(raw, key=show):
        parts.append(str(raw[a]) if not a else f"{show(a)}: {raw[a]}")
    for path in sorted(row.arrays, key=show):
        kids = sorted(row.arrays[path].values(), key=lambda r: (r.key, serialize_row(r)))
        parts.append(f"{show(path)}: [{'; '.join(serialize_row(k) for k in kids)}]")
    return " | ".join(parts)


def peel_exact_rows(
    pred: dict[Hashable, Row], gold: dict[Hashable, Row],
) -> tuple[list[tuple[Hashable, Hashable]], dict[Hashable, Row], dict[Hashable, Row]]:
    """Matches canonically identical rows 1-to-1 in `O(N + M)` before approximate stages run.

    Provably optimal for overlap-count weights and a fast heuristic for fuzzy, cross-encoder and LLM
    weights; also prevents top-K retrieval from starving duplicate rows."""
    by_p: dict[tuple, list[Hashable]] = defaultdict(list)
    by_g: dict[tuple, list[Hashable]] = defaultdict(list)
    for i, r in pred.items():
        by_p[r.key].append(i)
    for j, r in gold.items():
        by_g[r.key].append(j)

    peeled: list[tuple[Hashable, Hashable]] = []
    used_p: set[Hashable] = set()
    used_g: set[Hashable] = set()
    for key in sorted(set(by_p) & set(by_g)):
        ps = sorted(by_p[key], key=lambda i: (serialize_row(pred[i]), str(i)))
        gs = sorted(by_g[key], key=lambda j: (serialize_row(gold[j]), str(j)))
        for i, j in zip(ps, gs):
            peeled.append((i, j))
            used_p.add(i)
            used_g.add(j)
    rem_p = {i: r for i, r in pred.items() if i not in used_p}
    rem_g = {j: r for j, r in gold.items() if j not in used_g}
    return peeled, rem_p, rem_g


def _support_coords(n: int, m: int, support: sp.csr_matrix | None) -> tuple[np.ndarray, np.ndarray]:
    if support is None:
        return np.repeat(np.arange(n, dtype=np.int32), m), np.tile(np.arange(m, dtype=np.int32), n)
    coo = support.tocoo()
    keep = coo.data > 0.0
    return coo.row[keep].astype(np.int32), coo.col[keep].astype(np.int32)


def _support_mask(support: sp.csr_matrix) -> sp.csr_matrix:
    m = support.tocsr().copy()
    m.eliminate_zeros()
    if m.nnz:
        m.data[:] = 1.0
    return m


def _canon_overlap(pred_rows: Sequence[Row], gold_rows: Sequence[Row]) -> sp.csr_matrix:
    """Sparse `(N, M)` matrix counting matching canonical `(address, value)` named leaves."""
    n, m = len(pred_rows), len(gold_rows)
    vocab: dict[tuple[Address, Any], int] = {}

    def build(rows: Sequence[Row]) -> sp.csr_matrix:
        ptr, idx = [0], []
        for r in rows:
            for item in r.named.items():
                j = vocab.get(item)
                if j is None:
                    j = vocab[item] = len(vocab)
                idx.append(j)
            ptr.append(len(idx))
        return sp.csr_matrix(
            (np.ones(len(idx), dtype=np.float64), np.array(idx, dtype=np.int32), np.array(ptr, dtype=np.int64)),
            shape=(len(rows), len(vocab)),
        )

    P = build(pred_rows)
    G = build(gold_rows)
    if P.shape[1] < G.shape[1]:
        P = sp.csr_matrix((P.data, P.indices, P.indptr), shape=(n, G.shape[1]))
    out = (P @ G.T).tocsr()
    out.eliminate_zeros()
    return out


def exact_weights(pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                  support: sp.csr_matrix | None, ctx: AlignContext) -> sp.csr_matrix:
    """Counts matching canonical leaves per row pair, including nested arrays recursively.

    Acts as both a lossless scorer and a sparse blocking stage (`shared_canon`)."""
    n, m = len(pred_rows), len(gold_rows)
    W = _canon_overlap(pred_rows, gold_rows)
    if support is not None:
        W = W.multiply(_support_mask(support)).tocsr()

    deep_p = {i: {a for a, sub in r.arrays.items() if sub} for i, r in enumerate(pred_rows)}
    deep_g = {j: {a for a, sub in r.arrays.items() if sub} for j, r in enumerate(gold_rows)}
    shared_paths = (set().union(*deep_p.values()) & set().union(*deep_g.values())) if deep_p and deep_g else set()
    if shared_paths:
        scale = 1 + sum(_leaf_count(r) for r in pred_rows)
        if support is None:
            left = [i for i, ps in deep_p.items() if ps & shared_paths]
            right = [j for j, gs in deep_g.items() if gs & shared_paths]
            cand = [(i, j) for i in left for j in right]
        else:
            rs, cs = _support_coords(n, m, support)
            cand = [(i, j) for i, j in zip(rs.tolist(), cs.tolist(), strict=True)
                    if deep_p[i] & deep_g[j]]
        if cand:
            add_r, add_c, add_v = [], [], []
            for i, j in cand:
                nested = 0
                for path in deep_p[i] & deep_g[j]:
                    for _a, _b, mt, _sh in _best_pairing(pred_rows[i].arrays[path], gold_rows[j].arrays[path], scale):
                        nested += mt
                if nested:
                    add_r.append(i); add_c.append(j); add_v.append(float(nested))
            if add_v:
                W = (W + sp.csr_matrix((add_v, (add_r, add_c)), shape=(n, m), dtype=np.float64)).tocsr()
    W.eliminate_zeros()
    return W


_EMBED_CHUNK_CELLS = 16 * 10**6
_FLOAT32_TIE_EPS = 1e-6


def _embed_unique(texts: Sequence[str], embed_fn: Callable[[Sequence[str]], np.ndarray],
                  batch_size: int | None) -> np.ndarray:
    uniq: list[str] = []
    index: dict[str, int] = {}
    ids = np.empty(len(texts), dtype=np.int32)
    for idx, t in enumerate(texts):
        u = index.get(t)
        if u is None:
            u = index[t] = len(uniq)
            uniq.append(t)
        ids[idx] = u
    if batch_size is None or len(uniq) <= batch_size:
        vecs = np.asarray(embed_fn(uniq), dtype=np.float32)
    else:
        chunks = [np.asarray(embed_fn(uniq[s:s + batch_size]), dtype=np.float32)
                  for s in range(0, len(uniq), batch_size)]
        vecs = np.vstack(chunks)
    if vecs.ndim != 2 or vecs.shape[0] != len(uniq):
        raise ValueError(f"embed_fn must return a 2D array of shape ({len(uniq)}, D); got {vecs.shape}")
    if not np.all(np.isfinite(vecs)):
        raise ValueError("embed_fn returned NaN or Inf values")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = np.divide(vecs, norms, out=np.zeros_like(vecs), where=norms > 0)
    return vecs[ids]


def _topk_dense(A: np.ndarray, B: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, m = A.shape[0], B.shape[0]
    chunk = max(1, _EMBED_CHUNK_CELLS // max(m, 1))
    cap = max(2 * k, k + 16)
    out_r: list[np.ndarray] = []
    out_c: list[np.ndarray] = []
    out_v: list[np.ndarray] = []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sims = A[start:end] @ B.T
        if m <= k:
            for off in range(end - start):
                row = sims[off]
                keep = np.flatnonzero(row > 0.0)
                if len(keep):
                    out_r.append(np.full(len(keep), start + off, dtype=np.int32))
                    out_c.append(keep.astype(np.int32))
                    out_v.append(row[keep].astype(np.float64))
            continue
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for off in range(end - start):
            row = sims[off]
            cols = top[off]
            thresh = float(row[cols].min())
            ties = np.flatnonzero(row >= thresh - _FLOAT32_TIE_EPS)
            picked = ties if len(ties) <= cap else cols
            vals = row[picked]
            pos = vals > 0.0
            if pos.any():
                out_r.append(np.full(int(pos.sum()), start + off, dtype=np.int32))
                out_c.append(picked[pos].astype(np.int32))
                out_v.append(vals[pos].astype(np.float64))
    if not out_r:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    return np.concatenate(out_r), np.concatenate(out_c), np.concatenate(out_v)


def _csr_from_max(n: int, m: int, rows: np.ndarray, cols: np.ndarray, vals: np.ndarray) -> sp.csr_matrix:
    if len(rows) == 0:
        return sp.csr_matrix((n, m), dtype=np.float64)
    stride = max(int(m), 1)
    flat = rows.astype(np.int64) * stride + cols.astype(np.int64)
    order = np.argsort(flat, kind="mergesort")
    flat, vals = flat[order], vals[order]
    uniq_flat, first = np.unique(flat, return_index=True)
    max_vals = np.maximum.reduceat(vals, first)
    r = (uniq_flat // stride).astype(np.int32)
    c = (uniq_flat % stride).astype(np.int32)
    W = sp.csr_matrix((max_vals, (r, c)), shape=(n, m), dtype=np.float64)
    W.eliminate_zeros()
    return W


@dataclasses.dataclass(frozen=True)
class _TopKEmbed:
    embed_fn: Callable[[Sequence[str]], np.ndarray]
    k: int = 20
    threshold: float = 0.0
    serialize: Callable[[Row], str] = serialize_row
    batch_size: int | None = None
    prunes: bool = True

    def __call__(self, pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                 support: sp.csr_matrix | None, ctx: AlignContext) -> sp.csr_matrix:
        n, m = len(pred_rows), len(gold_rows)
        if not n or not m:
            return sp.csr_matrix((n, m), dtype=np.float64)
        texts = [self.serialize(r) for r in pred_rows] + [self.serialize(r) for r in gold_rows]
        vecs = _embed_unique(texts, self.embed_fn, self.batch_size)
        ep, eg = vecs[:n], vecs[n:]
        r1, c1, v1 = _topk_dense(ep, eg, self.k)
        c2, r2, v2 = _topk_dense(eg, ep, self.k)
        W = _csr_from_max(n, m, np.concatenate([r1, r2]), np.concatenate([c1, c2]), np.concatenate([v1, v2]))
        if self.threshold > 0.0 and W.nnz:
            W.data[W.data < self.threshold] = 0.0
            W.eliminate_zeros()
        if support is not None:
            W = W.multiply(_support_mask(support)).tocsr()
            W.eliminate_zeros()
        return W


def top_k_embed(
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    *,
    k: int = 20,
    threshold: float = 0.0,
    serialize: Callable[[Row], str] = serialize_row,
    batch_size: int | None = None,
) -> Stage:
    """Symmetric top-K retrieval from dense row embeddings (`O(N + M)` embed calls), returning positive
    cosine similarities (`>= threshold`) as sparse weights. Sees nested arrays through `serialize`."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k!r}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size!r}")
    return _TopKEmbed(embed_fn=embed_fn, k=k, threshold=threshold, serialize=serialize, batch_size=batch_size)


def _topk_sparse_csr(W: sp.csr_matrix, k: int, min_val: float) -> sp.csr_matrix:
    n, m = W.shape
    cap = max(2 * k, k + 16)
    rs: list[np.ndarray] = []
    cs: list[np.ndarray] = []
    vs: list[np.ndarray] = []

    def take(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, count: int, transpose: bool) -> None:
        for i in range(count):
            s, e = indptr[i], indptr[i + 1]
            if s == e:
                continue
            vals = data[s:e]
            cols = indices[s:e]
            keep = vals > 0.0 if min_val <= 0.0 else vals >= min_val
            vals, cols = vals[keep], cols[keep]
            if len(vals) == 0:
                continue
            if len(vals) > k:
                order = np.argsort(-vals, kind="mergesort")
                thresh = float(vals[order[k - 1]])
                ties = np.flatnonzero(vals >= thresh - 1e-12)
                picked = ties if len(ties) <= cap else order[:k]
                cols, vals = cols[picked], vals[picked]
            row_arr = np.full(len(cols), i, dtype=np.int32)
            col_arr = cols.astype(np.int32)
            rs.append(col_arr if transpose else row_arr)
            cs.append(row_arr if transpose else col_arr)
            vs.append(vals.astype(np.float64))

    take(W.indptr, W.indices, W.data, n, transpose=False)
    Wc = W.tocsc()
    take(Wc.indptr, Wc.indices, Wc.data, m, transpose=True)
    if not rs:
        return sp.csr_matrix((n, m), dtype=np.float64)
    return _csr_from_max(n, m, np.concatenate(rs), np.concatenate(cs), np.concatenate(vs))


@dataclasses.dataclass(frozen=True)
class _TopK:
    k: int
    min_weight: float = 0.0
    prunes: bool = True

    def __call__(self, pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                 support: sp.csr_matrix | None, ctx: AlignContext) -> sp.csr_matrix:
        if support is None:
            raise ValueError("top_k(k) prunes a previous stage's weight matrix; put a scoring stage before it")
        return _topk_sparse_csr(support.tocsr(), self.k, self.min_weight)


def top_k(k: int, *, min_weight: float = 0.0) -> Stage:
    """Prunes the previous stage's sparse weight matrix to symmetric top-`k` edges per row and column."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k!r}")
    return _TopK(k=k, min_weight=min_weight)


def _prunes(stage: Stage) -> bool:
    return bool(getattr(stage, "prunes", False))


@dataclasses.dataclass(frozen=True)
class _Union:
    stages: tuple[Stage, ...]

    @property
    def prunes(self) -> bool:
        return any(_prunes(s) for s in self.stages)

    def __call__(self, pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                 support: sp.csr_matrix | None, ctx: AlignContext) -> sp.csr_matrix:
        out = self.stages[0](pred_rows, gold_rows, support, ctx).tocsr()
        for stage in self.stages[1:]:
            out = out.maximum(stage(pred_rows, gold_rows, support, ctx).tocsr()).tocsr()
        out.eliminate_zeros()
        return out


def union(*stages: Stage) -> Stage:
    """Element-wise maximum of multiple stages (e.g. `union(exact_weights, column_sim(...))`)."""
    if not stages:
        raise ValueError("union requires at least one stage")
    return _Union(tuple(stages))


@dataclasses.dataclass(frozen=True)
class _Add:
    stages: tuple[Stage, ...]

    @property
    def prunes(self) -> bool:
        return any(_prunes(s) for s in self.stages)

    def __call__(self, pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                 support: sp.csr_matrix | None, ctx: AlignContext) -> sp.csr_matrix:
        out = self.stages[0](pred_rows, gold_rows, support, ctx).tocsr()
        for stage in self.stages[1:]:
            out = (out + stage(pred_rows, gold_rows, support, ctx).tocsr()).tocsr()
        out.eliminate_zeros()
        return out


def add(*stages: Stage) -> Stage:
    """Element-wise sum of multiple stages (e.g. `add(exact_weights, top_k_embed(embed, k=15, threshold=0.5))`),
    so exact column matches dominate while dense vector similarity breaks constant-column ties and rescues
    zero-overlap paraphrased rows."""
    if not stages:
        raise ValueError("add requires at least one stage")
    return _Add(tuple(stages))


def _encode_unique(items: Sequence[tuple[int, Any]]) -> tuple[list[Any], np.ndarray, np.ndarray]:
    uniq: list[Any] = []
    idx: dict[Hashable, int] = {}
    r_ids = np.empty(len(items), dtype=np.int32)
    u_ids = np.empty(len(items), dtype=np.int32)
    for pos, (row_i, val) in enumerate(items):
        k = matchers._freeze(val)
        u = idx.get(k)
        if u is None:
            u = idx[k] = len(uniq)
            uniq.append(val)
        r_ids[pos] = row_i
        u_ids[pos] = u
    return uniq, r_ids, u_ids


@dataclasses.dataclass(frozen=True)
class _ColumnSim:
    sim_matrix_fn: Callable[[Sequence[Any], Sequence[Any]], np.ndarray | sp.spmatrix]
    threshold: float = 0.0
    exact_shortcut: bool = True
    prunes: bool = False

    def __call__(self, pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                 support: sp.csr_matrix | None, ctx: AlignContext) -> sp.csr_matrix:
        n, m = len(pred_rows), len(gold_rows)
        rs, cs = (_support_coords(n, m, support) if support is not None else (None, None))
        if rs is not None and len(rs) == 0:
            return sp.csr_matrix((n, m), dtype=np.float64)

        active_p = set(rs.tolist()) if rs is not None else None
        active_g = set(cs.tolist()) if cs is not None else None
        p_cols: dict[Address, list[tuple[int, Any]]] = defaultdict(list)
        g_cols: dict[Address, list[tuple[int, Any]]] = defaultdict(list)
        for i, r in enumerate(pred_rows):
            if active_p is not None and i not in active_p:
                continue
            for a, v in _raw(r).items():
                p_cols[a].append((i, v))
        for j, r in enumerate(gold_rows):
            if active_g is not None and j not in active_g:
                continue
            for a, v in _raw(r).items():
                g_cols[a].append((j, v))

        if rs is None:
            total = sp.csr_matrix((n, m), dtype=np.float64)
        else:
            edge_scores = np.zeros(len(rs), dtype=np.float64)

        for a in set(p_cols) & set(g_cols):
            u_p, pr_ids, pu_ids = _encode_unique(p_cols[a])
            u_g, gr_ids, gu_ids = _encode_unique(g_cols[a])
            S = self.sim_matrix_fn(u_p, u_g)
            S_mat = (S.toarray().astype(np.float64, copy=True) if sp.issparse(S)
                     else np.asarray(S, dtype=np.float64).copy())
            if S_mat.shape != (len(u_p), len(u_g)):
                raise ValueError(f"sim_matrix_fn returned shape {S_mat.shape}, expected {(len(u_p), len(u_g))}")
            if not np.all(np.isfinite(S_mat)):
                raise ValueError("sim_matrix_fn returned NaN or Inf scores")
            if self.exact_shortcut and S_mat.size and float(S_mat.max()) > 1.0 + 1e-6:
                raise ValueError(
                    f"sim_matrix_fn returned values up to {float(S_mat.max()):g}, above 1.0; "
                    "normalise scores to [0, 1] (for example divide rapidfuzz scores by 100)"
                )
            if self.exact_shortcut:
                by_gc: dict[str, list[int]] = defaultdict(list)
                for j, v in enumerate(u_g):
                    by_gc[values.canon_key(v)].append(j)
                for i, v in enumerate(u_p):
                    if (ck := values.canon_key(v)) in by_gc:
                        S_mat[i, by_gc[ck]] = 1.0
            S_mat[S_mat <= 0.0 if self.threshold == 0.0 else S_mat < self.threshold] = 0.0

            if rs is None:
                S_sp = sp.csr_matrix(S_mat)
                if S_sp.nnz:
                    I_p = sp.csr_matrix((np.ones(len(pr_ids)), (pr_ids, pu_ids)), shape=(n, len(u_p)))
                    I_g = sp.csr_matrix((np.ones(len(gr_ids)), (gr_ids, gu_ids)), shape=(m, len(u_g)))
                    total = total + (I_p @ S_sp @ I_g.T)
            else:
                p_lookup = np.full(n, -1, dtype=np.int32)
                p_lookup[pr_ids] = pu_ids
                g_lookup = np.full(m, -1, dtype=np.int32)
                g_lookup[gr_ids] = gu_ids
                pi_u = p_lookup[rs]
                gi_u = g_lookup[cs]
                both = (pi_u >= 0) & (gi_u >= 0)
                if both.any():
                    edge_scores[both] += S_mat[pi_u[both], gi_u[both]]

        if rs is None:
            total = total.tocsr()
            total.eliminate_zeros()
            return total
        keep = edge_scores > 0.0
        W = sp.csr_matrix((edge_scores[keep], (rs[keep], cs[keep])), shape=(n, m), dtype=np.float64)
        W.eliminate_zeros()
        return W


def column_sim(
    sim_matrix_fn: Callable[[Sequence[Any], Sequence[Any]], np.ndarray | sp.spmatrix],
    *,
    threshold: float = 0.0,
    exact_shortcut: bool = True,
) -> Stage:
    """Row-pair weights via per-column unique-value similarity matrices (scores in `[0, 1]`).

    Prices flat `named` columns at this depth (not nested arrays). When a previous stage pruned candidates
    (`support is not None`), evaluates only unique values touched by `support` in `O(|support|)` memory."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
    return _ColumnSim(sim_matrix_fn=sim_matrix_fn, threshold=threshold, exact_shortcut=exact_shortcut)


@dataclasses.dataclass(frozen=True)
class _PairwiseMatrix:
    score_fn: Callable[[str, str], float] | None = None
    normalize: Callable[[Any], str] | None = None

    def __call__(self, u_p: Sequence[Any], u_g: Sequence[Any]) -> np.ndarray:
        sim = self.score_fn or matchers._default_sim
        norm = self.normalize or matchers._default_norm
        ps = [norm(v) for v in u_p]
        gs = [norm(v) for v in u_g]
        out = np.empty((len(ps), len(gs)), dtype=np.float64)
        for i, a in enumerate(ps):
            for j, b in enumerate(gs):
                out[i, j] = float(sim(a, b))
        return out


def fuzzy_weights(
    threshold: float = 0.8,
    *,
    score_fn: Callable[[str, str], float] | None = None,
    normalize: Callable[[Any], str] | None = None,
    exact_shortcut: bool = True,
) -> Stage:
    """Convenience `column_sim` stage sharing `matchers.fuzzy`'s defaults (or a custom `[0, 1]` `score_fn`)."""
    return column_sim(_PairwiseMatrix(score_fn, normalize), threshold=threshold, exact_shortcut=exact_shortcut)


@dataclasses.dataclass(frozen=True)
class _CrossEncoder:
    rerank_fn: Callable[[Sequence[tuple[str, str]]], Sequence[float]]
    threshold: float = 0.0
    serialize: Callable[[Row], str] = serialize_row
    batch_size: int | None = None
    prunes: bool = False

    def __call__(self, pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                 support: sp.csr_matrix | None, ctx: AlignContext) -> sp.csr_matrix:
        n, m = len(pred_rows), len(gold_rows)
        rs, cs = _support_coords(n, m, support)
        if len(rs) == 0:
            return sp.csr_matrix((n, m), dtype=np.float64)
        p_txt = [self.serialize(r) for r in pred_rows]
        g_txt = [self.serialize(r) for r in gold_rows]
        uniq: list[tuple[str, str]] = []
        u_idx: dict[tuple[str, str], int] = {}
        edge_uid = np.empty(len(rs), dtype=np.int32)
        for k, (i, j) in enumerate(zip(rs.tolist(), cs.tolist(), strict=True)):
            pair = (p_txt[i], g_txt[j])
            u = u_idx.get(pair)
            if u is None:
                u = u_idx[pair] = len(uniq)
                uniq.append(pair)
            edge_uid[k] = u

        if self.batch_size is None or len(uniq) <= self.batch_size:
            raw_scores = list(self.rerank_fn(uniq))
        else:
            raw_scores = []
            for start in range(0, len(uniq), self.batch_size):
                raw_scores.extend(self.rerank_fn(uniq[start:start + self.batch_size]))
        if len(raw_scores) != len(uniq):
            raise ValueError(f"rerank_fn returned {len(raw_scores)} scores for {len(uniq)} pairs")
        scores = np.asarray(raw_scores, dtype=np.float64)
        if not np.all(np.isfinite(scores)):
            raise ValueError("rerank_fn returned NaN or Inf scores")
        edge_scores = scores[edge_uid]
        keep = edge_scores > 0.0 if self.threshold <= 0.0 else edge_scores >= self.threshold
        W = sp.csr_matrix((edge_scores[keep], (rs[keep], cs[keep])), shape=(n, m), dtype=np.float64)
        W.eliminate_zeros()
        return W


def cross_encoder(
    rerank_fn: Callable[[Sequence[tuple[str, str]]], Sequence[float]],
    *,
    threshold: float = 0.0,
    serialize: Callable[[Row], str] = serialize_row,
    batch_size: int | None = None,
) -> Stage:
    """Scores candidate `(pred_row, gold_row)` edges with a pointwise cross-encoder / reranker callable.

    Deduplicates identical `(pred_text, gold_text)` pairs, sees nested arrays through `serialize`, and drops
    scores below `threshold` (or `<= 0`)."""
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size!r}")
    return _CrossEncoder(rerank_fn=rerank_fn, threshold=threshold, serialize=serialize, batch_size=batch_size)


@dataclasses.dataclass(frozen=True)
class _LeafWeights:
    matcher: matchers.Matcher
    max_pairs: int | None = None
    prunes: bool = False

    def __call__(self, pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                 support: sp.csr_matrix | None, ctx: AlignContext) -> sp.csr_matrix:
        n, m = len(pred_rows), len(gold_rows)
        rs, cs = _support_coords(n, m, support)
        if len(rs) == 0:
            return sp.csr_matrix((n, m), dtype=np.float64)
        leaf_pairs: list[matchers.LeafPair] = []
        edge_pos: list[int] = []
        for k, (i, j) in enumerate(zip(rs.tolist(), cs.tolist(), strict=True)):
            pr, gr = _raw(pred_rows[i]), _raw(gold_rows[j])
            small, big = (pr, gr) if len(pr) <= len(gr) else (gr, pr)
            row_id = ctx.pred_ids[i] if i < len(ctx.pred_ids) else i
            for a in small:
                if a not in big:
                    continue
                full = ctx.prefix + ((INDEX, row_id),) + a
                leaf_pairs.append(matchers.LeafPair(
                    full, pr[a], gr[a],
                    ctx.schema.get(node_key(full), matchers.EMPTY_SCHEMA),
                    descriptions(full, ctx.schema),
                ))
                edge_pos.append(k)
        if self.max_pairs is not None and len(leaf_pairs) > self.max_pairs:
            raise ValueError(
                f"leaf_weights would evaluate {len(leaf_pairs)} leaf pairs, above max_pairs={self.max_pairs}; "
                "put a candidate-pruning stage (such as top_k_embed or top_k) before leaf_weights"
            )
        if not leaf_pairs:
            return sp.csr_matrix((n, m), dtype=np.float64)
        decs = matchers.run(self.matcher, leaf_pairs)
        counts = np.zeros(len(rs), dtype=np.float64)
        for k, dec in zip(edge_pos, decs, strict=True):
            if dec.ok:
                counts[k] += 1.0
        keep = counts > 0.0
        W = sp.csr_matrix((counts[keep], (rs[keep], cs[keep])), shape=(n, m), dtype=np.float64)
        W.eliminate_zeros()
        return W


def leaf_weights(matcher: matchers.Matcher, *, max_pairs: int | None = None) -> Stage:
    """Scores candidate `(pred_row, gold_row)` edges by counting binary matches from a `LeafMatcher` across
    shared flat columns in one batched call.

    Pass `max_pairs` to guard an expensive LLM matcher against accidental `O(N * M)` evaluation. Pairs
    sharing a `dedup(..., cache=cache)` with final scoring reuse every decision."""
    if max_pairs is not None and max_pairs < 1:
        raise ValueError(f"max_pairs must be at least 1, got {max_pairs!r}")
    return _LeafWeights(matcher=matcher, max_pairs=max_pairs)


def _runner_up(W: sp.csr_matrix, idx: int, exclude: int) -> float:
    s, e = W.indptr[idx], W.indptr[idx + 1]
    if s == e:
        return 0.0
    cols = W.indices[s:e]
    vals = W.data[s:e]
    other = vals[cols != exclude]
    return float(other.max()) if len(other) else 0.0


@dataclasses.dataclass(frozen=True)
class _LockConfident:
    fast: Stage
    slow: Stage
    margin: float
    top_k: int = 3
    min_fast: float = 0.0
    min_slow: float = 0.0
    prunes: bool = True

    def __call__(self, pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                 support: sp.csr_matrix | None, ctx: AlignContext) -> sp.csr_matrix:
        n, m = len(pred_rows), len(gold_rows)
        W_fast = self.fast(pred_rows, gold_rows, support, ctx).tocsr()
        if W_fast.nnz == 0:
            W_slow = self.slow(pred_rows, gold_rows, support, ctx).tocsr()
            if self.min_slow > 0.0 and W_slow.nnz:
                W_slow.data[W_slow.data < self.min_slow] = 0.0
                W_slow.eliminate_zeros()
            return W_slow

        pairs, _, _ = OM.sparse_pairs(list(range(n)), list(range(m)), W_fast, min_weight=self.min_fast)
        Wc_fast = W_fast.tocsc()
        locked: list[tuple[int, int, float]] = []
        locked_p: set[int] = set()
        locked_g: set[int] = set()
        for i, j in pairs:
            w = float(W_fast[i, j])
            if (w - _runner_up(W_fast, i, j) > self.margin) and (w - _runner_up(Wc_fast, j, i) > self.margin):
                locked.append((i, j, w))
                locked_p.add(i)
                locked_g.add(j)

        free_p = [i for i in range(n) if i not in locked_p]
        free_g = [j for j in range(m) if j not in locked_g]
        W_locked = sp.csr_matrix(
            ([w for _, _, w in locked], ([i for i, _, _ in locked], [j for _, j, _ in locked])),
            shape=(n, m), dtype=np.float64,
        )
        if not free_p or not free_g:
            return W_locked

        sub_W = W_fast[free_p, :][:, free_g].tocsr()
        if sub_W.nnz:
            pruned_sub = _topk_sparse_csr(sub_W, self.top_k, self.min_fast)
            coo = pruned_sub.tocoo()
            fp, fg = np.array(free_p, dtype=np.int32), np.array(free_g, dtype=np.int32)
            sub_support = sp.csr_matrix((coo.data, (fp[coo.row], fg[coo.col])), shape=(n, m), dtype=np.float64)
        elif support is not None:
            sub_s = support[free_p, :][:, free_g].tocoo()
            fp, fg = np.array(free_p, dtype=np.int32), np.array(free_g, dtype=np.int32)
            sub_support = sp.csr_matrix((sub_s.data, (fp[sub_s.row], fg[sub_s.col])), shape=(n, m), dtype=np.float64)
        else:
            fp, fg = np.array(free_p, dtype=np.int32), np.array(free_g, dtype=np.int32)
            rr = np.repeat(fp, len(fg))
            cc = np.tile(fg, len(fp))
            sub_support = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(n, m), dtype=np.float64)

        if sub_support.nnz == 0:
            return W_locked
        W_slow = self.slow(pred_rows, gold_rows, sub_support, ctx).tocsr()
        W_slow = W_slow.multiply(_support_mask(sub_support)).tocsr()
        if self.min_slow > 0.0 and W_slow.nnz:
            W_slow.data[W_slow.data < self.min_slow] = 0.0
            W_slow.eliminate_zeros()
        out = (W_locked + W_slow).tocsr()
        out.eliminate_zeros()
        return out


def lock_confident(
    fast: Stage,
    slow: Stage,
    *,
    margin: float,
    top_k: int = 3,
    min_fast: float = 0.0,
    min_slow: float = 0.0,
) -> Stage:
    """Solves `fast` first, locks pairs whose matched weight beats the runner-up on both sides by more than
    `margin`, and calls `slow` only on the remaining uncertain rows (in a disjoint component so `fast` and
    `slow` weight scales cannot steal from each other). Set `min_fast`/`min_slow` here and keep
    `pair_pipeline(..., min_weight=0.0)` when the two stages use different scales."""
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k!r}")
    if margin < 0.0:
        raise ValueError(f"margin must be non-negative, got {margin!r}")
    return _LockConfident(fast=fast, slow=slow, margin=margin, top_k=top_k,
                          min_fast=min_fast, min_slow=min_slow)


@dataclasses.dataclass(frozen=True)
class _Pipeline:
    stages: tuple[Stage, ...]
    min_weight: float = 0.0
    peel_exact: bool = True

    def __call__(self, pred: dict[Hashable, Row], gold: dict[Hashable, Row],
                 ctx: AlignContext = AlignContext()) -> tuple[list[tuple[Hashable, Hashable]], bool]:
        if not pred or not gold:
            return [], True
        if self.peel_exact:
            peeled, rem_p, rem_g = peel_exact_rows(pred, gold)
            if not rem_p or not rem_g:
                return peeled, True
        else:
            peeled, rem_p, rem_g = [], pred, gold

        pi = sorted(rem_p, key=lambda i: (rem_p[i].key, serialize_row(rem_p[i])))
        gi = sorted(rem_g, key=lambda j: (rem_g[j].key, serialize_row(rem_g[j])))
        p_rows = [rem_p[i] for i in pi]
        g_rows = [rem_g[j] for j in gi]
        stage_ctx = AlignContext(ctx.prefix, ctx.schema, tuple(pi))
        support: sp.csr_matrix | None = None
        for stage in self.stages:
            support = stage(p_rows, g_rows, support, stage_ctx)
            if support.nnz == 0:
                return peeled, not any(_prunes(s) for s in self.stages)
        assert support is not None
        solved, _, _ = OM.sparse_pairs(pi, gi, support, min_weight=self.min_weight)
        is_exact = not any(_prunes(s) for s in self.stages)
        return peeled + solved, is_exact


def pair_pipeline(*stages: Stage, min_weight: float = 0.0, peel_exact: bool = True) -> Pairer:
    """Composable row pairer: exact-row peeling -> chained sparse-weight stages -> sparse Hungarian.

    Each stage takes `(pred_rows, gold_rows, support, ctx)` and returns a sparse `(N, M)` weight matrix,
    which becomes `support` for the next stage. With no stages, defaults to `exact_weights`."""
    chosen = stages if stages else (exact_weights,)
    return _Pipeline(stages=tuple(chosen), min_weight=min_weight, peel_exact=peel_exact)


def align(gold: Leaves, pred: Leaves, ordered: frozenset = frozenset(), *,
          pairer: Pairer = pair_exact,
          schema: Mapping[Address, dict[str, Any]] | None = None) -> tuple[Leaves, list]:
    """Renumbers the prediction's rows to match the gold's. Returns the rewritten addresses, and the sizes
    of any array not paired exactly.

    Object keys mean the same thing on both sides (the schema names them), but array indices don't: a
    system's row 0 may be the gold's row 2. Once rows are paired and renumbered, scoring compares two
    sets of addresses. By default (`pairer=pair_exact`) this runs exact canonical pairing, descending into
    nested arrays when pricing outer rows. Pass a custom `pairer` (such as `pair_pipeline(...)`) to align
    rows with fuzzy, embedding, cross-encoder or LLM weights.

    It works outside in, one depth at a time. When an outer row moves, its nested arrays are
    located again before pairing the next depth. An `ordered` array is left as it is.

    >>> g = flatten({"r": [{"a": 1}, {"a": 2}]})
    >>> p = flatten({"r": [{"a": 2}, {"a": 1}]})       # right answer, rows swapped
    >>> align(g, p)[0] == g
    True
    """
    inexact: list = []
    scale = 1 + len(pred)
    schema_nodes = schema if schema is not None else matchers.EMPTY_SCHEMA
    renamed_any = False
    paired_array = False
    # Renumbering can change array addresses, but preserves their depths and order policy.
    arrays = _find_arrays(chain(gold, pred))
    depths = sorted({len(prefix) for prefix in arrays if node_key(prefix) not in ordered})
    for depth in depths:
        gold_groups = _arrays_at_depth(gold, depth)
        pred_groups = _arrays_at_depth(pred, depth)
        moved: dict[Address, Address] = {}
        for prefix in arrays:
            if len(prefix) != depth or prefix not in pred_groups or prefix not in gold_groups:
                continue
            if node_key(prefix) in ordered:
                continue
            paired_array = True
            gold_rows = _extract_rows_at(gold_groups[prefix], prefix, ordered)
            pred_rows = _extract_rows_at(pred_groups[prefix], prefix, ordered)
            if pairer is pair_exact:
                paired = {i: j for i, j, _, _ in _best_pairing(pred_rows, gold_rows, scale, inexact)}
            else:
                ctx = AlignContext(prefix, schema_nodes)
                got_pairs, is_exact = pairer(pred_rows, gold_rows, ctx)
                if not is_exact:
                    inexact.append(max(len(pred_rows), len(gold_rows)))
                paired = dict(got_pairs)
            for pred_index in pred_rows:
                if pred_index in paired:
                    aligned_index = paired[pred_index]
                elif isinstance(pred_index, str):
                    continue  # This unmatched row already has a prediction-only label.
                else:
                    aligned_index = f"p{pred_index}"
                if aligned_index != pred_index:
                    moved[prefix + ((INDEX, pred_index),)] = prefix + ((INDEX, aligned_index),)

        # Sibling arrays have disjoint addresses. Apply all their row moves together,
        # preserving leaf iteration order for tie-breaking at the next depth.
        if moved:
            end = depth + 1
            renamed: Leaves = {}
            for address, value in pred.items():
                row = moved.get(address[:end])
                renamed[address if row is None else row + address[end:]] = value
            pred = renamed
            renamed_any = True
            if depth != depths[-1]:
                arrays = _find_arrays(chain(gold, pred))
    # Pairing an array returns a separate leaf map even when all its indices agree.
    if paired_array and not renamed_any:
        pred = pred.copy()
    return pred, inexact


def _arrays_at_depth(leaves: Leaves, depth: int) -> dict[Address, Leaves]:
    groups: defaultdict[Address, Leaves] = defaultdict(dict)
    for address, value in leaves.items():
        if len(address) > depth and address[depth][0] == INDEX:
            groups[address[:depth]][address] = value
    return groups
