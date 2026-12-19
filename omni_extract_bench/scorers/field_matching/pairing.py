"""Pairing rows: which predicted row goes with which gold row, so every value has the same address on both
sides.

- `align`: renumbers the prediction's rows to match the gold's, outside in by array depth;
- `pair_exact`: the default exact-equality pairer (sparse `P @ G.T`, recursive for nested arrays); and
- `pair_pipeline`: composable alignment for fuzzy and embedding matchers:
  exact-row peeling -> chained sparse-weight stages (`exact_weights`, `top_k_embed`, `column_sim`, `add`) ->
  sparse Hungarian solve."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from itertools import chain
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp

from . import matchers
from . import matching as OM
from . import values
from .documents import INDEX, KEY, Address, Leaves, _find_arrays, node_key
from .documents import flatten, show  # noqa: F401 -- the examples in the docstrings use them


class Row(NamedTuple):
    """One element of an array, split by how its values are reached.

    - `named`: canonicalised values reached by key (`issuer`), which the schema names the same on both
      sides, so they compare by lookup;
    - `arrays`: nested arrays, whose elements are reached by position, so they must be paired first
      (`_worth_if_paired`); and
    - `raw`: the original un-canonicalised values for `named`, used by fuzzy and embedding aligners.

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


def _named_overlap_csr(pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                       *, include_shared: bool = False, idf: bool = False):
    """Sparse `(N, M)` matrix of canonical `(address, value)` matches (optionally IDF-weighted so constant
    boilerplate columns approach 0 while unique values stay 1.0, and optionally returning shared-address counts)."""
    n, m = len(pred_rows), len(gold_rows)
    vals: dict = {}
    addrs: dict = {}

    def columns(rows):
        vptr, vidx, aptr, aidx = [0], [], [0], []
        for r in rows:
            for a, v in r.named.items():
                item = (a, v)
                j = vals.get(item)
                if j is None:
                    j = vals[item] = len(vals)
                vidx.append(j)
                if include_shared:
                    k = addrs.get(a)
                    if k is None:
                        k = addrs[a] = len(addrs)
                    aidx.append(k)
            vptr.append(len(vidx))
            if include_shared:
                aptr.append(len(aidx))
        return (vptr, vidx), (aptr, aidx)

    pv, pa = columns(pred_rows)
    gv, ga = columns(gold_rows)

    def csr(built, rows, width):
        ptr, idx = built
        return sp.csr_matrix((np.ones(len(idx), np.int32), np.array(idx, np.int32),
                              np.array(ptr, np.int64)), shape=(rows, width))

    P = csr(pv, n, len(vals))
    G = csr(gv, m, len(vals))
    if idf and len(vals):
        total = n + m
        if total > 2:
            df = np.asarray(P.sum(axis=0) + G.sum(axis=0)).ravel().astype(np.float64)
            w = np.clip(np.log((total + 1.0) / np.maximum(df, 1.0)) / np.log((total + 1.0) / 2.0), 0.0, 1.0)
            matched_sp = (P.astype(np.float64).multiply(w) @ G.astype(np.float64).T).tocsr()
        else:
            matched_sp = (P @ G.T).tocsr().astype(np.float64)
    else:
        matched_sp = (P @ G.T).tocsr()
    matched_sp.eliminate_zeros()
    if not include_shared:
        return matched_sp.astype(np.float64)
    shared_sp = (csr(pa, n, len(addrs)) @ csr(ga, m, len(addrs)).T).tocsr()
    return matched_sp, shared_sp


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
    try:
        matched_sp, shared_sp = _named_overlap_csr([pred[k] for k in pi], [gold[k] for k in gi],
                                                   include_shared=True)
    except TypeError:
        return None

    deep_p = {i: {a for a, sub in pred[k].arrays.items() if sub} for i, k in enumerate(pi)}
    deep_g = {j: {a for a, sub in gold[k].arrays.items() if sub} for j, k in enumerate(gi)}
    shared_paths = (set().union(*deep_p.values()) & set().union(*deep_g.values())) if deep_p and deep_g else set()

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


Pairer = Callable[[dict[Hashable, Row], dict[Hashable, Row]],
                  tuple[list[tuple[Hashable, Hashable]], list[int]]]
Stage = Callable[[Sequence[Row], Sequence[Row], sp.csr_matrix | None, list[int]], sp.csr_matrix]


def _leaf_count(row: Row) -> int:
    return len(row.named) + sum(_leaf_count(c) for sub in row.arrays.values() for c in sub.values())


def pair_exact(pred: dict[Hashable, Row], gold: dict[Hashable, Row]) -> tuple[list[tuple[Hashable, Hashable]], list[int]]:
    """The default exact-equality pairer: sparse `P @ G.T` for flat arrays, recursive for nested ones."""
    scale = 1 + sum(_leaf_count(r) for r in pred.values())
    inexact: list[int] = []
    pairs = _best_pairing(pred, gold, scale, inexact)
    return [(i, j) for i, j, _, _ in pairs], inexact


def _join_budgeted(parts: Sequence[str], max_chars: int | None, sep: str = " | ") -> str:
    """Joins `parts` with `sep`, keeping total length within `max_chars` via water-filling so short fields
    stay intact and long fields share the remaining budget equally."""
    if not parts:
        return ""
    if max_chars is None:
        return sep.join(parts)
    budget = max(max_chars - len(sep) * (len(parts) - 1), len(parts))
    if sum(len(p) for p in parts) <= budget:
        return sep.join(parts)
    # Water-fill shortest parts first so short identifying columns are never truncated by one huge prose field.
    rem = budget
    cap = budget
    for left, length in enumerate(sorted(len(p) for p in parts)):
        share = rem // (len(parts) - left)
        if length <= share:
            rem -= length
        else:
            cap = max(share, 1)
            break
    return sep.join(p[:cap] for p in parts)[:max_chars]


def serialize_row(row: Row, *, max_chars: int | None = None) -> str:
    """Deterministic text representation of a row for embeddings and tie-breaking, independent of row
    position. Includes nested array content. When `max_chars` is given, water-fills the budget across fields
    so one huge prose column cannot crowd out shorter identifying columns.

    >>> r = _extract_rows_at(flatten({"t": ["alpha"]}), ((KEY, "t"),), frozenset())[0]
    >>> serialize_row(r)
    'alpha'
    >>> r2 = _extract_rows_at(flatten({"r": [{"b": 2, "a": "x"}]}), ((KEY, "r"),), frozenset())[0]
    >>> serialize_row(r2)
    'a: x | b: 2'
    """
    raw = _raw(row)
    if not row.arrays and len(raw) == 1 and () in raw:
        s = str(raw[()])
        return s if max_chars is None else s[:max_chars]
    parts: list[str] = []
    for a in sorted(raw, key=show):
        parts.append(str(raw[a]) if not a else f"{show(a)}: {raw[a]}")
    for path in sorted(row.arrays, key=show):
        kids = sorted((r.key, serialize_row(r, max_chars=max_chars)) for r in row.arrays[path].values())
        inner = _join_budgeted([text for _, text in kids], max_chars, sep="; ")
        parts.append(f"{show(path)}: [{inner}]")
    return _join_budgeted(parts, max_chars, sep=" | ")


def peel_exact_rows(
    pred: dict[Hashable, Row], gold: dict[Hashable, Row],
) -> tuple[list[tuple[Hashable, Hashable]], dict[Hashable, Row], dict[Hashable, Row]]:
    """Matches canonically identical rows 1-to-1 in `O(N + M)` before approximate stages run.

    Provably optimal for leaf-count weights and a fast heuristic for embedding weights; also prevents
    top-K retrieval from starving duplicate rows."""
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


def _support_coords(support: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    coo = support.tocoo()
    keep = coo.data > 0.0
    return coo.row[keep].astype(np.int32), coo.col[keep].astype(np.int32)


def _exact_overlap(pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                   support: sp.csr_matrix | None, inexact: list[int], *, idf: bool) -> sp.csr_matrix:
    n, m = len(pred_rows), len(gold_rows)
    W = _named_overlap_csr(pred_rows, gold_rows, idf=idf)
    if support is not None:
        mask = support.tocsr().copy()
        mask.eliminate_zeros()
        if mask.nnz:
            mask.data[:] = 1.0
        W = W.multiply(mask).tocsr()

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
            rs, cs = _support_coords(support)
            cand = [(i, j) for i, j in zip(rs.tolist(), cs.tolist(), strict=True) if deep_p[i] & deep_g[j]]
        if cand:
            add_r, add_c, add_v = [], [], []
            for i, j in cand:
                nested = 0
                for path in deep_p[i] & deep_g[j]:
                    for _a, _b, mt, _sh in _best_pairing(pred_rows[i].arrays[path], gold_rows[j].arrays[path],
                                                         scale, inexact):
                        nested += mt
                if nested:
                    add_r.append(i); add_c.append(j); add_v.append(float(nested))
            if add_v:
                W = (W + sp.csr_matrix((add_v, (add_r, add_c)), shape=(n, m), dtype=np.float64)).tocsr()
    W.eliminate_zeros()
    return W


def exact_weights(pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                  support: sp.csr_matrix | None, inexact: list[int]) -> sp.csr_matrix:
    """Counts matching canonical leaves per row pair, including nested arrays recursively."""
    return _exact_overlap(pred_rows, gold_rows, support, inexact, idf=False)


def idf_exact_weights(pred_rows: Sequence[Row], gold_rows: Sequence[Row],
                      support: sp.csr_matrix | None, inexact: list[int]) -> sp.csr_matrix:
    """IDF-weighted canonical leaf overlap: unique `(column, value)` matches score 1.0 while constant
    boilerplate columns (such as `currency='USD'`) decay toward 0. Includes nested arrays recursively."""
    return _exact_overlap(pred_rows, gold_rows, support, inexact, idf=True)


def _l2_normalize_csr(X: sp.csr_matrix) -> sp.csr_matrix:
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    return sp.diags(inv) @ X


def _prune_csr_topk(W: sp.csr_matrix, k: int) -> tuple[sp.csr_matrix, bool]:
    n, m = W.shape
    cap = max(2 * k, k + 16)
    pruned = False
    rs: list[np.ndarray] = []
    cs: list[np.ndarray] = []
    vs: list[np.ndarray] = []

    def take(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, count: int, transpose: bool) -> None:
        nonlocal pruned
        for i in range(count):
            s, e = indptr[i], indptr[i + 1]
            if s == e:
                continue
            vals, cols = data[s:e], indices[s:e]
            if len(vals) > k:
                order = np.argsort(-vals, kind="mergesort")
                thresh = float(vals[order[k - 1]])
                ties = np.flatnonzero(vals >= thresh - 1e-12)
                picked = ties if len(ties) <= cap else order[:k]
                if len(picked) < len(vals):
                    pruned = True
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
        return sp.csr_matrix((n, m), dtype=np.float64), pruned
    return _csr_from_max(n, m, np.concatenate(rs), np.concatenate(cs), np.concatenate(vs)), pruned


def char_ngram_weights(*, n: int = 3, top_k: int = 50, exact_below: int = 2 * 10**6,
                       max_field_chars: int = 2000) -> Stage:
    """Column-scoped character n-gram TF-IDF cosine similarity (`O(nnz)` local sparse matmul, zero API calls).

    Captures OCR typos (`Sarl Conofrance` vs `Sari Copofrance`), formatting variants, and near-match names
    within matching columns while IDF automatically downweights boilerplate values."""
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n!r}")

    def _stage(pred_rows: Sequence[Row], gold_rows: Sequence[Row],
               support: sp.csr_matrix | None, inexact: list[int]) -> sp.csr_matrix:
        nr, mr = len(pred_rows), len(gold_rows)
        if not nr or not mr:
            return sp.csr_matrix((nr, mr), dtype=np.float64)
        vocab: dict[tuple[Address, str], int] = {}

        def build(rows: Sequence[Row]) -> sp.csr_matrix:
            ptr, idx = [0], []
            for r in rows:
                for a, v in _raw(r).items():
                    s = matchers.normalize_text(v)[:max_field_chars]
                    if not s:
                        continue
                    padded = f" {s} "
                    grams = {padded[i:i + n] for i in range(max(len(padded) - n + 1, 0))} or {padded}
                    for g in grams:
                        key = (a, g)
                        j = vocab.get(key)
                        if j is None:
                            j = vocab[key] = len(vocab)
                        idx.append(j)
                ptr.append(len(idx))
            return sp.csr_matrix(
                (np.ones(len(idx), dtype=np.float64), np.array(idx, dtype=np.int32), np.array(ptr, dtype=np.int64)),
                shape=(len(rows), len(vocab)),
            )

        P = build(pred_rows)
        G = build(gold_rows)
        if not vocab:
            return sp.csr_matrix((nr, mr), dtype=np.float64)
        if P.shape[1] < G.shape[1]:
            P = sp.csr_matrix((P.data, P.indices, P.indptr), shape=(nr, G.shape[1]))
        total = nr + mr
        if total > 2:
            df = np.asarray(P.sum(axis=0) + G.sum(axis=0)).ravel()
            idf = np.log((total + 1.0) / np.maximum(df, 1.0))
            P = P.multiply(idf).tocsr()
            G = G.multiply(idf).tocsr()
        P = _l2_normalize_csr(P)
        G = _l2_normalize_csr(G)
        W = (P @ G.T).tocsr()
        W.eliminate_zeros()
        if nr * mr > exact_below and W.nnz:
            W, pruned = _prune_csr_topk(W, top_k)
            if pruned:
                inexact.append(max(nr, mr))
        if support is not None:
            mask = support.tocsr().copy()
            mask.eliminate_zeros()
            if mask.nnz:
                mask.data[:] = 1.0
            W = W.multiply(mask).tocsr()
            W.eliminate_zeros()
        return W

    return _stage


_EMBED_CHUNK_CELLS = 16 * 10**6
_FLOAT32_TIE_EPS = 1e-6


def _embed_unique(texts: Sequence[str], embed_fn: Callable[[Sequence[str]], np.ndarray]) -> np.ndarray:
    uniq: list[str] = []
    index: dict[str, int] = {}
    ids = np.empty(len(texts), dtype=np.int32)
    for idx, t in enumerate(texts):
        u = index.get(t)
        if u is None:
            u = index[t] = len(uniq)
            uniq.append(t)
        ids[idx] = u
    vecs = np.asarray(embed_fn(uniq), dtype=np.float32)
    if vecs.ndim != 2 or vecs.shape[0] != len(uniq):
        raise ValueError(f"embed_fn must return a 2D array of shape ({len(uniq)}, D); got {vecs.shape}")
    if not np.all(np.isfinite(vecs)):
        raise ValueError("embed_fn returned NaN or Inf values")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = np.divide(vecs, norms, out=np.zeros_like(vecs), where=norms > 0)
    return vecs[ids]


def _topk_dense(A: np.ndarray, B: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    n, m = A.shape[0], B.shape[0]
    chunk = max(1, _EMBED_CHUNK_CELLS // max(m, 1))
    cap = max(2 * k, k + 16)
    pruned = False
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
            if len(picked) < int(np.count_nonzero(row > 0.0)):
                pruned = True
            vals = row[picked]
            pos = vals > 0.0
            if pos.any():
                out_r.append(np.full(int(pos.sum()), start + off, dtype=np.int32))
                out_c.append(picked[pos].astype(np.int32))
                out_v.append(vals[pos].astype(np.float64))
    if not out_r:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), pruned
    return np.concatenate(out_r), np.concatenate(out_c), np.concatenate(out_v), pruned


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


def top_k_embed(
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    *,
    k: int = 15,
    threshold: float = 0.0,
    serialize: Callable[[Row], str] = serialize_row,
    center: bool = False,
    exact_below: int = 0,
) -> Stage:
    """Symmetric top-K retrieval from dense row embeddings (`O(N + M)` embed calls), returning positive
    cosine similarities (`>= threshold`) as sparse weights.

    With `center=True` (when `n > 1 and m > 1`), subtracts the table's mean embedding vector before L2
    normalisation so shared schema boilerplate (`column: ... | currency: USD`) cancels out. With
    `exact_below > 0`, tables with `n * m <= exact_below` keep every positive pair without top-K pruning."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k!r}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")

    def _stage(pred_rows: Sequence[Row], gold_rows: Sequence[Row],
               support: sp.csr_matrix | None, inexact: list[int]) -> sp.csr_matrix:
        n, m = len(pred_rows), len(gold_rows)
        if not n or not m:
            return sp.csr_matrix((n, m), dtype=np.float64)
        texts = [serialize(r) for r in pred_rows] + [serialize(r) for r in gold_rows]
        vecs = _embed_unique(texts, embed_fn)
        if center and n > 1 and m > 1:
            vecs = vecs - vecs.mean(axis=0, keepdims=True)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = np.divide(vecs, norms, out=np.zeros_like(vecs), where=norms > 0)
        ep, eg = vecs[:n], vecs[n:]
        k_eff = max(n, m) if (exact_below and n * m <= exact_below) else k
        r1, c1, v1, p1 = _topk_dense(ep, eg, k_eff)
        c2, r2, v2, p2 = _topk_dense(eg, ep, k_eff)
        W = _csr_from_max(n, m, np.concatenate([r1, r2]), np.concatenate([c1, c2]), np.concatenate([v1, v2]))
        if threshold > 0.0 and W.nnz:
            W.data[W.data < threshold] = 0.0
            W.eliminate_zeros()
        if p1 or p2:
            inexact.append(max(n, m))
        if support is not None:
            mask = support.tocsr().copy()
            mask.eliminate_zeros()
            if mask.nnz:
                mask.data[:] = 1.0
            W = W.multiply(mask).tocsr()
            W.eliminate_zeros()
        return W

    return _stage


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


def column_sim(
    sim_matrix_fn: Callable[[Sequence[Any], Sequence[Any]], np.ndarray | sp.spmatrix],
    *,
    skip_exact: bool = False,
) -> Stage:
    """Row-pair weights via per-column unique-value similarity matrices.

    Prices flat `named` columns at this depth (not nested arrays). When `skip_exact=True`, zeroes out pairs
    whose `values.canon_key` already agrees so `add(exact_weights, column_sim(..., skip_exact=True))` never
    double-counts exact matches. When `support is not None`, evaluates only unique values touched by `support`
    in `O(|support|)` memory."""
    def _stage(pred_rows: Sequence[Row], gold_rows: Sequence[Row],
               support: sp.csr_matrix | None, inexact: list[int]) -> sp.csr_matrix:
        n, m = len(pred_rows), len(gold_rows)
        rs, cs = (_support_coords(support) if support is not None else (None, None))
        if rs is not None and len(rs) == 0:
            return sp.csr_matrix((n, m), dtype=np.float64)

        active_p = set(rs.tolist()) if rs is not None else None
        active_g = set(cs.tolist()) if cs is not None else None
        p_cols: dict[Address, list[tuple[int, Any]]] = defaultdict(list)
        g_cols: dict[Address, list[tuple[int, Any]]] = defaultdict(list)
        for i, r in enumerate(pred_rows):
            if active_p is None or i in active_p:
                for a, v in _raw(r).items():
                    p_cols[a].append((i, v))
        for j, r in enumerate(gold_rows):
            if active_g is None or j in active_g:
                for a, v in _raw(r).items():
                    g_cols[a].append((j, v))

        total = sp.csr_matrix((n, m), dtype=np.float64) if rs is None else None
        edge_scores = np.zeros(len(rs), dtype=np.float64) if rs is not None else None

        for a in set(p_cols) & set(g_cols):
            u_p, pr_ids, pu_ids = _encode_unique(p_cols[a])
            u_g, gr_ids, gu_ids = _encode_unique(g_cols[a])
            S = sim_matrix_fn(u_p, u_g)
            S_mat = (S.toarray().astype(np.float64, copy=True) if sp.issparse(S)
                     else np.asarray(S, dtype=np.float64).copy())
            if S_mat.shape != (len(u_p), len(u_g)):
                raise ValueError(f"sim_matrix_fn returned shape {S_mat.shape}, expected {(len(u_p), len(u_g))}")
            if not np.all(np.isfinite(S_mat)):
                raise ValueError("sim_matrix_fn returned NaN or Inf scores")
            if skip_exact:
                by_gc: dict[str, list[int]] = defaultdict(list)
                for j, v in enumerate(u_g):
                    by_gc[values.canon_key(v)].append(j)
                for i, v in enumerate(u_p):
                    if (ck := values.canon_key(v)) in by_gc:
                        S_mat[i, by_gc[ck]] = 0.0
            S_mat[S_mat <= 0.0] = 0.0

            if rs is None:
                S_sp = sp.csr_matrix(S_mat)
                if S_sp.nnz:
                    I_p = sp.csr_matrix((np.ones(len(pr_ids)), (pr_ids, pu_ids)), shape=(n, len(u_p)))
                    I_g = sp.csr_matrix((np.ones(len(gr_ids)), (gr_ids, gu_ids)), shape=(m, len(u_g)))
                    assert total is not None
                    total = total + (I_p @ S_sp @ I_g.T)
            else:
                p_lookup = np.full(n, -1, dtype=np.int32)
                p_lookup[pr_ids] = pu_ids
                g_lookup = np.full(m, -1, dtype=np.int32)
                g_lookup[gr_ids] = gu_ids
                pi_u, gi_u = p_lookup[rs], g_lookup[cs]
                both = (pi_u >= 0) & (gi_u >= 0)
                if both.any():
                    assert edge_scores is not None
                    edge_scores[both] += S_mat[pi_u[both], gi_u[both]]

        if rs is None:
            assert total is not None
            total = total.tocsr()
            total.eliminate_zeros()
            return total
        assert edge_scores is not None
        keep = edge_scores > 0.0
        W = sp.csr_matrix((edge_scores[keep], (rs[keep], cs[keep])), shape=(n, m), dtype=np.float64)
        W.eliminate_zeros()
        return W

    return _stage


def add(*stages: Stage) -> Stage:
    """Element-wise sum of multiple stages (e.g. `add(exact_weights, top_k_embed(embed, k=15, threshold=0.55))`)."""
    if not stages:
        raise ValueError("add requires at least one stage")

    def _stage(pred_rows: Sequence[Row], gold_rows: Sequence[Row],
               support: sp.csr_matrix | None, inexact: list[int]) -> sp.csr_matrix:
        out = stages[0](pred_rows, gold_rows, support, inexact).tocsr()
        for stage in stages[1:]:
            out = (out + stage(pred_rows, gold_rows, support, inexact).tocsr()).tocsr()
        out.eliminate_zeros()
        return out

    return _stage


def pair_pipeline(*stages: Stage, peel_exact: bool = True) -> Pairer:
    """Composable row pairer: exact-row peeling -> chained sparse-weight stages -> sparse Hungarian.

    Each stage takes `(pred_rows, gold_rows, support, inexact)` and returns a sparse `(N, M)` weight matrix,
    which becomes `support` for the next stage. With no stages, defaults to `exact_weights`."""
    chosen = stages if stages else (exact_weights,)

    def _pair(pred: dict[Hashable, Row], gold: dict[Hashable, Row]) -> tuple[list[tuple[Hashable, Hashable]], list[int]]:
        if not pred or not gold:
            return [], []
        if peel_exact:
            peeled, rem_p, rem_g = peel_exact_rows(pred, gold)
            if not rem_p or not rem_g:
                return peeled, []
        else:
            peeled, rem_p, rem_g = [], pred, gold

        pi = sorted(rem_p, key=lambda i: (rem_p[i].key, serialize_row(rem_p[i])))
        gi = sorted(rem_g, key=lambda j: (rem_g[j].key, serialize_row(rem_g[j])))
        p_rows = [rem_p[i] for i in pi]
        g_rows = [rem_g[j] for j in gi]
        inexact: list[int] = []
        support: sp.csr_matrix | None = None
        for stage in chosen:
            support = stage(p_rows, g_rows, support, inexact)
            if support.nnz == 0:
                return peeled, inexact
        assert support is not None
        solved, _, _ = OM.sparse_pairs(pi, gi, support)
        return peeled + solved, inexact

    return _pair


def _validate_pairs(pairs: Sequence[tuple[Hashable, Hashable]],
                    pred_rows: dict[Hashable, Row], gold_rows: dict[Hashable, Row]) -> dict[Hashable, Hashable]:
    paired: dict[Hashable, Hashable] = {}
    used_g: set[Hashable] = set()
    for p_idx, g_idx in pairs:
        if p_idx not in pred_rows:
            raise ValueError(f"pairer returned unknown predicted row index {p_idx!r}")
        if g_idx not in gold_rows:
            raise ValueError(f"pairer returned unknown gold row index {g_idx!r}")
        if p_idx in paired:
            raise ValueError(f"pairer mapped predicted row {p_idx!r} more than once")
        if g_idx in used_g:
            raise ValueError(f"pairer mapped two predicted rows to gold row {g_idx!r}")
        paired[p_idx] = g_idx
        used_g.add(g_idx)
    return paired


def align(gold: Leaves, pred: Leaves, ordered: frozenset = frozenset(), *,
          pairer: Pairer = pair_exact) -> tuple[Leaves, list]:
    """Renumbers the prediction's rows to match the gold's. Returns the rewritten addresses, and the sizes
    of any array not paired exactly.

    Object keys mean the same thing on both sides (the schema names them), but array indices don't: a
    system's row 0 may be the gold's row 2. Once rows are paired and renumbered, scoring compares two
    sets of addresses. By default (`pairer=pair_exact`) this runs exact canonical pairing, descending into
    nested arrays when pricing outer rows. Pass a custom `pairer` (such as `pair_pipeline(...)`) to align
    rows with fuzzy or embedding weights.

    It works outside in, one depth at a time. When an outer row moves, its nested arrays are
    located again before pairing the next depth. An `ordered` array is left as it is.

    >>> g = flatten({"r": [{"a": 1}, {"a": 2}]})
    >>> p = flatten({"r": [{"a": 2}, {"a": 1}]})       # right answer, rows swapped
    >>> align(g, p)[0] == g
    True
    """
    inexact: list = []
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
            got_pairs, arr_inexact = pairer(pred_rows, gold_rows)
            inexact.extend(arr_inexact)
            paired = _validate_pairs(got_pairs, pred_rows, gold_rows)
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
