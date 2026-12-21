#!/usr/bin/env python3
"""Row matching: the maximum-weight pairing of predicted rows to gold rows, exact when it fits in memory
and greedy (and reported as approximate) when it doesn't."""

import numpy as _np
import scipy.sparse as _sp
from scipy import optimize
from scipy.sparse import csgraph

MAX_EXACT = 20000
MAX_CELLS = 250 * 10**6
MAX_CELLS_DENSE = 500 * 10**6
EXACT_BYTES_PER_CELL = 8
GREEDY_BYTES_PER_PAIR = 72


def _exact_ok(n, m, positives=None):
    """Whether a block of `n` by `m` rows is solved exactly rather than greedily. Below `MAX_CELLS` it is
    exact; above `MAX_CELLS_DENSE` it is greedy, so memory stays bounded; in between it is whichever is
    cheaper, judged from `positives`, an upper bound on the pairs worth anything (None: as if it weren't
    given)."""
    lo, hi = (n, m) if n <= m else (m, n)
    if lo > MAX_EXACT:
        return False
    cells = lo * hi
    if cells <= MAX_CELLS:
        return True
    if positives is None or cells > MAX_CELLS_DENSE:
        return False
    return cells * EXACT_BYTES_PER_CELL <= positives * GREEDY_BYTES_PER_PAIR


def sparse_pairs(pred_rows, gt_rows, weights):
    """The exact maximum-weight pairing from a sparse weight matrix, without building a dense one.

    The sparse solver assigns every row of the smaller side, but this metric must be free to leave a row
    unpaired. So each row gets a private escape column worth less than any real gain:
    - for integer weights (`>= 1`), real weights are scaled by `n + m + 1` against escape weight `1`, so no
      set of escapes outweighs one real unit; and
    - for continuous float weights, blocks up to 2M cells solve directly via `optimal_pairs` (exact zero
      escapes), and larger blocks use `eps = min(w_min / (n + m + 1), w_max * 1e-10 / max(n, 1))`."""
    n, m = weights.shape
    W = weights.tocsr().astype(_np.float64, copy=True)
    if W.nnz:
        if not _np.all(_np.isfinite(W.data)):
            raise ValueError("weight matrix contains NaN or Inf; filter or sanitize scores before matching")
        if (drop := W.data <= 0.0).any():
            W.data[drop] = 0.0
    W.eliminate_zeros()
    if W.nnz == 0:
        return [], list(pred_rows), list(gt_rows)
    w_min = float(W.data.min())
    w_max = float(W.data.max())
    is_int = w_min >= 1.0 and bool(_np.all(W.data == _np.floor(W.data)))
    if not is_int and n * m <= 2 * 10**6:
        return optimal_pairs(pred_rows, gt_rows, weights=W.toarray())
    if is_int:
        escape = _sp.csr_matrix((_np.ones(n), (_np.arange(n), _np.arange(n))), shape=(n, n))
        aug = _sp.hstack([W * (n + m + 1), escape], format="csr")
    else:
        eps = min(w_min / (n + m + 1), w_max * 1e-10 / max(n, 1))
        escape = _sp.csr_matrix((_np.full(n, eps), (_np.arange(n), _np.arange(n))), shape=(n, n))
        aug = _sp.hstack([W, escape], format="csr")
    rows, cols = csgraph.min_weight_full_bipartite_matching(aug, maximize=True)

    rows, cols = rows[cols < m], cols[cols < m]
    if len(rows):
        kept = _np.asarray(W[rows, cols]).ravel() > 0.0
        rows, cols = rows[kept], cols[kept]
    taken_p, taken_g = set(rows.tolist()), set(cols.tolist())
    pairs = [(pred_rows[int(i)], gt_rows[int(j)]) for i, j in zip(rows, cols, strict=True)]
    up = [r for i, r in enumerate(pred_rows) if i not in taken_p]
    ug = [r for j, r in enumerate(gt_rows) if j not in taken_g]
    return pairs, up, ug


def optimal_pairs(pred_rows, gt_rows, weight=None, weights=None):
    """The maximum-weight pairing of `pred_rows` to `gt_rows`: `(pairs, unmatched_pred, unmatched_gt)`.

    `weight(p, g)` (or a precomputed `weights` matrix) gives each pair's weight. Only pairs worth more than 0
    are kept, since pairing two rows that share nothing would turn two misses into one bad pair."""
    if not pred_rows or not gt_rows:
        return [], list(pred_rows), list(gt_rows)
    if weights is not None and _sp.issparse(weights):
        return sparse_pairs(pred_rows, gt_rows, weights)
    transposed = len(pred_rows) > len(gt_rows)
    A, B = (gt_rows, pred_rows) if transposed else (pred_rows, gt_rows)
    if weights is not None:
        arr = _np.asarray(weights, dtype=float)
        if not _np.all(_np.isfinite(arr)):
            raise ValueError("weight matrix contains NaN or Inf; filter or sanitize scores before matching")
        cost = _np.maximum(arr.T if transposed else arr, 0.0)
    else:
        if weight is None:
            raise ValueError("optimal_pairs requires either `weight` or `weights`")
        cost = _np.empty((len(A), len(B)), dtype=float)
        for ia, a in enumerate(A):
            row = cost[ia]
            for jb, b in enumerate(B):
                v = float(weight(a, b) if not transposed else weight(b, a))
                row[jb] = v if v > 0.0 else 0.0
    _np.negative(cost, out=cost)
    rows, cols = optimize.linear_sum_assignment(cost)
    pairs, used_p, used_g = [], set(), set()
    for ia, jb in zip(rows.tolist(), cols.tolist(), strict=True):
        if cost[ia, jb] >= 0.0:
            continue
        a, b = A[ia], B[jb]
        p_idx, g_idx = (jb, ia) if transposed else (ia, jb)
        p_row, g_row = (b, a) if transposed else (a, b)
        pairs.append((p_row, g_row))
        used_p.add(p_idx)
        used_g.add(g_idx)
    up = [r for i, r in enumerate(pred_rows) if i not in used_p]
    ug = [r for j, r in enumerate(gt_rows) if j not in used_g]
    return pairs, up, ug


def match_rows(pred_rows, gt_rows, weight=None, positives=None, weights=None):
    """The best pairing over every candidate pair: `(pairs, unmatched_pred, unmatched_gt, exact)`.

    Every predicted row is priced against every gold row, with no partition or pre-filter, since a
    partition could only remove pairings the scorer would accept, without saying so. `positives` and
    `weights` are as in `_exact_ok` and `optimal_pairs`; the greedy path builds no matrix."""
    if not pred_rows or not gt_rows:
        return [], list(pred_rows), list(gt_rows), True
    if weights is not None and _sp.issparse(weights):
        p2, u2, g2 = sparse_pairs(pred_rows, gt_rows, weights)
        return p2, u2, g2, True
    if not _exact_ok(len(pred_rows), len(gt_rows), positives):
        p2, u2, g2 = _greedy(pred_rows, gt_rows, weight)
        return p2, u2, g2, False
    p2, u2, g2 = optimal_pairs(pred_rows, gt_rows, weight, weights)
    return p2, u2, g2, True


def _greedy(pred_rows, gt_rows, weight):
    """The fallback for blocks too large to solve exactly: best pairs first."""
    scored = []
    for i, p in enumerate(pred_rows):
        for j, g in enumerate(gt_rows):
            w = weight(p, g)
            if w > 0.0:
                scored.append((-w, i, j))
    scored.sort()
    up_used, ug_used, pairs = set(), set(), []
    for _, i, j in scored:
        if i in up_used or j in ug_used:
            continue
        up_used.add(i); ug_used.add(j)
        pairs.append((pred_rows[i], gt_rows[j]))
    up = [r for i, r in enumerate(pred_rows) if i not in up_used]
    ug = [r for j, r in enumerate(gt_rows) if j not in ug_used]
    return pairs, up, ug
