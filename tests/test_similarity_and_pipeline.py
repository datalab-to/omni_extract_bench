"""Tests for generalized binary leaf matchers, float-weight bipartite matching, and composable row alignment."""
from __future__ import annotations

import collections
import difflib
import pickle
import random

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import optimize

from omni_extract_bench.scorers.field_matching import (
    Decision,
    LeafPair,
    descriptions,
    documents,
    finish,
    matchers,
    matching,
    pair_pipeline,
    pairing,
    prepare,
    score,
)


def _pair(pred, gold, name="x", schema=None):
    return LeafPair(((documents.KEY, name),), pred, gold, schema or matchers.EMPTY_SCHEMA)


# --- schema_map & descriptions -------------------------------------------------


def test_schema_map_preserves_metadata_nested_scalars_and_skips_open_maps():
    schema = {
        "type": "object",
        "properties": {
            "issuer": {
                "description": "Legal company name",
                "evaluation_config": {"matcher": "llm"},
                "anyOf": [{"type": "string"}, {"type": "null"}],
            },
            "matrix": {
                "type": "array",
                "description": "2D score grid",
                "evaluation_config": "number_tolerance",
                "items": {"type": "array", "items": {"type": "number"}},
            },
            "rows": {
                "type": "array",
                "description": "Line items",
                "items": {
                    "type": "object",
                    "properties": {"amount": {"type": ["number", "null"], "description": "Line total"}},
                },
            },
            "bag": {"type": "object", "additionalProperties": {"type": "string"}},
        },
    }
    smap = documents.schema_map(schema)
    assert set(smap) == documents._schema_nodes(schema)
    issuer = smap[((documents.KEY, "issuer"),)]
    assert issuer["type"] == "string"
    assert issuer["description"] == "Legal company name"
    assert issuer["evaluation_config"] == {"matcher": "llm"}

    # 2D scalar array inherits description and evaluation_config all the way to matrix[*][*].
    cell = smap[((documents.KEY, "matrix"), (documents.INDEX, None), (documents.INDEX, None))]
    assert cell["description"] == "2D score grid"
    assert cell["evaluation_config"] == "number_tolerance"

    # Ancestor descriptions helper returns table -> column descriptions in order.
    amt_addr = ((documents.KEY, "rows"), (documents.INDEX, 0), (documents.KEY, "amount"))
    assert descriptions(amt_addr, smap) == ("Line items", "Line total")
    assert not any(documents.format_node(k).startswith("bag") for k in smap)


# --- matchers & combinators ----------------------------------------------------


def test_decide_accepts_bool_np_bool_and_rejects_non_binary():
    assert matchers.decide(True) == Decision(True)
    assert matchers.decide(np.bool_(False)) == Decision(False)
    assert matchers.decide(Decision(np.bool_(True), "ok")) == Decision(True, "ok")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool or Decision"):
        matchers.decide(0.85)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool or Decision"):
        matchers.decide(1)  # type: ignore[arg-type]


def test_run_validates_output_length():
    with pytest.raises(ValueError, match="returned 1 decisions for 2 pairs"):
        matchers.run(lambda pairs: [True], [_pair("a", "a"), _pair("b", "b")])


def test_numeric_matcher_and_zero_padded_ids():
    m = matchers.numeric(rtol=0.01, atol=0.5)
    pairs = [
        _pair(100.5, 100),
        _pair("$1,009", 1000),
        _pair("(50.2)", -50.0),
        _pair(120, 100),
        _pair("02000", "2000"),  # zero-padded ID stays non-numeric, matching values.py
        _pair(True, 1),
        _pair("nan", "nan"),
        _pair("abc", 10),
    ]
    got = [bool(d) for d in matchers.run(m, pairs)]
    assert got == [True, True, True, False, False, False, False, False]


def test_fuzzy_and_batched_concurrent():
    m = matchers.fuzzy(0.8)
    decs = matchers.run(m, [_pair("Acme Corp", "Acme Corps"), _pair("Acme", "Beta")])
    assert [d.ok for d in decs] == [True, False]
    assert decs[0].note.startswith("sim=")

    batch_sizes: list[int] = []

    def fake_judge(ps):
        batch_sizes.append(len(ps))
        return [Decision(str(p.pred).lower() == str(p.gold).lower(), "judged") for p in ps]

    bm = matchers.batched(fake_judge, batch_size=2, max_workers=2)
    out = matchers.run(bm, [_pair("A", "a"), _pair("B", "c"), _pair("D", "d"), _pair("E", "f"), _pair("G", "g")])
    assert sorted(batch_sizes) == [1, 2, 2]
    assert [d.ok for d in out] == [True, False, True, False, True]
    assert all(d.note == "judged" for d in out)


def test_any_of_and_all_of_short_circuit():
    seen_or: list[tuple] = []
    seen_and: list[tuple] = []

    def slow_or(ps):
        seen_or.extend((p.pred, p.gold) for p in ps)
        return [Decision(p.pred == "IBM" and p.gold == "International Business Machines", "llm") for p in ps]

    m_or = matchers.any_of(matchers.exact, slow_or)
    pairs = [_pair("$1,000", 1000), _pair("IBM", "International Business Machines"), _pair("foo", "bar")]
    res = matchers.run(m_or, pairs)
    assert [d.ok for d in res] == [True, True, False]
    assert seen_or == [("IBM", "International Business Machines"), ("foo", "bar")]
    assert res[1].note == "llm"

    def slow_and(ps):
        seen_and.extend((p.pred, p.gold) for p in ps)
        return [Decision(True, "confirmed") for _ in ps]

    m_and = matchers.all_of(matchers.fuzzy(0.6), slow_and)
    res2 = matchers.run(m_and, [_pair("Acme Corp", "Acme Corps"), _pair("Alpha", "Zebra")])
    assert [d.ok for d in res2] == [True, False]
    assert seen_and == [("Acme Corp", "Acme Corps")]


def test_route_by_type_path_and_string_or_dict_eval_config():
    p_num = _pair(100.5, 100, "amount", {"type": ["number", "null"], "evaluation_config": "number_tolerance"})
    p_str = _pair("Acme Corp", "Acme Corps", "issuer", {"type": "string", "evaluation_config": {"matcher": "fuzzy"}})
    p_id = _pair("00123", "123", "code", {"type": "string", "evaluation_config": "integer_exact"})

    m_type = matchers.route(matchers.by_schema_type, {"number": matchers.numeric(rtol=0.01)}, default=matchers.exact)
    assert [d.ok for d in matchers.run(m_type, [p_num, p_str, p_id])] == [True, False, False]

    m_path = matchers.route(matchers.by_path, {"issuer": matchers.fuzzy(0.8)}, default=matchers.exact)
    assert [d.ok for d in matchers.run(m_path, [p_num, p_str, p_id])] == [False, True, False]

    m_cfg = matchers.route(
        matchers.by_eval_config(),
        {"number_tolerance": matchers.numeric(rtol=0.01), "fuzzy": matchers.fuzzy(0.8)},
        default=matchers.exact,
    )
    assert [d.ok for d in matchers.run(m_cfg, [p_num, p_str, p_id])] == [True, True, False]


def test_dedup_cache_separates_schema_descriptions_and_is_picklable():
    calls: list[tuple] = []

    def judge(ps):
        calls.extend((p.description, p.pred, p.gold) for p in ps)
        return [Decision("loose" in p.description, p.description) for p in ps]

    cache: dict = {}
    m = matchers.dedup(judge, cache=cache)
    p_loose = _pair("IBM", "Intl Bus", "x", {"description": "loose match"})
    p_strict = _pair("IBM", "Intl Bus", "x", {"description": "strict match"})
    r = matchers.run(m, [p_loose, p_loose, p_strict])
    assert [d.ok for d in r] == [True, True, False]
    assert len(calls) == 2

    # Composed built-in matchers and pipelines survive pickle round-trips (needed by ProcessPoolExecutor).
    composed_m = matchers.any_of(
        matchers.exact,
        matchers.route(matchers.by_schema_type, {"number": matchers.numeric(rtol=0.01)}, default=matchers.fuzzy(0.8)),
    )
    rt_m = pickle.loads(pickle.dumps(composed_m))
    assert [d.ok for d in matchers.run(rt_m, [_pair(100.5, 100, "x", {"type": "number"})])] == [True]

    composed_p = pair_pipeline(pairing.fuzzy_weights(threshold=0.8), min_weight=0.5)
    rt_p = pickle.loads(pickle.dumps(composed_p))
    assert callable(rt_p)


# --- matching.py scale-invariant float weights & NaN guard ---------------------


def test_sparse_pairs_float_weights_match_dense_optimum_and_are_scale_invariant():
    # Scale invariance on ties: W and 0.5 * W must pick the same assignment.
    W_tie = np.array([[2.0, 1.0], [1.0, 0.0]])
    p_int, _, _ = matching.sparse_pairs([0, 1], [0, 1], sp.csr_matrix(W_tie))
    p_flt, _, _ = matching.sparse_pairs([0, 1], [0, 1], sp.csr_matrix(W_tie * 0.5))
    assert p_int == p_flt == [(0, 0)]

    with pytest.raises(ValueError, match="NaN or Inf"):
        matching.sparse_pairs([0], [0], sp.csr_matrix([[np.nan]]))

    rng = np.random.default_rng(42)
    for _ in range(40):
        n, m = int(rng.integers(2, 14)), int(rng.integers(2, 14))
        D = rng.uniform(0.0, 1.0, size=(n, m))
        D[rng.random((n, m)) < 0.55] = 0.0
        D[0, 0] = 0.003
        min_w = float(rng.choice([0.0, 0.25]))
        D_cut = np.where(D >= min_w, D, 0.0) if min_w > 0 else D
        aug_dense = np.hstack([D_cut, np.zeros((n, n))])
        rd, cd = optimize.linear_sum_assignment(-aug_dense)
        best_dense = float(aug_dense[rd, cd].sum())

        pairs, up, ug = matching.sparse_pairs(list(range(n)), list(range(m)), sp.csr_matrix(D), min_weight=min_w)
        best_sparse = sum(float(D[i, j]) for i, j in pairs)
        assert abs(best_dense - best_sparse) < 1e-9
        assert all(D[i, j] >= min_w and D[i, j] > 0 for i, j in pairs)
        assert len(pairs) + len(up) == n
        assert len(pairs) + len(ug) == m


def test_min_weight_prevents_subthreshold_blocking():
    W = np.array([[0.4, 0.85], [0.0, 0.5]])
    pairs_dense, _, _ = matching.optimal_pairs([0, 1], [0, 1], weights=W, min_weight=0.5)
    pairs_sparse, _, _ = matching.sparse_pairs([0, 1], [0, 1], sp.csr_matrix(W), min_weight=0.5)
    assert pairs_dense == [(0, 1)]
    assert pairs_sparse == [(0, 1)]


# --- pair_pipeline & unified stages --------------------------------------------


def test_pair_pipeline_default_handles_nested_arrays_with_tied_outer_fields():
    # Regression test: two outer books share identical title "X" and differ only in chapters.
    schema = {"properties": {"books": {"type": "array", "items": {"properties": {
        "title": {"type": "string"},
        "chapters": {"type": "array", "items": {"type": "number"}},
    }}}}}
    gold = {"books": [{"title": "X", "chapters": [1, 2, 3]}, {"title": "X", "chapters": [4, 5, 6]}]}
    pred = {"books": [{"title": "X", "chapters": [4, 5, 6]}, {"title": "X", "chapters": [1, 2, 3]}]}
    res = score(pred, gold, schema, aligner=pair_pipeline(peel_exact=False))
    assert res["accuracy"] == 1.0
    assert res["matching_exact"] is True


def test_peel_exact_eliminates_duplicate_row_starvation():
    schema = {"properties": {"lines": {"type": "array", "items": {"properties": {
        "item": {"type": "string"}, "amt": {"type": "number"},
    }}}}}
    gold = {"lines": [{"item": "Widget", "amt": 100} for _ in range(30)] + [{"item": "International Business Machines", "amt": 500}]}
    pred = {"lines": [{"item": "IBM", "amt": 500}] + [{"item": "Widget", "amt": 100} for _ in range(30)]}

    embed_calls: list[list[str]] = []

    def fake_embed(texts):
        embed_calls.append(list(texts))
        return np.ones((len(texts), 4), dtype=np.float32)

    aligner = pair_pipeline(
        pairing.union(pairing.exact_weights, pairing.top_k_embed(fake_embed, k=3)),
        pairing.exact_weights,
        peel_exact=True,
    )
    res = score(pred, gold, schema, aligner=aligner)
    assert res["matched_rows"] == 31
    assert sum(len(c) for c in embed_calls) == 2


def test_hybrid_retrieve_cross_encoder_and_llm_leaf_judge():
    schema = {"properties": {"holdings": {"type": "array", "items": {"properties": {
        "sku": {"type": "string"},
        "desc": {"type": "string"},
    }}}}}
    gold = {"holdings": [
        {"sku": "A-1042", "desc": "Widgets pack"},
        {"sku": "A-1043", "desc": "Widgets pack"},
        {"sku": "Z-9999", "desc": "International Business Machines"},
    ]}
    pred = {"holdings": [
        {"sku": "Z-9998", "desc": "IBM"},
        {"sku": "A-1043", "desc": "Widgets pack"},
        {"sku": "A-1042", "desc": "Widgets pack"},
    ]}

    def fake_embed(texts):
        return np.array([[1.0, 0.0] if ("IBM" in t or "International Business" in t) else [0.0, 1.0]
                         for t in texts], dtype=np.float32)

    def fake_rerank(pairs):
        return [0.95 if (("IBM" in p and "International" in g) or p == g) else 0.1 for p, g in pairs]

    judge_calls: list[tuple] = []

    def fake_llm(ps):
        judge_calls.extend((p.pred, p.gold) for p in ps)
        return [Decision(p.pred == "IBM" and "International" in str(p.gold), "same entity") for p in ps]

    aligner = pair_pipeline(
        pairing.union(pairing.exact_weights, pairing.top_k_embed(fake_embed, k=2)),
        pairing.cross_encoder(fake_rerank, threshold=0.5),
    )
    matcher = matchers.any_of(matchers.exact, matchers.dedup(fake_llm))
    res = score(pred, gold, schema, matcher=matcher, aligner=aligner, verdicts=True)
    assert res["matched_rows"] == 3
    assert res["matched"] == 5
    assert res["misread"] == 1
    assert res["matching_exact"] is False
    assert set(judge_calls) == {("IBM", "International Business Machines"), ("Z-9998", "Z-9999")}
    by_addr = {documents.show(v.address): v for v in res["verdicts"]}
    assert by_addr["holdings[2].desc"].result == "matched"
    assert by_addr["holdings[2].desc"].note == "same entity"
    assert by_addr["holdings[2].sku"].result == "misread"


def test_decoupled_zero_match_rows_are_unpaired_by_default():
    schema = {"properties": {"rows": {"type": "array", "items": {"properties": {
        "a": {"type": "string"}, "b": {"type": "string"},
    }}}}}
    gold = {"rows": [{"a": "x", "b": "y"}]}
    pred = {"rows": [{"a": "q", "b": "z"}]}
    aligner = pair_pipeline(pairing.cross_encoder(lambda ps: [0.9 for _ in ps]), peel_exact=False)
    reject = lambda ps: [Decision(False, "different values") for _ in ps]

    strict = score(pred, gold, schema, matcher=reject, aligner=aligner, verdicts=True)
    assert (strict["matched_rows"], strict["misread"], strict["unfound"], strict["invented_item"]) == (0, 0, 2, 2)
    assert strict["total"] == 4
    # Judge notes survive un-pairing on both unfound and invented_item verdicts.
    assert all(v.note == "unpaired: different values" for v in strict["verdicts"])

    kept = score(pred, gold, schema, matcher=reject, aligner=aligner, drop_zero_match_rows=False)
    assert (kept["matched_rows"], kept["misread"], kept["unfound"], kept["invented_item"]) == (1, 2, 0, 0)
    assert kept["total"] == 2


def test_prepare_and_finish_support_external_batch_judging():
    schema = {"properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
    p1 = prepare({"a": "IBM", "b": "ok"}, {"a": "International Business Machines", "b": "ok"}, schema)
    p2 = prepare({"a": "nope", "b": "ok"}, {"a": "yes", "b": "ok"}, schema)
    all_pairs = list(p1.pairs) + list(p2.pairs)
    all_decs = [Decision(p.pred == p.gold or p.pred == "IBM", "batch") for p in all_pairs]
    r1 = finish(p1, all_decs[:len(p1.pairs)], verdicts=True)
    r2 = finish(p2, all_decs[len(p1.pairs):])
    assert r1["accuracy"] == 1.0
    assert r2["accuracy"] == 0.5


def test_shared_cache_and_max_pairs_guard_in_leaf_weights():
    schema = {"properties": {"items": {"type": "array", "items": {"properties": {
        "name": {"type": "string"}, "val": {"type": "number"},
    }}}}}
    gold = {"items": [{"name": "International Business Machines", "val": 10}, {"name": "Alphabet Inc", "val": 20}]}
    pred = {"items": [{"name": "Google / Alphabet", "val": 20}, {"name": "IBM", "val": 10}]}

    llm_calls: list[tuple] = []
    seen_addrs: set[str] = set()

    def fake_llm(ps):
        llm_calls.extend((p.pred, p.gold) for p in ps)
        seen_addrs.update(documents.show(p.address) for p in ps)
        return [Decision(("IBM" in str(p.pred) and "International" in str(p.gold))
                         or ("Alphabet" in str(p.pred) and "Alphabet" in str(p.gold)), "llm")
                for p in ps]

    cache: dict = {}
    llm = matchers.dedup(fake_llm, cache=cache)
    matcher = matchers.any_of(matchers.exact, llm)
    aligner = pair_pipeline(pairing.leaf_weights(matcher), min_weight=1.0)
    res = score(pred, gold, schema, matcher=matcher, aligner=aligner)
    assert res["accuracy"] == 1.0
    assert res["matching_exact"] is True
    assert len(llm_calls) == len(set(llm_calls))
    assert seen_addrs <= {"items[0].name", "items[1].name", "items[0].val", "items[1].val"}
    assert "items[0].name" in seen_addrs and "items[1].name" in seen_addrs

    with pytest.raises(ValueError, match="max_pairs=2"):
        score(pred, gold, schema, aligner=pair_pipeline(pairing.leaf_weights(matcher, max_pairs=2)))


def test_top_k_stage_and_lock_confident_stage():
    schema = {"properties": {"rows": {"type": "array", "items": {"properties": {"k": {"type": "string"}}}}}}
    gold = {"rows": [{"k": "g0"}, {"k": "g1"}, {"k": "g2"}]}
    pred = {"rows": [{"k": "p0"}, {"k": "p1"}, {"k": "p2"}]}

    fast_mat = {
        ("k: p0", "k: g0"): 0.95, ("k: p0", "k: g1"): 0.10, ("k: p0", "k: g2"): 0.05,
        ("k: p1", "k: g0"): 0.10, ("k: p1", "k: g1"): 0.52, ("k: p1", "k: g2"): 0.50,
        ("k: p2", "k: g0"): 0.05, ("k: p2", "k: g1"): 0.50, ("k: p2", "k: g2"): 0.52,
    }
    slow_seen: list[tuple[str, str]] = []

    def slow_rerank(pairs):
        slow_seen.extend(pairs)
        return [10.0 if (p, g) in (("k: p1", "k: g2"), ("k: p2", "k: g1")) else 1.0 for p, g in pairs]

    # 1. lock_confident locks (p0, g0), never shows it to slow, and reports matching_exact=False.
    aligner = pair_pipeline(
        pairing.lock_confident(
            fast=pairing.cross_encoder(lambda ps: [fast_mat[p] for p in ps]),
            slow=pairing.cross_encoder(slow_rerank),
            margin=0.2,
            top_k=2,
        ),
        peel_exact=False,
    )
    want = {("p0", "g0"), ("p1", "g2"), ("p2", "g1")}
    res = score(pred, gold, schema, matcher=lambda ps: [(p.pred, p.gold) in want for p in ps], aligner=aligner)
    assert res["accuracy"] == 1.0
    assert res["matching_exact"] is False
    assert all("p0" not in p and "g0" not in g for p, g in slow_seen)

    # 2. Chained top_k(2) prunes before slow stage and reports matching_exact=False.
    slow_edges = 0

    def slow_count(pairs):
        nonlocal slow_edges
        slow_edges += len(pairs)
        return [1.0 if (p, g) in (("k: p0", "k: g0"), ("k: p1", "k: g2"), ("k: p2", "k: g1")) else 0.0 for p, g in pairs]

    aligner2 = pair_pipeline(
        pairing.cross_encoder(lambda ps: [fast_mat[p] for p in ps]),
        pairing.top_k(2),
        pairing.cross_encoder(slow_count),
        peel_exact=False,
    )
    res2 = score(pred, gold, schema, matcher=lambda ps: [(p.pred, p.gold) in want for p in ps], aligner=aligner2)
    assert res2["accuracy"] == 1.0
    assert res2["matching_exact"] is False
    assert slow_edges < 9


def test_column_sim_deduplicates_respects_support_and_rejects_unscaled_scores():
    schema = {"properties": {"lines": {"type": "array", "items": {"properties": {
        "currency": {"type": "string"},
        "name": {"type": "string"},
    }}}}}
    gold = {"lines": [
        {"currency": "USD", "name": "Acme Corporation"},
        {"currency": "USD", "name": "Beta Industries"},
        {"currency": "USD", "name": "Cygnus Holdings"},
    ]}
    pred = {"lines": [
        {"currency": "USD", "name": "Cygnus Holding"},
        {"currency": "USD", "name": "Acme Corp."},
        {"currency": "USD", "name": "Beta Industriess"},
    ]}

    seen_shapes: list[tuple[int, int]] = []

    def counting_sim(u_p, u_g):
        seen_shapes.append((len(u_p), len(u_g)))
        return np.array([[difflib.SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio()
                          for b in u_g] for a in u_p])

    aligner = pair_pipeline(pairing.column_sim(counting_sim, threshold=0.65))
    res = score(pred, gold, schema, matcher=matchers.any_of(matchers.exact, matchers.fuzzy(0.65)), aligner=aligner)
    assert res["matched_rows"] == 3
    assert res["accuracy"] == 1.0
    assert (1, 1) in seen_shapes
    assert (3, 3) in seen_shapes

    # Unscaled 0..100 matrix (e.g. raw rapidfuzz) is rejected loudly when exact_shortcut=True.
    bad_aligner = pair_pipeline(pairing.column_sim(lambda up, ug: np.full((len(up), len(ug)), 95.0)))
    with pytest.raises(ValueError, match="above 1.0"):
        score(pred, gold, schema, aligner=bad_aligner)

    # With a sparse support from an earlier stage, column_sim only touches active rows.
    seen_sparse: list[tuple[int, int]] = []

    def sparse_sim(u_p, u_g):
        seen_sparse.append((len(u_p), len(u_g)))
        return np.eye(len(u_p), len(u_g), dtype=np.float64)

    only_row0 = lambda pr, gr, sup, ctx: sp.csr_matrix(([1.0], ([0], [0])), shape=(len(pr), len(gr)))
    res_sp = score(pred, gold, schema, aligner=pair_pipeline(only_row0, pairing.column_sim(sparse_sim)))
    assert all(s == (1, 1) for s in seen_sparse)
    assert res_sp["matched_rows"] <= 1


def test_scalar_arrays_and_nested_arrays_in_pair_pipeline():
    schema = {"properties": {
        "tags": {"type": "array", "items": {"type": "string"}},
        "books": {"type": "array", "items": {"properties": {
            "title": {"type": "string"},
            "chapters": {"type": "array", "items": {"properties": {"h": {"type": "string"}}}},
        }}},
    }}
    gold = {
        "tags": ["Machine Learning", "Natural Language Processing"],
        "books": [
            {"title": "Introduction to Algorithms", "chapters": [{"h": "Sorting"}, {"h": "Graphs"}]},
            {"title": "Database Internals", "chapters": [{"h": "B-Trees"}]},
        ],
    }
    pred = {
        "tags": ["Natural Lang Processing", "Machine Learnings"],
        "books": [
            {"title": "Database Internal", "chapters": [{"h": "B-Tree"}]},
            {"title": "Intro to Algorithms", "chapters": [{"h": "Graph"}, {"h": "Sortings"}]},
        ],
    }
    aligner = pair_pipeline(pairing.fuzzy_weights(threshold=0.7))
    matcher = matchers.any_of(matchers.exact, matchers.fuzzy(0.7))
    res = score(pred, gold, schema, matcher=matcher, aligner=aligner, verdicts=True)
    assert res["accuracy"] == 1.0
    hist = collections.Counter(v.result for v in res["verdicts"])
    assert hist["matched"] == res["matched"] == res["total"]


def test_pair_pipeline_is_permutation_invariant():
    schema = {"properties": {"rows": {"type": "array", "items": {"properties": {
        "name": {"type": "string"}, "val": {"type": "number"},
    }}}}}
    gold = {"rows": [
        {"name": "Alpha Systems", "val": 10},
        {"name": "Beta Logistics", "val": 20},
        {"name": "Gamma Energy", "val": 30},
        {"name": "Delta Foods", "val": 40},
    ]}
    pred = {"rows": [
        {"name": "Alpha System", "val": 10},
        {"name": "Beta Logistic", "val": 21},
        {"name": "Gamma Energ", "val": 30},
        {"name": "Unrelated Corp", "val": 99},
    ]}
    aligner = pair_pipeline(pairing.fuzzy_weights(threshold=0.75))
    matcher = matchers.any_of(matchers.exact, matchers.fuzzy(0.75))
    base = score(pred, gold, schema, matcher=matcher, aligner=aligner)
    rng = random.Random(7)
    for _ in range(15):
        p_shuf = {"rows": rng.sample(pred["rows"], len(pred["rows"]))}
        g_shuf = {"rows": rng.sample(gold["rows"], len(gold["rows"]))}
        assert score(p_shuf, g_shuf, schema, matcher=matcher, aligner=aligner) == base


def test_field_descriptions_carry_through_refs_unions_arrays_and_alignment():
    schema = {
        "$defs": {"Entity": {"type": "string", "description": "Generic entity name"}},
        "type": "object",
        "properties": {
            "buyer": {
                "description": "Legal name of the purchasing company",
                "anyOf": [{"$ref": "#/$defs/Entity"}, {"type": "null"}],
            },
            "tags": {
                "type": "array",
                "description": "Topic labels on the cover page",
                "items": {"type": "string"},
            },
            "lines": {
                "type": "array",
                "description": "Invoice line items",
                "items": {"type": "object", "properties": {
                    "desc": {"type": "string", "description": "Line item description"},
                }},
            },
        },
    }
    gold = {"buyer": "Acme Inc", "tags": ["Finance"], "lines": [{"desc": "Widget pack"}]}
    pred = {"buyer": "Acme Incorporated", "tags": ["Financials"], "lines": [{"desc": "Widgets pack"}]}

    seen_align: dict[str, str] = {}
    seen_score: dict[str, str] = {}

    def record(bucket):
        def _judge(ps):
            for p in ps:
                bucket[documents.format_node(documents.node_key(p.address))] = p.description
            return [True for _ in ps]
        return _judge

    aligner = pair_pipeline(pairing.leaf_weights(record(seen_align)))
    res = score(pred, gold, schema, matcher=record(seen_score), aligner=aligner)
    assert res["accuracy"] == 1.0
    assert seen_score == {
        "buyer": "Legal name of the purchasing company",
        "tags[*]": "Topic labels on the cover page",
        "lines[*].desc": "Line item description",
    }
    assert seen_align == {
        "tags[*]": "Topic labels on the cover page",
        "lines[*].desc": "Line item description",
    }


def test_default_aligner_never_calls_matcher_quadratically():
    schema = {"properties": {"rows": {"type": "array", "items": {"properties": {
        "id": {"type": "string"}, "note": {"type": "string"},
    }}}}}
    gold = {"rows": [{"id": f"R{i}", "note": f"gold-{i}"} for i in range(10)]}
    pred = {"rows": [{"id": f"R{i}", "note": f"pred-{i}"} for i in reversed(range(10))]}
    seen = 0

    def counting_matcher(ps):
        nonlocal seen
        seen += len(ps)
        return [True for _ in ps]

    res = score(pred, gold, schema, matcher=counting_matcher)
    assert res["accuracy"] == 1.0
    assert seen == 20


# --- FuzzyMatching scorer + CLI end-to-end -------------------------------------


def test_fuzzy_matching_protects_dates_numbers_and_ids_by_default():
    from omni_extract_bench.scorers.field_matching import FuzzyMatching, Gold

    schema = {"type": "object", "properties": {
        "date": {"type": "string"},
        "ein": {"type": "string"},
        "amount": {"type": "number"},
        "issuer": {"type": "string"},
        "lines": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "val": {"type": "number"},
        }}},
    }}
    gold = {
        "date": "2024-01-01",
        "ein": "31-1440073",
        "amount": 1234.56,
        "issuer": "Acme Corporation",
        "lines": [
            {"name": "Widget Deluxe Pack", "val": 100.0},
            {"name": "Gadget Standard Kit", "val": 200.0},
        ],
    }
    pred = {
        "date": "2024-01-02",       # close string, different date -> MUST stay misread
        "ein": "31-1440074",        # close string, different ID -> MUST stay misread
        "amount": 1234.59,          # close number, rtol=0 -> MUST stay misread
        "issuer": "Acme Corporaton",  # 1-char typo in text -> matched
        "lines": [
            {"name": "Gadget Standard Kits", "val": 200.0},
            {"name": "Widget Deluxe Packs", "val": 100.5},
        ],
    }
    fm = FuzzyMatching(threshold=0.85, metric="ratio")
    s = fm.score(pred, Gold(gold, schema))
    by_addr = {documents.show(v["address"]): v["result"] for v in s.details}
    assert by_addr["date"] == "misread"
    assert by_addr["ein"] == "misread"
    assert by_addr["amount"] == "misread"
    assert by_addr["issuer"] == "matched"
    assert by_addr["lines[0].name"] == "matched"
    assert by_addr["lines[1].name"] == "matched"
    assert by_addr["lines[0].val"] == "misread"

    # With rtol=0.01, numeric fields within 1% also match (works with or without rapidfuzz).
    fm_tol = FuzzyMatching(threshold=0.85, metric="ratio", rtol=0.01)
    s2 = fm_tol.score(pred, Gold(gold, schema))
    by_addr2 = {documents.show(v["address"]): v["result"] for v in s2.details}
    assert by_addr2["amount"] == "matched"
    assert by_addr2["lines[0].val"] == "matched"
    assert by_addr2["date"] == "misread"
    assert by_addr2["ein"] == "misread"

    # RapidFuzz-only metrics work when rapidfuzz is installed, and fail cleanly when absent.
    try:
        import rapidfuzz  # noqa: F401
        has_rf = True
    except ImportError:
        has_rf = False
    if has_rf:
        fm_ts = FuzzyMatching(threshold=0.85, metric="token_sort_ratio", rtol=0.01)
        assert fm_ts.score(pred, Gold(gold, schema)).result["matched"] == s2.result["matched"]
    else:
        with pytest.raises(ImportError, match="rapidfuzz"):
            FuzzyMatching(threshold=0.85, metric="token_sort_ratio")


def test_fuzzy_matching_blocks_alphanumeric_codes_changed_digits_and_short_words():
    from omni_extract_bench.scorers.field_matching import FuzzyMatching, Gold

    schema = {"type": "object", "properties": {
        "patent": {"type": "string"},
        "vin": {"type": "string"},
        "vin_letter": {"type": "string"},
        "gstin": {"type": "string"},
        "invoice": {"type": "string"},
        "code": {"type": "string"},
        "short_word": {"type": "string"},
        "temp": {"type": "string"},
        "dosage": {"type": "string"},
        "frac": {"type": "string"},
        "timestamp": {"type": "string"},
        "coord": {"type": "string"},
        "prose": {"type": "string"},
    }}
    gold = {
        "patent": "US-2015/0374545-A1",
        "vin": "NMTBE3JE40R226401",
        "vin_letter": "VF32MKFT0CY025741",
        "gstin": "27AAHCC1775A1ZX",
        "invoice": "FC-0001-19416513",
        "code": "450GRUNBER",
        "short_word": "Backing",
        "temp": "Annealing (1200 °C, 24 h)",
        "dosage": "UROCIT-K 5",
        "frac": "Dose 0.05 mg daily",
        "timestamp": "07/02/25 9:53 AM",
        "coord": "19° 03.485' S",
        "prose": "Maintain a safe work environment",
    }
    pred = {
        "patent": "US-2015/0374645-A1",       # bad: different patent
        "vin": "NMTBE3JE40R226601",           # bad: different VIN
        "vin_letter": "VF32MKRTOCY025741",    # bad: 0->O & F->R in VIN
        "gstin": "27AAHCC1775A12X",           # bad: different GSTIN
        "invoice": "FC-0001-19416613",        # bad: different invoice ID
        "code": "450GRUNBEF",                 # bad: single-token code
        "short_word": "Packing",              # bad: 7-char word
        "temp": "Annealing (1100 °C, 2 h, Ar)",  # bad: wrong numbers
        "dosage": "UROCIT-K",                 # bad: dropped number
        "frac": "Dose 0.5 mg daily",          # bad: 0.05 != 0.5
        "timestamp": "07/02/25 9:54 AM",      # bad: wrong minute
        "coord": "19° 3.485' S",              # good: leading zero on integer part
        "prose": "Maintain safe work environment",  # good: minor prose wording
    }
    fm = FuzzyMatching(threshold=0.85, metric="ratio")
    s = fm.score(pred, Gold(gold, schema))
    by_addr = {documents.show(v["address"]): v["result"] for v in s.details}
    for k in ("patent", "vin", "vin_letter", "gstin", "invoice", "code", "short_word",
              "temp", "dosage", "frac", "timestamp"):
        assert by_addr[k] == "misread", f"expected {k} to stay misread, got {by_addr[k]}"
    assert by_addr["coord"] == "matched"
    assert by_addr["prose"] == "matched"


# --- add stage + LLMMatching (mocked OpenRouter client) ------------------------


def test_add_stage_breaks_constant_column_ties_with_vector_similarity():
    schema = {"properties": {"lines": {"type": "array", "items": {"properties": {
        "currency": {"type": "string"},
        "issuer": {"type": "string"},
    }}}}}
    gold = {"lines": [
        {"currency": "USD", "issuer": "International Business Machines"},
        {"currency": "USD", "issuer": "Alphabet Incorporated"},
    ]}
    pred = {"lines": [
        {"currency": "USD", "issuer": "Google / Alphabet"},
        {"currency": "USD", "issuer": "IBM"},
    ]}

    def fake_embed(texts):
        return np.array([
            [1.0, 0.0] if ("IBM" in t or "International Business" in t) else [0.0, 1.0]
            for t in texts
        ], dtype=np.float32)

    aligner = pair_pipeline(
        pairing.add(pairing.exact_weights, pairing.top_k_embed(fake_embed, k=5, threshold=0.5)),
        min_weight=0.5,
    )
    want = {("IBM", "International Business Machines"), ("Google / Alphabet", "Alphabet Incorporated")}
    matcher = matchers.any_of(matchers.exact, lambda ps: [(p.pred, p.gold) in want for p in ps])
    res = score(pred, gold, schema, matcher=matcher, aligner=aligner)
    assert res["matched_rows"] == 2
    assert res["accuracy"] == 1.0


def test_llm_matching_verdict_parser_and_mocked_end_to_end(monkeypatch):
    import dataclasses
    import json
    from types import SimpleNamespace
    from typing import ClassVar
    from omni_bench_core import adapter, errors
    from omni_extract_bench.scorers.field_matching import Gold, LLMMatching
    from omni_extract_bench.scorers.field_matching import field_matching as fm_mod

    # 1. Verdict JSON parser validation (including optional markdown code fences)
    parsed = fm_mod._parse_verdicts_json(
        "```json\n" + json.dumps({"verdicts": [
            {"id": 1, "match": False, "reason": "different entity"},
            {"id": 0, "match": True, "reason": "standard abbreviation"},
        ]}) + "\n```",
        2,
    )
    assert parsed == [Decision(True, "standard abbreviation"), Decision(False, "different entity")]
    with pytest.raises(ValueError, match="omitted"):
        fm_mod._parse_verdicts_json(json.dumps({"verdicts": [{"id": 0, "match": True, "reason": "ok"}]}), 2)
    with pytest.raises(ValueError, match="boolean"):
        fm_mod._parse_verdicts_json(json.dumps({"verdicts": [{"id": 0, "match": "yes", "reason": "ok"}]}), 1)

    # 2. End-to-end mocked OpenRouter client through scorer.ask (slottable rubric + real cost accounting)
    embed_batches: list[list[str]] = []
    judge_payloads: list[tuple[str, list[dict]]] = []

    class FakeClient:
        class embeddings:
            @staticmethod
            def create(*, model, input, timeout):
                embed_batches.append(list(input))
                data = []
                for idx, txt in enumerate(input):
                    vec = [1.0, 0.0] if ("IBM" in txt or "International" in txt) else [0.0, 1.0]
                    data.append(SimpleNamespace(index=idx, embedding=vec))
                usage = SimpleNamespace(
                    prompt_tokens=20, completion_tokens=0, cost=0.0,
                    model_extra={"is_byok": True, "cost_details": {"upstream_inference_cost": 0.0001}},
                )
                return SimpleNamespace(data=data, usage=usage)

        class chat:
            class completions:
                @staticmethod
                def create(**req):
                    rubric_sent = req["messages"][0]["content"]
                    items = json.loads(req["messages"][1]["content"])
                    judge_payloads.append((rubric_sent, items))
                    verdicts = []
                    for it in items:
                        ok = ("IBM" in str(it["pred"]) and "International" in str(it["gold"])) or (
                            "Alphabet" in str(it["pred"]) and "Alphabet" in str(it["gold"])
                        )
                        verdicts.append({"id": it["id"], "match": ok, "reason": "same" if ok else "diff"})
                    usage = SimpleNamespace(
                        prompt_tokens=150, completion_tokens=40, cost=0.0,
                        model_extra={"is_byok": True, "cost_details": {"upstream_inference_cost": 0.00025}},
                    )
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"verdicts": verdicts})))],
                        usage=usage,
                    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-fake")
    monkeypatch.setattr(fm_mod, "_openai_client", lambda base_url, timeout: FakeClient())
    fm_mod._EMBED_CACHE.clear()

    schema = {"type": "object", "properties": {"holdings": {
        "type": "array",
        "description": "Schedule of investments",
        "items": {"type": "object", "properties": {
            "currency": {"type": "string"},
            "issuer": {"type": "string", "description": "Legal company name"},
        }},
    }}}
    gold = {"holdings": [
        {"currency": "USD", "issuer": "Exact Co"},
        {"currency": "USD", "issuer": "International Business Machines"},
        {"currency": "USD", "issuer": "Alphabet Inc"},
    ]}
    pred = {"holdings": [
        {"currency": "USD", "issuer": "Google / Alphabet"},
        {"currency": "USD", "issuer": "Exact Co"},
        {"currency": "USD", "issuer": "IBM"},
    ]}

    custom_rubric = "CUSTOM RUBRIC: follow description strictly."
    lm = LLMMatching(model="openai/gpt-6-luna", rubric=custom_rubric, align="embed", batch_size=10, batch_workers=2)
    got = lm.score(pred, Gold(gold, schema))
    assert got.result["accuracy"] == 1.0
    assert got.result["matched_rows"] == 3
    assert got.result["judge_calls"] == 1
    assert got.result["judge_usd"] == pytest.approx(0.00025)
    assert got.result["judge_tokens_in"] == 150
    assert got.result["judge_tokens_out"] == 40
    assert got.result["embed_calls"] == 1
    assert got.result["embed_tokens_in"] == 20
    assert got.result["embed_usd"] == pytest.approx(0.0001)
    # Failure result keys match scored result keys (omni-bench-core invariant) and summarize totals costs.
    fail = lm.score_failure(Gold(gold, schema))
    assert set(fail.result) == set(got.result)
    summ = lm.summarize([{"row": {"suite": "s"}, **got.result}, {"row": {"suite": "s"}, **fail.result}])
    assert summ["judge_usd"] == pytest.approx(0.00025)
    assert summ["embed_usd"] == pytest.approx(0.0001)
    assert summ["embed_tokens_in"] == 20
    assert summ["judge_calls"] == 1
    # Exact Co was peeled before embedding (only 2 pred + 2 gold non-identical rows embedded).
    assert sum(len(b) for b in embed_batches) == 4
    # Custom rubric was passed as the system prompt, and ancestor > leaf descriptions reached the judge.
    assert judge_payloads[0][0] == custom_rubric
    sent_items = [it for _, batch in judge_payloads for it in batch]
    assert len(sent_items) == 2
    assert all(it["description"] == "Schedule of investments > Legal company name" for it in sent_items)

    # 3. Missing key fails loudly with PermissionError before any call
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(PermissionError, match="OPENROUTER_API_KEY"):
        lm.score(pred, Gold(gold, schema))

    # 4. Bring-your-own judge adapter: exhausted transient failure raises errors.Unscored via scorer.ask
    @dataclasses.dataclass(frozen=True)
    class FailingJudge(adapter.Adapter):
        name: ClassVar[str] = "failing_judge"
        retries: ClassVar[int] = 0

        def call(self, items, *, timeout):
            raise errors.SystemFailed("rate limited", status=429)

    lm_fail = LLMMatching(align="exact", judge=FailingJudge())
    with pytest.raises(errors.Unscored, match="failing_judge"):
        lm_fail.score({"holdings": [{"currency": "USD", "issuer": "IBM"}]},
                      Gold({"holdings": [{"currency": "USD", "issuer": "International Business Machines"}]}, schema))


def test_oeb_score_and_grade_with_fuzzy_matching_cli(tmp_path, capsys):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tests.folders import oeb, predictions

    schema = {"type": "object", "properties": {"company": {"type": "string"}}}
    ds = tmp_path / "ds"
    (ds / "pdfs").mkdir(parents=True)
    (ds / "gold").mkdir()
    (ds / "pdfs" / "d0.pdf").write_bytes(b"%PDF")
    (ds / "gold" / "d0.json").write_text(json.dumps({"company": "Acme Corporation"}))
    pq.write_table(pa.Table.from_pylist([{
        "doc_id": "d0", "suite": "invoices", "doc_path": "pdfs/d0.pdf",
        "gt_path": "gold/d0.json", "schema": json.dumps(schema),
    }]), ds / "manifest.parquet")

    # 1. `oeb score --scorer fuzzy_matching`
    pred_path = tmp_path / "pred.json"
    schema_path = tmp_path / "schema.json"
    pred_path.write_text(json.dumps({"company": "Acme Corporaton"}))
    schema_path.write_text(json.dumps(schema))
    code, out, _ = oeb(capsys, "score", "--pred", str(pred_path), "--gold", str(ds / "gold" / "d0.json"),
                       "--schema", str(schema_path), "--scorer", "fuzzy_matching",
                       "--scorer-options", '{"threshold": 0.85}')
    assert code == 0
    assert json.loads(out)["accuracy"] == 1.0

    # 2. `oeb grade --scorer field_matching fuzzy_matching` grades both side by side into separate folders.
    from omni_extract_bench.scorers.field_matching import FuzzyMatching
    fm_folder = FuzzyMatching(threshold=0.85).folder_name
    run_dir = predictions(tmp_path / "mine", {"d0.json": {"company": "Acme Corporaton"}})
    code, out, _ = oeb(capsys, "grade", str(run_dir), "--dataset", str(ds),
                       "--scorer", "field_matching", "fuzzy_matching",
                       "--scorer-options", '{"fuzzy_matching": {"threshold": 0.85}}')
    assert code == 0
    got = json.loads(out)
    assert got["scorers"]["field_matching"]["accuracy"] == 0.0
    assert got["scorers"][fm_folder]["accuracy"] == 1.0
    assert (run_dir / "field_matching" / "summary.json").is_file()
    assert (run_dir / fm_folder / "summary.json").is_file()

