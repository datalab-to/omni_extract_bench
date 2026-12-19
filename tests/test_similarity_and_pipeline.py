"""Tests for generalized binary leaf matchers, float-weight bipartite matching, composable row alignment,
FuzzyMatching, and LLMMatching."""
from __future__ import annotations

import collections
import dataclasses
import difflib
import json
import random
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import scipy.sparse as sp
from omni_bench_core import adapter, errors
from scipy import optimize

from omni_extract_bench import cli
from omni_extract_bench.scorers.field_matching import (
    Decision,
    FuzzyMatching,
    Gold,
    LLMJudge,
    LLMMatching,
    LeafPair,
    documents,
    finish,
    matchers,
    matching,
    pair_pipeline,
    pairing,
    prepare,
    score,
)
from omni_extract_bench.scorers.field_matching import field_matching as fm_mod


def _has_rapidfuzz() -> bool:
    try:
        import rapidfuzz  # noqa: F401
        return True
    except ImportError:
        return False


def _pair(pred, gold, name="x", schema=None, descriptions=()):
    return LeafPair(((documents.KEY, name),), pred, gold, schema or matchers.EMPTY_SCHEMA, descriptions)


# --- schema_map & descriptions -------------------------------------------------


def test_schema_map_and_ancestor_descriptions():
    schema = {
        "$defs": {"Entity": {"type": "string", "description": "Generic entity"}},
        "type": "object",
        "properties": {
            "issuer": {
                "description": "Legal company name",
                "anyOf": [{"$ref": "#/$defs/Entity"}, {"type": "null"}],
            },
            "matrix": {
                "type": "array",
                "description": "2D score grid",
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
    resolved = documents.resolve_refs(schema)
    smap = documents.schema_map(resolved)
    assert set(smap) == documents._schema_nodes(resolved)
    # Outer description wins over generic $ref description.
    assert smap[((documents.KEY, "issuer"),)]["description"] == "Legal company name"
    # Ancestor descriptions walk down arbitrarily nested scalar and object arrays.
    mat_cell = ((documents.KEY, "matrix"), (documents.INDEX, 0), (documents.INDEX, 1))
    assert documents.descriptions(mat_cell, smap) == ("2D score grid",)
    amt_addr = ((documents.KEY, "rows"), (documents.INDEX, 0), (documents.KEY, "amount"))
    assert documents.descriptions(amt_addr, smap) == ("Line items", "Line total")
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


def test_fuzzy_any_of_dedup_and_batched():
    m = matchers.fuzzy(0.8)
    decs = matchers.run(m, [_pair("Acme Corp", "Acme Corps"), _pair("Acme", "Beta")])
    assert [d.ok for d in decs] == [True, False]
    assert decs[0].note.startswith("sim=")

    seen: list[tuple] = []
    batch_sizes: list[int] = []

    def slow(ps):
        batch_sizes.append(len(ps))
        seen.extend((p.pred, p.gold) for p in ps)
        return [Decision(p.pred == "IBM" and p.gold == "International Business Machines", "llm") for p in ps]

    pipe = matchers.any_of(matchers.exact, matchers.dedup(matchers.batched(slow, batch_size=2, max_workers=2)))
    pairs = [
        _pair("$1,000", 1000, "amt"),
        _pair("IBM", "International Business Machines", "co"),
        _pair("IBM", "International Business Machines", "co"),  # deduplicated
        _pair("foo", "bar", "a"),
        _pair("baz", "qux", "b"),
    ]
    res = matchers.run(pipe, pairs)
    assert [d.ok for d in res] == [True, True, True, False, False]
    assert res[1].note == "llm"
    assert len(seen) == 3
    assert sorted(batch_sizes) == [1, 2]


# --- matching.py continuous float weights & list inputs ------------------------


def test_sparse_pairs_continuous_weights_match_dense_optimum():
    # Regression test (Opus A1): escape weights must not beat a real continuous-weight gain.
    W_2x2 = np.array([[0.95, 0.5], [0.5, 0.0]])
    p_sp, _, _ = matching.sparse_pairs([0, 1], [0, 1], sp.csr_matrix(W_2x2))
    p_dn, _, _ = matching.optimal_pairs([0, 1], [0, 1], weights=W_2x2.tolist())  # also tests nested list input
    assert sorted(p_sp) == [(0, 1), (1, 0)]
    assert sorted(p_dn) == [(0, 1), (1, 0)]

    with pytest.raises(ValueError, match="NaN or Inf"):
        matching.sparse_pairs([0], [0], sp.csr_matrix([[np.nan]]))

    rng = np.random.default_rng(42)
    for _ in range(40):
        n, m = int(rng.integers(2, 14)), int(rng.integers(2, 14))
        D = rng.uniform(0.0, 1.0, size=(n, m))
        D[rng.random((n, m)) < 0.55] = 0.0
        D[0, 0] = 0.003
        aug_dense = np.hstack([D, np.zeros((n, n))])
        rd, cd = optimize.linear_sum_assignment(-aug_dense)
        best_dense = float(aug_dense[rd, cd].sum())

        pairs, up, ug = matching.sparse_pairs(list(range(n)), list(range(m)), sp.csr_matrix(D))
        best_sparse = sum(float(D[i, j]) for i, j in pairs)
        assert abs(best_dense - best_sparse) < 1e-9
        assert len(pairs) + len(up) == n and len(pairs) + len(ug) == m


# --- pair_pipeline & align validation ------------------------------------------


def test_align_validates_custom_pairer_output():
    schema = {"properties": {"r": {"type": "array", "items": {"properties": {"k": {"type": "string"}}}}}}
    gold = {"r": [{"k": "a"}, {"k": "b"}]}
    pred = {"r": [{"k": "x"}, {"k": "y"}]}

    # Two predicted rows mapped to the same gold index must raise ValueError, not silently overwrite leaves.
    with pytest.raises(ValueError, match="two predicted rows to gold row"):
        score(pred, gold, schema, aligner=lambda pr, gr: ([(0, 0), (1, 0)], []))
    with pytest.raises(ValueError, match="unknown gold row index"):
        score(pred, gold, schema, aligner=lambda pr, gr: ([(0, 99)], []))
    with pytest.raises(ValueError, match="unknown predicted row index"):
        score(pred, gold, schema, aligner=lambda pr, gr: ([(99, 0)], []))


def test_pair_pipeline_default_handles_nested_arrays_with_tied_outer_fields():
    schema = {"properties": {"books": {"type": "array", "items": {"properties": {
        "title": {"type": "string"},
        "chapters": {"type": "array", "items": {"type": "number"}},
    }}}}}
    gold = {"books": [{"title": "X", "chapters": [1, 2, 3]}, {"title": "X", "chapters": [4, 5, 6]}]}
    pred = {"books": [{"title": "X", "chapters": [4, 5, 6]}, {"title": "X", "chapters": [1, 2, 3]}]}
    res = score(pred, gold, schema, aligner=pair_pipeline(peel_exact=False))
    assert res["accuracy"] == 1.0
    assert res["matching_exact"] is True


def test_peel_exact_eliminates_duplicate_row_starvation_and_exactness_flag():
    schema = {"properties": {"lines": {"type": "array", "items": {"properties": {
        "item": {"type": "string"}, "amt": {"type": "number"},
    }}}}}
    gold = {"lines": [{"item": "Widget", "amt": 100} for _ in range(30)] + [{"item": "International Business Machines", "amt": 500}]}
    pred = {"lines": [{"item": "IBM", "amt": 500}] + [{"item": "Widget", "amt": 100} for _ in range(30)]}

    embed_calls: list[list[str]] = []

    def fake_embed(texts):
        embed_calls.append(list(texts))
        return np.ones((len(texts), 4), dtype=np.float32)

    aligner = pair_pipeline(pairing.add(pairing.exact_weights, pairing.top_k_embed(fake_embed, k=3)))
    res = score(pred, gold, schema, aligner=aligner)
    assert res["matched_rows"] == 31
    # Only the 1 non-identical pair reached the embedder (2 texts total, not 62).
    assert sum(len(c) for c in embed_calls) == 2
    # Only 1x1 remained after peeling (<= k=3), so nothing was pruned -> matching_exact is True!
    assert res["matching_exact"] is True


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

    aligner = pair_pipeline(pairing.add(pairing.exact_weights, pairing.top_k_embed(fake_embed, k=5, threshold=0.5)))
    want = {("IBM", "International Business Machines"), ("Google / Alphabet", "Alphabet Incorporated")}
    matcher = matchers.any_of(matchers.exact, lambda ps: [(p.pred, p.gold) in want for p in ps])
    res = score(pred, gold, schema, matcher=matcher, aligner=aligner)
    assert res["matched_rows"] == 2
    assert res["accuracy"] == 1.0


def test_decoupled_zero_match_rows_always_unpair_and_preserve_notes():
    schema = {"properties": {"rows": {"type": "array", "items": {"properties": {
        "a": {"type": "string"}, "b": {"type": "string"},
    }}}}}
    gold = {"rows": [{"a": "x", "b": "y"}]}
    pred = {"rows": [{"a": "q", "b": "z"}]}
    always_pair = lambda pr, gr: ([(0, 0)], [])
    reject = lambda ps: [Decision(False, "different values") for _ in ps]

    got = score(pred, gold, schema, matcher=reject, aligner=always_pair, verdicts=True)
    assert (got["matched_rows"], got["misread"], got["unfound"], got["invented_item"]) == (0, 0, 2, 2)
    assert got["total"] == 4
    assert all(v.note == "unpaired: different values" for v in got["verdicts"])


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


def test_column_sim_deduplicates_skips_exact_and_respects_support():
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

    def binary_sim(u_p, u_g):
        seen_shapes.append((len(u_p), len(u_g)))
        return np.array([[1.0 if difflib.SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio() >= 0.65 else 0.0
                          for b in u_g] for a in u_p])

    aligner = pair_pipeline(pairing.add(pairing.exact_weights, pairing.column_sim(binary_sim, skip_exact=True)))
    res = score(pred, gold, schema, matcher=matchers.any_of(matchers.exact, matchers.fuzzy(0.65)), aligner=aligner)
    assert res["matched_rows"] == 3
    assert res["accuracy"] == 1.0
    assert (1, 1) in seen_shapes and (3, 3) in seen_shapes

    # With sparse support, column_sim only inspects active rows.
    seen_sparse: list[tuple[int, int]] = []

    def sparse_sim(u_p, u_g):
        seen_sparse.append((len(u_p), len(u_g)))
        return np.eye(len(u_p), len(u_g), dtype=np.float64)

    only_row0 = lambda pr, gr, sup, inex: sp.csr_matrix(([1.0], ([0], [0])), shape=(len(pr), len(gr)))
    res_sp = score(pred, gold, schema, aligner=pair_pipeline(only_row0, pairing.column_sim(sparse_sim)))
    assert all(s == (1, 1) for s in seen_sparse)
    assert res_sp["matched_rows"] <= 1


def test_scalar_nested_arrays_and_permutation_invariance():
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

    def sim_mat(u_p, u_g):
        return np.array([[1.0 if difflib.SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio() >= 0.7 else 0.0
                          for b in u_g] for a in u_p])

    aligner = pair_pipeline(pairing.add(pairing.exact_weights, pairing.column_sim(sim_mat, skip_exact=True)))
    matcher = matchers.any_of(matchers.exact, matchers.fuzzy(0.7))
    base = score(pred, gold, schema, matcher=matcher, aligner=aligner, verdicts=True)
    assert base["accuracy"] == 1.0
    assert collections.Counter(v.result for v in base["verdicts"])["matched"] == base["total"]

    rng = random.Random(7)
    for _ in range(10):
        p_shuf = {"tags": rng.sample(pred["tags"], 2), "books": rng.sample(pred["books"], 2)}
        g_shuf = {"tags": rng.sample(gold["tags"], 2), "books": rng.sample(gold["books"], 2)}
        got = score(p_shuf, g_shuf, schema, matcher=matcher, aligner=aligner)
        assert got["accuracy"] == base["accuracy"] and got["total"] == base["total"]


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


# --- FuzzyMatching (requires rapidfuzz) ----------------------------------------


def test_fuzzy_matching_guards_and_rapidfuzz_requirement():
    if not _has_rapidfuzz():
        with pytest.raises(ImportError, match="rapidfuzz"):
            FuzzyMatching()
        return

    schema = {"type": "object", "properties": {
        "date": {"type": "string"},
        "ein": {"type": "string"},
        "amount": {"type": "number"},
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
        "lines": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "val": {"type": "number"},
        }}},
    }}
    gold = {
        "date": "2024-01-01",
        "ein": "31-1440073",
        "amount": 1234.56,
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
        "lines": [{"name": "Widget Deluxe Pack", "val": 100.0}, {"name": "Gadget Standard Kit", "val": 200.0}],
    }
    pred = {
        "date": "2024-01-02",
        "ein": "31-1440074",
        "amount": 1234.59,
        "patent": "US-2015/0374645-A1",
        "vin": "NMTBE3JE40R226601",
        "vin_letter": "VF32MKRTOCY025741",
        "gstin": "27AAHCC1775A12X",
        "invoice": "FC-0001-19416613",
        "code": "450GRUNBEF",
        "short_word": "Packing",
        "temp": "Annealing (1100 °C, 2 h, Ar)",
        "dosage": "UROCIT-K",
        "frac": "Dose 0.5 mg daily",
        "timestamp": "07/02/25 9:54 AM",
        "coord": "19° 3.485' S",
        "prose": "Maintain safe work environment",
        "lines": [{"name": "Gadget Standard Kits", "val": 200.0}, {"name": "Widget Deluxe Packs", "val": 100.5}],
    }
    fm = FuzzyMatching(threshold=0.85, metric="ratio")
    s = fm.score(pred, Gold(gold, schema))
    by_addr = {documents.show(v["address"]): v["result"] for v in s.details}
    for k in ("date", "ein", "amount", "patent", "vin", "vin_letter", "gstin", "invoice",
              "code", "short_word", "temp", "dosage", "frac", "timestamp", "lines[0].val"):
        assert by_addr[k] == "misread", f"expected {k} to stay misread, got {by_addr[k]}"
    for k in ("coord", "prose", "lines[0].name", "lines[1].name"):
        assert by_addr[k] == "matched"


def test_oeb_score_grade_and_configure_validation(tmp_path, capsys):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tests.folders import oeb, predictions

    # cli.build_scorers uses adapter.configure (strict type coercion) and rejects foreign keys.
    with pytest.raises(ValueError, match="only asked for"):
        cli.build_scorers(["llm_matching"], '{"field_matching": {}}')
    with pytest.raises(ValueError):
        cli.build_scorers(["llm_matching"], '{"top_k": "not-an-int"}')

    # LLMMatching does not shadow Scorer.batch_size (500).
    assert LLMMatching().batch_size == 500
    assert LLMMatching().leaf_batch_size == 20

    if not _has_rapidfuzz():
        return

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

    pred_path = tmp_path / "pred.json"
    schema_path = tmp_path / "schema.json"
    pred_path.write_text(json.dumps({"company": "Acme Corporaton"}))
    schema_path.write_text(json.dumps(schema))
    code, out, _ = oeb(capsys, "score", "--pred", str(pred_path), "--gold", str(ds / "gold" / "d0.json"),
                       "--schema", str(schema_path), "--scorer", "fuzzy_matching",
                       "--scorer-options", '{"threshold": 0.85}')
    assert code == 0 and json.loads(out)["accuracy"] == 1.0

    fm_folder = FuzzyMatching(threshold=0.85).folder_name
    run_dir = predictions(tmp_path / "mine", {"d0.json": {"company": "Acme Corporaton"}})
    code, out, _ = oeb(capsys, "grade", str(run_dir), "--dataset", str(ds),
                       "--scorer", "field_matching", "fuzzy_matching",
                       "--scorer-options", '{"fuzzy_matching": {"threshold": 0.85}}')
    assert code == 0
    got = json.loads(out)
    assert got["scorers"]["field_matching"]["accuracy"] == 0.0
    assert got["scorers"][fm_folder]["accuracy"] == 1.0


# --- LLMMatching (mocked OpenRouter client via scorer.ask) ---------------------


def test_llm_matching_verdict_parser_cost_rubric_and_cli(tmp_path, capsys, monkeypatch):
    from tests.folders import oeb

    # 1. Verdict parser: fences, out-of-order IDs, duplicates, missing IDs, non-bool
    parsed = fm_mod._parse_verdicts_json(
        "```json\n" + json.dumps({"verdicts": [
            {"id": 1, "match": False, "reason": "different entity"},
            {"id": 0, "match": True, "reason": "standard abbreviation"},
        ]}) + "\n```",
        2,
    )
    assert parsed == [{"match": True, "reason": "standard abbreviation"},
                      {"match": False, "reason": "different entity"}]
    with pytest.raises(ValueError, match="duplicate"):
        fm_mod._parse_verdicts_json(json.dumps({"verdicts": [
            {"id": 0, "match": True, "reason": "a"}, {"id": 0, "match": False, "reason": "b"},
        ]}), 2)
    with pytest.raises(ValueError, match="omitted"):
        fm_mod._parse_verdicts_json(json.dumps({"verdicts": [{"id": 0, "match": True, "reason": "ok"}]}), 2)
    with pytest.raises(ValueError, match="boolean"):
        fm_mod._parse_verdicts_json(json.dumps({"verdicts": [{"id": 0, "match": "yes", "reason": "ok"}]}), 1)

    # 2. Paid malformed response preserves cost on SystemFailed (Opus A3)
    class BadJsonClient:
        class chat:
            class completions:
                @staticmethod
                def create(**req):
                    usage = SimpleNamespace(prompt_tokens=50, completion_tokens=10, cost=0.0005)
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))],
                        usage=usage,
                    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-fake")
    monkeypatch.setattr(fm_mod, "_openai_client", lambda base_url: BadJsonClient())
    with pytest.raises(errors.SystemFailed) as exc_info:
        LLMJudge().call([{"id": 0, "field": "x", "gold": "a", "pred": "b"}], timeout=30.0)
    assert exc_info.value.cost.usd == pytest.approx(0.0005)

    # 3. End-to-end mocked client (BYOK cost, ancestor descriptions, slottable rubric, oeb score CLI)
    embed_batches: list[list[str]] = []
    judge_payloads: list[tuple[str, list[dict]]] = []

    class FakeClient:
        class embeddings:
            @staticmethod
            def create(*, model, input, timeout):
                embed_batches.append(list(input))
                data = [SimpleNamespace(index=idx, embedding=[1.0, 0.0] if ("IBM" in t or "International" in t) else [0.0, 1.0])
                        for idx, t in enumerate(input)]
                usage = SimpleNamespace(
                    prompt_tokens=20, completion_tokens=0, cost=0.0,
                    model_extra={"is_byok": True, "cost_details": {"upstream_inference_cost": 0.0001}},
                )
                return SimpleNamespace(data=data, usage=usage)

        class chat:
            class completions:
                @staticmethod
                def create(**req):
                    judge_payloads.append((req["messages"][0]["content"], json.loads(req["messages"][1]["content"])))
                    items = judge_payloads[-1][1]
                    verdicts = [{
                        "id": it["id"],
                        "match": ("IBM" in str(it["pred"]) and "International" in str(it["gold"]))
                                 or ("Alphabet" in str(it["pred"]) and "Alphabet" in str(it["gold"])),
                        "reason": "same",
                    } for it in items]
                    usage = SimpleNamespace(
                        prompt_tokens=150, completion_tokens=40, cost=0.0,
                        model_extra={"is_byok": True, "cost_details": {"upstream_inference_cost": 0.00025}},
                    )
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"verdicts": verdicts})))],
                        usage=usage,
                    )

    monkeypatch.setattr(fm_mod, "_openai_client", lambda base_url: FakeClient())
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
    lm = LLMMatching(model="openai/gpt-6-luna", rubric=custom_rubric, align="embed", leaf_batch_size=10, batch_workers=2)
    got = lm.score(pred, Gold(gold, schema))
    assert got.result["accuracy"] == 1.0 and got.result["matched_rows"] == 3
    assert got.result["judge_usd"] == pytest.approx(0.00025)
    assert got.result["embed_usd"] == pytest.approx(0.0001) and got.result["embed_tokens_in"] == 20
    fail = lm.score_failure(Gold(gold, schema))
    assert set(fail.result) == set(got.result)
    summ = lm.summarize([{"row": {"suite": "s"}, **got.result}, {"row": {"suite": "s"}, **fail.result}])
    assert summ["judge_usd"] == pytest.approx(0.00025) and summ["embed_tokens_in"] == 20
    # Unknown USD on any doc with calls > 0 makes summary judge_usd None rather than partial sum.
    unknown_line = {"row": {"suite": "s"}, **got.result, "judge_usd": None}
    assert lm.summarize([{"row": {"suite": "s"}, **got.result}, unknown_line])["judge_usd"] is None
    assert sum(len(b) for b in embed_batches) == 4
    assert judge_payloads[0][0] == custom_rubric
    assert all(it["description"] == "Schedule of investments > Legal company name" for it in judge_payloads[0][1])

    # `oeb score --scorer llm_matching` returns cost fields too (Hydrogen #2).
    (tmp_path / "p.json").write_text(json.dumps(pred))
    (tmp_path / "g.json").write_text(json.dumps(gold))
    (tmp_path / "s.json").write_text(json.dumps(schema))
    code, out, _ = oeb(capsys, "score", "--pred", str(tmp_path / "p.json"), "--gold", str(tmp_path / "g.json"),
                       "--schema", str(tmp_path / "s.json"), "--scorer", "llm_matching")
    assert code == 0
    cli_out = json.loads(out)
    assert cli_out["accuracy"] == 1.0 and cli_out["judge_usd"] == pytest.approx(0.00025)

    # Missing key raises PermissionError upfront (including embedder key check).
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(PermissionError, match="OPENROUTER_API_KEY"):
        lm.score(pred, Gold(gold, schema))

    # Bring-your-own judge adapter: exhausted transient failure raises errors.Unscored via scorer.ask.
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


def test_row_embedder_truncation_batch_budget_and_http_400_retry(monkeypatch):
    import httpx
    import openai
    from omni_extract_bench.scorers.field_matching import RowEmbedder

    # 1. Batch character budget splits long rows so total request tokens stay bounded.
    chunks = fm_mod._embed_chunks(["x" * 10_000 for _ in range(40)])
    assert len(chunks) == 2 and [len(c) for c in chunks] == [25, 15]

    # 2. RowEmbedder truncates to 4,000 chars, turns whitespace into " ", and shrinks further on HTTP 400.
    seen_lengths: list[list[int]] = []

    class TruncatingClient:
        class embeddings:
            @staticmethod
            def create(*, model, input, timeout):
                seen_lengths.append([len(s) for s in input])
                if max(len(s) for s in input) > 1500:
                    req = httpx.Request("POST", "https://openrouter.ai/api/v1/embeddings")
                    raise openai.APIStatusError(
                        "maximum context length is 8192 tokens",
                        response=httpx.Response(400, request=req),
                        body={"error": "too many tokens"},
                    )
                data = [SimpleNamespace(index=i, embedding=[1.0, 0.0]) for i in range(len(input))]
                return SimpleNamespace(data=data, usage=SimpleNamespace(prompt_tokens=10, cost=0.0001))

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-fake")
    monkeypatch.setattr(fm_mod, "_openai_client", lambda base_url: TruncatingClient())
    call = RowEmbedder().call(["a" * 12_000, "   "], timeout=30.0)
    assert seen_lengths == [[4000, 1], [1500, 1]]
    assert len(call.raw) == 2


def test_serialize_row_water_fills_budget_across_fields():
    # One huge alphabetically-first column must not crowd out short identifying columns after it.
    leaves = documents.flatten({"r": [{
        "a_notes": "x" * 10_000,
        "b_issuer": "Acme Corp",
        "c_date": "2024-03-31",
        "d_amount": 125.0,
    }]})
    row = pairing._extract_rows_at(leaves, ((documents.KEY, "r"),), frozenset())[0]
    text = pairing.serialize_row(row, max_chars=200)
    assert len(text) <= 200
    assert "b_issuer: Acme Corp" in text
    assert "c_date: 2024-03-31" in text
    assert "d_amount: 125.0" in text
    assert "a_notes: xxx" in text

    # Four equally huge columns share the budget evenly.
    leaves4 = documents.flatten({"r": [{f"k{i}": chr(65 + i) * 5000 for i in range(4)}]})
    row4 = pairing._extract_rows_at(leaves4, ((documents.KEY, "r"),), frozenset())[0]
    text4 = pairing.serialize_row(row4, max_chars=200)
    assert len(text4) <= 200
    for i in range(4):
        assert f"k{i}: {chr(65 + i) * 10}" in text4

    # Single huge column gets the full budget.
    leaves1 = documents.flatten({"r": [{"body": "z" * 5000}]})
    row1 = pairing._extract_rows_at(leaves1, ((documents.KEY, "r"),), frozenset())[0]
    assert len(pairing.serialize_row(row1, max_chars=200)) == 200


def test_comem_select_aligner_locks_confident_rows_and_uses_rubric(monkeypatch):
    # 1. Selector JSON parser checks
    got = fm_mod._parse_selector_json(
        json.dumps({"selected": [
            {"id": 1, "cid": None, "second_cid": None, "reason": "no match"},
            {"id": 0, "cid": 1, "second_cid": 0, "reason": "matches account"},
        ]}),
        [2, 2],
    )
    assert got == [{"cid": 1, "second_cid": 0, "reason": "matches account"},
                   {"cid": None, "second_cid": None, "reason": "no match"}]
    with pytest.raises(ValueError, match="invalid cid"):
        fm_mod._parse_selector_json(
            json.dumps({"selected": [{"id": 0, "cid": 3, "second_cid": None, "reason": "bad"}]}),
            [2],
        )

    # 2. End-to-end: row 0 is mutually confident (locked, never sent to selector); rows 1 & 2 are tied and
    #    both pick cid=0 with a distinct second_cid so Hungarian resolves the collision cleanly using rubric.
    selector_prompts: list[str] = []
    selector_items: list[dict] = []

    class FakeSelectClient:
        class embeddings:
            @staticmethod
            def create(*, model, input, timeout):
                data = []
                for idx, txt in enumerate(input):
                    # Confident row sits on axis 0; ambiguous rows both sit on axis 1 (tied cosine 1.0!).
                    vec = [1.0, 0.0] if "CONFIDENT" in txt else [0.0, 1.0]
                    data.append(SimpleNamespace(index=idx, embedding=vec))
                return SimpleNamespace(data=data, usage=SimpleNamespace(prompt_tokens=10, cost=0.0001))

        class chat:
            class completions:
                @staticmethod
                def create(**req):
                    sys_prompt = req["messages"][0]["content"]
                    items = json.loads(req["messages"][1]["content"])
                    if "candidates" in items[0]:
                        selector_prompts.append(sys_prompt)
                        selector_items.extend(items)
                        selected = []
                        for it in items:
                            # Match by account id (`ACC-1` / `ACC-2`) per custom rubric, with collision on second_cid.
                            target = "ACC-1" if "ACC-1" in it["pred_row"] else "ACC-2"
                            best = next(c["cid"] for c in it["candidates"] if target in c["gold_row"])
                            other = next(c["cid"] for c in it["candidates"] if c["cid"] != best)
                            selected.append({"id": it["id"], "cid": best, "second_cid": other, "reason": "same account"})
                        content = json.dumps({"selected": selected})
                    else:
                        verdicts = [{"id": it["id"], "match": True, "reason": "ok"} for it in items]
                        content = json.dumps({"verdicts": verdicts})
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=15, cost=0.0002),
                    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-fake")
    monkeypatch.setattr(fm_mod, "_openai_client", lambda base_url: FakeSelectClient())
    schema = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {
        "acct": {"type": "string", "description": "Account identifier"},
        "note": {"type": "string", "description": "Free-form memo"},
    }}}}}
    gold = {"rows": [
        {"acct": "CONFIDENT-0", "note": "exact"},
        {"acct": "ACC-1", "note": "memo alpha"},
        {"acct": "ACC-2", "note": "memo beta"},
    ]}
    pred = {"rows": [
        {"acct": "CONFIDENT-0", "note": "exact-typo"},
        {"acct": "ACC-2", "note": "memo alpha"},
        {"acct": "ACC-1", "note": "memo beta"},
    ]}
    custom_rubric = "CUSTOM ACCOUNT RUBRIC: match strictly by acct."
    lm = LLMMatching(align="select", rubric=custom_rubric, select_k=5, select_margin=0.25)
    got = lm.score(pred, Gold(gold, schema))
    assert got.result["accuracy"] == 1.0 and got.result["matched_rows"] == 3
    # Confident row was locked and never sent to selector; only the 2 tied rows went to RowSelector!
    assert len(selector_items) == 2
    assert all("CONFIDENT-0" not in it["pred_row"] for it in selector_items)
    assert custom_rubric in selector_prompts[0]
    assert selector_items[0]["field_descriptions"]["acct"] == "Account identifier"
