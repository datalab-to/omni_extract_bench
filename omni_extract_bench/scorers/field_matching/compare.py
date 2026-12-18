"""One document compared with its gold (`score`): every address paired, given a verdict, and counted. The
documents are flattened by `documents.py`, and their rows paired by `pairing.py`."""
from __future__ import annotations

import collections
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

from . import matchers, pairing, values
from .documents import (INDEX, KEY, Address, Leaves, _classify_extra, _document_arrays, _has_ref, _reading_order,
                        _schema_arrays, descriptions, flatten, format_node, node_key, prep_ground_truth,
                        prep_prediction, resolve_refs, schema_map, show)
from .pairing import align, pair_exact


def _object_rows(leaves: Iterable[Address]) -> set[Address]:
    """An index followed by a key identifies an object row. Its full aligned address
    distinguishes rows in different arrays, including arrays nested inside other rows."""
    # Profiling all 620 OmniExtractBench gold extractions on Python 3.12 took 0.28 s with indexing,
    # compared with 0.44 s for pairwise(address) and 0.53 s for zip(address, address[1:]).
    return {address[:d] for address in leaves for d in range(1, len(address))
            if address[d - 1][0] == INDEX and address[d][0] == KEY}


def _resolve_order(order_matters: bool | Iterable[str], schema: Any,
                   documents: Iterable[Any]) -> frozenset:
    """The caller's array names (`order_matters`) as node keys; `True` names every array, `False` none.

    A name that fits no array is an error, since a typo would silently leave the array order-free. A
    name fits if the schema declares it or any of `documents` holds it (passed before and after
    preparation), so an array that is empty here, or undeclared, still counts."""
    if isinstance(order_matters, str):
        raise TypeError(
            f"order_matters takes a list of array names, not one string. Did you mean "
            f"[{order_matters!r}]? A bare string iterates as characters."
        )
    known: dict[str, set] = {}
    found = list(_schema_arrays(schema))
    for doc in documents:
        found += _document_arrays(doc)
    for key in found:
        known.setdefault(format_node(key), set()).add(key)

    clashing = sorted(n for n, keys in known.items() if len(keys) > 1)
    if clashing:
        raise ValueError(
            f"two different arrays are both written {clashing[0]!r}, so naming one in "
            f"order_matters would silently mean the other. This should not be reachable -- "
            f"keys holding a dot or a bracket are quoted to prevent it. Please report it."
        )
    if isinstance(order_matters, bool):
        return frozenset(found) if order_matters else frozenset()

    out = set()
    for name in order_matters:
        if not isinstance(name, str):
            raise TypeError(
                f"order_matters takes array names as strings, got {name!r}. Write the name "
                f"the way it is printed: 'invoice.lines', or 'matrix[*]' for the lists "
                f"inside matrix."
            )
        if name not in known:
            near = sorted(known)
            raise ValueError(
                f"order_matters names {name!r}, which is not an array here. "
                + (f"Arrays available: {', '.join(repr(n) for n in near[:12])}"
                   + (f" (and {len(near) - 12} more)" if len(near) > 12 else "")
                   if near else "This document has no arrays.")
            )
        out |= known[name]
    return frozenset(out)


class Plan(NamedTuple):
    """An aligned document ready for leaf matching (`prepare` -> judge `plan.pairs` -> `finish`)."""

    gold_leaves: Leaves
    pred_leaves: Leaves
    skipped: tuple[Address, ...]
    slots: frozenset[Address]
    ordered: frozenset[Address]
    inexact: tuple[int, ...]
    pred_missing: bool
    schema_nodes: dict[Address, dict[str, Any]]
    shared: tuple[Address, ...]
    pairs: tuple[matchers.LeafPair, ...]


def prepare(pred: Any, gold: Any, schema: Any,
            order_matters: bool | Iterable[str] = (),
            absent: Callable[[Any], bool] = values.states_nothing,
            *,
            aligner: pairing.Pairer = pair_exact) -> Plan:
    """Flattens and aligns one document pair, returning a `Plan` whose `pairs` can be judged offline,
    batched across a dataset, or passed straight to `finish`."""
    if pred is not None and not isinstance(pred, dict):
        raise TypeError(f"the prediction must be a JSON object, the extraction, or None for no answer; "
                        f"got a {type(pred).__name__}")
    if gold is not None and not isinstance(gold, dict):
        raise TypeError(
            f"ground truth must be a JSON object, got {type(gold).__name__}. A schema whose root "
            f"is an array cannot be sent to the vendors this benchmark measures -- OpenAI's "
            f"structured outputs rejects one outright -- so a document shaped like this was "
            f"never asked for. Wrap it in an object, on both sides."
        )
    if schema is not None and not isinstance(schema, dict):
        raise TypeError(f"schema must be a JSON object, got {type(schema).__name__}.")
    if not schema:
        raise TypeError(
            "a schema is required. Without it an additionalProperties object cannot be "
            "found, so an ungraded subtree would be graded silently, and the slots the "
            "model was offered are unknown, so a fabricated value cannot be told from an "
            "invented one. Pass the schema the prediction was generated against."
        )
    schema = resolve_refs(schema)
    if _has_ref(schema):
        raise ValueError(
            "schema still contains $ref after inlining, which means it is recursive beyond "
            "the resolver's depth limit. An additionalProperties object behind a surviving "
            "ref would be graded, while the same object written inline is skipped -- so this "
            "schema cannot be scored consistently. Flatten the recursion first."
        )
    pred_missing = pred is None
    raw_gt, pred_raw = gold or {}, pred or {}
    gold = prep_ground_truth(raw_gt)
    pred = prep_prediction(pred_raw)
    ordered = _resolve_order(order_matters, schema, (raw_gt, pred_raw, gold, pred))
    schema_nodes = schema_map(schema)
    found_open: list[Address] = []
    gold_leaves = flatten(gold, schema, skipped=found_open, absent=absent)
    pred_leaves, inexact = align(
        gold_leaves, flatten(pred, schema, skipped=found_open, absent=absent), ordered,
        pairer=aligner, schema=schema_nodes)
    skipped = tuple(sorted(set(found_open), key=_reading_order))
    shared = tuple(sorted(set(gold_leaves) & set(pred_leaves), key=_reading_order))
    pairs = tuple(
        matchers.LeafPair(
            a, pred_leaves[a], gold_leaves[a],
            schema_nodes.get(node_key(a), matchers.EMPTY_SCHEMA),
            descriptions(a, schema_nodes),
        )
        for a in shared
    )
    return Plan(
        gold_leaves=gold_leaves,
        pred_leaves=pred_leaves,
        skipped=skipped,
        slots=frozenset(schema_nodes),
        ordered=ordered,
        inexact=tuple(inexact),
        pred_missing=pred_missing,
        schema_nodes=schema_nodes,
        shared=shared,
        pairs=pairs,
    )


def _unpair_zero_match_rows(gold_leaves: Leaves, pred_leaves: Leaves, ordered: frozenset[Address],
                            by_addr: dict[Address, matchers.Decision]) -> tuple[Leaves, dict[Address, str]]:
    """Re-labels any paired unordered array element that earned zero matched leaves under `by_addr` to an
    unpaired prediction-only label (`p...`), preserving METRIC_SPEC §3.3 under decoupled alignment. Also
    returns a map of preserved judge notes for the un-paired gold and pred addresses."""
    gold_prefixes: set[Address] = set()
    for a in gold_leaves:
        for d, step in enumerate(a):
            if step[0] == INDEX:
                gold_prefixes.add(a[:d + 1])

    ok_prefixes: set[Address] = set()
    for a, dec in by_addr.items():
        if dec.ok:
            for d, step in enumerate(a):
                if step[0] == INDEX:
                    ok_prefixes.add(a[:d + 1])

    paired_rows: set[Address] = set()
    used_labels: dict[Address, set[str]] = collections.defaultdict(set)
    for a in pred_leaves:
        for d, step in enumerate(a):
            if step[0] != INDEX:
                continue
            prefix = a[:d]
            if isinstance(step[1], str):
                used_labels[prefix].add(step[1])
            elif node_key(prefix) not in ordered and a[:d + 1] in gold_prefixes:
                paired_rows.add(a[:d + 1])

    dead = sorted(paired_rows - ok_prefixes, key=len)
    if not dead:
        return pred_leaves, {}

    renames: dict[Address, Address] = {}
    for row_prefix in dead:
        # Note: if an enclosing row is already un-paired, its children become invented_item automatically.
        if any(row_prefix[:d] in renames for d in range(1, len(row_prefix))):
            continue
        arr_prefix, idx = row_prefix[:-1], row_prefix[-1][1]
        label = f"p{idx}"
        n = 0
        while label in used_labels[arr_prefix]:
            label = f"pu{idx}_{n}"
            n += 1
        used_labels[arr_prefix].add(label)
        renames[row_prefix] = arr_prefix + ((INDEX, label),)

    if not renames:
        return pred_leaves, {}
    out: Leaves = {}
    notes: dict[Address, str] = {}
    for a, v in pred_leaves.items():
        moved = a
        for d in range(1, len(a) + 1):
            if (new_prefix := renames.get(a[:d])) is not None:
                moved = new_prefix + a[d:]
                break
        out[moved] = v
        if moved != a and (dec := by_addr.get(a)) is not None and dec.note:
            note = f"unpaired: {dec.note}"
            notes[a] = note
            notes[moved] = note
    return out, notes


def finish(plan: Plan, decisions: Sequence[bool | matchers.Decision], *,
           verdicts: bool = False, drop_zero_match_rows: bool = True) -> dict:
    """Completes a `Plan` given one binary decision per pair in `plan.pairs`.

    When `drop_zero_match_rows=True` (default), any unordered array element paired by a decoupled aligner
    that ended up with zero matched leaves under `decisions` is un-paired (`unfound` + `invented_item`),
    so the metric's "one matching value" bar (METRIC_SPEC §3.3) cannot be bypassed."""
    decs = [matchers.decide(d) for d in decisions]
    if len(decs) != len(plan.pairs):
        raise ValueError(f"finish expected {len(plan.pairs)} decisions for plan.pairs, got {len(decs)}")
    by_addr = dict(zip(plan.shared, decs, strict=True))
    if drop_zero_match_rows:
        pred_leaves, unpair_notes = _unpair_zero_match_rows(plan.gold_leaves, plan.pred_leaves, plan.ordered, by_addr)
    else:
        pred_leaves, unpair_notes = plan.pred_leaves, {}
    gold_leaves = plan.gold_leaves
    shared = set(gold_leaves) & set(pred_leaves)
    only_gold = set(gold_leaves) - shared
    only_pred = set(pred_leaves) - shared
    union = shared | only_gold | only_pred
    matched = sum(1 for a in shared if by_addr[a].ok)
    misread = len(shared) - matched
    unfound = len(only_gold)
    extra_kind = {a: _classify_extra(a, plan.slots) for a in only_pred}
    extra = collections.Counter(extra_kind.values())
    gold_rows = _object_rows(gold_leaves)
    pred_rows = _object_rows(pred_leaves)

    total = len(union)
    asserted = len(pred_leaves)
    if total == 0 and not plan.skipped and not plan.pred_missing:
        # Both sides asserted zero non-empty leaves (e.g. an empty filtered array or all-null
        # object) with nothing skipped: exact empty-vs-empty agreement satisfies P1 identity.
        accuracy = found = read_right = recall = precision = f1 = 1.0
    else:
        accuracy = (matched / total) if total else 0.0
        found = len(shared) / total if total else 0.0
        read_right = matched / len(shared) if shared else 0.0
        recall = matched / len(gold_leaves) if gold_leaves else 0.0
        precision = matched / asserted if asserted else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    per_address: list[Verdict] = []
    if verdicts:
        per_address = [Verdict(a, None, None, None, None, result="skipped_open_map")
                       for a in plan.skipped]
        for a in sorted(union, key=_reading_order):
            gold_canon = values.canon_key(gold_leaves[a]) if a in gold_leaves else None
            pred_canon = values.canon_key(pred_leaves[a]) if a in pred_leaves else None
            note: str | None = None
            if a in shared:
                dec = by_addr[a]
                result = "matched" if dec.ok else "misread"
                note = dec.note or None
            elif a in only_gold:
                result = "unfound"
                note = unpair_notes.get(a)
            else:
                result = extra_kind[a]
                note = unpair_notes.get(a)
            per_address.append(Verdict(a, gold_leaves.get(a), pred_leaves.get(a),
                                       gold_canon=gold_canon, pred_canon=pred_canon,
                                       result=result, note=note))

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total": total,
        "matched": matched,
        "misread": misread,
        "unfound": unfound,
        "fabricated": extra["fabricated"],
        "invented_item": extra["invented_item"],
        "invented_field": extra["invented_field"],
        "asserted": asserted,
        "addresses_found": found,
        "addresses_read_right": read_right,
        "gold_rows": len(gold_rows),
        "pred_rows": len(pred_rows),
        "matched_rows": len(gold_rows & pred_rows),
        "matching_exact": not plan.inexact,
        "approximated": sorted(set(plan.inexact), reverse=True),
        "skipped_open_maps": [show(a) for a in plan.skipped],
        **({"verdicts": per_address} if verdicts else {}),
    }


def score(pred: Any, gold: Any, schema: Any,
          order_matters: bool | Iterable[str] = (), verdicts: bool = False,
          absent: Callable[[Any], bool] = values.states_nothing,
          *,
          matcher: matchers.Matcher = matchers.exact,
          aligner: pairing.Pairer = pair_exact,
          drop_zero_match_rows: bool = True) -> dict:
    """One prediction scored against one gold. The result holds, among others:

    - `accuracy`: from 0 to 1, the headline;
    - `f1`: reported beside accuracy, because it charges a hopeless guess;
    - `recall`: matched addresses over gold addresses;
    - `precision`: matched addresses over asserted addresses;
    - `gold_rows`, `pred_rows` and `matched_rows`: the row counts; and
    - `matching_exact`: False when an array was too large to pair exactly or used candidate pruning.

    An address is a key path, so a value read wrongly is charged on both sides. `verdicts=True` adds one
    `Verdict` per address. `absent` decides which values state nothing and get no address: by default
    `null`, `""`, `[]` and `{}`; `lambda v: False` makes each a value to reproduce. Scores under
    different `absent`s aren't comparable.

    `matcher` decides whether each aligned `(pred, gold)` leaf pair agrees (binary, default: exact
    `canon_key` equality). `aligner` decides how array rows are paired before leaf scoring (default:
    exact canonical pairing, never silently calling `matcher` on `N * M` pairs). For dataset-wide batching
    or async leaf judging, call `prepare(...)` and `finish(...)` directly."""
    plan = prepare(pred, gold, schema, order_matters=order_matters, absent=absent, aligner=aligner)
    return finish(plan, matchers.run(matcher, plan.pairs), verdicts=verdicts,
                  drop_zero_match_rows=drop_zero_match_rows)


class Verdict(NamedTuple):
    """What happened at one address, from `score(..., verdicts=True)`."""
    address: Address
    gold_raw: Any
    pred_raw: Any
    gold_canon: str | None
    pred_canon: str | None
    result: str     # matched, misread, unfound, an invented kind, or skipped_open_map
    note: str | None = None


if __name__ == "__main__":
    import doctest

    failures, tests = doctest.testmod()
    print(f"doctests: {tests - failures}/{tests} pass")

    GOLD = {"filing_date": "2024-03-31",
            "holdings": [{"issuer": "Acme", "value": 125.0},
                         {"issuer": "Beta", "value": 310.5},
                         {"issuer": "Cygnus", "value": 88.25}]}
    PRED = {"filing_date": "03/31/2024",
            "holdings": [{"issuer": "Cygnus", "value": 88.25},
                         {"issuer": "Acme", "value": 999.0},
                         {"issuer": "Delta", "value": 42.0}]}
    SCHEMA = {"properties": {
        "filing_date": {"type": "string"},
        "holdings": {"type": "array", "items": {"properties": {
            "issuer": {"type": "string"}, "value": {"type": "number"}}}}}}
    r = score(PRED, GOLD, SCHEMA)
    print(f"\naccuracy {r['accuracy']:.4f}  "
          f"= addresses_found {r['addresses_found']:.4f}"
          f" x addresses_read_right {r['addresses_read_right']:.4f}")
    assert failures == 0
    print("\nok")
