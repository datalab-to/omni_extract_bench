"""Field matching: a prediction and its gold extraction compared value by value, each value addressed by its
key path, with rows paired by content.

It works in stages, one module each:

    documents.py       what is compared: vendor wrappers and sidecar fields stripped, the schema read, and each
                       document flattened into addresses, one per value
    pairing.py         which predicted row goes with which gold row (with `matching.py`, the assignment solver)
    compare.py         one document compared with its gold: a verdict per address, and the document's numbers
    field_matching.py  a dataset: each document's gold read and checked, every document's numbers summarized,
                       and `FieldMatching`, the scorer as omni-bench-core grades a run

`values.py` says whether two values are equal, and `recognise.py` whether a text is a date or a number.

Every module but `field_matching.py` works on its own, with nothing from omni-bench-core or the rest of oeb. A
malformed gold raises a `ValueError`. The public functions are imported here, so
`field_matching.score(pred, gold, schema)` scores one prediction.
"""
from . import compare, documents, matchers, matching, pairing, recognise, values
from .compare import Plan, Verdict, finish, prepare, score
from .documents import (INDEX, KEY, descriptions, format_node, is_open_map, node_key, resolve_refs,
                        schema_map, show, unwrap_schema)
from .field_matching import (DEFAULT_RUBRIC, FieldMatching, FuzzyMatching, Gold, LLMJudge, LLMMatching,
                             RowEmbedder, check, gold, summarize)
from .matchers import Decision, LeafPair
from .pairing import align, pair_pipeline

__all__ = ["DEFAULT_RUBRIC", "INDEX", "KEY", "Decision", "FieldMatching", "FuzzyMatching", "Gold",
           "LLMJudge", "LLMMatching", "LeafPair", "Plan", "RowEmbedder", "Verdict", "align", "check",
           "compare", "descriptions", "documents", "finish", "format_node", "gold", "is_open_map",
           "matchers", "matching", "node_key", "pair_pipeline", "pairing", "prepare", "recognise",
           "resolve_refs", "schema_map", "score", "show", "summarize", "unwrap_schema", "values"]
