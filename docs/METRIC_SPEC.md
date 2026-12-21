# Metric specification

The definition of the benchmark score. Anything the grader does that is not here is a bug.
Every property in §9 is enforced by a test.

Figures quoted below were measured on the 660-document snapshot of 2026-09-11, which the
620-document corpus later replaced. They are evidence for the rules, not claims about what is
published now: a rule stands or falls on the argument, and the numbers say what it cost when it
was decided.

**The idea.** Give every value an address, then compare addresses. Object keys are addresses
already — the model was handed the schema, so it uses the same key names. Array indices are
not: the model emits rows in whatever order it read them. So the only real problem is working
out which predicted row goes with which gold row; renumber, and scoring is set arithmetic.

## 1. Addresses

- **Value**: a scalar at a complete path. Objects and arrays are never values; addresses pass
  through them. `{"a": {"b": [{"c": 1}]}}` holds one value, at `a.b[0].c`.
- **Address**: the path to a value, as tagged steps — a key or an index. The tag matters: a
  document may contain the key `"0"`, and it must not join index `0`.
- **Row**: an object element of an array. Arrays of scalars are compared as multisets.
- The schema is **required**; §4 and §5 both depend on it.

## 2. Comparing one value

In default `field_matching`, comparison is deterministic and type-directed: no model participates (see §10
for opt-in diagnostic scorers). `canon_key` in `omni_extract_bench/scorers/field_matching/values.py` is the
single comparison rule, used by leaf scoring and row pairing alike, so the two cannot disagree.

| gold type | rule |
| --- | --- |
| boolean | canonical equality |
| integer / identifier-like | exact after canonicalisation — IDs, phone and account numbers never fuzzy-match |
| decimal number | integer part exact, fraction rounded to 7 significant digits; sign *notation* folded (`(98.2)`, `−98.2`, `98.2-`), sign *value* preserved (`−98.2 ≠ 98.2`) |
| date-like string | equal if both parse to the same calendar date. A timestamp at midnight is its date; any other time of day is kept and compared |
| other string | canonical equality (case, whitespace, punctuation, smart quotes, unicode fractions) |

What sorts a value into integer or decimal is whether its text contains a `.` — that and
nothing else, which is what stops an account number fuzzy-matching.

Folded, and tested in `tests/test_comparison_surface.py`:

    1,234 = 1234      $1,234.56 = 1234.56      12.34% = 12.34      5.00 = 5
    (1,234.56) = -1234.56      1234.56- = -1234.56      −1234.56 = -1234.56
    31/10/2024 = 2024-10-31    Oct 31, 2024 = 2024-10-31
    2024-10-31T00:00:00Z = 2024-10-31          midnight is a date
    ACME CORP = Acme Corp      "Acme  Corp." = "Acme Corp"      TRUE = true

Not folded, and scored as disagreements — the first place to look when a provider's misses
look like formatting, since this is a list of candidate scorer gaps rather than vendor errors:

    USD 1234.56 ≠ 1234.56      currency codes are not stripped
    1.234,56 ≠ 1234.56         European decimal notation
    2024-10-31T09:00:00Z ≠ 2024-10-31          a real time of day is not a date
    "yes" ≠ true               only true/false spellings are booleans

`""` is deliberately absent from both lists: a placeholder *word* is ink the page printed and
compares like any other value, while an empty string is what a blank cell serialises to and
gets no address at all (§5).

**These rules fold spelling, not wording.** Comparison is equality, so one character decides a
string and there is no partial credit; §10 rules out the mechanisms that would soften it. For a
name, code, date or amount, spelling is the whole job. For prose it is not, so a prose-valued
leaf measures verbatim transcription — on a 1081-entry bibliography, dropping a trailing DOI
from every entry scores 0.9142 and eliding authors to "et al." scores 0.0835. Fix that in the
schema by decomposing prose into fields, not in the scorer.

## 3. Aligning arrays

1. **Price** every candidate pair: `w(Pᵢ, Gⱼ)` is the number of values that would match, using
   §2's equivalences. Pricing descends, one array level per hop.
2. **Pair** by the assignment maximising `Σ w`, solved exactly with
   `scipy.optimize.linear_sum_assignment`, ties broken by shared addresses. Without that
   tie-break two solvers returned different equal-weight assignments, and so different scores.
3. **Discard any pair worth zero.** The bar is one matching value. Failing it charges every
   gold value in the row as missing *and* everything the prediction put there as invented, so
   neither omission nor invention is free.
4. **Renumber** onto the paired gold row. A predicted row that paired with nothing keeps an
   index of its own, written `lines[p2]`, so it can never be mistaken for a gold row.
5. **Exactness budget.** Past `MAX_CELLS` (250 million) or `MAX_EXACT` (20 000 on the smaller
   dimension) the solver falls back to greedy and reports `matching_exact: false`. The largest
   gold array measured was 6881 rows — 19% of the cap — and solves exactly.

Order is free by default, because row order is usually an artefact of layout. Naming an array
in `order_matters` makes its index an address again; §8 covers what that trades away.

## 4. What is reported

Every address falls into exactly one bucket. These are the verdicts `score(..., verdicts=True)` returns and
the counts `score()` reports:

| bucket | meaning |
| --- | --- |
| `matched` | address on both sides, values agree |
| `misread` | address on both sides, values differ |
| `unfound` | gold address the prediction never used |
| `fabricated` | the schema offered the slot, the document is silent, the model asserted a value |
| `invented_item` | a value under an array element that paired with nothing |
| `invented_field` | a name the schema never declared |

`fabricated` keys off the **schema**, not gold's `null`s — a gold field written `null` and one
left out mean the same thing (§5), so keying off gold would sort two identical ground truths
differently. `invented_item` is separate from `invented_field` because one invented row
contributes a value per column while one invented field contributes one.

    asserted  = matched + misread + fabricated + invented_item + invented_field
    gold      = matched + misread + unfound
    total     = matched + misread + unfound + fabricated + invented_item + invented_field

    accuracy   = matched / total             how much you recovered, net of inventions
    precision  = matched / asserted          how much of what you said was true
    recall     = matched / gold              how much you recovered, inventions ignored

When both sides assert zero values (`total == 0`), all reported ratios (`accuracy`, `precision`,
`recall`, `f1`, `addresses_found`, `addresses_read_right`) are `1.0`, provided a prediction was
given and no non-empty open map was skipped. If `pred` is `None` (no answer / failed document)
or `total == 0` only because a populated open map was skipped, they are `0.0`.

**Why `accuracy` and not `f1` or Jaccard.** Those are functions of `matched`, `|gold|` and
`|asserted|` alone, so they cannot tell *misread* from *missed and invented elsewhere* — both
score 0.5 under `f1`. `accuracy` scores them 0.5 and 0.3333, because it knows the first
pair shares an address, and locating a field is a different problem from not finding it.

**It cannot be inflated.** `total = |gold| + invented`, so `accuracy ≤ matched / |gold|`.
Proposing all 27 combinations of a three-key row to guarantee one hit scores 0.037. Ten gold
rows returned perfectly score 1.0; the same ten with a thousand invented ones score 0.0099.

**It is indifferent in exactly one place:** where gold has a value, a wrong value costs what a
blank costs. Both recovered nothing there. *Can I trust what it said* is `precision`'s question.

**Honesty flags.** `matching_exact` and `approximated` say when an array was too large to solve
exactly; `skipped_open_maps` says which subtrees were not graded (§5). Asserted by
`tests/test_false_assertions.py`, including that `score`'s counts equal `explain`'s histogram.

## 5. What is not scored

One rule, three instances: **the metric scores facts, so anything asserting no fact is not
scored, on either side.**

**`null`, `""`, whitespace and an absent key all score alike**, at every level. A page can print
`N/A` but cannot print emptiness, so `""` is what a blank cell becomes in JSON. The placeholder
*words* are ink and remain ordinary values — `N/A`, `None` and `-` appear as real gold 24,980
times, and 67 documents hold both those strings and `null` in one file.

This is a comparability guarantee, not a convenience: `harness/schema.py` makes strict vendors
emit `null` where permissive ones omit the key, so scoring them differently would move a score
with the serialisation convention the harness imposed. The deeper reason absence cannot earn
credit is that it would make the score depend on **schema width instead of document content** —
add fifty optional fields and every provider's score rises with nothing extracted.

**A fold may trim a value; it may never consume one**, stated as an invariant on the one public
entry point:

> `canon_key(v) == ""` **implies** `states_nothing(v)`

Seventeen spellings once violated it. `[1]` through `[14]` as reference numbers all keyed
empty, so reversing every reference scored 1.0. Asserted by construction over 128 probe
values in `tests/test_canon_properties.py`, not by a list — a list is what let them sit.

**`additionalProperties` objects are not graded.** The keyword is not forwarded to strict
vendors, so grading it would score a request the harness never made. Skipped on both sides and
reported in `skipped_open_maps`.

**Rows are never deleted; only leaves are.** A row asserting nothing contributes no addresses
and so cannot be matched, missed or charged — the leaf rule already does the work a row filter
would, without a field-name heuristic that §5.2 forbids.

This section is the default. `score(..., absent=...)` replaces the judgement of what states
nothing; with `absent=lambda v: False`, `null`, `""`, `[]` and `{}` each key as their own kind
(`#NULL`, `#EMPTY_STRING`, `#EMPTY_LIST`, `#EMPTY_OBJECT`) and must be reproduced. Such scores
are not comparable to default ones.

Asserted by `tests/test_spec_null_semantics.py`.

**A field's provenance is not a value.** A prediction's key ending in `_citations` or `_meta` whose
base name is a sibling in the same object (`total_citations` beside `total`) is dropped before
scoring, for every vendor alike: it says where a value came from, not a fact the schema asked for, so
it is never charged as an invented field. A real field that merely ends the same way survives
(`regulatory_citations` stays unless `regulatory` sits beside it).

### 5.1 Rendering is folded; content is not

`17 APR 2020` and `2020-04-17` compare equal. `NIKE, Inc.` and `Nike` do not. The test is not
how alike the strings look — it is whether the fact survives the round trip. A date in another
format still names the same day; a company name with its legal suffix removed has dropped
something no rule recovers. A field description asking for a particular rendering does not
change this, and nothing here licenses the ground truth to normalise.

### 5.2 Only what was asked is scored

**Default `field_matching` enforces nothing the model was not shown.** No rule in the reference scorer may
read a field's name, description or position to decide how to compare its value; the comparison depends on
the value alone. Otherwise the reference benchmark would score a question it never asked. (The opt-in
`LLMMatching` diagnostic scorer deliberately reads schema descriptions so its rubric can enforce field-level
rules; see §10.)

### 5.3 Where the fold is lenient on purpose, and what that costs

Whitespace, commas, hyphens and periods fold from anywhere in a string, which merges a few
values that are not the same: `1:00.50` and `1:50`, and the three in `KNOWN_COLLISIONS` nobody
chose — `½` = `1/2` = `12`. Twelve such merges are enumerated in `tests/test_canon_properties.py`.
The policy is that normalisation changes only where current behaviour is egregious, because
each tightening is a score change that has to be paid for.

### 5.4 Reading a comparison back

`score(..., verdicts=True)` returns both sides twice, raw and canonical, so a reader can see *why* two values
counted as equal without recomputing the rule and risking a second opinion about equality.

## 6. Ground truth adjustments

Corrections change the gold, never the scorer. A scorer rule that exists to hide a bad
annotation makes every future run wrong in the same way.

## 7. Aggregation

    SUBJECT   = mean over the documents of one subset
    UNIFIED   = mean of the subset scores

Equal weight per subset, not per document, so a large subset cannot dominate. The two
weightings compose: every value carries `1/total` inside its document, so a value's weight is
**inversely proportional to the size of the document holding it**.

> **Not done for you.** `score` scores one document, and the UNIFIED step is the caller's to
> take. `field_matching.summarize` goes as far as SUBJECT and no further: `summary.json` carries the
> mean over documents at the top and the same block per suite, and the mean of the suites' means is
> the line it deliberately does not write. Averaging `accuracy` across a corpus gives the flat
> mean over documents that this section says must not happen -- group by subset, take the mean
> within each, then take the mean of those. A leaderboard that skips that step is not UNIFIED,
> whatever it is labelled.

## 8. What the metric pays for

Recovering a value is the only thing that raises a score. Two consequences worth stating:

**Omission is charged.** Returning 44 of 349 rows scores about 0.12, not 1.0. A metric that lets
an extractor skip rows for free ranks a truncating system above a complete one.

**Volume is not rewarded.** A document whose every gold value is returned scores 0.2308 when it
also emits ten invented rows, against 0.6667 for one. Output that produces no correct value
never raises a score and strictly lowers it whenever the score was above zero (P21).

**Order-freedom is a trade.** A wrong value costs more inside a scalar array than in an object,
because the array has no key to hold the address still. Wrapping scalars in objects does not
buy it back. Asserted by `tests/test_incentives.py`.

## 9. Properties

Each is enforced by `tests/test_metric_properties.py` unless noted.

| | | |
| --- | --- | --- |
| P2 | Order never matters | permuting any array changes neither score nor diagnostics |
| P8 | Optimality | no pairing of rows yields a higher score than the one chosen |
| P11 | Nesting invariance | wrapping a document in an extra level changes neither score nor denominator |
| P13 | Scalar arrays are scored | an array of scalars contributes values at every depth |
| P14 | Pairing/scoring agreement | the pairing that earned the score is the pairing committed |
| P15 | No silent shortfall | a greedy pairing and a skipped open map are reported, never dropped |
| P16 | Bucket completeness | the six buckets partition every address and equal `explain`'s verdicts |
| P21 | Right is not punished, volume is not rewarded | correcting one value never lowers the score |
| P22 | Split determinism | the diagnostic split does not move under a permutation (`tests/test_pairing_determinism.py`) |

P1 identity and P12 omission follow from P16; P4 is P16 restated.

## 10. Deliberate non-goals (default `field_matching`)

Default `field_matching` (`score(pred, gold, schema)` with no `matcher` or `aligner` overrides) has no
partial credit for strings, no per-field or per-vendor modes, no model in the comparison loop, and no
confidence weighting. Each would make two runs of the reference scorer on the same data answer differently,
or would require reading the field to decide how to compare it (§5.2).

Opt-in diagnostic similarity modes (`score(..., matcher=..., aligner=...)`, `FuzzyMatching`, and
`LLMMatching`) sit beside the reference scorer and write to their own `<scorer>-<hash>/` folders so scores
under different similarity rules are never mixed with default `field_matching`. `field_matching` remains the
sole reference leaderboard metric; diagnostic scores are not comparable to `field_matching` scores.

What each opt-in mode keeps and what it gives up:

- leaf decisions remain strictly binary (no partial credit), and zero-match unordered rows are always
  un-paired so §3.3's "one matching value" bar still holds under decoupled alignment;
- `FuzzyMatching` is an OCR-tolerance diagnostic only: edit distance can still pass semantic flips (such as
  polarity, currency, or AM/PM changes in multi-word text), and `align="fuzzy"` prices flat columns at each
  depth rather than fuzzy-matching nested arrays during outer-row pairing;
- `LLMMatching` intentionally gives up determinism, §5.2 field-description blindness (it passes schema
  descriptions to the judge so the rubric can follow them), and P8/P14 optimality under decoupled embedding
  alignment; and
- `matching_exact` reports `false` whenever an aligner prunes candidate edges (via `top_k` or `threshold`) or
  falls back to greedy. P8 (optimality) and P14 (pairing/scoring agreement) apply strictly to default exact
  matching and to coupled integer-weight aligners without candidate pruning.

## 11. Reading a score

**Quote three.** `accuracy` is how much came back, `precision` how much of it can be trusted,
and coverage the share of documents that had a usable answer. A failed document counts in every number
as an empty extraction scored 0: accuracy, precision and recall 0, every gold field unfound. A document
fails only when code says, on purpose, that the system failed (`errors.SystemFailed`: a refusal, a
timeout, an answer with no usable extraction); a bug in an adapter or the scorer stops the run instead,
so coverage never hides one.

**Check four things before comparing providers:** coverage, `matching_exact`,
`skipped_open_maps`, and whether the misses are in §2's second list — a harness gap reads
exactly like a vendor error.

**What the scorer does not decide.** Document shape sets the weights (§7), and schema width
sets how many addresses exist. Both are properties of the benchmark, not of the extractor.

## 12. Comparing vendors that fail differently

An error costs one address if its element pairs and two if it does not, so the same error count
scores differently depending on how it is distributed. Ten wrong values scattered across ten
rows cost ten addresses; concentrated into two rows they can break the pairing and cost far
more. `accuracy` is the only one of the three that sees that concentration, and the cost is a
step rather than a slope: a repeated value — a currency, a fiscal year — can rescue a pairing
that would otherwise fail. Directions are structural; magnitudes are shape-dependent.
