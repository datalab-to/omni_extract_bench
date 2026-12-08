# Changelog

## 1.5.2 - 2026-12-08

Changed:

- Field-matching scoring is ~30% faster: sibling arrays at the same depth are aligned in one pass
  and object rows are counted directly from aligned leaf addresses. Every score and per-address
  verdict is unchanged.
- Updated `README.md` (and PyPI project page) with the OmniExtractBench v1.1 and
  ExtractBenchPro-Flat results tables, custom-dataset usage, and `docs/API.md` updates.

## 1.5.1 - 2026-12-07

New:

- `claude-code` and `codex` adapters run Claude Code and Codex headlessly on each document, through
  OpenRouter or a direct API key.
- `datalab`: `skip_cache` asks Datalab for a fresh answer instead of the one it stored for an earlier
  run on the same account; `citation_granularity` (`block` or `phrase`) sets how fine citations are.
- `llamaextract`: LlamaExtract v2 options (`tier`, `effort`, `version`, `parse_tier`, citations,
  confidence scores) and per-job credit tracking.
- `extend`: `base_processor`, `citations`, `parse_engine` and related options. Descriptions and enums
  on array items are kept.

Changed:

- `oeb init <system>` defaults for `extend`, `reducto`, `llamaextract`, `claude-code` and `codex`
  match the published citations-enabled benchmark runs.
- `reducto` uses Extract v4 and Deep Extract v3 or v4 (`deep_extract` is on by default; the removed
  `v2` model is gone), parses with `r-1`, uses citations v2 and reports per-page billing.
- An Extend run that is out of credits fails with HTTP 402.

## 1.5.0 - 2026-11-04

New:

- The manifest describes each document with seven columns computed without a model: `pages`,
  `scanned`, `gold_chars`, `table_rows`, `num_values`, `num_null` and `max_depth`. Use them to
  slice results by document type.

## 1.4.0 - 2026-11-02

Changed:

- Requires omni-bench-core 0.14. The summary no longer has `answered`; every row's numbers and
  status are in `scores.jsonl`, for any slice. Headlines and every other number are unchanged.

## 1.3.0 - 2026-11-02

Changed:

- Requires omni-bench-core 0.13. Each summary gains `answered`, the summary of the answered rows
  alone, for diagnosing a system rather than ranking it. Headlines are unchanged.

## 1.2.0 - 2026-10-29

Changed:

- Requires omni-bench-core 0.12. Precision, recall, the error rates and `per_suite` now count failed
  documents too; before, they described only the scored ones. The headline is unchanged: mean
  accuracy, with a failed document counting 0.

## 1.1.0 - 2026-10-29

Changed:

- Requires omni-bench-core 0.11.
- Each verdict carries its `doc_id` and suite.

## 1.0.0 - 2026-10-26

Breaking:

- omni-extract-bench and omni-parse-bench now share one layout: the same modules, names and rules.
  Modules are renamed and regrouped (`data`, `scorers.field_matching`, `errors`, `benchmark`,
  `harness`); `docs/API.md` lists the full surface.
- `headline` is the mean accuracy over every document, with a failed or missing document counting
  0, so a system can't rank higher by failing on hard documents.
- `score()` takes `gold` instead of `gt`, and a verdict's `verdict` field is now `result`.
- Every existing run is graded again once (no provider is called).

New:

- Adapters are discovered as plugins under the `omni_extract_bench.adapters` entry point.
- `score()` takes an `absent` argument to handle nulls your own way, and `order_matters` accepts a
  bool.

Fixed:

- An edge case was labeled `invented_field` instead of `fabricated` (scores are unchanged).

## 1.0.0rc1 - 2026-10-16

- Release candidate for 1.0.0.

## 0.1.7 - 2026-09-23

- Documentation and code comments.

## 0.1.6 - 2026-09-23

- Takes a manifest path instead of `--repo`, so one repository can hold several manifests.

## 0.1.5 - 2026-09-22

- Simpler schema and prediction code, clearer errors for custom datasets, and an update for
  LlamaExtract API changes.

## 0.1.4 - 2026-09-21

- Datasets are stored in the Hugging Face cache by default.

## 0.1.3 - 2026-09-21

- The benchmark is built on two functions, `score()` and `predict()`, and runs with one command,
  `oeb benchmark`.

## 0.1.2 - 2026-09-16

- `oeb predict` accepts all of its flags again.

## 0.1.1 - 2026-09-16

- Installation and README fixes.

## 0.1.0 - 2026-09-16

- First release: the public scorer and the harness that produced the published predictions.
