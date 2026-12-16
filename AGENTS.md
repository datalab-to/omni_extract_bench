# omni-extract-bench

A benchmark for document-extraction systems: a deterministic field-matching scorer, the datasets on
Hugging Face, and adapters for the systems it runs. It is a task package on
[omni-bench-core](https://github.com/datalab-to/omni-bench-core), which runs the predict-and-grade
loop; [omni-parse-bench](https://github.com/datalab-to/omni_parse_bench) is its sibling for
document parsing. Published to PyPI as `omni-extract-bench`, with the `oeb` command. User
documentation: the README and `docs/API.md`.

## Layout

| Path | What it is |
| --- | --- |
| `omni_extract_bench/` | The task, the rows, the stats and the `oeb` CLI (`cli.py`) |
| `omni_extract_bench/scorers/field_matching/` | The scorer: leaf value accuracy with optimal row matching |
| `omni_extract_bench/harness/` | The system adapters that produce predictions (`providers/`) |
| `tests/` | The scorer's properties, the metric spec's claims, the adapters and the CLI flow |
| `docs/` | `API.md` (every public function and command) and `METRIC_SPEC.md` (the definition of the score) |
| `data/` | Two small examples, for scoring and for predicting one document; `data/README.md` describes them |
| `assets/` | The README's animations |

## Setup and checks

```bash
uv venv --python 3.12 && . .venv/bin/activate
uv pip install --no-sources -e ".[benchmark]" --group test
pytest -n auto
```

This is what CI runs on every PR (`test.yml`), on Python 3.12, 3.13 and 3.14. `--no-sources`
installs omni-bench-core from PyPI, as CI does. The tests need no API keys. Running a system end to
end (`oeb run`) needs its API key, and downloading a dataset needs the `benchmark` extra.

## Rules

- Follow the [org guide](https://github.com/datalab-to/.github/blob/main/CONTRIBUTING.md). Write PR
  descriptions with the headings in the PR template.
- Title PRs as Conventional Commits, `<type>(<scope>): <description>`; the guide lists the types.
  Add a scope naming the part of the repo you changed, usually a package or top-level folder
  (`fix(cli): ...`); leave it out only when no single part fits. PRs are squash-merged, so the
  title becomes the commit message.
- Keep each PR to one change. Match the patterns and tests near the code you change, and don't
  reformat unrelated files.
- Run the smallest relevant checks first, and say in the PR which checks you didn't run and why.
- Don't bump the version or edit `CHANGELOG.md` unless a maintainer asks: merging a version bump
  publishes to PyPI. When asked, load the `release` skill.
- `docs/METRIC_SPEC.md` defines the score: anything the scorer does that isn't in it is a bug. When
  you change how a score is computed, update the spec and the test that enforces it.
- When you change a CLI flag, Python API or output format, update `docs/API.md` and the README to
  match.
- Don't commit API keys, the benchmark corpus, or documents you don't have the rights to share.

## Skills

Skills live in `.agents/skills/`; `.claude/skills` is a link to the same folder.

- `release`: bump the version and write the changelog section.
