"""Offline tests of the `codex` extraction adapter."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest
from omni_bench_core import errors

from omni_extract_bench import harness
from omni_extract_bench.harness import contract
from omni_extract_bench.harness.providers import _coding_harness
from omni_extract_bench.harness.providers import codex as adapter

TOTAL_SCHEMA = {"type": "object", "properties": {"total": {"type": "number"}}}


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    import pypdf

    w = pypdf.PdfWriter()
    for _ in range(3):
        w.add_blank_page(612, 792)
    path = tmp_path / "doc.pdf"
    with path.open("wb") as f:
        w.write(f)
    return path


def _make_stub_codex(tmp_path: Path, script_body: str) -> Path:
    """Create an executable Python stub standing in for the `codex` CLI."""
    bin_path = tmp_path / "fake-codex"
    bin_path.write_text(f"#!{sys.executable}\n{script_body}\n", encoding="utf-8")
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR)
    return bin_path


def test_codex_direct_openai_default_with_isolated_config_and_token_pricing(
    pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = tmp_path / "capture.json"
    stub = _make_stub_codex(
        tmp_path,
        f"""
import json, os, sys
from pathlib import Path

if sys.argv[1:] == ["--version"]:
    print("codex-cli 0.169.0")
    sys.exit(0)

codex_home = Path(os.environ["CODEX_HOME"])
Path({str(capture)!r}).write_text(json.dumps({{
    "argv": sys.argv[1:],
    "env": dict(os.environ),
    "config_toml": (codex_home / "config.toml").read_text(),
    "files": sorted(p.name for p in Path.cwd().iterdir()),
}}))

Path("output.json").write_text(json.dumps({{"total": 42}}))
print(json.dumps({{"type": "thread.started", "thread_id": "t1"}}))
print(json.dumps({{
    "type": "turn.completed",
    "usage": {{
        "input_tokens": 100_000,
        "cached_input_tokens": 50_000,
        "cache_write_input_tokens": 20_000,
        "output_tokens": 10_000,
        "reasoning_output_tokens": 2_000,
    }},
}}))
""",
    )

    monkeypatch.setattr(adapter, "BINARY", str(stub))
    monkeypatch.setattr(
        _coding_harness,
        "_openrouter_pricing_catalog",
        lambda: {"openai/gpt-6-luna": (0.10 / 1e6, 0.125 / 1e6, 0.01 / 1e6, 0.50 / 1e6)},
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("DATALAB_API_KEY", "dl-secret-must-not-leak")

    sys_adapter = harness.system("codex", {"model": "gpt-6-luna", "effort": "high"})
    assert sys_adapter.missing_keys() == []
    call = sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)

    seen = json.loads(capture.read_text())
    assert seen["files"] == ["document.pdf", "schema.json"]
    assert "DATALAB_API_KEY" not in seen["env"]
    assert "OPENROUTER_API_KEY" not in seen["env"]
    assert seen["env"]["OPENAI_API_KEY"] == "sk-openai-test-key"

    toml = seen["config_toml"]
    assert 'web_search = "disabled"' in toml
    assert 'model_reasoning_effort = "high"' in toml
    assert "model_provider" not in toml

    argv = seen["argv"]
    assert argv[0] == "exec" and "--ephemeral" in argv and "--skip-git-repo-check" in argv and "--ignore-rules" in argv
    assert "--json" in argv and argv[argv.index("--model") + 1] == "gpt-6-luna"

    assert call.cost.usd == 0.011
    assert call.cost.source == "openrouter list prices"
    assert call.cost.tokens_in == 100_000 and call.cost.tokens_out == 10_000
    assert call.raw["cli_version"] == "codex-cli 0.169.0"
    assert call.raw["output_source"] == "output.json"
    assert call.raw["num_turns"] == 1
    assert sys_adapter.read(call.raw, None) == {"total": 42}


def test_codex_openrouter_base_url_writes_provider_block_and_uses_openrouter_key(
    pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = tmp_path / "capture.json"
    stub = _make_stub_codex(
        tmp_path,
        f"""
import json, os, sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    sys.exit(0)
codex_home = Path(os.environ["CODEX_HOME"])
Path({str(capture)!r}).write_text(json.dumps({{
    "env": dict(os.environ),
    "config_toml": (codex_home / "config.toml").read_text(),
}}))
Path("output.json").write_text(json.dumps({{"total": 5}}))
print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 10, "output_tokens": 5}}}}))
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(stub))
    monkeypatch.setattr(_coding_harness, "_openrouter_pricing_catalog", lambda: {})
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    sys_adapter = harness.system(
        "codex",
        {"model": "openai/gpt-6-luna", "base_url": "https://openrouter.ai/api/v1"},
    )
    assert sys_adapter.missing_keys() == ["OPENROUTER_API_KEY"]

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    assert sys_adapter.missing_keys() == []
    sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)
    seen = json.loads(capture.read_text())
    assert seen["env"]["OPENROUTER_API_KEY"] == "sk-or-test-key"
    assert 'model_provider = "openrouter"' in seen["config_toml"]
    assert 'base_url = "https://openrouter.ai/api/v1"' in seen["config_toml"]
    assert 'env_key = "OPENROUTER_API_KEY"' in seen["config_toml"]


def test_last_message_fallback_and_account_error_stop(pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setattr(_coding_harness, "_openrouter_pricing_catalog", lambda: {})

    fallback = _make_stub_codex(
        tmp_path,
        """
import json, sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    sys.exit(0)
out_path = Path(sys.argv[sys.argv.index("-o") + 1])
out_path.write_text('```json\\n{"total": 9}\\n```')
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}))
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(fallback))
    sys_adapter = adapter.Codex(model="gpt-6-luna")
    call = sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)
    assert call.raw["output_source"] == "last_message.txt"
    assert call.cost.source == "codex tokens (unpriced)"
    assert sys_adapter.read(call.raw, None) == {"total": 9}

    empty_acct = _make_stub_codex(
        tmp_path,
        """
import json, sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    sys.exit(0)
Path("output.json").write_text('{"total": null}')
print(json.dumps({"type": "turn.failed", "error": {"message": "API error 402 Insufficient credits"}}))
sys.exit(1)
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(empty_acct))
    with pytest.raises(RuntimeError, match="account/auth error"):
        sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)

    plan_401k = _make_stub_codex(
        tmp_path,
        """
import json, sys
if sys.argv[1:] == ["--version"]:
    sys.exit(0)
print(json.dumps({"type": "turn.failed", "error": {"message": "Could not parse the 401(k) table"}}))
sys.exit(1)
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(plan_401k))
    with pytest.raises(errors.SystemFailed, match=r"no output\.json"):
        sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)


def test_timeout_missing_binary_bad_output_and_validation(pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setattr(_coding_harness, "_openrouter_pricing_catalog", lambda: {})

    monkeypatch.setattr(adapter, "BINARY", str(tmp_path / "does-not-exist"))
    with pytest.raises(FileNotFoundError, match="not found on PATH"):
        adapter.Codex(model="gpt-6-luna").extract(pdf, TOTAL_SCHEMA, timeout=10.0)

    sleeper = _make_stub_codex(tmp_path, "import sys, time\nif sys.argv[1:] == ['--version']: sys.exit(0)\ntime.sleep(30)\n")
    monkeypatch.setattr(adapter, "BINARY", str(sleeper))
    with pytest.raises(errors.SystemTimeout, match="did not finish"):
        adapter.Codex(model="gpt-6-luna").extract(pdf, TOTAL_SCHEMA, timeout=1.0)

    bad_json = _make_stub_codex(
        tmp_path,
        "import sys\nfrom pathlib import Path\nif sys.argv[1:] == ['--version']: sys.exit(0)\nPath('output.json').write_text('not json')\n",
    )
    monkeypatch.setattr(adapter, "BINARY", str(bad_json))
    sys_adapter = adapter.Codex(model="gpt-6-luna")
    call = sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=10.0)
    with pytest.raises(errors.SystemFailed, match="codex output"):
        sys_adapter.read(call.raw, None)

    with pytest.raises(ValueError, match="effort"):
        adapter.Codex(model="gpt-6-luna", effort="turbo")


def test_codex_citations_appends_prompt_and_records_citation_stats(
    pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = tmp_path / "capture.json"
    stub = _make_stub_codex(
        tmp_path,
        f"""
import json, sys
from pathlib import Path

if sys.argv[1:] == ["--version"]:
    sys.exit(0)
Path({str(capture)!r}).write_text(json.dumps({{"prompt": sys.argv[-1]}}))
Path("output.json").write_text(json.dumps({{
    "total": 42,
    "total_citations": {{"page": 1, "bbox": [100, 200, 250, 230]}},
    "bad": "x",
    "bad_citations": {{"page": 99, "bbox": [10, 10, 20, 20]}},
}}))
print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 100, "output_tokens": 20}}}}))
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(stub))
    monkeypatch.setattr(_coding_harness, "_openrouter_pricing_catalog", lambda: {})
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")

    sys_adapter = adapter.Codex(model="gpt-6-luna", citations=True)
    call = sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)
    sent_prompt = json.loads(capture.read_text())["prompt"]
    assert "## Citations" in sent_prompt and "pdftotext -bbox" in sent_prompt
    assert call.raw["citation_stats"] == {
        "fields_requiring_citation": 2,
        "cited_fields": 1,
        "missing_fields": 0,
        "valid_boxes": 1,
        "invalid_boxes": 1,
        "full_page_boxes": 0,
    }
    q = contract.Question(pdf, {"type": "object", "properties": {"total": {"type": "number"}, "regulatory_citations": {"type": "string"}}})
    stripped = sys_adapter.read(
        {"output_text": json.dumps({
            "total": 42,
            "total_citations": {"page": 1, "bbox": [100, 200, 250, 230]},
            "orphan_citations": {"page": 1, "bbox": [10, 20, 30, 40]},
            "regulatory_citations": "17 CFR 240",
        })},
        q,
    )
    assert stripped == {"total": 42, "regulatory_citations": "17 CFR 240"}
    with pytest.raises(ValueError, match="citations"):
        adapter.Codex(model="gpt-6-luna", citations="yes")  # type: ignore[arg-type]
