"""Offline tests of the `claude-code` extraction adapter."""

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
from omni_extract_bench.harness.providers import claude_code as adapter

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


def _make_stub_claude(tmp_path: Path, script_body: str) -> Path:
    """Create an executable Python stub standing in for the `claude` CLI."""
    bin_path = tmp_path / "fake-claude"
    bin_path.write_text(f"#!{sys.executable}\n{script_body}\n", encoding="utf-8")
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR)
    return bin_path


def test_claude_code_direct_anthropic_default_with_env_isolation_and_envelope_cost(
    pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = tmp_path / "capture.json"
    stub = _make_stub_claude(
        tmp_path,
        f"""
import json, os, sys
from pathlib import Path

if sys.argv[1:] == ["--version"]:
    print("2.1.331 (Claude Code)")
    sys.exit(0)

Path({str(capture)!r}).write_text(json.dumps({{
    "argv": sys.argv[1:],
    "env": dict(os.environ),
    "files": sorted(p.name for p in Path.cwd().iterdir()),
}}))

Path("output.json").write_text(json.dumps({{"total": 42}}))
print(json.dumps({{
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "num_turns": 2,
    "total_cost_usd": 0.042,
    "usage": {{
        "input_tokens": 200,
        "cache_creation_input_tokens": 50,
        "cache_read_input_tokens": 100,
        "output_tokens": 80,
    }},
    "result": "done",
}}))
""",
    )

    monkeypatch.setattr(adapter, "BINARY", str(stub))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("DATALAB_API_KEY", "dl-secret-must-not-leak")

    sys_adapter = harness.system(
        "claude-code",
        {
            "model": "claude-sonnet-5-5",
            "effort": "high",
            "budget_per_page_usd": 0.0225,
            "budget_min_pages": 5,
            "max_budget_usd": 15.0,
        },
    )
    assert sys_adapter.missing_keys() == []
    call = sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)

    seen = json.loads(capture.read_text())
    assert seen["files"] == ["document.pdf", "schema.json"]
    assert "DATALAB_API_KEY" not in seen["env"]
    assert "ANTHROPIC_BASE_URL" not in seen["env"]
    assert "ANTHROPIC_AUTH_TOKEN" not in seen["env"]
    assert seen["env"]["ANTHROPIC_API_KEY"] == "sk-ant-test-key"
    assert seen["env"]["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "claude-sonnet-5-5"
    assert seen["env"]["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "claude-sonnet-5-5"
    assert seen["env"]["CLAUDE_CODE_SUBAGENT_MODEL"] == "claude-sonnet-5-5"

    argv = seen["argv"]
    assert "--bare" in argv and "--no-session-persistence" in argv and "--strict-mcp-config" in argv
    assert "--disable-slash-commands" in argv
    assert argv[argv.index("--effort") + 1] == "high"
    assert argv[argv.index("--max-budget-usd") + 1] == "0.1125"
    assert argv[argv.index("--tools") + 1] == adapter.DEFAULT_TOOLS
    assert "WebFetch" not in argv[argv.index("--tools") + 1] and "WebSearch" not in argv[argv.index("--tools") + 1]

    assert call.cost.usd == 0.042
    assert call.cost.source == "claude-code total_cost_usd"
    assert call.cost.tokens_in == 350 and call.cost.tokens_out == 80
    assert call.raw["cli_version"] == "2.1.331 (Claude Code)"
    assert call.raw["output_source"] == "output.json"
    assert call.raw["num_turns"] == 2
    assert sys_adapter.read(call.raw, None) == {"total": 42}


def test_claude_code_openrouter_base_url_uses_openrouter_key(
    pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = tmp_path / "capture.json"
    stub = _make_stub_claude(
        tmp_path,
        f"""
import json, os, sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    sys.exit(0)
Path({str(capture)!r}).write_text(json.dumps({{"env": dict(os.environ)}}))
Path("output.json").write_text(json.dumps({{"total": 5}}))
print(json.dumps({{"type": "result", "is_error": False, "total_cost_usd": 0.01}}))
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(stub))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    sys_adapter = harness.system(
        "claude-code",
        {"model": "anthropic/claude-sonnet-5.5", "base_url": "https://openrouter.ai/api"},
    )
    assert sys_adapter.missing_keys() == ["OPENROUTER_API_KEY"]

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    assert sys_adapter.missing_keys() == []
    sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)
    seen = json.loads(capture.read_text())["env"]
    assert seen["ANTHROPIC_BASE_URL"] == "https://openrouter.ai/api"
    assert seen["ANTHROPIC_AUTH_TOKEN"] == "sk-or-test-key"
    assert seen["ANTHROPIC_API_KEY"] == ""
    assert "OPENROUTER_API_KEY" not in seen


def test_envelope_fallback_and_account_error_stop(pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    fallback = _make_stub_claude(
        tmp_path,
        """
import json, sys
if sys.argv[1:] == ["--version"]:
    sys.exit(0)
print(json.dumps({"type": "result", "is_error": False, "total_cost_usd": 0.01, "result": "```json\\n{\\"total\\": 7}\\n```"}))
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(fallback))
    sys_adapter = adapter.ClaudeCode(model="claude-sonnet-5-5")
    call = sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)
    assert call.raw["output_source"] == "envelope.result"
    assert sys_adapter.read(call.raw, None) == {"total": 7}

    empty_acct = _make_stub_claude(
        tmp_path,
        """
import json, sys
from pathlib import Path
if sys.argv[1:] == ["--version"]:
    sys.exit(0)
Path("output.json").write_text('{"total": null}')
print(json.dumps({"type": "result", "is_error": True, "result": "API Error: 402 Insufficient credits"}))
sys.exit(1)
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(empty_acct))
    with pytest.raises(RuntimeError, match="account/auth error"):
        sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)

    plan_401k = _make_stub_claude(
        tmp_path,
        """
import json, sys
if sys.argv[1:] == ["--version"]:
    sys.exit(0)
print(json.dumps({"type": "result", "is_error": True, "result": "Could not parse the 401(k) table on page 4"}))
sys.exit(1)
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(plan_401k))
    with pytest.raises(errors.SystemFailed, match=r"no output\.json"):
        sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)


def test_timeout_missing_binary_bad_output_and_validation(pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    monkeypatch.setattr(adapter, "BINARY", str(tmp_path / "does-not-exist"))
    with pytest.raises(FileNotFoundError, match="not found on PATH"):
        adapter.ClaudeCode(model="claude-sonnet-5-5").extract(pdf, TOTAL_SCHEMA, timeout=10.0)

    sleeper = _make_stub_claude(tmp_path, "import sys, time\nif sys.argv[1:] == ['--version']: sys.exit(0)\ntime.sleep(30)\n")
    monkeypatch.setattr(adapter, "BINARY", str(sleeper))
    with pytest.raises(errors.SystemTimeout, match="did not finish"):
        adapter.ClaudeCode(model="claude-sonnet-5-5").extract(pdf, TOTAL_SCHEMA, timeout=1.0)

    silent = _make_stub_claude(tmp_path, "import sys\nsys.exit(1)\n")
    monkeypatch.setattr(adapter, "BINARY", str(silent))
    with pytest.raises(errors.SystemFailed, match=r"no output\.json"):
        adapter.ClaudeCode(model="claude-sonnet-5-5").extract(pdf, TOTAL_SCHEMA, timeout=10.0)

    bad_json = _make_stub_claude(
        tmp_path,
        "import sys\nfrom pathlib import Path\nif sys.argv[1:] == ['--version']: sys.exit(0)\nPath('output.json').write_text('not json')\n",
    )
    monkeypatch.setattr(adapter, "BINARY", str(bad_json))
    sys_adapter = adapter.ClaudeCode(model="claude-sonnet-5-5")
    call = sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=10.0)
    with pytest.raises(errors.SystemFailed, match="claude-code output"):
        sys_adapter.read(call.raw, None)

    assert _coding_harness.budget_for_pages(3, budget_per_page_usd=0.0075, budget_min_pages=5, max_budget_usd=0.0) == 0.0375
    assert _coding_harness.budget_for_pages(100, budget_per_page_usd=0.0225, budget_min_pages=5, max_budget_usd=0.0) == 2.25
    assert _coding_harness.budget_for_pages(100, budget_per_page_usd=0.0225, budget_min_pages=5, max_budget_usd=1.0) == 1.0
    assert _coding_harness.budget_for_pages(10, budget_per_page_usd=0.0, budget_min_pages=5, max_budget_usd=15.0) == 15.0

    with pytest.raises(ValueError, match="effort"):
        adapter.ClaudeCode(model="claude-sonnet-5-5", effort="turbo")
    with pytest.raises(ValueError, match="budget_min_pages"):
        adapter.ClaudeCode(model="claude-sonnet-5-5", budget_per_page_usd=0.0, budget_min_pages=10)


def test_claude_code_citations_appends_prompt_and_records_citation_stats(
    pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = tmp_path / "capture.json"
    stub = _make_stub_claude(
        tmp_path,
        f"""
import json, sys
from pathlib import Path

if sys.argv[1:] == ["--version"]:
    sys.exit(0)
Path({str(capture)!r}).write_text(json.dumps({{"prompt": sys.argv[sys.argv.index("-p") + 1]}}))
Path("output.json").write_text(json.dumps({{
    "total": 42,
    "total_citations": {{"page": 1, "bbox": [100, 200, 250, 230]}},
    "items": [{{"name": "a"}}],
    "items_citations": [{{"page": 2, "bbox": [0, 0, 1000, 1000]}}],
    "note": "missing citation",
}}))
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": 0.02}}))
""",
    )
    monkeypatch.setattr(adapter, "BINARY", str(stub))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    sys_adapter = adapter.ClaudeCode(model="claude-sonnet-5-5", citations=True)
    call = sys_adapter.extract(pdf, TOTAL_SCHEMA, timeout=60.0)
    sent_prompt = json.loads(capture.read_text())["prompt"]
    assert "## Citations" in sent_prompt and "pdftotext -bbox" in sent_prompt
    assert call.raw["citation_stats"] == {
        "fields_requiring_citation": 3,
        "cited_fields": 2,
        "missing_fields": 1,
        "valid_boxes": 2,
        "invalid_boxes": 0,
        "full_page_boxes": 1,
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
        adapter.ClaudeCode(model="claude-sonnet-5-5", citations="yes")  # type: ignore[arg-type]
