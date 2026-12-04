"""Claude Code: Anthropic's `claude` CLI running headlessly on a PDF in an isolated workspace.
Talks directly to Anthropic by default (`ANTHROPIC_API_KEY`), or to an Anthropic-compatible endpoint
such as OpenRouter when `base_url` is set (`OPENROUTER_API_KEY` or `ANTHROPIC_API_KEY`).

    oeb init claude-code > claude-code.yaml
    oeb run --config claude-code.yaml
    oeb run --config claude-code.yaml --set system.claude-code.base_url=https://openrouter.ai/api \\
        --set system.claude-code.model=anthropic/claude-sonnet-5.5"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, ClassVar

from omni_bench_core import adapter, errors

from .. import contract
from . import _coding_harness

BINARY = "claude"
DEFAULT_MODEL = "claude-sonnet-5-5"
EFFORTS = ("", "low", "medium", "high", "max")
DEFAULT_TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
DEFAULT_PROMPT = (
    "Extract structured data from `document.pdf` according to the JSON Schema in `schema.json` in the current working "
    "directory.\n"
    "Write the final extracted JSON object to `output.json` in the current working directory.\n"
    "Use `null` for fields not present in the document. For array fields with no items in the document, use `[]`.\n"
    "You may use Bash, Python (`pypdf`, `pypdfium2`, `PIL`, `pdftoppm`, `pdftotext`, `pdfinfo`, `tesseract`), and "
    "`Read` (including on rendered page images) to inspect the document.\n"
    "Before finishing, verify with Python that `output.json` is valid JSON matching `schema.json`."
)


def _parse_envelope(stdout: str) -> dict[str, Any] | None:
    """Parse Claude Code's `--output-format json` stdout into a dict, or None when stdout is not a JSON object."""
    text = stdout.strip()
    if not text:
        return None
    try:
        with adapter.reading("claude-code stdout"):
            parsed = json.loads(text)
    except errors.SystemFailed:
        return None
    return parsed if isinstance(parsed, dict) else None


def _finite_usd(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return round(val, 6) if math.isfinite(val) and val >= 0 else None


def _int_or_zero(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _cost_from_envelope(envelope: dict[str, Any] | None) -> adapter.Cost:
    """Cost and token counts from Claude Code's `--output-format json` envelope."""
    if not isinstance(envelope, dict):
        return adapter.Cost(usd=0.0, source="claude-code total_cost_usd")
    usage = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
    tokens_in = (
        _int_or_zero(usage.get("input_tokens"))
        + _int_or_zero(usage.get("cache_creation_input_tokens"))
        + _int_or_zero(usage.get("cache_read_input_tokens"))
    )
    tokens_out = _int_or_zero(usage.get("output_tokens"))
    usd = _finite_usd(envelope.get("total_cost_usd"))
    return adapter.Cost(
        usd=usd if usd is not None else 0.0,
        tokens_in=tokens_in or None,
        tokens_out=tokens_out or None,
        source="claude-code total_cost_usd",
    )


def _resolve_auth(base_url: str) -> dict[str, str]:
    """Build auth env vars for `claude -p`: direct Anthropic when `base_url` is empty, else `ANTHROPIC_BASE_URL`
    with `OPENROUTER_API_KEY` (as `ANTHROPIC_AUTH_TOKEN`) or `ANTHROPIC_API_KEY`."""
    if not base_url:
        return {"ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"]}
    is_openrouter = "openrouter.ai" in base_url.lower()
    if is_openrouter:
        if key := os.environ.get("OPENROUTER_API_KEY"):
            return {"ANTHROPIC_BASE_URL": base_url, "ANTHROPIC_AUTH_TOKEN": key, "ANTHROPIC_API_KEY": ""}
        if key := os.environ.get("ANTHROPIC_API_KEY"):
            return {"ANTHROPIC_BASE_URL": base_url, "ANTHROPIC_AUTH_TOKEN": key, "ANTHROPIC_API_KEY": ""}
        raise KeyError("OPENROUTER_API_KEY")
    if key := os.environ.get("ANTHROPIC_API_KEY"):
        return {"ANTHROPIC_BASE_URL": base_url, "ANTHROPIC_API_KEY": key}
    if key := os.environ.get("OPENROUTER_API_KEY"):
        return {"ANTHROPIC_BASE_URL": base_url, "ANTHROPIC_AUTH_TOKEN": key, "ANTHROPIC_API_KEY": ""}
    raise KeyError("ANTHROPIC_API_KEY")


@dataclasses.dataclass(frozen=True)
class ClaudeCode(contract.Extractor):
    """Claude Code (`claude -p`) extracting fields from a PDF in an isolated temporary workspace."""

    name: ClassVar[str] = "claude-code"
    keys: ClassVar[tuple[str, ...]] = ("ANTHROPIC_API_KEY",)
    workers: ClassVar[int] = 16

    model: str = dataclasses.field(
        default=DEFAULT_MODEL,
        metadata={"help": "model id (e.g. claude-sonnet-5-5 directly, or anthropic/claude-sonnet-5.5 via OpenRouter)"},
    )
    base_url: str = dataclasses.field(
        default="",
        metadata={"help": "empty for direct Anthropic API; or an Anthropic-compatible endpoint such as https://openrouter.ai/api"},
    )
    effort: str = dataclasses.field(
        default="",
        metadata={"choices": list(EFFORTS), "help": 'Claude Code `--effort` level: "" (CLI default), low, medium, high or max'},
    )
    budget_per_page_usd: float = dataclasses.field(
        default=0.0,
        metadata={"help": "0: no per-page cap; else USD per page with budget_min_pages floor"},
    )
    budget_min_pages: int = dataclasses.field(
        default=5,
        metadata={"help": "minimum billable page count for budget_per_page_usd"},
    )
    max_budget_usd: float = dataclasses.field(
        default=0.0,
        metadata={"help": "0: no flat cap; else maximum USD per document (tighter cap wins if budget_per_page_usd is also set)"},
    )
    tools: str = dataclasses.field(
        default=DEFAULT_TOOLS,
        metadata={"help": "Claude Code `--tools` allowlist (WebFetch and WebSearch excluded by default)"},
    )
    citations: bool = dataclasses.field(
        default=False,
        metadata={"help": "require tight page/bbox `<field>_citations` alongside extracted values"},
    )
    prompt: str = dataclasses.field(
        default=DEFAULT_PROMPT,
        metadata={"help": "prompt sent to `claude -p` instructing it to read document.pdf and schema.json and write output.json"},
    )

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError(f"model is a non-empty model id; not {self.model!r}.")
        if not isinstance(self.base_url, str):
            raise ValueError(f"base_url is a string; not {type(self.base_url).__name__}.")
        if self.effort not in EFFORTS:
            raise ValueError(f'effort is "" or one of low, medium, high, max; not {self.effort!r}.')
        _coding_harness.validate_budget_options(self.budget_per_page_usd, self.budget_min_pages, self.max_budget_usd)
        if not isinstance(self.tools, str):
            raise ValueError(f"tools is a string for `--tools`; not {type(self.tools).__name__}.")
        if type(self.citations) is not bool:
            raise ValueError(f"citations is a boolean; not {self.citations!r}.")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

    def missing_keys(self) -> list[str]:
        """Direct Anthropic requires ANTHROPIC_API_KEY; custom `base_url` accepts OPENROUTER_API_KEY or ANTHROPIC_API_KEY."""
        if not self.base_url:
            return [] if os.environ.get("ANTHROPIC_API_KEY") else ["ANTHROPIC_API_KEY"]
        if os.environ.get("OPENROUTER_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"):
            return []
        return ["OPENROUTER_API_KEY"] if "openrouter.ai" in self.base_url.lower() else ["ANTHROPIC_API_KEY"]

    def extract(self, pdf: Path, schema: dict, *, timeout: float) -> adapter.Call:
        if shutil.which(BINARY) is None:
            raise FileNotFoundError(f"{BINARY!r} CLI not found on PATH; install `@anthropic-ai/claude-code`.")

        clock = adapter.Budget(timeout)
        auth_env = _resolve_auth(self.base_url.rstrip("/"))
        version = _coding_harness.cli_version(BINARY)

        with tempfile.TemporaryDirectory(prefix="oeb-claude-code-", ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            try:
                work, home, num_pages = _coding_harness.prepare_workspace(
                    pdf,
                    schema,
                    root,
                    need_pages=self.budget_per_page_usd > 0,
                )
            except ValueError as exc:
                raise errors.SystemFailed(str(exc)) from None

            doc_budget = _coding_harness.budget_for_pages(
                num_pages,
                budget_per_page_usd=self.budget_per_page_usd,
                budget_min_pages=self.budget_min_pages,
                max_budget_usd=self.max_budget_usd,
            )

            cmd = [
                BINARY,
                "-p",
                _coding_harness.effective_prompt(self.prompt, citations=self.citations),
                "--model",
                self.model,
                "--output-format",
                "json",
                "--permission-mode",
                "bypassPermissions",
                "--no-session-persistence",
                "--bare",
                "--setting-sources",
                "",
                "--strict-mcp-config",
                "--disable-slash-commands",
                "--tools",
                self.tools,
            ]
            if self.effort:
                cmd.extend(["--effort", self.effort])
            if doc_budget > 0:
                cmd.extend(["--max-budget-usd", f"{doc_budget:.4f}"])

            # Pin every Claude Code model tier to `self.model` so helper/subagent calls never send unmapped IDs.
            extra_env = {
                **auth_env,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": self.model,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": self.model,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": self.model,
                "CLAUDE_CODE_SUBAGENT_MODEL": self.model,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "DISABLE_TELEMETRY": "1",
                "DISABLE_ERROR_REPORTING": "1",
                "DISABLE_AUTOUPDATER": "1",
            }
            result = _coding_harness.run_cli(
                cmd,
                root=root,
                work=work,
                home=home,
                extra_env=extra_env,
                timeout=clock.remaining(),
            )

            envelope = _parse_envelope(result.stdout)
            cost = _cost_from_envelope(envelope)

            if result.timed_out:
                raise errors.SystemTimeout(f"claude-code did not finish within {timeout:.0f} s", cost=cost)

            errored = result.exit_code != 0 or (isinstance(envelope, dict) and bool(envelope.get("is_error")))
            err_detail = (
                (str(envelope.get("result") or "") if isinstance(envelope, dict) and envelope.get("is_error") else "")
                or (envelope.get("subtype") if isinstance(envelope, dict) else "")
                or result.stderr.strip()[-400:]
                or result.stdout.strip()[-400:]
                or f"exit {result.exit_code}"
            )
            if errored and _coding_harness.is_account_error(f"{err_detail}\n{result.stderr[-400:]}"):
                raise RuntimeError(f"claude-code API account/auth error (stopping run): {err_detail}")

            output_file = work / "output.json"
            output_text: str | None = None
            output_source: str | None = None
            if output_file.is_file():
                output_text = output_file.read_text(encoding="utf-8", errors="replace")
                output_source = "output.json"
            elif (
                isinstance(envelope, dict)
                and not envelope.get("is_error")
                and isinstance(res := envelope.get("result"), str)
                and res.strip()
            ):
                output_text = res
                output_source = "envelope.result"

            if output_text is None:
                raise errors.SystemFailed(
                    f"claude-code produced no output.json (exit={result.exit_code}): {err_detail}",
                    cost=cost,
                )

            usage = envelope.get("usage") if isinstance(envelope, dict) and isinstance(envelope.get("usage"), dict) else {}
            raw: dict[str, Any] = {
                "output_text": output_text,
                "output_source": output_source,
                "cli_version": version,
                "pages": num_pages,
                "budget_usd": doc_budget,
                "budget_exceeded": isinstance(envelope, dict) and envelope.get("subtype") == "error_max_budget_usd",
                "exit_code": result.exit_code,
                "duration_s": result.duration_s,
                "num_turns": envelope.get("num_turns") if isinstance(envelope, dict) else None,
                "subtype": envelope.get("subtype") if isinstance(envelope, dict) else None,
                "is_error": envelope.get("is_error") if isinstance(envelope, dict) else None,
                "usage": {
                    "input_tokens": _int_or_zero(usage.get("input_tokens")),
                    "cache_creation_input_tokens": _int_or_zero(usage.get("cache_creation_input_tokens")),
                    "cache_read_input_tokens": _int_or_zero(usage.get("cache_read_input_tokens")),
                    "output_tokens": _int_or_zero(usage.get("output_tokens")),
                },
                "stderr_tail": result.stderr[-2000:] if result.stderr else "",
            }
            if self.citations:
                try:
                    raw["citation_stats"] = _coding_harness.citation_stats(
                        _coding_harness.parse_json_object(output_text),
                        pages=num_pages,
                    )
                except (ValueError, errors.SystemFailed):
                    raw["citation_stats"] = None
            return adapter.Call(raw=raw, cost=cost)

    def read(self, raw: Any, q: contract.Question) -> dict:
        """The extracted JSON object written to `output.json` (or returned in Claude Code's final result)."""
        with adapter.reading("claude-code output"):
            text = raw["output_text"]
            if not isinstance(text, str):
                raise ValueError(f"expected JSON text, got {type(text).__name__}")
            got = _coding_harness.parse_json_object(text)
            if self.citations:
                schema = q.schema if q is not None else None
                got = _coding_harness.strip_citation_sidecars(got, schema)
        return contract.extraction(got)
