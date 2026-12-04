"""Codex: OpenAI's `codex exec` CLI running headlessly on a PDF in an isolated workspace.
Talks directly to OpenAI by default (`OPENAI_API_KEY`), or to an OpenAI-compatible endpoint
such as OpenRouter when `base_url` is set (`OPENROUTER_API_KEY` or `OPENAI_API_KEY`).

    oeb init codex > codex.yaml
    oeb run --config codex.yaml
    oeb run --config codex.yaml --set system.codex.base_url=https://openrouter.ai/api/v1 \\
        --set system.codex.model=openai/gpt-6-luna"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, ClassVar

from omni_bench_core import adapter, errors

from .. import contract
from . import _coding_harness

BINARY = "codex"
DEFAULT_MODEL = "gpt-6-luna"
EFFORTS = ("", "low", "medium", "high", "xhigh")
DEFAULT_PROMPT = (
    "Extract structured data from `document.pdf` according to the JSON Schema in `schema.json` in the current working "
    "directory.\n"
    "Write the final extracted JSON object to `output.json` in the current working directory.\n"
    "Use `null` for fields not present in the document. For array fields with no items in the document, use `[]`.\n"
    "You may use shell commands, Python (`pypdf`, `pypdfium2`, `PIL`, `pdftoppm`, `pdftotext`, `pdfinfo`, `tesseract`), "
    "and image viewing on rendered page images to inspect the document.\n"
    "Before finishing, verify with Python that `output.json` is valid JSON matching `schema.json`."
)


def _int_or_zero(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _parse_jsonl(stdout: str) -> dict[str, Any]:
    """Summarize `codex exec --json` JSONL events into token totals, turn count, and error messages."""
    turns = 0
    input_tokens = 0
    cached_input_tokens = 0
    cache_write_input_tokens = 0
    output_tokens = 0
    reasoning_output_tokens = 0
    last_error = ""
    last_message = ""

    for line in stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            with adapter.reading("codex jsonl"):
                ev = json.loads(text)
        except errors.SystemFailed:
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get("type")
        if ev_type == "turn.completed":
            turns += 1
            if isinstance(usage := ev.get("usage"), dict):
                input_tokens += _int_or_zero(usage.get("input_tokens"))
                cached_input_tokens += _int_or_zero(usage.get("cached_input_tokens"))
                cache_write_input_tokens += _int_or_zero(usage.get("cache_write_input_tokens"))
                output_tokens += _int_or_zero(usage.get("output_tokens"))
                reasoning_output_tokens += _int_or_zero(usage.get("reasoning_output_tokens"))
        elif ev_type == "turn.failed":
            err = ev.get("error")
            last_error = str(err.get("message") if isinstance(err, dict) else err or "")
        elif ev_type == "error":
            last_error = str(ev.get("message") or ev.get("error") or "")
        elif ev_type == "item.completed" and isinstance(item := ev.get("item"), dict):
            if item.get("type") == "agent_message" and isinstance(msg := item.get("text"), str) and msg.strip():
                last_message = msg

    return {
        "turns": turns,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "cache_write_input_tokens": cache_write_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_output_tokens": reasoning_output_tokens,
        "last_error": last_error,
        "last_message": last_message,
    }


def _resolve_auth(base_url: str) -> tuple[str, str]:
    """Return `(env_key, api_key)` for `codex exec`: direct OpenAI when `base_url` is empty, else
    `OPENROUTER_API_KEY` or `OPENAI_API_KEY`."""
    if not base_url:
        return "OPENAI_API_KEY", os.environ["OPENAI_API_KEY"]
    if "openrouter.ai" in base_url.lower():
        if key := os.environ.get("OPENROUTER_API_KEY"):
            return "OPENROUTER_API_KEY", key
        if key := os.environ.get("OPENAI_API_KEY"):
            return "OPENAI_API_KEY", key
        raise KeyError("OPENROUTER_API_KEY")
    if key := os.environ.get("OPENAI_API_KEY"):
        return "OPENAI_API_KEY", key
    if key := os.environ.get("OPENROUTER_API_KEY"):
        return "OPENROUTER_API_KEY", key
    raise KeyError("OPENAI_API_KEY")


def _codex_config_toml(effort: str, *, base_url: str = "", env_key: str = "OPENAI_API_KEY") -> str:
    """Isolated `$CODEX_HOME/config.toml` with web search disabled and optional custom provider."""
    lines: list[str] = ['web_search = "disabled"']
    if effort:
        lines.append(f'model_reasoning_effort = "{effort}"')
    if base_url:
        provider_name = "openrouter" if "openrouter.ai" in base_url.lower() else "custom"
        lines.insert(0, f'model_provider = "{provider_name}"')
        lines.extend(
            [
                "",
                f"[model_providers.{provider_name}]",
                f'name = "{provider_name}"',
                f'base_url = "{base_url}"',
                f'env_key = "{env_key}"',
            ]
        )
    lines.append("")
    return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class Codex(contract.Extractor):
    """Codex CLI (`codex exec`) extracting fields from a PDF in an isolated temporary workspace."""

    name: ClassVar[str] = "codex"
    keys: ClassVar[tuple[str, ...]] = ("OPENAI_API_KEY",)
    workers: ClassVar[int] = 16

    model: str = dataclasses.field(
        default=DEFAULT_MODEL,
        metadata={"help": "model id (e.g. gpt-6-luna directly, or openai/gpt-6-luna via OpenRouter)"},
    )
    base_url: str = dataclasses.field(
        default="",
        metadata={"help": "empty for direct OpenAI API; or an OpenAI-compatible endpoint such as https://openrouter.ai/api/v1"},
    )
    effort: str = dataclasses.field(
        default="medium",
        metadata={"choices": list(EFFORTS), "help": 'Codex `model_reasoning_effort`: "" (CLI default), low, medium, high or xhigh'},
    )
    citations: bool = dataclasses.field(
        default=True,
        metadata={"help": "require tight page/bbox `<field>_citations` alongside extracted values"},
    )
    prompt: str = dataclasses.field(
        default=DEFAULT_PROMPT,
        metadata={"help": "prompt sent to `codex exec` instructing it to read document.pdf and schema.json and write output.json"},
    )

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError(f"model is a non-empty model id; not {self.model!r}.")
        if not isinstance(self.base_url, str):
            raise ValueError(f"base_url is a string; not {type(self.base_url).__name__}.")
        if self.effort not in EFFORTS:
            raise ValueError(f'effort is "" or one of low, medium, high, xhigh; not {self.effort!r}.')
        if type(self.citations) is not bool:
            raise ValueError(f"citations is a boolean; not {self.citations!r}.")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

    def missing_keys(self) -> list[str]:
        """Direct OpenAI requires OPENAI_API_KEY; custom `base_url` accepts OPENROUTER_API_KEY or OPENAI_API_KEY."""
        if not self.base_url:
            return [] if os.environ.get("OPENAI_API_KEY") else ["OPENAI_API_KEY"]
        if os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY"):
            return []
        return ["OPENROUTER_API_KEY"] if "openrouter.ai" in self.base_url.lower() else ["OPENAI_API_KEY"]

    def extract(self, pdf: Path, schema: dict, *, timeout: float) -> adapter.Call:
        if shutil.which(BINARY) is None:
            raise FileNotFoundError(f"{BINARY!r} CLI not found on PATH; install `@openai/codex`.")

        clock = adapter.Budget(timeout)
        base_url = self.base_url.rstrip("/")
        env_key, api_key = _resolve_auth(base_url)
        version = _coding_harness.cli_version(BINARY)

        with tempfile.TemporaryDirectory(prefix="oeb-codex-", ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            try:
                work, home, num_pages = _coding_harness.prepare_workspace(pdf, schema, root)
            except ValueError as exc:
                raise errors.SystemFailed(str(exc)) from None

            codex_home = home / ".codex"
            codex_home.mkdir(parents=True, exist_ok=True)
            (codex_home / "config.toml").write_text(
                _codex_config_toml(self.effort, base_url=base_url, env_key=env_key),
                encoding="utf-8",
            )
            last_msg_path = home / "last_message.txt"

            # Note: inside Linux containers running as root (dropped to `agent`), Landlock/bwrap sandboxing can fail.
            # Locally, keep Codex's `workspace-write` sandbox on.
            sandbox_args = ["--dangerously-bypass-approvals-and-sandbox"] if os.geteuid() == 0 else ["--sandbox", "workspace-write"]
            cmd = [
                BINARY,
                "exec",
                "-C",
                str(work),
                "--skip-git-repo-check",
                "--ephemeral",
                "--ignore-rules",
                "--model",
                self.model,
                *sandbox_args,
                "--json",
                "-o",
                str(last_msg_path),
                _coding_harness.effective_prompt(self.prompt, citations=self.citations),
            ]
            extra_env = {
                "CODEX_HOME": str(codex_home),
                env_key: api_key,
            }
            result = _coding_harness.run_cli(
                cmd,
                root=root,
                work=work,
                home=home,
                extra_env=extra_env,
                timeout=clock.remaining(),
            )

            events = _parse_jsonl(result.stdout)
            price_model = self.model if "/" in self.model else f"openai/{self.model}"
            usd = _coding_harness.price_openrouter_tokens(
                price_model,
                input_tokens=events["input_tokens"],
                cached_input_tokens=events["cached_input_tokens"],
                cache_write_input_tokens=events["cache_write_input_tokens"],
                output_tokens=events["output_tokens"],
            )
            cost = adapter.Cost(
                usd=usd if usd is not None else 0.0,
                tokens_in=events["input_tokens"] or None,
                tokens_out=events["output_tokens"] or None,
                source="openrouter list prices" if usd is not None else "codex tokens (unpriced)",
            )

            if result.timed_out:
                raise errors.SystemTimeout(f"codex did not finish within {timeout:.0f} s", cost=cost)

            errored = result.exit_code != 0 or bool(events["last_error"])
            err_detail = events["last_error"] or result.stderr.strip()[-400:] or result.stdout.strip()[-400:] or f"exit {result.exit_code}"
            if errored and _coding_harness.is_account_error(f"{err_detail}\n{result.stderr[-400:]}"):
                raise RuntimeError(f"codex API account/auth error (stopping run): {err_detail}")

            output_file = work / "output.json"
            output_text: str | None = None
            output_source: str | None = None
            if output_file.is_file():
                output_text = output_file.read_text(encoding="utf-8", errors="replace")
                output_source = "output.json"
            elif last_msg_path.is_file() and (msg := last_msg_path.read_text(encoding="utf-8", errors="replace").strip()):
                output_text = msg
                output_source = "last_message.txt"
            elif events["last_message"]:
                output_text = events["last_message"]
                output_source = "agent_message"

            if output_text is None:
                raise errors.SystemFailed(f"codex produced no output.json (exit={result.exit_code}): {err_detail}", cost=cost)

            raw: dict[str, Any] = {
                "output_text": output_text,
                "output_source": output_source,
                "cli_version": version,
                "pages": num_pages,
                "exit_code": result.exit_code,
                "duration_s": result.duration_s,
                "num_turns": events["turns"],
                "last_error": events["last_error"],
                "usage": {
                    "input_tokens": events["input_tokens"],
                    "cached_input_tokens": events["cached_input_tokens"],
                    "cache_write_input_tokens": events["cache_write_input_tokens"],
                    "output_tokens": events["output_tokens"],
                    "reasoning_output_tokens": events["reasoning_output_tokens"],
                },
                "stderr_tail": result.stderr[-2000:] if result.stderr else "",
            }
            if self.citations:
                try:
                    raw["citation_stats"] = _coding_harness.citation_stats(
                        _coding_harness.parse_json_object(output_text),
                        pages=num_pages,
                    )
                except ValueError:
                    raw["citation_stats"] = None
            return adapter.Call(raw=raw, cost=cost)

    def read(self, raw: Any, q: contract.Question) -> dict:
        """The extracted JSON object written to `output.json` (or returned in Codex's last message)."""
        with adapter.reading("codex output"):
            text = raw["output_text"]
            if not isinstance(text, str):
                raise ValueError(f"expected JSON text, got {type(text).__name__}")
            got = _coding_harness.parse_json_object(text)
            if self.citations:
                schema = q.schema if q is not None else None
                got = _coding_harness.strip_citation_sidecars(got, schema)
        return contract.extraction(got)
