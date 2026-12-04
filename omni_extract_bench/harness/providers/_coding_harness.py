"""Shared workspace, subprocess, budget, pricing, and output helpers for coding-harness extraction adapters."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import math
import os
import pwd
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from omni_bench_core import adapter

# Allowlisted host environment variables passed to a coding-harness subprocess so untrusted documents cannot read
# unrelated vendor credentials (each adapter adds only its own API key via `extra_env`).
ENV_ALLOWLIST = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "FONTCONFIG_PATH",
    "FONTCONFIG_FILE",
    "XDG_DATA_DIRS",
)
AGENT_USER = "agent"
_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL)
ACCOUNT_ERROR_RE = re.compile(
    r"(?:HTTP|API|status|error)[^\n]{0,40}\b(?:401|402)\b"
    r"|insufficient credits|credit balance|invalid api key|authentication_error|unauthorized",
    re.IGNORECASE,
)
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
CITATIONS_PROMPT = (
    "\n\n## Citations\n"
    "Include bounding-box citations in `output.json` alongside the extracted values:\n"
    "- Coordinates use 1-based `page` and `[x0, y0, x1, y1]` in thousandths of the page width and height from the "
    "top-left corner (`0` to `1000`, `x0 < x1`, `y0 < y1`), tight around the printed value (never whole-page boxes).\n"
    "- Beside every printed non-null field `<x>` outside array items, put `<x>_citations`: "
    '`{"page": n, "bbox": [x0, y0, x1, y1]}`. Put `null` when `<x>` is `null`.\n'
    "- Beside every non-empty array `<x>`, put `<x>_citations`: a list of "
    '`{"page": n, "bbox": [x0, y0, x1, y1]}` boxes (one box per page covering its items), or `[]` when `<x>` is empty.\n'
    "- Fields inside an array's items, and derived fields, have no `<x>_citations`.\n"
    "- Compute real coordinates from `pdftotext -bbox` / `pypdfium2` (for digital PDFs) or `tesseract ... tsv` / "
    "rendered page images (for scans). Verify in Python before finishing that every non-null printed field and "
    "non-empty array has a valid tight `<x>_citations` box within `1..pages` and `0..1000`."
)


def effective_prompt(prompt: str, *, citations: bool) -> str:
    """`prompt`, with `CITATIONS_PROMPT` appended when `citations` is enabled."""
    return f"{prompt.rstrip()}{CITATIONS_PROMPT}" if citations else prompt


def _valid_box(box: Any, *, pages: int) -> tuple[bool, bool]:
    """Check one `{"page": n, "bbox": [x0, y0, x1, y1]}` citation; returns `(valid, is_full_page)`."""
    if not isinstance(box, dict):
        return False, False
    page = box.get("page")
    bbox = box.get("bbox")
    if type(page) is not int or not (1 <= page <= max(1, pages)):
        return False, False
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False, False
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox):
        return False, False
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
        return False, False
    is_full = (x1 - x0) >= 950 and (y1 - y0) >= 950
    return True, is_full


def citation_stats(answer: Any, *, pages: int) -> dict[str, int]:
    """Deterministic structural summary of `<field>_citations` outside array items: counts non-null/non-empty fields
    that carry valid boxes, invalid boxes, whole-page boxes, or are missing citations."""
    stats = {
        "fields_requiring_citation": 0,
        "cited_fields": 0,
        "missing_fields": 0,
        "valid_boxes": 0,
        "invalid_boxes": 0,
        "full_page_boxes": 0,
    }

    def check_box_list(items: list[Any]) -> bool:
        ok = bool(items)
        for b in items:
            valid, full = _valid_box(b, pages=pages)
            if valid:
                stats["valid_boxes"] += 1
                if full:
                    stats["full_page_boxes"] += 1
            else:
                stats["invalid_boxes"] += 1
                ok = False
        return ok

    def walk(obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        for k, v in obj.items():
            if not isinstance(k, str) or k.endswith("_citations"):
                continue
            if isinstance(v, dict):
                walk(v)
                continue
            cit_key = f"{k}_citations"
            if isinstance(v, list):
                if not v:
                    continue
                stats["fields_requiring_citation"] += 1
                cit = obj.get(cit_key)
                if (isinstance(cit, list) and check_box_list(cit)) or (isinstance(cit, dict) and check_box_list([cit])):
                    stats["cited_fields"] += 1
                else:
                    if cit is None:
                        stats["missing_fields"] += 1
                    elif not isinstance(cit, (list, dict)):
                        stats["invalid_boxes"] += 1
            elif v is not None:
                stats["fields_requiring_citation"] += 1
                cit = obj.get(cit_key)
                if isinstance(cit, dict):
                    if check_box_list([cit]):
                        stats["cited_fields"] += 1
                elif isinstance(cit, list):
                    if check_box_list(cit):
                        stats["cited_fields"] += 1
                elif cit is None:
                    stats["missing_fields"] += 1
                else:
                    stats["invalid_boxes"] += 1

    walk(answer)
    return stats


def is_account_error(text: str) -> bool:
    """Whether `text` indicates an OpenRouter 401/402 auth or empty-balance error that should stop the run."""
    return bool(ACCOUNT_ERROR_RE.search(text))


@functools.lru_cache(maxsize=1)
def _openrouter_pricing_catalog() -> dict[str, tuple[float, float, float, float]]:
    """Fetch OpenRouter's model pricing once per process: `model_id -> (prompt, cache_write, cache_read, completion)` in
    USD per token. Returns `{}` if OpenRouter cannot be reached."""
    import httpx

    try:
        r = httpx.get(OPENROUTER_MODELS_URL, timeout=15.0)
        if r.status_code != 200:
            return {}
        with adapter.reading("openrouter pricing catalog"):
            data = r.json().get("data")
    except Exception:
        return {}
    if not isinstance(data, list):
        return {}
    out: dict[str, tuple[float, float, float, float]] = {}
    for item in data:
        if not isinstance(item, dict) or not isinstance(mid := item.get("id"), str):
            continue
        pricing = item.get("pricing")
        if not isinstance(pricing, dict):
            continue
        try:
            prompt = float(pricing.get("prompt") or 0.0)
            completion = float(pricing.get("completion") or 0.0)
            cache_read = float(pricing.get("input_cache_read") or prompt)
            cache_write = float(pricing.get("input_cache_write") or prompt)
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(x) and x >= 0 for x in (prompt, cache_write, cache_read, completion)):
            out[mid] = (prompt, cache_write, cache_read, completion)
    return out


def price_openrouter_tokens(
    model: str,
    *,
    input_tokens: int,
    cached_input_tokens: int,
    cache_write_input_tokens: int,
    output_tokens: int,
) -> float | None:
    """Compute USD spend for Codex-style token counts (`input_tokens` includes cached and cache-write tokens) using
    OpenRouter's listed per-token rates. Returns `None` if `model` is not in the catalog."""
    rates = _openrouter_pricing_catalog().get(model)
    if rates is None:
        return None
    prompt_rate, write_rate, read_rate, out_rate = rates
    uncached = max(0, input_tokens - cached_input_tokens - cache_write_input_tokens)
    usd = uncached * prompt_rate + cache_write_input_tokens * write_rate + cached_input_tokens * read_rate + output_tokens * out_rate
    return round(usd, 6)


@dataclasses.dataclass(frozen=True)
class RunResult:
    """What one headless CLI invocation returned."""

    exit_code: int | None
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool


def validate_budget_options(budget_per_page_usd: float, budget_min_pages: int, max_budget_usd: float) -> None:
    """Check the per-page and flat USD budget options shared by coding-harness adapters."""
    for field, val in (("budget_per_page_usd", budget_per_page_usd), ("max_budget_usd", max_budget_usd)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
            raise ValueError(f"{field} is 0 or a finite positive dollar amount; not {val!r}.")
    if type(budget_min_pages) is not int or budget_min_pages < 1:
        raise ValueError(f"budget_min_pages is a positive integer; not {budget_min_pages!r}.")
    if budget_per_page_usd == 0 and budget_min_pages != 5:
        raise ValueError("budget_min_pages only applies when budget_per_page_usd > 0; leave it at 5 or set a budget.")


def budget_for_pages(pages: int, *, budget_per_page_usd: float, budget_min_pages: int, max_budget_usd: float) -> float:
    """Effective per-document USD spend cap (`0.0` when uncapped). When both per-page and flat caps are set, the tighter
    cap applies."""
    per_page = budget_per_page_usd * max(budget_min_pages, pages) if budget_per_page_usd > 0 else 0.0
    if per_page > 0 and max_budget_usd > 0:
        return round(min(per_page, max_budget_usd), 6)
    return round(per_page or max_budget_usd, 6)


def prepare_workspace(
    pdf: Path,
    schema: dict[str, Any],
    root: Path,
    *,
    need_pages: bool = False,
) -> tuple[Path, Path, int]:
    """Build an isolated `work/` (with `document.pdf` and `schema.json`) and `home/` under `root`. Returns
    `(work, home, num_pages)`. Raises `ValueError` for unreadable PDFs."""
    try:
        from pypdf import PdfReader
    except ImportError:
        if need_pages:
            raise ImportError(
                "pypdf is required to count PDF pages for per-page budgets; install 'omni-extract-bench[benchmark]'"
            ) from None
        num_pages = 0
    else:
        try:
            num_pages = len(PdfReader(str(pdf)).pages)
        except Exception as exc:
            raise ValueError(f"{pdf.name} could not be read as PDF ({type(exc).__name__}: {exc})") from None

    work = root / "work"
    home = root / "home"
    work.mkdir(parents=True, exist_ok=True)
    for sub in (home, home / "tmp", home / ".config", home / ".cache", home / ".local" / "state"):
        sub.mkdir(parents=True, exist_ok=True)

    shutil.copy2(pdf, work / "document.pdf")
    (work / "schema.json").write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return work, home, num_pages


def _drop_privileges_kwargs(root: Path, work: Path, home: Path) -> dict[str, Any]:
    """When running as root (Linux containers), drop the agent subprocess to the non-root `agent` user so harnesses
    that refuse `--permission-mode bypassPermissions` as root can run and cannot read `/proc/1/environ`."""
    if os.geteuid() != 0:
        return {}
    try:
        pw = pwd.getpwnam(AGENT_USER)
    except KeyError:
        raise RuntimeError(
            f"running as root without non-root user {AGENT_USER!r}; create the user with `useradd -m {AGENT_USER}`"
        ) from None
    # Note: let `agent` traverse `root` into `work` and `home`, while keeping `work` and `home` owned by `agent` only.
    os.chmod(root, 0o711)
    for base in (work, home):
        for dirpath, dirnames, filenames in os.walk(base):
            os.chown(dirpath, pw.pw_uid, pw.pw_gid)
            for name in dirnames:
                os.chown(os.path.join(dirpath, name), pw.pw_uid, pw.pw_gid)
            for name in filenames:
                os.chown(os.path.join(dirpath, name), pw.pw_uid, pw.pw_gid)
        os.chmod(base, 0o700)
    return {"user": pw.pw_uid, "group": pw.pw_gid, "extra_groups": []}


@functools.lru_cache(maxsize=16)
def _cached_cli_version(resolved: str, mtime_ns: int, timeout: float) -> str:
    try:
        p = subprocess.run([resolved, "--version"], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    text = (p.stdout or p.stderr or "").strip()
    return text.splitlines()[0] if text else ""


def cli_version(binary: str, *, timeout: float = 10.0) -> str:
    """The CLI's `--version` output (single line), cached per resolved executable path and mtime, or '' if unavailable."""
    resolved = shutil.which(binary) or binary
    try:
        mtime_ns = os.stat(resolved).st_mtime_ns
    except OSError:
        return ""
    return _cached_cli_version(resolved, mtime_ns, timeout)


def run_cli(
    cmd: list[str],
    *,
    root: Path,
    work: Path,
    home: Path,
    extra_env: dict[str, str],
    timeout: float,
) -> RunResult:
    """Run `cmd` in `work` with an allowlisted env, isolated `home`, and process-group timeout kill."""
    env = {k: v for k in ENV_ALLOWLIST if (v := os.environ.get(k)) is not None} | {
        "HOME": str(home),
        "TMPDIR": str(home / "tmp"),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_STATE_HOME": str(home / ".local" / "state"),
        **extra_env,
    }
    privs = _drop_privileges_kwargs(root, work, home)
    t0 = time.monotonic()
    p = subprocess.Popen(
        cmd,
        cwd=str(work),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        **privs,
    )
    try:
        stdout, stderr = p.communicate(timeout=max(1.0, timeout))
        return RunResult(
            exit_code=p.returncode,
            stdout=stdout,
            stderr=stderr,
            duration_s=round(time.monotonic() - t0, 3),
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        stdout, stderr = p.communicate()
        return RunResult(
            exit_code=None,
            stdout=stdout or "",
            stderr=stderr or "",
            duration_s=round(time.monotonic() - t0, 3),
            timed_out=True,
        )
    finally:
        # Reap any lingering child processes before the caller cleans up the temporary workspace.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse `text` (plain JSON or a single fenced ```json block) as a JSON object; raises ValueError otherwise."""
    stripped = text.strip()
    if m := _FENCE_RE.match(stripped):
        stripped = m.group(1).strip()
    got = json.loads(
        stripped,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite JSON constant {c!r}")),
    )
    if not isinstance(got, dict):
        raise ValueError(f"expected a JSON object, got {type(got).__name__}")
    return got


def _schema_keys(node: Any) -> set[str]:
    """Every property name declared anywhere in `node`."""
    keys: set[str] = set()
    if isinstance(node, dict):
        props = node.get("properties")
        if isinstance(props, dict):
            keys.update(k for k in props if isinstance(k, str))
        for v in node.values():
            keys.update(_schema_keys(v))
    elif isinstance(node, list):
        for item in node:
            keys.update(_schema_keys(item))
    return keys


def strip_citation_sidecars(obj: Any, schema: dict[str, Any] | None = None) -> Any:
    """Recursively drop `*_citations` sidecar keys unless declared in `schema`."""
    declared = _schema_keys(schema) if isinstance(schema, dict) else set()

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                k: walk(v)
                for k, v in node.items()
                if not (isinstance(k, str) and k.endswith("_citations") and k not in declared)
            }
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(obj)
