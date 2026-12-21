"""Tool definitions and async execution engine for multi-turn local-swarm workers."""

from __future__ import annotations

import asyncio
import glob as glob_mod
import json
import os
import re
import shutil
import signal
import time
from pathlib import Path
from typing import Any

VALID_TOOL_MODES = ("none", "readonly", "full")
IGNORED_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "__pycache__",
    "target",
    ".pytest_cache",
    ".mypy_cache",
}

_MAX_READ_LINES = 400
_MAX_READ_CHARS = 24000
_MAX_CMD_CHARS = 16000
_MAX_GREP_CHARS = 16000
_MAX_LIST_ENTRIES = 200
_MAX_GLOB_RESULTS = 200
_MAX_GREP_RESULTS = 200

_FILE_LOCKS: dict[str, asyncio.Lock] = {}

READONLY_TOOL_NAMES = {"read_file", "list_dir", "glob_files", "grep_search"}
WRITE_TOOL_NAMES = {"write_file", "edit_file", "run_command"}

READONLY_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file with 1-based line numbers (max 400 lines / 24,000 chars per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (relative to working_dir or absolute)."},
                    "start_line": {"type": "integer", "description": "First line to read (1-based, default 1)."},
                    "end_line": {"type": "integer", "description": "Last line to read (inclusive, default 250)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories inside a directory (skips .git, node_modules, .venv, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default '.')."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob_files",
            "description": "Find files matching a glob pattern relative to working_dir (e.g. 'src/**/*.py').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Relative glob pattern."},
                    "max_results": {"type": "integer", "description": "Maximum number of paths to return (default 100, max 200)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search file contents for a regex pattern under working_dir (uses ripgrep when available).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."},
                    "path": {"type": "string", "description": "Subdirectory or file path relative to working_dir (default '.')."},
                    "glob_filter": {"type": "string", "description": "Optional glob filter (e.g. '*.py')."},
                    "max_results": {"type": "integer", "description": "Maximum matches to return (default 60, max 200)."},
                },
                "required": ["pattern"],
            },
        },
    },
]

WRITE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file inside working_dir (creates parent directories as needed).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside working_dir."},
                    "content": {"type": "string", "description": "Full file content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text in a UTF-8 file inside working_dir.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside working_dir."},
                    "target": {"type": "string", "description": "Exact existing text to replace."},
                    "replacement": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false; errors if target appears more than once)."},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in working_dir and return its exit code plus combined stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command line to run."},
                    "timeout_seconds": {"type": "integer", "description": "Timeout in seconds (default 30, range 1..120)."},
                },
                "required": ["command"],
            },
        },
    },
]


def get_tool_schemas(mode: str) -> list[dict[str, Any]]:
    norm = (mode or "none").strip().lower()
    if norm == "none":
        return []
    if norm == "readonly":
        return list(READONLY_TOOL_SCHEMAS)
    if norm == "full":
        return list(READONLY_TOOL_SCHEMAS) + list(WRITE_TOOL_SCHEMAS)
    raise ValueError(f"Unknown tools mode '{mode}'. Valid modes: {', '.join(VALID_TOOL_MODES)}")


def _get_file_lock(path: Path) -> asyncio.Lock:
    key = str(path.resolve())
    lock = _FILE_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _FILE_LOCKS[key] = lock
    return lock


def _resolve_path(raw_path: str, root: Path, must_stay_within_root: bool) -> Path:
    root_resolved = root.expanduser().resolve()
    p = Path(raw_path).expanduser()
    candidate = p if p.is_absolute() else (root_resolved / p)
    resolved = candidate.resolve()
    if must_stay_within_root and resolved != root_resolved and root_resolved not in resolved.parents:
        raise ValueError(f"Path escapes working_dir ({root_resolved}): {raw_path}")
    return resolved


def _is_ignored(path: Path, root: Path) -> bool:
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts
    return any(part in IGNORED_DIRS for part in rel_parts)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated at {limit} of {len(text)} chars]"


def format_args_preview(args: Any, max_len: int = 90) -> str:
    if isinstance(args, str):
        raw = " ".join(args.split())
    elif isinstance(args, dict):
        parts: list[str] = []
        for k, v in args.items():
            if isinstance(v, str):
                vs = " ".join(v.split())
                if len(vs) > 48:
                    vs = vs[:45] + "..."
                parts.append(f"{k}={vs!r}")
            else:
                parts.append(f"{k}={v!r}")
        raw = ", ".join(parts)
    else:
        raw = repr(args)
    if len(raw) > max_len:
        return raw[: max_len - 1] + "…"
    return raw


def _tool_read_file(args: dict[str, Any], root: Path) -> str:
    path_arg = args.get("path")
    if not path_arg:
        raise ValueError("Missing required argument 'path'")
    p = _resolve_path(str(path_arg), root, must_stay_within_root=False)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if not p.is_file():
        raise IsADirectoryError(f"Not a file: {p}")

    raw = p.read_bytes()
    if b"\x00" in raw[:8192]:
        raise ValueError(f"Binary file cannot be read as text: {p}")

    lines = raw.decode("utf-8", errors="replace").splitlines()
    total = len(lines)
    start = max(1, int(args.get("start_line") or 1))
    end = int(args.get("end_line") or min(total or 1, start + 249))
    if end < start:
        end = start
    if end - start + 1 > _MAX_READ_LINES:
        end = start + _MAX_READ_LINES - 1

    slice_lines = lines[start - 1 : end]
    numbered = [f"L{idx}: {line}" for idx, line in enumerate(slice_lines, start=start)]
    header = f"# {p} (lines {start}-{min(end, total)} of {total})"
    return _truncate("\n".join([header, *numbered]), _MAX_READ_CHARS)


def _tool_list_dir(args: dict[str, Any], root: Path) -> str:
    p = _resolve_path(str(args.get("path") or "."), root, must_stay_within_root=False)
    if not p.exists():
        raise FileNotFoundError(f"Directory not found: {p}")
    if not p.is_dir():
        raise NotADirectoryError(f"Not a directory: {p}")

    dirs: list[str] = []
    files: list[str] = []
    for entry in sorted(p.iterdir(), key=lambda x: x.name.lower()):
        if entry.name in IGNORED_DIRS:
            continue
        if entry.is_dir():
            dirs.append(f"{entry.name}/")
        else:
            files.append(entry.name)
    entries = dirs + files
    truncated = len(entries) > _MAX_LIST_ENTRIES
    shown = entries[:_MAX_LIST_ENTRIES]
    body = "\n".join(shown) if shown else "(empty directory)"
    if truncated:
        body += f"\n... ({len(entries) - _MAX_LIST_ENTRIES} more entries omitted)"
    return body


def _tool_glob_files(args: dict[str, Any], root: Path) -> str:
    pattern = str(args.get("pattern") or "").strip()
    if not pattern:
        raise ValueError("Missing required argument 'pattern'")
    root_resolved = root.expanduser().resolve()
    max_res = min(max(1, int(args.get("max_results") or 100)), _MAX_GLOB_RESULTS)
    raw_pat = Path(pattern)
    search_pat = pattern if raw_pat.is_absolute() else str(root_resolved / pattern)
    matches: list[str] = []
    seen: set[Path] = set()
    for m in sorted(glob_mod.glob(search_pat, recursive=True)):
        mp = Path(m).resolve()
        if mp in seen or not mp.is_file():
            continue
        if _is_ignored(mp, root_resolved):
            continue
        seen.add(mp)
        try:
            matches.append(str(mp.relative_to(root_resolved)))
        except ValueError:
            matches.append(str(mp))
        if len(matches) >= max_res:
            break
    if not matches:
        return "(no matching files)"
    return "\n".join(matches)


async def _tool_grep_search(args: dict[str, Any], root: Path) -> str:
    pattern = str(args.get("pattern") or "")
    if not pattern:
        raise ValueError("Missing required argument 'pattern'")
    root_resolved = root.expanduser().resolve()
    target = _resolve_path(str(args.get("path") or "."), root_resolved, must_stay_within_root=False)
    if not target.exists():
        raise FileNotFoundError(f"Search path not found: {target}")
    glob_filter = args.get("glob_filter")
    max_res = min(max(1, int(args.get("max_results") or 60)), _MAX_GREP_RESULTS)

    rg_bin = shutil.which("rg")
    if rg_bin:
        cmd = [
            rg_bin,
            "--no-heading",
            "--line-number",
            "--color=never",
            "-m",
            str(max_res),
        ]
        for ignored in sorted(IGNORED_DIRS):
            cmd.extend(["-g", f"!{ignored}/**"])
        if glob_filter:
            cmd.extend(["-g", str(glob_filter)])
        cmd.extend(["--", pattern, str(target)])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(root_resolved),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=20.0)
        if proc.returncode not in (0, 1):
            err_text = stderr_b.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"rg failed (exit {proc.returncode}): {err_text}")
        raw_lines = stdout_b.decode("utf-8", errors="replace").splitlines()
        if not raw_lines:
            return "(no matches)"
        rel_lines: list[str] = []
        prefix = str(root_resolved) + os.sep
        for line in raw_lines[:max_res]:
            rel_lines.append(line[len(prefix) :] if line.startswith(prefix) else line)
        out = "\n".join(rel_lines)
        if len(raw_lines) > max_res:
            out += f"\n... ({len(raw_lines) - max_res} more matches omitted)"
        return _truncate(out, _MAX_GREP_CHARS)

    # Python fallback when rg is unavailable.
    regex = re.compile(pattern)
    results: list[str] = []
    if target.is_file():
        candidates = [target]
    else:
        candidates = [p for p in sorted(target.rglob("*")) if p.is_file() and not _is_ignored(p, root_resolved)]
    for fp in candidates:
        if glob_filter and not fp.match(str(glob_filter)):
            continue
        try:
            raw = fp.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        for idx, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), start=1):
            if regex.search(line):
                try:
                    rel = fp.relative_to(root_resolved)
                except ValueError:
                    rel = fp
                results.append(f"{rel}:{idx}:{line}")
                if len(results) >= max_res:
                    return _truncate("\n".join(results), _MAX_GREP_CHARS)
    return _truncate("\n".join(results), _MAX_GREP_CHARS) if results else "(no matches)"


async def _tool_write_file(args: dict[str, Any], root: Path) -> str:
    path_arg = args.get("path")
    if not path_arg:
        raise ValueError("Missing required argument 'path'")
    if "content" not in args:
        raise ValueError("Missing required argument 'content'")
    p = _resolve_path(str(path_arg), root, must_stay_within_root=True)
    content = str(args["content"])
    async with _get_file_lock(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {p}"


async def _tool_edit_file(args: dict[str, Any], root: Path) -> str:
    path_arg = args.get("path")
    if not path_arg:
        raise ValueError("Missing required argument 'path'")
    target = args.get("target")
    replacement = args.get("replacement")
    if target is None or replacement is None:
        raise ValueError("Missing required 'target' or 'replacement' argument")
    target_s = str(target)
    if not target_s:
        raise ValueError("'target' must be non-empty")
    replacement_s = str(replacement)
    replace_all = bool(args.get("replace_all", False))

    p = _resolve_path(str(path_arg), root, must_stay_within_root=True)
    async with _get_file_lock(p):
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        text = p.read_text(encoding="utf-8")
        count = text.count(target_s)
        if count == 0:
            raise ValueError(f"Target text not found in {p}")
        if count > 1 and not replace_all:
            raise ValueError(
                f"Target text appeared {count} times in {p}; include more context or set replace_all=true"
            )
        new_text = text.replace(target_s, replacement_s) if replace_all else text.replace(target_s, replacement_s, 1)
        p.write_text(new_text, encoding="utf-8")
    applied = count if replace_all else 1
    return f"Replaced {applied} occurrence(s) in {p}"


async def _tool_run_command(args: dict[str, Any], root: Path) -> tuple[bool, int, str]:
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        raise ValueError("Missing required argument 'command'")
    timeout_s = min(max(1, int(args.get("timeout_seconds") or 30)), 120)
    root_resolved = root.expanduser().resolve()
    proc = await asyncio.create_subprocess_shell(
        cmd,
        cwd=str(root_resolved),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=float(timeout_s))
    except asyncio.TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await proc.communicate()
        except Exception:
            pass
        return (False, -1, f"Command timed out after {timeout_s}s")

    exit_code = int(proc.returncode or 0)
    output = _truncate(stdout_b.decode("utf-8", errors="replace").strip(), _MAX_CMD_CHARS)
    return (exit_code == 0, exit_code, output or "(no output)")


async def execute_tool_call(
    name: str,
    raw_arguments: str | dict[str, Any],
    working_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Execute one tool call subject to `mode` ('readonly' or 'full') and return structured result."""
    t0 = time.monotonic()
    norm_mode = (mode or "none").strip().lower()
    allowed = set()
    if norm_mode == "readonly":
        allowed = READONLY_TOOL_NAMES
    elif norm_mode == "full":
        allowed = READONLY_TOOL_NAMES | WRITE_TOOL_NAMES

    if name not in allowed:
        ms = round((time.monotonic() - t0) * 1000)
        msg = f"Tool '{name}' is not permitted under tools='{norm_mode}'"
        return {"ok": False, "error": msg, "output": msg, "ms": ms}

    try:
        if isinstance(raw_arguments, dict):
            args = raw_arguments
        elif not raw_arguments or not str(raw_arguments).strip():
            args = {}
        else:
            parsed = json.loads(raw_arguments)
            if not isinstance(parsed, dict):
                raise ValueError(f"Tool arguments must be a JSON object, got {type(parsed).__name__}")
            args = parsed

        if name == "read_file":
            out = await asyncio.to_thread(_tool_read_file, args, working_dir)
            res: dict[str, Any] = {"ok": True, "output": out}
        elif name == "list_dir":
            out = await asyncio.to_thread(_tool_list_dir, args, working_dir)
            res = {"ok": True, "output": out}
        elif name == "glob_files":
            out = await asyncio.to_thread(_tool_glob_files, args, working_dir)
            res = {"ok": True, "output": out}
        elif name == "grep_search":
            out = await _tool_grep_search(args, working_dir)
            res = {"ok": True, "output": out}
        elif name == "write_file":
            out = await _tool_write_file(args, working_dir)
            res = {"ok": True, "output": out}
        elif name == "edit_file":
            out = await _tool_edit_file(args, working_dir)
            res = {"ok": True, "output": out}
        elif name == "run_command":
            ok, exit_code, out = await _tool_run_command(args, working_dir)
            res = {"ok": ok, "exit_code": exit_code, "output": out}
            if not ok:
                res["error"] = f"Command exited with code {exit_code}"
        else:
            raise ValueError(f"Unknown tool: {name}")
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        res = {"ok": False, "error": msg, "output": msg}

    res["ms"] = round((time.monotonic() - t0) * 1000)
    return res
