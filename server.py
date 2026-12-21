"""FastMCP/MCPServer stdio server exposing the 4-tier local RTX 5070 swarm."""

import logging
import sys
from pathlib import Path
from typing import Any

# Ensure sibling modules resolve regardless of caller cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)

from mcp.server.mcpserver import Context, MCPServer

import backend
import monitor
import runner

mcp = MCPServer(
    name="local-swarm",
    version="0.3.0",
    instructions=(
        "Local 4-tier continuous-batching worker swarm on this machine's RTX 5070 (12 GB VRAM). "
        "Choose the right `tier` for each wave (call `swarm_models` to inspect availability/slots):\n"
        "- `tiny`: LFM3 1.7B (QAD-Q4_0, mega-swarm; 64 rec / 256 max slots via slots=256 for large batches of short prompts) — ultra-fast high-volume triage, classification, JSON extraction, filtering.\n"
        "- `fast` (default): Qwen3.5 4B (UD-Q4_K_XL, 24 rec / 48 max slots) — balanced repo audits, summaries, test drafting, general tasks.\n"
        "- `smart`: Gemma 4 12B (UD-Q4_K_XL, 8 rec / 12 max slots) — harder coding, subtle bugs, deeper reasoning.\n"
        "- `heavy`: Qwen4 35B-A3B (NVFP4 via Magnitude, 2 rec / 2 max slots, ~25-30s cold load) — senior local review without cloud quota.\n"
        "Best pattern: run a funnel wave (`tiny`/`fast` over many files -> `smart` on flagged items -> `heavy` or Boss final review). "
        "Workers support multi-turn tool calling on any tier via `tools`: `none` (default single-turn), "
        "`readonly` (`read_file`, `list_dir`, `glob_files`, `grep_search` — safe in parallel), or "
        "`full` (adds `write_file`, `edit_file`, `run_command` scoped to `working_dir`). Pass `working_dir` and `max_turns` (default 8, max 30). "
        "Switching tiers hot-swaps automatically (stopping Magnitude or llama-server as needed). "
        "Prefer a shared system_prompt for prefix caching, json_schema for structured outputs, and thinking=False unless needed. "
        "Live worker streaming dashboard: http://127.0.0.1:8090 (or `local-swarm watch` in a terminal). "
        "The user prefers that you always keep the dashboard visible inside T3 Code without opening duplicate tabs: "
        "ensure `monitor_running` is true (via `swarm_start` if needed), call `preview_status` first and inspect "
        "`url` and every entry in `tabs`; if a tab is already on port 8090 (`localhost:8090` / `127.0.0.1:8090` or "
        "title contains `local-swarm`), do NOT call `preview_open` (it updates live via SSE). Only if no tab is on "
        "port 8090, call `preview_open` with `{\"target\": {\"kind\": \"environment-port\", \"port\": 8090}}` "
        "(passing `\"reuseExistingTab\": false` if an unrelated tab is already open) right before `swarm_run` or "
        "`swarm_map_files`, and leave the preview tab open after replying."
    ),
    log_level="WARNING",
)


@mcp.tool()
def swarm_models() -> dict[str, Any]:
    """List the 4 available local-swarm tiers (tiny, fast, smart, heavy), install status, slots, and guidance."""
    return {
        "default_tier": backend.DEFAULT_TIER,
        "tiers": backend.list_tiers(),
        "tip": "Use funnel waves: tiny/fast to scan widely, smart (Gemma 4 12B) for harder items, heavy (Qwen4 35B-A3B) for senior local review.",
    }


@mcp.tool()
def swarm_status() -> dict[str, Any]:
    """Check whether the local swarm server is running, active tier, slot usage, VRAM, dashboard URL, and Magnitude status."""
    return backend.backend_status()


@mcp.tool()
def swarm_start(
    tier: str = backend.DEFAULT_TIER,
    slots: int | None = None,
    ctx_size: int | None = None,
    per_slot_ctx: int | None = None,
    idle_timeout_seconds: int = backend.DEFAULT_IDLE_TIMEOUT,
    unload_magnitude: bool = True,
) -> dict[str, Any]:
    """Start or hot-swap the local-swarm backend to `tier` (`tiny`, `fast`, `smart`, `heavy`) and start the dashboard.

    Pass `slots` to override the tier's default parallel slot count (up to 256 on `tiny`).
    """
    monitor.ensure_monitor_running()
    return backend.start_backend(
        tier=tier,
        slots=slots,
        ctx_size=ctx_size,
        per_slot_ctx=per_slot_ctx,
        idle_timeout_seconds=idle_timeout_seconds,
        unload_magnitude=unload_magnitude,
    )


@mcp.tool()
def swarm_stop(include_magnitude: bool = False) -> dict[str, Any]:
    """Stop the local swarm llama-server immediately and release RTX 5070 VRAM."""
    return backend.stop_backend(include_magnitude=include_magnitude)


@mcp.tool()
async def swarm_run(
    tasks: list[str | dict[str, Any]],
    ctx: Context,
    tier: str = backend.DEFAULT_TIER,
    system_prompt: str = "",
    thinking: bool = False,
    json_schema: dict[str, Any] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    concurrency: int | None = None,
    slots: int | None = None,
    retries: int = 1,
    unload_magnitude: bool = True,
    tools: str = "none",
    working_dir: str | None = None,
    max_turns: int = 8,
) -> dict[str, Any]:
    """Fan out many independent prompts in parallel across local workers at the chosen `tier`.

    `tier` may be `tiny` (LFM3 1.7B), `fast` (Qwen3.5 4B, default), `smart` (Gemma 4 12B),
    or `heavy` (Qwen4 35B-A3B via Magnitude). Pass `slots` to override the backend's slot
    count (e.g., `slots=256` on `tiny` for large batches of short prompts). Set `tools` to
    `none` (default single-turn), `readonly` (`read_file`, `list_dir`, `glob_files`,
    `grep_search`), or `full` (adds `write_file`, `edit_file`, `run_command` scoped to
    `working_dir`) with `max_turns` (default 8, max 30). When running multiple `tools="full"`
    workers concurrently, assign disjoint files/dirs so they do not overwrite each other.
    Each element of `tasks` may be a prompt string
    or `{"id": "...", "prompt": "..."}`. Keep `system_prompt` identical across tasks so
    prefix caching reuses it across slots. When `json_schema` is provided, output is
    strictly schema-constrained and parsed into `parsed_json`. Per user preference, ensure
    `monitor_running` is true (via `swarm_start` if needed), call `preview_status` first, and
    only call `preview_open(target={"kind": "environment-port", "port": 8090})` (with
    `reuseExistingTab=False` if another unrelated tab is open) if no tab is already on port
    8090 / titled `local-swarm`; leave the preview tab open.
    """
    async def _progress(done: int, total: int, active: int, agg_tps: float, _tid: str) -> None:
        try:
            await ctx.report_progress(
                done,
                total,
                f"[{tier}] {done}/{total} workers done ({active} active, ~{agg_tps:.0f} tok/s) — http://127.0.0.1:8090",
            )
        except Exception:
            pass

    return await runner.run_swarm_tasks(
        tasks=tasks,
        system_prompt=system_prompt,
        tier=tier,
        thinking=thinking,
        json_schema=json_schema,
        max_tokens=max_tokens,
        temperature=temperature,
        concurrency=concurrency,
        slots=slots,
        retries=retries,
        unload_magnitude=unload_magnitude,
        tools=tools,
        working_dir=working_dir,
        max_turns=max_turns,
        on_progress=_progress,
    )


@mcp.tool()
async def swarm_map_files(
    paths: list[str],
    instruction: str,
    ctx: Context,
    tier: str = backend.DEFAULT_TIER,
    system_prompt: str = "",
    thinking: bool = False,
    json_schema: dict[str, Any] | None = None,
    max_tokens: int = 1024,
    max_chars_per_file: int = 24000,
    concurrency: int | None = None,
    slots: int | None = None,
    retries: int = 1,
    unload_magnitude: bool = True,
    tools: str = "none",
    working_dir: str | None = None,
    max_turns: int = 8,
) -> dict[str, Any]:
    """Run one instruction across many files (supports glob patterns) in parallel at the chosen `tier`.

    `tier` may be `tiny` (LFM3 1.7B), `fast` (Qwen3.5 4B, default), `smart` (Gemma 4 12B),
    or `heavy` (Qwen4 35B-A3B via Magnitude). Pass `slots` to override the backend's slot
    count (e.g., `slots=256` on `tiny` for large batches of short files/prompts). Set `tools`
    to `none` (default single-turn), `readonly` (`read_file`, `list_dir`, `glob_files`,
    `grep_search`), or `full` (adds `write_file`, `edit_file`, `run_command` scoped to
    `working_dir`) with `max_turns` (default 8, max 30). Skips binary files and truncates
    files larger
    than `max_chars_per_file`. Per user preference, ensure `monitor_running` is true (via
    `swarm_start` if needed), call `preview_status` first, and only call
    `preview_open(target={"kind": "environment-port", "port": 8090})` (with
    `reuseExistingTab=False` if another unrelated tab is open) if no tab is already on port
    8090 / titled `local-swarm`; leave the preview tab open.
    """
    async def _progress(done: int, total: int, active: int, agg_tps: float, _tid: str) -> None:
        try:
            await ctx.report_progress(
                done,
                total,
                f"[{tier}] {done}/{total} files done ({active} active, ~{agg_tps:.0f} tok/s) — http://127.0.0.1:8090",
            )
        except Exception:
            pass

    return await runner.map_files_swarm(
        paths=paths,
        instruction=instruction,
        system_prompt=system_prompt,
        tier=tier,
        thinking=thinking,
        json_schema=json_schema,
        max_tokens=max_tokens,
        max_chars_per_file=max_chars_per_file,
        concurrency=concurrency,
        slots=slots,
        retries=retries,
        unload_magnitude=unload_magnitude,
        tools=tools,
        working_dir=working_dir,
        max_turns=max_turns,
        on_progress=_progress,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
