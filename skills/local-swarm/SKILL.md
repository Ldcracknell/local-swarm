---
name: local-swarm
description: >-
  ONLY activate when the user explicitly asks to use `local-swarm` or the local
  worker swarm. Provides the 4-tier local RTX 5070 model routing guide
  (tiny/fast/smart/heavy), funnel-wave workflow, and T3 Code live dashboard
  preference. Do not load this skill or invoke `local-swarm` tools unless the
  user asks for it.
---

# Local Swarm (`local-swarm` MCP)

You are the **Boss** and have access to a 4-tier local worker swarm running on this machine's RTX 5070 (12 GB VRAM) via the `local-swarm` MCP server at zero cloud token cost.

Use `local-swarm` to offload parallel, high-volume, or repetitive work (repo-wide audits, file classification/triage, structured JSON extraction, summarization, test drafting, batch reviews) **and** multi-turn tool-using subtasks (codebase exploration, targeted edits, running checks/tests) on any tier. **Do not** send trivial 1-file tasks to the swarm unless the user wants local execution; you handle top-level orchestration and final verification.

## Available Tiers (`tier` parameter)

Call `swarm_models` if you want to verify installed tiers, live slots, or VRAM state.

| Tier | Model | Parallel Slots (Rec / Max) | Avg Budget & `max_tokens` | Best For |
| :--- | :--- | :--- | :--- | :--- |
| `tiny` | `LFM3-1.7B-QAD-Q4_0` | 64 rec / 256 max (262K ctx) | ~4K @ 64 / ~1K @ 256 · `max_tokens` `128–512` | Ultra-fast triage, filtering, tagging, simple JSON extraction; pass `slots=256` for huge batches of short prompts. |
| `fast` *(default)* | `Qwen3.5-4B-UD-Q4_K_XL` | 24 rec / 48 max (131K ctx) | ~5.4K @ 24 / ~2.7K @ 48 · `max_tokens` `512–1024` | Balanced workhorse for repo audits, summaries, boilerplate/test drafting, general subtasks. |
| `smart` | `gemma-4-12B-it-qat-UD-Q4_K_XL` | 8 rec / 12 max (65K ctx) | ~8.2K @ 8 / ~5.4K @ 12 · `max_tokens` `1024–2048` | Harder code analysis, subtle bug hunting, nuanced reviews, deeper reasoning. |
| `heavy` | `Qwen4-35B-A3B-NVFP4` *(Magnitude)* | 2 rec / 2 max (512K ctx) | up to 512K · `max_tokens` `2048–4096+` | Senior local second opinion / deep review without cloud quota (~25–30s cold load). |

## How to Use It Well

- **Funnel pattern:** Scan broadly with `tiny` or `fast`, escalate only flagged/tricky items to `smart`, and reserve `heavy` (or yourself) for final review and code edits.
- **Right tool:** Use `swarm_map_files` for per-file fan-out (supports globs) and `swarm_run` for arbitrary prompts.
- **Fast & reliable outputs:** Keep `system_prompt` identical across a batch (enables KV prefix caching), pass `json_schema` whenever you need structured output, and leave `thinking=False` unless a step genuinely needs reasoning.
- **Tool calling (`tools`, `working_dir`, `max_turns`):** Any tier (`tiny`, `fast`, `smart`, `heavy`) can run multi-turn tool loops with live call traces on `http://127.0.0.1:8090`:
  - `tools="none"` *(default)*: fastest single-turn fan-out for pure text/JSON batches.
  - `tools="readonly"` (`read_file`, `list_dir`, `glob_files`, `grep_search`): safe across parallel workers so they can inspect related files and follow imports on their own. Always pass `working_dir`.
  - `tools="full"` (adds `write_file`, `edit_file`, `run_command`): lets workers edit files and run commands/tests inside `working_dir` (writes are scoped to `working_dir`). When running multiple `tools="full"` workers concurrently, assign disjoint files/dirs so they don't overwrite each other.
  - Tune `max_turns` (default `8`, max `30`) for deeper multi-step tasks.
- **Standalone agentic Qwen4 (worktree):** For full autonomous multi-turn coding with `Qwen4 35B-A3B` in an isolated git worktree, you can also use T3 Code's `delegate_task` targeting `opencode` (connected to Magnitude). Call `swarm_stop` first if `llama-server` is holding VRAM.
- **Token budgets (`max_tokens`):** Default `max_tokens` is `1024`. Each `llama-server` slot caps at `16K` (`per_slot_ctx`) while sharing the tier's unified KV pool (`ctx_size / active_slots` for prompt + output combined). Tighten `max_tokens` to **`128–384`** on `tiny` at `slots=256` (with short prompts) to prevent KV pressure and `finish=length` JSON truncation; raise `max_tokens` to **`2048–4096`** whenever `thinking=True` (reasoning tokens count against `max_tokens`) or when generating long code/reviews on `smart`/`heavy`.
- **High-concurrency `tiny` (`slots=256`):** Default `64` slots (~5.2 GiB VRAM) is best for general `tiny` work. Pass `slots=256` (on `swarm_run`, `swarm_map_files`, or `swarm_start`) when blasting >64 short prompts (measured 5.75 GiB VRAM, ~814 tok/s; raise `ctx_size=524288` via `swarm_start` if prompts need ~2K avg tokens each).
- **Tier switching & VRAM:** Switching `tier` hot-swaps automatically (stopping `llama-server` or unloading Magnitude as needed). Group work by tier to avoid repeated swaps — especially with `heavy`'s ~25–30s cold load. `llama-server` auto-unloads after 15 minutes idle (or call `swarm_stop` to free VRAM immediately).

## Live Dashboard Preference

The live worker dashboard runs at `http://127.0.0.1:8090` (0 MB VRAM). Whenever you invoke `swarm_run` or `swarm_map_files`:

1. Ensure the dashboard server on port `8090` is running (`swarm_start` if `swarm_status` reports `monitor_running: false`).
2. If T3 Code preview tools (`preview_status` / `preview_open`) are available:
   - Call `preview_status` **first** and inspect `url` and every entry in `tabs`.
   - If a tab is **already open** on port `8090` (`localhost:8090` or `127.0.0.1:8090`, or title contains `local-swarm`), **do not call `preview_open`** — the dashboard updates live via SSE automatically.
   - Only if **no** tab is on port `8090`, call `preview_open` with `{"target": {"kind": "environment-port", "port": 8090}}` (and pass `"reuseExistingTab": false` if another unrelated tab is already open so you don't replace it) right before invoking `swarm_run` or `swarm_map_files`.
3. Leave the swarm dashboard preview tab open after replying so the user can inspect the live workers and finished results.
