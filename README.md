# local-swarm

Run dozens of local LLM prompts in parallel on a single GPU via MCP.

Use a strong cloud model (in Antigravity, Codex, OpenCode, Claude, etc.) as the coordinator, and hand off repetitive or bulk work — file audits, classification, JSON extraction, summaries, test drafting — to local models on your GPU for free.

Built for a single 12 GB GPU (tested on an RTX 5070), with 4 model tiers that swap automatically and a live web dashboard at `http://127.0.0.1:8090`.

## Model Tiers

| Tier | Model | Engine | Parallel Slots (Rec / Max) | Context | RTX 5070 Benchmark | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`tiny`** | `LFM3-1.7B-QAD-Q4_0` (1.05 GB) | `llama-server` | 64 / 256 | 262K | 821 tok/s · 5.2 GiB | High-volume triage, tagging, simple JSON extraction |
| **`fast`** *(default)* | `Qwen3.5-4B-UD-Q4_K_XL` (2.91 GB) | `llama-server` | 24 / 48 | 131K | 207 tok/s · 8.4 GiB | Repo audits, summaries, test drafting, general tasks |
| **`smart`** | `gemma-4-12B-it-qat-UD-Q4_K_XL` (6.72 GB) | `llama-server` | 8 / 12 | 65K | 185 tok/s · 10.4 GiB | Harder code analysis, bug hunting, deeper reasoning |
| **`heavy`** | `Qwen4-35B-A3B-NVFP4` | `magnitude` | 2 / 2 | 512K | 47 tok/s · ~27s cold load | Senior local second opinions without cloud quota |

Switching tiers automatically swaps the active model and coordinates VRAM between `llama-server` and [Magnitude](https://magnitude.dev). `llama-server` unloads itself after 15 minutes idle. Pass `slots=256` on `tiny` for huge batches of short prompts (~5.75 GiB VRAM, 814 tok/s measured on RTX 5070).

## Setup

**Requirements:** Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and a CUDA `llama-server` binary (auto-detected from `LOCAL_SWARM_LLAMA_BIN`, `PATH`, or `~/.lmstudio/extensions/backends/`).

### 1. Install dependencies
```bash
uv sync
```

### 2. Download models
By default, models load from `~/models/local-swarm` (override with `LOCAL_SWARM_MODELS_DIR`):

```bash
mkdir -p ~/models/local-swarm
curl -fSL -C - -o ~/models/local-swarm/LFM3-1.7B-QAD-Q4_0.gguf \
  "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf"
curl -fSL -C - -o ~/models/local-swarm/Qwen3.5-4B-UD-Q4_K_XL.gguf \
  "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-UD-Q4_K_XL.gguf"
curl -fSL -C - -o ~/models/local-swarm/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \
  "https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF/resolve/main/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"
```

For the optional `heavy` tier, install [Magnitude](https://magnitude.dev) and pull `magnitudedev/Qwen4-35B-A3B-GGUF:NVFP4`.

### 3. Register the MCP server
Point your MCP client at:
- **Command:** `<repo>/.venv/bin/python`
- **Args:** `["<repo>/server.py"]`

MCP tools exposed:
- `swarm_models` — list tiers, whether each model is installed, slot counts, and active tier
- `swarm_status` — check running tier, active slots, GPU VRAM, dashboard URL, and Magnitude status
- `swarm_start` — start or switch to a tier (`tiny`, `fast`, `smart`, `heavy`)
- `swarm_stop` — stop `llama-server` (and optionally Magnitude) to free VRAM immediately
- `swarm_run` — run prompts in parallel (supports shared `system_prompt`, `json_schema`, `thinking`, `slots`, and tool calling via `tools="none"|"readonly"|"full"`, `working_dir`, `max_turns`)
- `swarm_map_files` — run one instruction across multiple files or globs in parallel (supports `slots`, `tools`, `working_dir`, and `max_turns`)

### 4. Link the opt-in Agent Skill *(optional)*
`skills/local-swarm/SKILL.md` gives agents the tier guide and dashboard workflow **only when you explicitly ask to use `local-swarm`** (stays dormant otherwise):

```bash
mkdir -p ~/.agents/skills
ln -s /path/to/local-swarm/skills/local-swarm ~/.agents/skills/local-swarm
```

`~/.agents/skills/` is auto-discovered by Antigravity, Codex, and OpenCode. For Claude Code, also link `~/.claude/skills/local-swarm`.

## Dashboard & CLI

The browser dashboard starts automatically at **`http://127.0.0.1:8090`** (uses 0 MB VRAM). It shows live streaming output for each worker, throughput, past runs, GPU usage, and a **Stop GPU** button.

```bash
local-swarm models              # List tiers and install status
local-swarm status              # Running tier, VRAM, and Magnitude status
local-swarm start --tier fast          # Start or switch backend + dashboard (add --slots N to override)
local-swarm bench --tier tiny --slots 256  # Run a parallel JSON benchmark (up to 256 workers on tiny)
local-swarm run --tier smart --tools full --cwd . "Fix the bug in foo.py and run pytest"
local-swarm watch                          # Watch workers live in the terminal
local-swarm monitor status      # Manage dashboard server (start|stop|status)
local-swarm stop                # Free GPU memory now
```

## Files

- `server.py` — MCP server exposing the `swarm_*` tools
- `backend.py` — tier config, `llama-server` / Magnitude switching, VRAM checks, and idle timeout
- `tools.py` — multi-turn worker tools (`readonly`: read/list/glob/grep; `full`: + write/edit/run_command) with per-file locks
- `runner.py` — parallel request runner, multi-turn tool loop, JSON schema parsing, and dashboard progress updates
- `monitor.py` — background dashboard server on port `8090`
- `dashboard.html` — web UI for live workers and run history
- `cli.py` — `local-swarm` CLI and terminal watcher
- `skills/local-swarm/SKILL.md` — opt-in skill for AI coding agents
