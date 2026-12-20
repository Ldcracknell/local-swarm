# local-swarm

A 4-tier local continuous-batching worker swarm MCP server (`stdio`) with a live SSE browser dashboard and terminal viewer — designed for a **Boss + Local Swarm** workflow on a single 12 GB consumer GPU (calibrated on an RTX 5070).

A frontier/cloud model (or any MCP client) acts as the **Boss**, decomposing work into narrow, verifiable subtasks and fanning them out across local GPU workers at zero API cost.

## Worker Tiers

| Tier | Model | Engine | Default Slots | Context | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`tiny`** | `LFM3-1.7B-QAD-Q4_0` (1.05 GB) | `llama-server` | **64** | 262K unified | Mega-swarm triage, classification, JSON extraction |
| **`fast`** *(default)* | `Qwen3.5-4B-UD-Q4_K_XL` (2.91 GB) | `llama-server` | **24** | 131K unified | Repo-wide audits, summaries, test drafting |
| **`smart`** | `gemma-4-12B-it-qat-UD-Q4_K_XL` (6.72 GB) | `llama-server` | **8** | 65K unified | Harder coding, subtle bug hunting, deeper reasoning |
| **`heavy`** | `Qwen4-35B-A3B-NVFP4` | `magnitude` | **2** | 512K | Senior local second-opinion / deep review |

Tiers hot-swap automatically on demand (and coordinate VRAM with [Magnitude](https://magnitude.dev) so `llama-server` and Magnitude don't fight over the GPU).

### Verified RTX 5070 (12 GB) Benchmarks
Strict JSON-schema streaming runs:
- **`tiny`**: 64/64 ok in 14.9s (**821.1 tok/s** aggregate, 5.2 GiB total VRAM)
- **`fast`**: 24/24 ok in 11.2s (**206.9 tok/s** aggregate, 8.4 GiB total VRAM)
- **`smart`**: 8/8 ok in 4.5s (**184.7 tok/s** aggregate, 10.4 GiB total VRAM)
- **`heavy`**: 2/2 ok in 7.3s warm (**47.1 tok/s** aggregate; ~27s cold load)

## Setup

### 1. Install dependencies
Requires Python `>=3.11`, [`uv`](https://docs.astral.sh/uv/), and a CUDA-enabled `llama-server` binary (auto-discovered from `LOCAL_SWARM_LLAMA_BIN`, `PATH`, or `~/.lmstudio/extensions/backends/`).

```bash
uv sync
```

### 2. Download models into `~/models/local-swarm`
```bash
mkdir -p ~/models/local-swarm
curl -fSL -C - -o ~/models/local-swarm/LFM3-1.7B-QAD-Q4_0.gguf \
  "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf"
curl -fSL -C - -o ~/models/local-swarm/Qwen3.5-4B-UD-Q4_K_XL.gguf \
  "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-UD-Q4_K_XL.gguf"
curl -fSL -C - -o ~/models/local-swarm/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \
  "https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF/resolve/main/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"
```
Override paths with `LOCAL_SWARM_MODELS_DIR` and `LOCAL_SWARM_LLAMA_BIN` if needed.

For the optional `heavy` tier, install Magnitude and pull `magnitudedev/Qwen4-35B-A3B-GGUF:NVFP4`.

### 3. Register as an MCP server
Command: `<repo>/.venv/bin/python`
Args: `["<repo>/server.py"]`

Exposed MCP tools:
- `swarm_models` — list tiers, install status, default slots, and active tier
- `swarm_status` — server state, active tier, slots, VRAM, dashboard URL, Magnitude status
- `swarm_start` — start or hot-swap to a tier (`tiny`, `fast`, `smart`, `heavy`)
- `swarm_stop` — stop `llama-server` (and optionally Magnitude) to free VRAM
- `swarm_run` — fan out prompts in parallel with shared prefix caching, optional `json_schema`, and `thinking`
- `swarm_map_files` — apply one instruction across files/globs in parallel

### 4. Link the Agent Skill (optional, opt-in)
`skills/local-swarm/SKILL.md` teaches agents the 4-tier routing table, funnel-wave pattern, and live dashboard preference — and only activates when you explicitly ask to use `local-swarm`:

```bash
mkdir -p ~/.agents/skills
ln -s /path/to/local-swarm/skills/local-swarm ~/.agents/skills/local-swarm
```

`~/.agents/skills/` is natively discovered by Antigravity, Codex, and OpenCode (for Claude Code, also symlink `~/.claude/skills/local-swarm`).

## CLI Usage

```bash
local-swarm models                 # List tiers and install status
local-swarm status                 # Server, VRAM, and Magnitude status
local-swarm start --tier fast      # Start or hot-swap backend + dashboard
local-swarm bench --tier tiny      # Parallel JSON-schema benchmark (defaults to tier slots)
local-swarm watch                  # Live ANSI terminal stream viewer
local-swarm monitor status         # Manage live dashboard server (start|stop|status)
local-swarm stop                   # Release VRAM (auto-stops after 15 min idle)
```

## Live Dashboard

Runs automatically on **`http://127.0.0.1:8090`** (uses 0 MB VRAM). Shows every worker streaming live token-by-token via SSE with per-worker/aggregate TPS, tier badges (`TINY` / `FAST` / `SMART` / `HEAVY`), run history (latest 20 runs), click-to-inspect modal, VRAM/GPU util bar, and a **Stop GPU** button.

## Architecture

- `backend.py` — 4-tier registry, `llama-server` / Magnitude lifecycle, idle reaper, hot-swap & VRAM guards
- `runner.py` — async SSE-streaming fan-out, prefix caching, strict JSON schema parsing, 80ms coalesced telemetry
- `monitor.py` — Starlette/Uvicorn SSE event hub (`127.0.0.1:8090`) + `nvidia-smi` / slot polling
- `dashboard.html` — zero-dependency single-page live dashboard UI
- `server.py` — MCP `stdio` server (`mcp` 2.x `MCPServer`) with progress notifications
- `cli.py` — CLI wrapper including `local-swarm watch`
- `skills/local-swarm/SKILL.md` — opt-in cross-tool Agent Skill for Boss routing and live dashboard workflow
