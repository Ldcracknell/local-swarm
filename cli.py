"""Command-line management, benchmark, dashboard, and live terminal viewer for local-swarm."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

import backend
import monitor
import runner

_BENCH_TOPICS = [
    ("cache_invalidation", "def get_user(uid): return db.fetch(uid)", "Explain the main caching tradeoff."),
    ("sql_injection", "f'SELECT * FROM users WHERE name={name}'", "Identify the bug and safe fix."),
    ("race_condition", "if not exists(p): open(p, 'w').write(x)", "Identify the concurrency issue."),
    ("memory_leak", "handlers.append(lambda e: self.log(e))", "Explain how this retains memory."),
    ("off_by_one", "for i in range(len(arr) - 1): check(arr[i])", "Spot the boundary bug."),
    ("null_deref", "return user.profile.email.lower()", "List what can raise AttributeError."),
    ("float_eq", "if a + b == 0.3: return True", "Explain why equality fails for floats."),
    ("mutable_default", "def add(x, items=[]): items.append(x); return items", "Explain the Python gotcha."),
    ("re_dos", "re.match(r'(a+)+$', s)", "Explain catastrophic backtracking risk."),
    ("path_traversal", "open(os.path.join('/var/data', user_file))", "Identify the security risk."),
    ("unbounded_retry", "while True: try: call(); break; except: pass", "Identify the reliability flaw."),
    ("blocking_async", "async def f(): time.sleep(5)", "Explain the event loop problem."),
    ("silent_except", "try: save() except Exception: return None", "Explain why this hides bugs."),
    ("n_plus_one", "for o in orders: print(o.customer.name)", "Explain the ORM query issue."),
    ("weak_hash", "hashlib.md5(password.encode()).hexdigest()", "Explain why MD5 is unsafe for passwords."),
    ("cors_wildcard", "Access-Control-Allow-Origin: * with credentials", "Explain the browser policy issue."),
    ("shell_injection", "subprocess.run(f'ls {user_dir}', shell=True)", "Identify the risk and safe fix."),
    ("missing_timeout", "requests.get('https://api.example.com')", "Explain the failure mode."),
    ("timezone_naive", "datetime.now() - created_at", "Explain the timezone bug risk."),
    ("unclosed_file", "data = open(path).read()", "Explain the resource leak risk."),
    ("broad_lock", "with lock: result = http_post(payload)", "Explain the throughput problem."),
    ("weak_rng", "token = ''.join(random.choices(chars, k=16))", "Explain why random is unsuitable."),
    ("missing_index", "SELECT * FROM events WHERE user_id = ? ORDER BY ts", "Suggest an index."),
    ("json_big_int", "return {'id': 9007199254740993}", "Explain the JS precision risk."),
]

_BENCH_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string"},
        "severity": {"type": "string", "enum": ["low", "medium", "high"]},
        "summary": {"type": "string"},
        "fix": {"type": "string"},
    },
    "required": ["category", "severity", "summary", "fix"],
    "additionalProperties": False,
}


def cmd_models(_args: argparse.Namespace) -> None:
    print(json.dumps(backend.list_tiers(), indent=2))


def cmd_status(_args: argparse.Namespace) -> None:
    print(json.dumps(backend.backend_status(), indent=2))


def cmd_start(args: argparse.Namespace) -> None:
    monitor.ensure_monitor_running()
    res = backend.start_backend(
        tier=args.tier,
        slots=args.slots,
        ctx_size=args.ctx_size,
        per_slot_ctx=args.per_slot_ctx,
        idle_timeout_seconds=args.idle_timeout,
        unload_magnitude=not args.no_unload_magnitude,
    )
    print(json.dumps(res, indent=2))


def cmd_stop(args: argparse.Namespace) -> None:
    print(json.dumps(backend.stop_backend(include_magnitude=args.include_magnitude), indent=2))


def cmd_monitor(args: argparse.Namespace) -> None:
    action = args.action
    if action == "start":
        url = monitor.ensure_monitor_running()
        print(json.dumps({"running": monitor.is_monitor_healthy(), "url": url}, indent=2))
    elif action == "stop":
        print(json.dumps(monitor.stop_monitor(), indent=2))
    else:
        print(json.dumps({"running": monitor.is_monitor_healthy(), "url": monitor.MONITOR_URL}, indent=2))


def cmd_bench(args: argparse.Namespace) -> None:
    cfg = backend.resolve_tier(args.tier)
    n = args.n if args.n is not None else (args.slots if args.slots is not None else cfg["slots"])
    tasks = []
    for i in range(n):
        name, snippet, q = _BENCH_TOPICS[i % len(_BENCH_TOPICS)]
        tasks.append(
            {
                "id": f"{i:02d}-{name}",
                "prompt": f"Snippet:\n{snippet}\n\nTask: {q}",
            }
        )
    res = asyncio.run(
        runner.run_swarm_tasks(
            tasks=tasks,
            system_prompt=(
                "You are a concise code review worker. "
                "Respond strictly according to the JSON schema with crisp, accurate engineering advice."
            ),
            tier=args.tier,
            thinking=False,
            json_schema=_BENCH_SCHEMA,
            max_tokens=512,
            temperature=0.3,
            concurrency=args.concurrency,
            slots=args.slots,
            retries=1,
            unload_magnitude=not args.no_unload_magnitude,
            label=f"[{args.tier}] bench ({n} workers)",
        )
    )
    gpu = backend.get_gpu_memory()
    summary = {
        "dashboard_url": res["stats"]["dashboard_url"],
        "stats": res["stats"],
        "gpu_after": gpu,
        "sample_ok": next((r for r in res["results"] if r.get("ok")), None),
        "failures": [r for r in res["results"] if not r.get("ok")][:5],
    }
    print(json.dumps(summary, indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    tasks = [{"id": f"task-{i}", "prompt": p} for i, p in enumerate(args.prompts)]
    res = asyncio.run(
        runner.run_swarm_tasks(
            tasks=tasks,
            system_prompt=args.system or "",
            tier=args.tier,
            thinking=args.thinking,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            slots=args.slots,
            retries=args.retries,
            tools=args.tools,
            working_dir=args.cwd,
            max_turns=args.max_turns,
            unload_magnitude=not args.no_unload_magnitude,
            label=f"[{args.tier}] run ({len(tasks)}, tools={args.tools})",
        )
    )
    print(json.dumps(res, indent=2))


def _apply_event_local(view: dict[str, Any], ev: dict[str, Any]) -> None:
    etype = ev.get("type")
    if etype == "metrics":
        view["gpu"] = ev.get("gpu")
        view["slots_total"] = ev.get("slots_total")
        view["slots_busy"] = ev.get("slots_busy")
        view["backend_running"] = ev.get("backend_running", False)
    elif etype == "run_start":
        view["run"] = ev["run"]
    elif etype == "batch" and view.get("run") and view["run"]["run_id"] == ev.get("run_id"):
        tasks = view["run"].setdefault("tasks", {})
        for u in ev.get("updates", []):
            t = tasks.get(u.get("id"))
            if not t:
                continue
            kind = u.get("kind")
            if kind == "worker_start":
                t["status"] = "running"
                t["content"] = ""
                t["tokens"] = 0
                t["tps"] = 0.0
            elif kind == "worker_retry":
                t["status"] = "retrying"
                t["content"] = ""
            elif kind == "worker_delta":
                if t["status"] == "queued":
                    t["status"] = "running"
                if u.get("dc"):
                    t["content"] = (t.get("content") or "") + u["dc"]
                if isinstance(u.get("tok"), (int, float)):
                    t["tokens"] = int(u["tok"])
                if isinstance(u.get("tps"), (int, float)):
                    t["tps"] = float(u["tps"])
            elif kind == "worker_done":
                t["status"] = "ok" if u.get("ok") else "failed"
                if u.get("content") is not None:
                    t["content"] = u["content"]
                if isinstance(u.get("tokens"), (int, float)):
                    t["tokens"] = int(u["tokens"])
                if isinstance(u.get("tps"), (int, float)):
                    t["tps"] = float(u["tps"])
    elif etype == "run_end" and view.get("run") and view["run"]["run_id"] == ev.get("run_id"):
        view["run"]["status"] = ev.get("status", "done")
        view["run"]["ended_at"] = ev.get("ended_at", time.time())
        view["run"]["stats"] = ev.get("stats")


def _render_watch_frame(view: dict[str, Any]) -> str:
    cols, rows = shutil.get_terminal_size((110, 32))
    run = view.get("run")
    gpu = view.get("gpu")
    vram_s = (
        f"{gpu['used_mib']/1024:.1f}/{gpu['total_mib']/1024:.1f} GiB ({gpu['gpu_util_pct']}%)"
        if gpu
        else "n/a"
    )

    lines: list[str] = []
    if run:
        order = run.get("task_order") or list(run.get("tasks", {}).keys())
        tasks = run.get("tasks", {})
        total = len(order)
        done = sum(1 for i in order if tasks.get(i, {}).get("status") in ("ok", "failed"))
        failed = sum(1 for i in order if tasks.get(i, {}).get("status") == "failed")
        active = sum(1 for i in order if tasks.get(i, {}).get("status") in ("running", "retrying"))
        stats = run.get("stats")
        if stats and isinstance(stats.get("aggregate_tok_per_s"), (int, float)):
            agg_tps = float(stats["aggregate_tok_per_s"])
        else:
            tot_tok = sum(int(tasks.get(i, {}).get("tokens") or 0) for i in order)
            elapsed = max(0.25, (run.get("ended_at") or time.time()) - (run.get("started_at") or time.time()))
            agg_tps = tot_tok / elapsed

        tier_tag = f"[{run.get('tier', 'fast').upper()}] "
        lines.append(
            f"local-swarm live | {monitor.MONITOR_URL} | {tier_tag}run={run['run_id']} ({run.get('status')}) | "
            f"{done}/{total} done ({failed} err) | {active} active | {agg_tps:.1f} t/s | VRAM {vram_s}"[:cols]
        )
        bar_w = max(10, min(50, cols - 20))
        filled = int(round(bar_w * (done / total))) if total > 0 else 0
        bar = "#" * filled + "-" * (bar_w - filled)
        pct = (done / total * 100) if total > 0 else 0
        lines.append(f"[{bar}] {pct:5.1f}%  model={run.get('model','')}"[:cols])
        lines.append("-" * min(cols, 120))

        icons = {"queued": ".", "running": ">", "retrying": "~", "ok": "+", "failed": "!"}
        max_items = max(1, rows - 5)
        snip_w = max(16, cols - 48)
        for tid in order[:max_items]:
            t = tasks.get(tid, {})
            st = t.get("status", "queued")
            ic = icons.get(st, "?")
            tok = int(t.get("tokens") or 0)
            tps = float(t.get("tps") or 0.0)
            raw = (t.get("content") or t.get("error") or "").replace("\n", " ").strip()
            if len(raw) > snip_w:
                raw = "..." + raw[-(snip_w - 3):]
            tid_s = tid if len(tid) <= 24 else ("…" + tid[-23:])
            lines.append(f"[{ic}] {tid_s:<24} {tok:>4}t {tps:>6.1f} t/s  {raw}"[:cols])
        if len(order) > max_items:
            lines.append(f"... ({len(order) - max_items} more tasks; open {monitor.MONITOR_URL} to view all)")
    else:
        slots_s = (
            f"{view.get('slots_busy') or 0}/{view.get('slots_total') or 0} slots"
            if view.get("backend_running")
            else "llama-server stopped"
        )
        lines.append(f"local-swarm live | {monitor.MONITOR_URL} | {slots_s} | VRAM {vram_s}"[:cols])
        lines.append("Waiting for a swarm run (launch from Gemini Neon or `local-swarm bench --n 24`)...")

    return "\n".join(lines)


def cmd_watch(args: argparse.Namespace) -> None:
    monitor.ensure_monitor_running()
    with httpx.Client(timeout=5.0) as client:
        data = client.get(f"{monitor.MONITOR_URL}/api/state").json()
    latest = None
    for entry in data.get("runs", []):
        if entry.get("full"):
            latest = entry["full"]
            break
    view: dict[str, Any] = {
        "run": latest,
        "gpu": data.get("gpu"),
        "slots_total": data.get("slots_total"),
        "slots_busy": data.get("slots_busy"),
        "backend_running": data.get("backend_running", False),
    }

    if args.once:
        print(_render_watch_frame(view))
        return

    last_paint = 0.0
    sys.stdout.write("\x1b[?25l")
    try:
        sys.stdout.write("\x1b[2J\x1b[H" + _render_watch_frame(view) + "\n")
        sys.stdout.flush()
        with httpx.Client(timeout=None) as client:
            with client.stream("GET", f"{monitor.MONITOR_URL}/api/events") as resp:
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    _apply_event_local(view, ev)
                    now = time.monotonic()
                    if now - last_paint >= 0.15 or ev.get("type") in ("run_start", "run_end"):
                        last_paint = now
                        sys.stdout.write("\x1b[2J\x1b[H" + _render_watch_frame(view) + "\n")
                        sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[?25h\n")
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(prog="local-swarm", description="Manage the local Qwen3.5-4B swarm")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_models = sub.add_parser("models", help="List the 4 available swarm tiers and install status")
    p_models.set_defaults(func=cmd_models)

    p_status = sub.add_parser("status", help="Show swarm server and GPU status")
    p_status.set_defaults(func=cmd_status)

    p_start = sub.add_parser("start", help="Start or hot-swap the local swarm backend and dashboard")
    p_start.add_argument("--tier", choices=list(backend.TIERS.keys()), default=backend.DEFAULT_TIER)
    p_start.add_argument("--slots", type=int, default=None)
    p_start.add_argument("--ctx-size", type=int, default=None)
    p_start.add_argument("--per-slot-ctx", type=int, default=None)
    p_start.add_argument("--idle-timeout", type=int, default=backend.DEFAULT_IDLE_TIMEOUT)
    p_start.add_argument("--no-unload-magnitude", action="store_true")
    p_start.set_defaults(func=cmd_start)

    p_stop = sub.add_parser("stop", help="Stop the local llama-server swarm backend")
    p_stop.add_argument("--include-magnitude", action="store_true")
    p_stop.set_defaults(func=cmd_stop)

    p_mon = sub.add_parser("monitor", help="Manage the live browser dashboard server (:8090)")
    p_mon.add_argument("action", nargs="?", choices=["start", "stop", "status"], default="status")
    p_mon.set_defaults(func=cmd_monitor)

    p_watch = sub.add_parser("watch", help="Watch all workers streaming live in the terminal")
    p_watch.add_argument("--once", action="store_true", help="Print a single frame and exit")
    p_watch.set_defaults(func=cmd_watch)

    p_bench = sub.add_parser("bench", help="Run a parallel JSON-schema coding benchmark")
    p_bench.add_argument("--tier", choices=list(backend.TIERS.keys()), default=backend.DEFAULT_TIER)
    p_bench.add_argument("--n", type=int, default=None)
    p_bench.add_argument("--slots", type=int, default=None)
    p_bench.add_argument("--concurrency", type=int, default=None)
    p_bench.add_argument("--no-unload-magnitude", action="store_true")
    p_bench.set_defaults(func=cmd_bench)

    p_run = sub.add_parser("run", help="Run one or more prompts with optional multi-turn tool calling")
    p_run.add_argument("--tier", choices=list(backend.TIERS.keys()), default=backend.DEFAULT_TIER)
    p_run.add_argument("--tools", choices=["none", "readonly", "full"], default="none")
    p_run.add_argument("--cwd", default=None, help="Working directory for tool calls (defaults to current dir)")
    p_run.add_argument("--max-turns", type=int, default=8)
    p_run.add_argument("--slots", type=int, default=None)
    p_run.add_argument("--max-tokens", type=int, default=1024)
    p_run.add_argument("--temperature", type=float, default=0.2)
    p_run.add_argument("--retries", type=int, default=1)
    p_run.add_argument("--system", default="")
    p_run.add_argument("--thinking", action="store_true")
    p_run.add_argument("--no-unload-magnitude", action="store_true")
    p_run.add_argument("prompts", nargs="+", help="One or more prompts to run in parallel")
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
