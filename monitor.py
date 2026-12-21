"""Live event hub and browser dashboard server for local-swarm (127.0.0.1:8090)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backend

ROOT_DIR = Path(__file__).resolve().parent
DASHBOARD_FILE = ROOT_DIR / "dashboard.html"
MONITOR_HOST = "127.0.0.1"
MONITOR_PORT = 8090
MONITOR_URL = f"http://{MONITOR_HOST}:{MONITOR_PORT}"
MONITOR_STATE_FILE = ROOT_DIR / "monitor.json"
MONITOR_LOG_FILE = ROOT_DIR / "monitor.log"
MAX_RUNS = 20

_prev_cpu: tuple[int, int] | None = None


def _read_cpu_times() -> tuple[int, int] | None:
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            first = f.readline()
        if not first.startswith("cpu "):
            return None
        vals = [int(x) for x in first.split()[1:]]
        if len(vals) < 4:
            return None
        total = sum(vals)
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return (total, idle)
    except Exception:
        return None


def _read_ram_info() -> dict[str, Any] | None:
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = int(parts[1])
        total_kb = info.get("MemTotal")
        if not total_kb or total_kb <= 0:
            return None
        if "MemAvailable" in info:
            avail_kb = info["MemAvailable"]
        else:
            avail_kb = info.get("MemFree", 0) + info.get("Buffers", 0) + info.get("Cached", 0)
        used_kb = max(0, total_kb - avail_kb)
        return {
            "ram_used_mib": round(used_kb / 1024),
            "ram_total_mib": round(total_kb / 1024),
            "ram_pct": round((used_kb / total_kb) * 100.0, 1),
        }
    except Exception:
        return None


def get_system_metrics() -> dict[str, Any]:
    """Return host CPU utilization (%) and RAM usage (MiB / %) using /proc."""
    global _prev_cpu
    curr = _read_cpu_times()
    cpu_pct: float | None = None
    if curr is not None:
        if _prev_cpu is not None:
            dt = curr[0] - _prev_cpu[0]
            di = curr[1] - _prev_cpu[1]
            if dt > 0:
                cpu_pct = round(max(0.0, min(100.0, (1.0 - di / dt) * 100.0)), 1)
        _prev_cpu = curr
    out: dict[str, Any] = {
        "cpu_pct": cpu_pct,
        "cpu_cores": os.cpu_count() or 0,
    }
    ram = _read_ram_info()
    if ram:
        out.update(ram)
    return out


_prev_cpu = _read_cpu_times()


class MonitorHub:
    def __init__(self) -> None:
        self.runs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.active_run_id: str | None = None
        self.subscribers: set[asyncio.Queue[str]] = set()
        self.metrics: dict[str, Any] = {
            "gpu": None,
            "system": None,
            "slots_total": None,
            "slots_busy": None,
            "backend_running": False,
        }

    def _summarize(self, run: dict[str, Any]) -> dict[str, Any]:
        tasks = run.get("tasks", {})
        completed = sum(1 for t in tasks.values() if t.get("status") in ("ok", "failed"))
        return {
            "run_id": run["run_id"],
            "tier": run.get("tier", "fast"),
            "engine": run.get("engine", "llama-server"),
            "label": run.get("label", run["run_id"]),
            "model": run.get("model"),
            "concurrency": run.get("concurrency"),
            "thinking": run.get("thinking", False),
            "tools": run.get("tools", "none"),
            "status": run.get("status", "running"),
            "total": len(run.get("task_order", [])),
            "completed": completed,
            "started_at": run.get("started_at"),
            "ended_at": run.get("ended_at"),
            "stats": run.get("stats"),
        }

    def broadcast(self, event: dict[str, Any]) -> None:
        payload = json.dumps(event, separators=(",", ":"))
        dead: list[asyncio.Queue[str]] = []
        for q in list(self.subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self.subscribers.discard(q)

    def ingest(self, event: dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "run_start":
            run = event["run"]
            rid = run["run_id"]
            self.runs[rid] = run
            self.runs.move_to_end(rid)
            while len(self.runs) > MAX_RUNS:
                self.runs.popitem(last=False)
            self.active_run_id = rid
            self.broadcast(event)
            return

        if etype == "batch":
            rid = event.get("run_id")
            run = self.runs.get(rid)
            if run is not None:
                tasks = run.setdefault("tasks", {})
                for u in event.get("updates", []):
                    t = tasks.get(u.get("id"))
                    if t is None:
                        continue
                    kind = u.get("kind")
                    if kind == "worker_start":
                        t["status"] = "running"
                        t["attempts"] = u.get("attempts", t.get("attempts", 1))
                        t["started_at"] = u.get("ts", time.time())
                        t["content"] = ""
                        t["reasoning"] = ""
                        t["error"] = None
                        t["tool_calls"] = []
                        t["tokens"] = 0
                        t["tps"] = 0.0
                        t["latency_s"] = None
                    elif kind == "worker_retry":
                        t["status"] = "retrying"
                        t["attempts"] = u.get("attempts", t.get("attempts", 1) + 1)
                        t["error"] = u.get("error")
                        t["content"] = ""
                        t["reasoning"] = ""
                        t["tool_calls"] = []
                    elif kind == "worker_tool":
                        if t["status"] == "queued":
                            t["status"] = "running"
                        tool_ev = u.get("tool")
                        if isinstance(tool_ev, dict):
                            tc_list = t.setdefault("tool_calls", [])
                            if len(tc_list) < 60:
                                tc_list.append(tool_ev)
                    elif kind == "worker_delta":
                        if t["status"] == "queued":
                            t["status"] = "running"
                        if u.get("dc"):
                            t["content"] = (t.get("content") or "") + u["dc"]
                        if u.get("dr"):
                            t["reasoning"] = (t.get("reasoning") or "") + u["dr"]
                        if isinstance(u.get("tok"), (int, float)):
                            t["tokens"] = int(u["tok"])
                        if isinstance(u.get("tps"), (int, float)):
                            t["tps"] = float(u["tps"])
                    elif kind == "worker_done":
                        t["status"] = "ok" if u.get("ok") else "failed"
                        if u.get("content") is not None:
                            t["content"] = u["content"]
                        if u.get("reasoning") is not None:
                            t["reasoning"] = u["reasoning"]
                        if "parsed_json" in u:
                            t["parsed_json"] = u["parsed_json"]
                        if u.get("tool_calls") is not None:
                            t["tool_calls"] = u["tool_calls"]
                        t["error"] = u.get("error")
                        if isinstance(u.get("tokens"), (int, float)):
                            t["tokens"] = int(u["tokens"])
                        if isinstance(u.get("prompt_tokens"), (int, float)):
                            t["prompt_tokens"] = int(u["prompt_tokens"])
                        if isinstance(u.get("tps"), (int, float)):
                            t["tps"] = float(u["tps"])
                        if isinstance(u.get("latency_s"), (int, float)):
                            t["latency_s"] = float(u["latency_s"])
                        if isinstance(u.get("attempts"), int):
                            t["attempts"] = u["attempts"]
                        t["finished_at"] = u.get("ts", time.time())
            self.broadcast(event)
            return

        if etype == "run_end":
            rid = event.get("run_id")
            run = self.runs.get(rid)
            if run is not None:
                run["status"] = event.get("status", "done")
                run["ended_at"] = event.get("ended_at", time.time())
                run["stats"] = event.get("stats")
            if self.active_run_id == rid:
                self.active_run_id = None
            self.broadcast(event)

    def snapshot(self) -> dict[str, Any]:
        runs_desc = list(reversed(self.runs.values()))
        latest_id = self.active_run_id or (runs_desc[0]["run_id"] if runs_desc else None)
        entries = []
        for r in runs_desc:
            item: dict[str, Any] = {"summary": self._summarize(r)}
            if r["run_id"] == latest_id:
                item["full"] = r
            entries.append(item)
        return {
            "dashboard_url": MONITOR_URL,
            "active_run_id": self.active_run_id,
            "runs": entries,
            **self.metrics,
        }


hub = MonitorHub()


async def _poll_metrics_once() -> None:
    gpu, sys_metrics, healthy, slots, mag_active = await asyncio.gather(
        asyncio.to_thread(backend.get_gpu_memory),
        asyncio.to_thread(get_system_metrics),
        asyncio.to_thread(backend.is_healthy, 1.0),
        asyncio.to_thread(backend.fetch_slots, 1.0),
        asyncio.to_thread(backend.get_magnitude_active_model),
    )
    slots_total = len(slots) if slots is not None else None
    slots_busy = sum(1 for s in slots if s.get("is_processing")) if slots is not None else None
    active_tier = None
    if healthy:
        st = backend.read_state() or {}
        active_tier = st.get("tier") or backend.DEFAULT_TIER
    elif mag_active:
        active_tier = "heavy" if "Qwen4-35B-A3B" in mag_active else None
    hub.metrics = {
        "gpu": gpu,
        "system": sys_metrics,
        "backend_running": healthy,
        "active_tier": active_tier,
        "magnitude_active_model": mag_active,
        "slots_total": slots_total,
        "slots_busy": slots_busy,
    }
    hub.broadcast({"type": "metrics", **hub.metrics})


async def _metrics_loop() -> None:
    while True:
        try:
            await _poll_metrics_once()
        except Exception:
            pass
        await asyncio.sleep(1.0)


@asynccontextmanager
async def lifespan(_app: Starlette):
    task = asyncio.create_task(_metrics_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def index(_request: Request) -> Response:
    if not DASHBOARD_FILE.exists():
        return HTMLResponse("<h1>dashboard.html missing</h1>", status_code=500)
    return HTMLResponse(DASHBOARD_FILE.read_text(encoding="utf-8"))


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


async def api_state(_request: Request) -> JSONResponse:
    return JSONResponse(hub.snapshot())


async def api_run(request: Request) -> JSONResponse:
    rid = request.path_params["run_id"]
    run = hub.runs.get(rid)
    if run is None:
        return JSONResponse({"error": "run not found"}, status_code=404)
    return JSONResponse(run)


async def api_ingest(request: Request) -> JSONResponse:
    body = await request.json()
    if isinstance(body, list):
        for ev in body:
            if isinstance(ev, dict):
                hub.ingest(ev)
    elif isinstance(body, dict):
        hub.ingest(body)
    return JSONResponse({"ok": True})


async def api_events(request: Request) -> StreamingResponse:
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=256)
    hub.subscribers.add(queue)

    async def gen():
        try:
            yield f"data: {json.dumps({'type': 'metrics', **hub.metrics})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {msg}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            hub.subscribers.discard(queue)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def api_stop_backend(_request: Request) -> JSONResponse:
    llama_up = await asyncio.to_thread(backend.is_healthy, 1.0)
    result = await asyncio.to_thread(backend.stop_backend, not llama_up)
    await _poll_metrics_once()
    return JSONResponse(result)


app = Starlette(
    routes=[
        Route("/", index),
        Route("/health", health),
        Route("/api/state", api_state),
        Route("/api/run/{run_id}", api_run),
        Route("/api/ingest", api_ingest, methods=["POST"]),
        Route("/api/events", api_events),
        Route("/api/stop-backend", api_stop_backend, methods=["POST"]),
    ],
    lifespan=lifespan,
)


def is_monitor_healthy(timeout: float = 1.0) -> bool:
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(f"{MONITOR_URL}/health")
            return r.status_code == 200
    except Exception:
        return False


def ensure_monitor_running(wait_seconds: float = 8.0) -> str:
    """Start monitor.py detached if not already healthy and return its URL."""
    if is_monitor_healthy():
        return MONITOR_URL

    ROOT_DIR.mkdir(parents=True, exist_ok=True)
    log_handle = open(MONITOR_LOG_FILE, "a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve())],
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    finally:
        log_handle.close()

    MONITOR_STATE_FILE.write_text(
        json.dumps({"pid": proc.pid, "url": MONITOR_URL, "started_at": time.time()}, indent=2) + "\n",
        encoding="utf-8",
    )

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        if is_monitor_healthy(timeout=0.8):
            return MONITOR_URL
        time.sleep(0.2)
    return MONITOR_URL


def stop_monitor() -> dict[str, Any]:
    stopped = False
    try:
        data = json.loads(MONITOR_STATE_FILE.read_text(encoding="utf-8"))
        pid = int(data.get("pid") or 0)
        if pid:
            stopped = backend._terminate_pid(pid, "monitor.py", grace_seconds=3.0)
    except Exception:
        pass
    try:
        MONITOR_STATE_FILE.unlink(missing_ok=True)
    except Exception:
        pass
    return {"stopped": stopped, "running": is_monitor_healthy(timeout=0.8), "url": MONITOR_URL}


if __name__ == "__main__":
    uvicorn.run(app, host=MONITOR_HOST, port=MONITOR_PORT, log_level="warning")
