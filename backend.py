"""GPU lifecycle, 4-tier model registry, and hot-swap management for local-swarm."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent


def _resolve_models_dir() -> Path:
    env_dir = os.environ.get("LOCAL_SWARM_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    home_dir = Path.home() / "models" / "local-swarm"
    local_dir = ROOT_DIR / "models"
    if home_dir.exists() or not local_dir.exists():
        return home_dir
    return local_dir


def _find_llama_server() -> Path:
    env_bin = os.environ.get("LOCAL_SWARM_LLAMA_BIN")
    if env_bin:
        return Path(env_bin).expanduser()
    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)
    backends_root = Path.home() / ".lmstudio" / "extensions" / "backends"
    if backends_root.exists():
        cuda_hits = sorted(backends_root.glob("llama.cpp-*-cuda*/llama-server"), reverse=True)
        if cuda_hits:
            return cuda_hits[0]
        any_hits = sorted(backends_root.glob("llama.cpp-*/llama-server"), reverse=True)
        if any_hits:
            return any_hits[0]
    return Path("llama-server")


MODELS_DIR = _resolve_models_dir()
LLAMA_BIN = _find_llama_server()
LLAMA_DIR = LLAMA_BIN.parent

PORT = 8089
HOST = "127.0.0.1"
BASE_URL = f"http://{HOST}:{PORT}"
MAGNITUDE_BASE_URL = "http://127.0.0.1:10100"
DASHBOARD_URL = "http://127.0.0.1:8090"

STATE_FILE = ROOT_DIR / "state.json"
LAST_USED_FILE = ROOT_DIR / "last_used"
LOG_FILE = ROOT_DIR / "llama-server.log"

DEFAULT_TIER = "fast"
DEFAULT_MODEL = MODELS_DIR / "Qwen3.5-4B-UD-Q4_K_XL.gguf"
DEFAULT_SLOTS = 24
DEFAULT_CTX_SIZE = 131072
DEFAULT_PER_SLOT_CTX = 16384
DEFAULT_IDLE_TIMEOUT = 900

TIERS: dict[str, dict[str, Any]] = {
    "tiny": {
        "tier": "tiny",
        "engine": "llama-server",
        "model_path": MODELS_DIR / "LFM3-1.7B-QAD-Q4_0.gguf",
        "model_name": "LFM3-1.7B-QAD-Q4_0",
        "slots": 64,
        "max_slots": 256,
        "ctx_size": 262144,
        "per_slot_ctx": 16384,
        "min_free_vram_mib": 3500,
        "description": "Ultra-fast mega-swarm (1.05 GB LFM3 1.7B, 64 rec / 256 max slots) for high-volume triage, classification, JSON extraction, and filtering.",
    },
    "fast": {
        "tier": "fast",
        "engine": "llama-server",
        "model_path": MODELS_DIR / "Qwen3.5-4B-UD-Q4_K_XL.gguf",
        "model_name": "Qwen3.5-4B-UD-Q4_K_XL",
        "slots": 24,
        "max_slots": 48,
        "ctx_size": 131072,
        "per_slot_ctx": 16384,
        "min_free_vram_mib": 7000,
        "description": "Balanced default workhorse (2.91 GB Qwen3.5 4B, 24 rec / 48 max slots) for repo audits, summaries, test drafting, and general coding subtasks.",
    },
    "smart": {
        "tier": "smart",
        "engine": "llama-server",
        "model_path": MODELS_DIR / "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf",
        "model_name": "gemma-4-12B-it-qat-UD-Q4_K_XL",
        "slots": 8,
        "max_slots": 12,
        "ctx_size": 65536,
        "per_slot_ctx": 16384,
        "min_free_vram_mib": 8200,
        "description": "Smarter mini-swarm (6.72 GB Gemma 4 12B, 8 rec / 12 max slots) for harder coding, subtle bug hunting, and deeper reasoning.",
    },
    "heavy": {
        "tier": "heavy",
        "engine": "magnitude",
        "base_url": MAGNITUDE_BASE_URL,
        "model_id": "hf:magnitudedev/Qwen4-35B-A3B-GGUF/NVFP4/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf",
        "model_name": "Qwen4-35B-A3B-NVFP4",
        "slots": 2,
        "max_slots": 2,
        "ctx_size": 524288,
        "per_slot_ctx": 524288,
        "min_free_vram_mib": 6500,
        "description": "Senior local reviewer (Qwen4 35B-A3B NVFP4 via Magnitude, 2 rec / 2 max slots, ~25-30s cold load) for deep second opinions without cloud quota.",
    },
}


def resolve_tier(tier: str | None = None) -> dict[str, Any]:
    key = (tier or DEFAULT_TIER).strip().lower()
    if key not in TIERS:
        valid = ", ".join(TIERS.keys())
        raise ValueError(f"Unknown tier '{tier}'. Valid tiers: {valid}")
    return dict(TIERS[key])


def get_gpu_memory() -> dict[str, int] | None:
    """Return GPU memory usage (MiB) and utilization (%) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        line = out.splitlines()[0]
        used, free, total, util = [int(x.strip()) for x in line.split(",")]
        return {
            "used_mib": used,
            "free_mib": free,
            "total_mib": total,
            "gpu_util_pct": util,
        }
    except Exception:
        return None


def get_magnitude_active_model() -> str | None:
    """Best-effort check of whether Magnitude currently has a model loaded."""
    try:
        proc = subprocess.run(
            ["magnitude", "status"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        for line in proc.stdout.splitlines():
            if line.strip().startswith("Active model"):
                val = line.split("Active model", 1)[1].strip()
                return None if val.lower() == "none" else val
    except Exception:
        pass
    return None


def is_magnitude_reachable(timeout: float = 2.0) -> bool:
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(f"{MAGNITUDE_BASE_URL}/inference/v1/models")
            return r.status_code == 200
    except Exception:
        return False


def _magnitude_has_model(model_id: str, timeout: float = 2.0) -> bool:
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(f"{MAGNITUDE_BASE_URL}/inference/v1/models")
            if r.status_code != 200:
                return False
            data = r.json().get("data") or []
            return any(item.get("id") == model_id for item in data)
    except Exception:
        return False


def is_monitor_healthy(timeout: float = 0.8) -> bool:
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(f"{DASHBOARD_URL}/health")
            return r.status_code == 200
    except Exception:
        return False


def touch_last_used() -> None:
    ROOT_DIR.mkdir(parents=True, exist_ok=True)
    LAST_USED_FILE.touch()


def read_state() -> dict[str, Any] | None:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_state(state: dict[str, Any]) -> None:
    ROOT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATE_FILE)


def remove_state() -> None:
    try:
        STATE_FILE.unlink(missing_ok=True)
    except Exception:
        pass


def is_pid_matching(pid: int | None, needle: str) -> bool:
    if not pid or pid <= 0:
        return False
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    try:
        raw = cmdline_path.read_bytes().decode("utf-8", errors="ignore")
        return needle in raw
    except Exception:
        return False


def is_healthy(timeout: float = 2.0) -> bool:
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(f"{BASE_URL}/health")
            return r.status_code == 200
    except Exception:
        return False


def fetch_slots(timeout: float = 2.0) -> list[dict[str, Any]] | None:
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(f"{BASE_URL}/slots")
            if r.status_code == 200:
                data = r.json()
                return data if isinstance(data, list) else None
    except Exception:
        pass
    return None


def _tail_log(lines: int = 40) -> str:
    try:
        content = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except Exception:
        return ""


def _terminate_pid(pid: int, needle: str, grace_seconds: float = 5.0) -> bool:
    if not is_pid_matching(pid, needle):
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if not is_pid_matching(pid, needle):
            return True
        time.sleep(0.15)
    try:
        if is_pid_matching(pid, needle):
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return True


def _unload_magnitude() -> bool:
    try:
        subprocess.run(
            ["magnitude", "models", "stop"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return True
    except Exception:
        return False


def _spawn_reaper(llama_pid: int, idle_timeout_seconds: int) -> int:
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "_reap", str(llama_pid), str(idle_timeout_seconds)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    return proc.pid


def list_tiers() -> list[dict[str, Any]]:
    """Return metadata, installation status, and active state for all 4 swarm tiers."""
    healthy = is_healthy(timeout=1.0)
    state = read_state() if healthy else None
    active_llama_tier = state.get("tier") if state else None
    mag_active = get_magnitude_active_model()

    out: list[dict[str, Any]] = []
    for name, cfg in TIERS.items():
        if cfg["engine"] == "magnitude":
            installed = _magnitude_has_model(cfg["model_id"])
            size_label: str | float = "installed in Magnitude" if installed else "not found in Magnitude"
            is_active = bool(mag_active and cfg["model_id"] in mag_active) or (mag_active == cfg["model_name"])
        else:
            p: Path = cfg["model_path"]
            installed = p.exists()
            size_label = round(p.stat().st_size / 1e9, 2) if installed else 0.0
            is_active = healthy and (active_llama_tier == name or state.get("model") == str(p) if state else False)

        out.append(
            {
                "tier": name,
                "engine": cfg["engine"],
                "model_name": cfg["model_name"],
                "installed": installed,
                "size_gb": size_label,
                "default_slots": cfg["slots"],
                "max_slots": cfg["max_slots"],
                "default_ctx_size": cfg["ctx_size"],
                "per_slot_ctx": cfg["per_slot_ctx"],
                "active": is_active,
                "description": cfg["description"],
            }
        )
    return out


def start_backend(
    tier: str = DEFAULT_TIER,
    slots: int | None = None,
    ctx_size: int | None = None,
    per_slot_ctx: int | None = None,
    idle_timeout_seconds: int = DEFAULT_IDLE_TIMEOUT,
    unload_magnitude: bool = True,
    model: Path | None = None,
) -> dict[str, Any]:
    """Start or hot-swap the local-swarm backend for the requested tier."""
    cfg = resolve_tier(tier)
    tier_name = cfg["tier"]
    engine = cfg["engine"]

    if engine == "magnitude":
        if not is_magnitude_reachable(timeout=2.0):
            raise RuntimeError(
                "Magnitude is not reachable at http://127.0.0.1:10100. "
                "Start Magnitude Desktop (or run `magnitude serve`) before using tier='heavy'."
            )
        # Release llama-server VRAM before running Qwen4 35B-A3B in Magnitude.
        if is_healthy(timeout=1.0) or read_state():
            stop_backend(include_magnitude=False)
            time.sleep(0.5)
        eff_slots = int(slots if slots is not None else cfg["slots"])
        max_slots = int(cfg["max_slots"])
        if not (1 <= eff_slots <= max_slots):
            raise ValueError(
                f"Invalid slots={eff_slots} for tier '{tier_name}': must be between 1 and {max_slots}."
            )
        return {
            "running": True,
            "tier": tier_name,
            "engine": "magnitude",
            "base_url": f"{MAGNITUDE_BASE_URL}/inference/v1",
            "api_model_id": cfg["model_id"],
            "model_name": cfg["model_name"],
            "dashboard_url": DASHBOARD_URL,
            "monitor_running": is_monitor_healthy(),
            "slots_total": eff_slots,
            "slots_busy": 0,
            "gpu": get_gpu_memory(),
            "magnitude_active_model": get_magnitude_active_model(),
        }

    # llama-server tiers: tiny, fast, smart
    target_model = model or cfg["model_path"]
    eff_slots = int(slots if slots is not None else cfg["slots"])
    max_slots = int(cfg["max_slots"])
    if not (1 <= eff_slots <= max_slots):
        raise ValueError(
            f"Invalid slots={eff_slots} for tier '{tier_name}': must be between 1 and {max_slots}."
        )
    eff_ctx = int(ctx_size if ctx_size is not None else cfg["ctx_size"])
    eff_per_slot = int(per_slot_ctx if per_slot_ctx is not None else cfg["per_slot_ctx"])
    min_free = int(cfg["min_free_vram_mib"])
    if tier_name == "tiny" and eff_slots > 64:
        min_free = max(min_free, 5200)

    if is_healthy():
        cur = read_state() or {}
        same_model = cur.get("model") == str(target_model)
        same_tier = cur.get("tier") == tier_name
        explicit_override = (
            (slots is not None and int(cur.get("slots") or 0) != eff_slots)
            or (ctx_size is not None and int(cur.get("ctx_size") or 0) != eff_ctx)
            or (per_slot_ctx is not None and int(cur.get("per_slot_ctx") or 0) != eff_per_slot)
        )
        if same_model and same_tier and not explicit_override:
            touch_last_used()
            return backend_status()
        # Hot-swap to requested tier/config
        stop_backend(include_magnitude=False)
        time.sleep(0.5)

    # Clean up stale state if process died
    old_state = read_state()
    if old_state:
        _terminate_pid(old_state.get("reaper_pid", 0), "backend.py")
        _terminate_pid(old_state.get("pid", 0), "llama-server")
        remove_state()

    if not target_model.exists():
        raise FileNotFoundError(f"Model file for tier '{tier_name}' not found: {target_model}")
    if not LLAMA_BIN.exists():
        raise FileNotFoundError(f"llama-server binary not found: {LLAMA_BIN}")

    gpu = get_gpu_memory()
    if gpu and gpu["free_mib"] < min_free:
        mag_active = get_magnitude_active_model()
        if unload_magnitude and mag_active:
            _unload_magnitude()
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                time.sleep(0.5)
                gpu = get_gpu_memory()
                if gpu and gpu["free_mib"] >= min_free:
                    break
        if gpu and gpu["free_mib"] < min_free:
            hint = ""
            if mag_active:
                hint = (
                    f" Magnitude currently has '{mag_active}' loaded. "
                    "Retry with unload_magnitude=True to free VRAM."
                )
            raise RuntimeError(
                f"Insufficient free VRAM for tier '{tier_name}': {gpu['free_mib']} MiB free / "
                f"{gpu['total_mib']} MiB total (need at least {min_free} MiB).{hint}"
            )

    ROOT_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if LLAMA_DIR.is_dir():
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{existing_ld}" if existing_ld else str(LLAMA_DIR)

    cmd = [
        str(LLAMA_BIN),
        "-m", str(target_model),
        "--host", HOST,
        "--port", str(PORT),
        "-ngl", "99",
        "-np", str(eff_slots),
        "-c", str(eff_ctx),
        "--kv-unified",
        "--kv-unified-per-slot", str(eff_per_slot),
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-b", "2048",
        "-ub", "512",
        "--jinja",
        "--slot-prompt-similarity", "0.5",
    ]

    log_handle = open(LOG_FILE, "w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    finally:
        log_handle.close()

    deadline = time.monotonic() + 60.0
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = _tail_log(40)
            raise RuntimeError(
                f"llama-server (tier '{tier_name}') exited early with code {proc.returncode}.\n{tail}"
            )
        if is_healthy(timeout=1.5):
            ready = True
            break
        time.sleep(0.4)

    if not ready:
        _terminate_pid(proc.pid, "llama-server")
        tail = _tail_log(40)
        raise RuntimeError(f"llama-server (tier '{tier_name}') failed to become healthy within 60s.\n{tail}")

    touch_last_used()
    reaper_pid = 0
    if idle_timeout_seconds > 0:
        reaper_pid = _spawn_reaper(proc.pid, idle_timeout_seconds)

    state = {
        "pid": proc.pid,
        "reaper_pid": reaper_pid,
        "tier": tier_name,
        "engine": "llama-server",
        "slots": eff_slots,
        "ctx_size": eff_ctx,
        "per_slot_ctx": eff_per_slot,
        "model": str(target_model),
        "model_name": cfg["model_name"] if model is None else target_model.stem,
        "port": PORT,
        "base_url": BASE_URL,
        "idle_timeout_seconds": idle_timeout_seconds,
        "started_at": time.time(),
    }
    write_state(state)
    return backend_status()


def stop_backend(include_magnitude: bool = False) -> dict[str, Any]:
    """Stop llama-server and its idle reaper cleanly (and optionally Magnitude's active model)."""
    state = read_state()
    stopped_llama = False
    stopped_reaper = False
    stopped_magnitude = False
    if state:
        reaper_pid = state.get("reaper_pid", 0)
        if reaper_pid and reaper_pid != os.getpid():
            stopped_reaper = _terminate_pid(reaper_pid, "backend.py", grace_seconds=2.0)
        stopped_llama = _terminate_pid(state.get("pid", 0), "llama-server", grace_seconds=5.0)
        remove_state()

    if include_magnitude and get_magnitude_active_model():
        stopped_magnitude = _unload_magnitude()

    if stopped_llama or stopped_magnitude:
        time.sleep(0.5)

    return {
        "stopped": stopped_llama,
        "stopped_reaper": stopped_reaper,
        "stopped_magnitude": stopped_magnitude,
        "running": is_healthy(timeout=1.0),
        "gpu": get_gpu_memory(),
        "magnitude_active_model": get_magnitude_active_model(),
    }


def backend_status() -> dict[str, Any]:
    """Return structured status of the local-swarm server, tiers, and GPU."""
    healthy = is_healthy(timeout=1.5)
    state = read_state() if healthy else None
    slots_info = fetch_slots(timeout=1.5) if healthy else None
    busy_slots = None
    total_slots = None
    if slots_info is not None:
        total_slots = len(slots_info)
        busy_slots = sum(1 for s in slots_info if s.get("is_processing"))
    last_used_age = None
    if LAST_USED_FILE.exists():
        last_used_age = round(max(0.0, time.time() - LAST_USED_FILE.stat().st_mtime), 1)
    mag_active = get_magnitude_active_model()

    active_tier = None
    active_engine = None
    if healthy and state:
        active_tier = state.get("tier") or DEFAULT_TIER
        active_engine = "llama-server"
    elif mag_active:
        active_tier = "heavy" if "Qwen4-35B-A3B" in mag_active else None
        active_engine = "magnitude"

    tiers_installed = {
        name: (
            _magnitude_has_model(cfg["model_id"])
            if cfg["engine"] == "magnitude"
            else cfg["model_path"].exists()
        )
        for name, cfg in TIERS.items()
    }

    return {
        "running": healthy,
        "active_tier": active_tier,
        "active_engine": active_engine,
        "base_url": f"{BASE_URL}/v1",
        "dashboard_url": DASHBOARD_URL,
        "monitor_running": is_monitor_healthy(),
        "model_path": (state.get("model") if state else str(DEFAULT_MODEL)),
        "model_name": (state.get("model_name") if state else None),
        "model_present": DEFAULT_MODEL.exists(),
        "config": state,
        "slots_total": total_slots,
        "slots_busy": busy_slots,
        "last_used_seconds_ago": last_used_age,
        "gpu": get_gpu_memory(),
        "magnitude_active_model": mag_active,
        "tiers_installed": tiers_installed,
    }


def _run_reaper(llama_pid: int, idle_timeout_seconds: int) -> None:
    """Background idle reaper: exits when llama-server dies or shuts it down after idle timeout."""
    while True:
        time.sleep(30)
        if not is_pid_matching(llama_pid, "llama-server"):
            return
        state = read_state()
        if not state or state.get("pid") != llama_pid:
            return
        try:
            idle_for = time.time() - LAST_USED_FILE.stat().st_mtime
        except FileNotFoundError:
            idle_for = 0.0
        if idle_for < idle_timeout_seconds:
            continue
        slots_info = fetch_slots(timeout=2.0)
        if slots_info and any(s.get("is_processing") for s in slots_info):
            touch_last_used()
            continue
        _terminate_pid(llama_pid, "llama-server", grace_seconds=5.0)
        remove_state()
        return


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_reap":
        _run_reaper(int(sys.argv[2]), int(sys.argv[3]))
