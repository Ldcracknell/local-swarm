"""Async parallel SSE-streaming fan-out runner for the multi-tier local-swarm backend."""

from __future__ import annotations

import asyncio
import glob
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

import backend
import monitor

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>\s*", re.DOTALL)
_THOUGHT_ALT_RE = re.compile(r"<\|thought\|>.*?<\|thought\|>\s*", re.DOTALL)

ProgressCallback = Callable[[int, int, int, float, str], Awaitable[None]]


def _strip_inline_reasoning(text: str) -> str:
    text = _THINK_BLOCK_RE.sub("", text)
    text = _GEMMA_THOUGHT_RE.sub("", text)
    text = _THOUGHT_ALT_RE.sub("", text)
    return text.strip()


class TelemetryPublisher:
    """Coalesces live SSE worker deltas and posts batches to monitor.py without stalling workers."""

    def __init__(self, run_id: str, flush_interval_s: float = 0.08) -> None:
        self.run_id = run_id
        self.flush_interval_s = flush_interval_s
        self._events: list[dict[str, Any]] = []
        self._deltas: dict[str, dict[str, Any]] = {}
        self._client: httpx.AsyncClient | None = None
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    async def start(self, run_obj: dict[str, Any]) -> None:
        try:
            await asyncio.to_thread(monitor.ensure_monitor_running)
        except Exception:
            return
        self._client = httpx.AsyncClient(timeout=1.5)
        await self._post({"type": "run_start", "run": run_obj})
        self._task = asyncio.create_task(self._flush_loop())

    def emit_event(self, update: dict[str, Any]) -> None:
        if self._closed or self._client is None:
            return
        self._events.append(update)

    def emit_delta(
        self,
        task_id: str,
        dc: str = "",
        dr: str = "",
        tok: int = 0,
        tps: float = 0.0,
    ) -> None:
        if self._closed or self._client is None:
            return
        entry = self._deltas.get(task_id)
        if entry is None:
            self._deltas[task_id] = {
                "kind": "worker_delta",
                "id": task_id,
                "dc": dc,
                "dr": dr,
                "tok": tok,
                "tps": tps,
            }
        else:
            if dc:
                entry["dc"] += dc
            if dr:
                entry["dr"] += dr
            entry["tok"] = tok
            entry["tps"] = tps

    async def _post(self, payload: dict[str, Any]) -> None:
        if self._client is None:
            return
        try:
            await self._client.post(f"{monitor.MONITOR_URL}/api/ingest", json=payload)
        except Exception:
            pass

    async def _flush_once(self) -> None:
        if not self._events and not self._deltas:
            return
        updates: list[dict[str, Any]] = []
        if self._deltas:
            updates.extend(self._deltas.values())
            self._deltas.clear()
        if self._events:
            updates.extend(self._events)
            self._events.clear()
        await self._post({"type": "batch", "run_id": self.run_id, "updates": updates})

    async def _flush_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(self.flush_interval_s)
            await self._flush_once()

    async def finish(self, status: str, stats: dict[str, Any]) -> None:
        self._closed = True
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        await self._flush_once()
        await self._post(
            {
                "type": "run_end",
                "run_id": self.run_id,
                "status": status,
                "ended_at": time.time(),
                "stats": stats,
            }
        )
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _extract_json_or_none(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            inner = "\n".join(lines[1:-1]).strip()
            try:
                return json.loads(inner)
            except json.JSONDecodeError:
                return None
    return None


def _normalize_task(idx: int, item: str | dict[str, Any]) -> tuple[str, str]:
    if isinstance(item, str):
        return (f"task-{idx}", item)
    if isinstance(item, dict):
        task_id = str(item.get("id", f"task-{idx}"))
        prompt = item.get("prompt")
        if prompt is None:
            raise ValueError(f"Task '{task_id}' is missing required 'prompt' field")
        return (task_id, str(prompt))
    raise TypeError(f"Task at index {idx} must be a string or dict with 'prompt'")


def _build_payload(
    engine: str,
    api_model_id: str | None,
    prompt: str,
    system_prompt: str,
    thinking: bool,
    json_schema: dict[str, Any] | None,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    if engine == "magnitude":
        payload: dict[str, Any] = {
            "model": api_model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "reasoning_effort": "high" if thinking else "none",
        }
    else:
        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "repeat_penalty": 1.05,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        }

    if json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "worker_output",
                "strict": True,
                "schema": json_schema,
            },
        }
    return payload


async def _run_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    publisher: TelemetryPublisher,
    endpoint_url: str,
    engine: str,
    api_model_id: str | None,
    task_id: str,
    prompt: str,
    system_prompt: str,
    thinking: bool,
    json_schema: dict[str, Any] | None,
    max_tokens: int,
    temperature: float,
    retries: int,
    on_done: Callable[[str, int], Awaitable[None]],
) -> dict[str, Any]:
    payload = _build_payload(
        engine=engine,
        api_model_id=api_model_id,
        prompt=prompt,
        system_prompt=system_prompt,
        thinking=thinking,
        json_schema=json_schema,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    last_error = ""
    attempts = max(1, retries + 1)
    async with sem:
        for attempt in range(1, attempts + 1):
            t0 = time.monotonic()
            t_first_tok: float | None = None
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            est_tokens = 0
            prompt_tokens = 0
            completion_tokens: int | None = None
            finish_reason: str | None = None
            predicted_tps: float | None = None

            if attempt == 1:
                publisher.emit_event(
                    {"kind": "worker_start", "id": task_id, "attempts": attempt, "ts": time.time()}
                )
            else:
                publisher.emit_event(
                    {
                        "kind": "worker_retry",
                        "id": task_id,
                        "attempts": attempt,
                        "error": last_error,
                        "ts": time.time(),
                    }
                )

            try:
                async with client.stream("POST", endpoint_url, json=payload) as resp:
                    if resp.status_code != 200:
                        body = await resp.aread()
                        last_error = f"HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')[:300]}"
                        if attempt < attempts:
                            await asyncio.sleep(0.4 * attempt)
                            continue
                        lat = round(time.monotonic() - t0, 3)
                        res = {
                            "id": task_id,
                            "ok": False,
                            "error": last_error,
                            "attempts": attempt,
                            "latency_s": lat,
                        }
                        publisher.emit_event(
                            {
                                "kind": "worker_done",
                                "id": task_id,
                                "ok": False,
                                "error": last_error,
                                "attempts": attempt,
                                "latency_s": lat,
                                "ts": time.time(),
                            }
                        )
                        await on_done(task_id, 0)
                        return res

                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            if usage.get("prompt_tokens") is not None:
                                prompt_tokens = int(usage["prompt_tokens"])
                            if usage.get("completion_tokens") is not None:
                                completion_tokens = int(usage["completion_tokens"])

                        timings = chunk.get("timings")
                        if isinstance(timings, dict) and timings.get("predicted_per_second") is not None:
                            predicted_tps = float(timings["predicted_per_second"])

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        c0 = choices[0]
                        if c0.get("finish_reason") is not None:
                            finish_reason = c0["finish_reason"]
                        delta = c0.get("delta") or {}
                        dc = delta.get("content") or ""
                        dr = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if dc or dr:
                            if t_first_tok is None:
                                t_first_tok = time.monotonic()
                            if dc:
                                content_parts.append(dc)
                            if dr:
                                reasoning_parts.append(dr)
                            est_tokens += 1
                            denom = max(0.05, time.monotonic() - t_first_tok)
                            live_tps = round(est_tokens / denom, 1)
                            publisher.emit_delta(task_id, dc=dc, dr=dr, tok=est_tokens, tps=live_tps)

                lat = round(time.monotonic() - t0, 3)
                raw_content = "".join(content_parts)
                reasoning = "".join(reasoning_parts)
                if not reasoning and any(tag in raw_content for tag in ("<think>", "<|channel>thought", "<|thought|>")):
                    raw_content = _strip_inline_reasoning(raw_content)
                content = raw_content.strip()

                tok_final = completion_tokens if completion_tokens is not None else est_tokens
                if predicted_tps is not None and predicted_tps > 0:
                    tps_final = round(predicted_tps, 1)
                elif t_first_tok is not None:
                    tps_final = round(tok_final / max(0.05, time.monotonic() - t_first_tok), 1)
                else:
                    tps_final = 0.0

                parsed = None
                if json_schema is not None:
                    parsed = _extract_json_or_none(content)
                    if parsed is None:
                        last_error = f"Invalid JSON output (finish={finish_reason}): {content[:200]}"
                        if attempt < attempts:
                            continue
                        res = {
                            "id": task_id,
                            "ok": False,
                            "error": last_error,
                            "content": content,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": tok_final,
                            "finish_reason": finish_reason,
                            "attempts": attempt,
                            "latency_s": lat,
                        }
                        publisher.emit_event(
                            {
                                "kind": "worker_done",
                                "id": task_id,
                                "ok": False,
                                "error": last_error,
                                "content": content,
                                "reasoning": reasoning if (thinking and reasoning) else None,
                                "tokens": tok_final,
                                "prompt_tokens": prompt_tokens,
                                "tps": tps_final,
                                "latency_s": lat,
                                "attempts": attempt,
                                "ts": time.time(),
                            }
                        )
                        await on_done(task_id, tok_final)
                        return res

                result: dict[str, Any] = {
                    "id": task_id,
                    "ok": True,
                    "content": content,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": tok_final,
                    "finish_reason": finish_reason,
                    "attempts": attempt,
                    "latency_s": lat,
                }
                if json_schema is not None:
                    result["parsed_json"] = parsed
                if thinking and reasoning:
                    result["reasoning"] = reasoning

                publisher.emit_event(
                    {
                        "kind": "worker_done",
                        "id": task_id,
                        "ok": True,
                        "content": content,
                        "reasoning": reasoning if (thinking and reasoning) else None,
                        "parsed_json": parsed if json_schema is not None else None,
                        "tokens": tok_final,
                        "prompt_tokens": prompt_tokens,
                        "tps": tps_final,
                        "latency_s": lat,
                        "attempts": attempt,
                        "ts": time.time(),
                    }
                )
                await on_done(task_id, tok_final)
                return result
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < attempts:
                    await asyncio.sleep(0.4 * attempt)
                    continue
                lat = round(time.monotonic() - t0, 3)
                publisher.emit_event(
                    {
                        "kind": "worker_done",
                        "id": task_id,
                        "ok": False,
                        "error": last_error,
                        "attempts": attempt,
                        "latency_s": lat,
                        "ts": time.time(),
                    }
                )
                await on_done(task_id, 0)
                return {
                    "id": task_id,
                    "ok": False,
                    "error": last_error,
                    "attempts": attempt,
                    "latency_s": lat,
                }

    await on_done(task_id, 0)
    return {"id": task_id, "ok": False, "error": last_error or "Unknown error"}


async def run_swarm_tasks(
    tasks: list[str | dict[str, Any]],
    system_prompt: str = "",
    tier: str = backend.DEFAULT_TIER,
    thinking: bool = False,
    json_schema: dict[str, Any] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    concurrency: int | None = None,
    slots: int | None = None,
    retries: int = 1,
    timeout_seconds: float | None = None,
    unload_magnitude: bool = True,
    label: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run many independent prompts concurrently against the selected local-swarm tier."""
    cfg = backend.resolve_tier(tier)
    tier_name = cfg["tier"]
    engine = cfg["engine"]
    run_id = uuid.uuid4().hex[:8]
    if not tasks:
        return {
            "stats": {
                "run_id": run_id,
                "tier": tier_name,
                "engine": engine,
                "dashboard_url": monitor.MONITOR_URL,
                "total_tasks": 0,
                "succeeded": 0,
                "failed": 0,
                "wall_seconds": 0.0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "aggregate_tok_per_s": 0.0,
                "concurrency": 0,
                "model": cfg["model_name"],
            },
            "results": [],
        }

    normalized = [_normalize_task(i, t) for i, t in enumerate(tasks)]
    status = backend.start_backend(tier=tier_name, slots=slots, unload_magnitude=unload_magnitude)
    if engine == "llama-server":
        backend.touch_last_used()

    endpoint_url = f"{status['base_url']}/chat/completions"
    api_model_id = status.get("api_model_id") if engine == "magnitude" else None
    active_slots = int(status.get("slots_total") or cfg["slots"])
    eff_concurrency = max(1, min(int(concurrency or active_slots), len(normalized)))
    model_name = (
        status.get("model_name")
        or (status.get("config") or {}).get("model_name")
        or cfg["model_name"]
    )
    eff_timeout = float(timeout_seconds if timeout_seconds is not None else (300.0 if engine == "magnitude" else 180.0))

    run_label = label or f"[{tier_name}] {len(normalized)} tasks"
    tasks_init: dict[str, dict[str, Any]] = {}
    task_order: list[str] = []
    for task_id, prompt in normalized:
        unique_id = task_id
        if unique_id in tasks_init:
            n = 2
            while f"{task_id}#{n}" in tasks_init:
                n += 1
            unique_id = f"{task_id}#{n}"
        task_order.append(unique_id)
        preview = " ".join(prompt.split())
        if len(preview) > 140:
            preview = preview[:140] + "…"
        tasks_init[unique_id] = {
            "id": unique_id,
            "prompt": prompt[:8000],
            "prompt_preview": preview,
            "status": "queued",
            "content": "",
            "reasoning": None,
            "parsed_json": None,
            "error": None,
            "tokens": 0,
            "prompt_tokens": 0,
            "tps": 0.0,
            "latency_s": None,
            "attempts": 0,
            "started_at": None,
            "finished_at": None,
        }

    run_started_at = time.time()
    publisher = TelemetryPublisher(run_id)
    await publisher.start(
        {
            "run_id": run_id,
            "tier": tier_name,
            "engine": engine,
            "label": run_label,
            "model": model_name,
            "concurrency": eff_concurrency,
            "thinking": bool(thinking),
            "status": "running",
            "started_at": run_started_at,
            "ended_at": None,
            "stats": None,
            "task_order": task_order,
            "tasks": tasks_init,
        }
    )

    done_count = 0
    done_tokens = 0
    total_count = len(task_order)
    t_start = time.monotonic()

    async def _on_done(task_id: str, tok_count: int) -> None:
        nonlocal done_count, done_tokens
        done_count += 1
        done_tokens += tok_count
        if on_progress is not None:
            elapsed = max(0.05, time.monotonic() - t_start)
            active_est = max(0, min(eff_concurrency, total_count - done_count))
            try:
                await on_progress(done_count, total_count, active_est, done_tokens / elapsed, task_id)
            except Exception:
                pass

    sem = asyncio.Semaphore(eff_concurrency)
    limits = httpx.Limits(
        max_connections=eff_concurrency + 4,
        max_keepalive_connections=eff_concurrency + 4,
    )

    async with httpx.AsyncClient(limits=limits, timeout=eff_timeout) as client:
        results = await asyncio.gather(
            *[
                _run_one(
                    client=client,
                    sem=sem,
                    publisher=publisher,
                    endpoint_url=endpoint_url,
                    engine=engine,
                    api_model_id=api_model_id,
                    task_id=unique_id,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    thinking=thinking,
                    json_schema=json_schema,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    retries=retries,
                    on_done=_on_done,
                )
                for unique_id, (_orig_id, prompt) in zip(task_order, normalized)
            ]
        )

    wall_s = max(1e-6, time.monotonic() - t_start)
    if engine == "llama-server":
        backend.touch_last_used()

    succeeded = sum(1 for r in results if r.get("ok"))
    failed = len(results) - succeeded
    total_prompt = sum(int(r.get("prompt_tokens") or 0) for r in results)
    total_completion = sum(int(r.get("completion_tokens") or 0) for r in results)

    stats = {
        "run_id": run_id,
        "tier": tier_name,
        "engine": engine,
        "dashboard_url": monitor.MONITOR_URL,
        "total_tasks": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "wall_seconds": round(wall_s, 3),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "aggregate_tok_per_s": round(total_completion / wall_s, 1),
        "concurrency": eff_concurrency,
        "model": model_name,
    }
    await publisher.finish("done" if failed == 0 else "failed", stats)

    return {
        "stats": stats,
        "results": results,
    }


def _expand_paths(paths: list[str]) -> list[Path]:
    seen: set[Path] = set()
    expanded: list[Path] = []
    for raw in paths:
        matches = glob.glob(raw, recursive=True)
        if not matches and Path(raw).exists():
            matches = [raw]
        for m in sorted(matches):
            p = Path(m).resolve()
            if p.is_file() and p not in seen:
                seen.add(p)
                expanded.append(p)
    return expanded


def _read_text_file(path: Path, max_chars: int) -> tuple[str | None, str | None]:
    try:
        raw = path.read_bytes()
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if b"\x00" in raw[:8192]:
        return None, "binary file skipped"
    text = raw.decode("utf-8", errors="replace")
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n\n[truncated at {max_chars} chars of {len(text)} total]"
    return text, None


async def map_files_swarm(
    paths: list[str],
    instruction: str,
    system_prompt: str = "",
    tier: str = backend.DEFAULT_TIER,
    thinking: bool = False,
    json_schema: dict[str, Any] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    max_chars_per_file: int = 24000,
    concurrency: int | None = None,
    slots: int | None = None,
    retries: int = 1,
    unload_magnitude: bool = True,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Fan out one instruction across many files in parallel."""
    resolved = _expand_paths(paths)
    tasks: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for p in resolved:
        content, err = _read_text_file(p, max_chars_per_file)
        if err is not None:
            skipped.append({"id": str(p), "reason": err})
            continue
        prompt = (
            f"File: {p}\n"
            f"---\n{content}\n---\n\n"
            f"Task: {instruction}"
        )
        tasks.append({"id": str(p), "prompt": prompt})

    out = await run_swarm_tasks(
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
        label=f"[{tier}] map_files ({len(tasks)} files)",
        on_progress=on_progress,
    )
    if skipped:
        out["skipped"] = skipped
        out["stats"]["skipped_files"] = len(skipped)
    return out
