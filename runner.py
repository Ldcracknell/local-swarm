"""Async parallel SSE-streaming fan-out runner for the multi-tier local-swarm backend."""

from __future__ import annotations

import asyncio
import glob
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

import backend
import monitor
import tools as swarm_tools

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
    messages: list[dict[str, Any]],
    thinking: bool,
    tool_schemas: list[dict[str, Any]] | None,
    json_schema: dict[str, Any] | None,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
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

    if tool_schemas:
        # Omit response_format during tool turns to avoid grammar conflicts in llama-server.
        payload["tools"] = tool_schemas
        payload["tool_choice"] = "auto"
    elif json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "worker_output",
                "strict": True,
                "schema": json_schema,
            },
        }
    return payload


async def _stream_chat_turn(
    client: httpx.AsyncClient,
    endpoint_url: str,
    payload: dict[str, Any],
    publisher: TelemetryPublisher,
    task_id: str,
    turn: int,
    base_tokens: int = 0,
) -> dict[str, Any]:
    t_first_tok: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, str]] = {}
    est_tokens = 0
    prompt_tokens = 0
    completion_tokens: int | None = None
    finish_reason: str | None = None
    predicted_tps: float | None = None

    async with client.stream("POST", endpoint_url, json=payload) as resp:
        if resp.status_code != 200:
            body = await resp.aread()
            return {
                "ok": False,
                "error": f"HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')[:300]}",
                "content": "",
                "reasoning": "",
                "tool_calls": [],
                "prompt_tokens": 0,
                "completion_tokens": None,
                "est_tokens": 0,
                "finish_reason": None,
                "predicted_tps": None,
                "t_first_tok": None,
            }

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

            tc_deltas = delta.get("tool_calls") or []
            for tc in tc_deltas:
                if not isinstance(tc, dict):
                    continue
                idx = int(tc.get("index", 0) or 0)
                slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if isinstance(fn, dict):
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    arg_chunk = fn.get("arguments")
                    if isinstance(arg_chunk, dict):
                        slot["arguments"] += json.dumps(arg_chunk)
                    elif isinstance(arg_chunk, str):
                        slot["arguments"] += arg_chunk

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
                publisher.emit_delta(task_id, dc=dc, dr=dr, tok=base_tokens + est_tokens, tps=live_tps)

    raw_content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    if not reasoning and any(tag in raw_content for tag in ("<think>", "<|channel>thought", "<|thought|>")):
        raw_content = _strip_inline_reasoning(raw_content)

    tool_calls: list[dict[str, str]] = []
    for idx in sorted(tool_acc.keys()):
        item = tool_acc[idx]
        if not item["name"]:
            continue
        tool_calls.append(
            {
                "id": item["id"] or f"call_{turn}_{idx}",
                "name": item["name"],
                "arguments": item["arguments"] or "{}",
            }
        )

    return {
        "ok": True,
        "error": None,
        "content": raw_content.strip(),
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "est_tokens": est_tokens,
        "finish_reason": finish_reason,
        "predicted_tps": predicted_tps,
        "t_first_tok": t_first_tok,
    }


def _emit_worker_fail(
    publisher: TelemetryPublisher,
    task_id: str,
    last_error: str,
    attempt: int,
    lat: float,
    content: str = "",
    reasoning: str | None = None,
    tokens: int = 0,
    prompt_tokens: int = 0,
    tps: float = 0.0,
    tool_calls: list[dict[str, Any]] | None = None,
    turns: int | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "id": task_id,
        "ok": False,
        "error": last_error,
        "attempts": attempt,
        "latency_s": lat,
    }
    if content:
        res["content"] = content
    if prompt_tokens:
        res["prompt_tokens"] = prompt_tokens
    if tokens:
        res["completion_tokens"] = tokens
    if finish_reason is not None:
        res["finish_reason"] = finish_reason
    if tool_calls is not None:
        res["tool_calls"] = tool_calls
    if turns is not None:
        res["turns"] = turns

    ev: dict[str, Any] = {
        "kind": "worker_done",
        "id": task_id,
        "ok": False,
        "error": last_error,
        "content": content or None,
        "reasoning": reasoning,
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "tps": tps,
        "latency_s": lat,
        "attempts": attempt,
        "ts": time.time(),
    }
    if tool_calls is not None:
        ev["tool_calls"] = tool_calls
    publisher.emit_event(ev)
    return res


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
    tools_mode: str,
    working_dir: Path,
    max_turns: int,
    on_done: Callable[[str, int], Awaitable[None]],
) -> dict[str, Any]:
    tool_schemas = swarm_tools.get_tool_schemas(tools_mode)
    use_tools = bool(tool_schemas)
    last_error = ""
    attempts = max(1, retries + 1)

    async with sem:
        for attempt in range(1, attempts + 1):
            t0 = time.monotonic()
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
                if not use_tools:
                    messages: list[dict[str, Any]] = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": prompt})
                    payload = _build_payload(
                        engine=engine,
                        api_model_id=api_model_id,
                        messages=messages,
                        thinking=thinking,
                        tool_schemas=None,
                        json_schema=json_schema,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    turn_res = await _stream_chat_turn(
                        client=client,
                        endpoint_url=endpoint_url,
                        payload=payload,
                        publisher=publisher,
                        task_id=task_id,
                        turn=1,
                    )
                    if not turn_res["ok"]:
                        last_error = turn_res["error"] or "Request failed"
                        if attempt < attempts:
                            await asyncio.sleep(0.4 * attempt)
                            continue
                        lat = round(time.monotonic() - t0, 3)
                        res = _emit_worker_fail(publisher, task_id, last_error, attempt, lat)
                        await on_done(task_id, 0)
                        return res

                    lat = round(time.monotonic() - t0, 3)
                    content = turn_res["content"]
                    reasoning = turn_res["reasoning"]
                    prompt_tokens = int(turn_res["prompt_tokens"])
                    tok_final = (
                        int(turn_res["completion_tokens"])
                        if turn_res["completion_tokens"] is not None
                        else int(turn_res["est_tokens"])
                    )
                    pred_tps = turn_res["predicted_tps"]
                    t_first = turn_res["t_first_tok"]
                    if pred_tps is not None and pred_tps > 0:
                        tps_final = round(pred_tps, 1)
                    elif t_first is not None:
                        tps_final = round(tok_final / max(0.05, time.monotonic() - t_first), 1)
                    else:
                        tps_final = 0.0

                    parsed = None
                    if json_schema is not None:
                        parsed = _extract_json_or_none(content)
                        if parsed is None:
                            last_error = f"Invalid JSON output (finish={turn_res['finish_reason']}): {content[:200]}"
                            if attempt < attempts:
                                continue
                            res = _emit_worker_fail(
                                publisher,
                                task_id,
                                last_error,
                                attempt,
                                lat,
                                content=content,
                                reasoning=reasoning if (thinking and reasoning) else None,
                                tokens=tok_final,
                                prompt_tokens=prompt_tokens,
                                tps=tps_final,
                                finish_reason=turn_res["finish_reason"],
                            )
                            await on_done(task_id, tok_final)
                            return res

                    result: dict[str, Any] = {
                        "id": task_id,
                        "ok": True,
                        "content": content,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": tok_final,
                        "finish_reason": turn_res["finish_reason"],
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

                # Multi-turn tool-calling loop
                sys_hint = (
                    f"You have local workspace tools (mode: {tools_mode}) rooted at {working_dir}. "
                    "Use tools when needed to inspect, edit, or verify work, then give a concise final answer."
                )
                full_system = f"{system_prompt}\n\n{sys_hint}".strip() if system_prompt else sys_hint
                messages = [
                    {"role": "system", "content": full_system},
                    {"role": "user", "content": prompt},
                ]
                tool_trace: list[dict[str, Any]] = []
                total_prompt_tokens = 0
                total_completion_tokens = 0
                all_reasoning: list[str] = []
                final_content = ""
                finish_reason: str | None = None
                last_pred_tps: float | None = None
                turns_used = 0
                hit_limit_with_tools = False
                retry_outer = False

                for turn in range(1, max_turns + 1):
                    payload = _build_payload(
                        engine=engine,
                        api_model_id=api_model_id,
                        messages=messages,
                        thinking=thinking,
                        tool_schemas=tool_schemas,
                        json_schema=None,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    turn_res = await _stream_chat_turn(
                        client=client,
                        endpoint_url=endpoint_url,
                        payload=payload,
                        publisher=publisher,
                        task_id=task_id,
                        turn=turn,
                        base_tokens=total_completion_tokens,
                    )
                    if not turn_res["ok"]:
                        last_error = turn_res["error"] or "Request failed"
                        if turn == 1 and attempt < attempts:
                            await asyncio.sleep(0.4 * attempt)
                            retry_outer = True
                            break
                        lat = round(time.monotonic() - t0, 3)
                        res = _emit_worker_fail(
                            publisher,
                            task_id,
                            last_error,
                            attempt,
                            lat,
                            content=final_content,
                            tokens=total_completion_tokens,
                            prompt_tokens=total_prompt_tokens,
                            tool_calls=tool_trace,
                            turns=turns_used,
                        )
                        await on_done(task_id, total_completion_tokens)
                        return res

                    turns_used = turn
                    total_prompt_tokens += int(turn_res["prompt_tokens"])
                    turn_tok = (
                        int(turn_res["completion_tokens"])
                        if turn_res["completion_tokens"] is not None
                        else int(turn_res["est_tokens"])
                    )
                    total_completion_tokens += turn_tok
                    finish_reason = turn_res["finish_reason"]
                    if turn_res["predicted_tps"] is not None and turn_res["predicted_tps"] > 0:
                        last_pred_tps = turn_res["predicted_tps"]
                    if turn_res["reasoning"]:
                        all_reasoning.append(turn_res["reasoning"])

                    tcs = turn_res["tool_calls"]
                    if not tcs:
                        final_content = turn_res["content"]
                        break

                    # Use "" rather than None for llama.cpp Jinja compatibility.
                    messages.append(
                        {
                            "role": "assistant",
                            "content": turn_res["content"] or "",
                            "tool_calls": [
                                {
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": {
                                        "name": tc["name"],
                                        "arguments": tc["arguments"],
                                    },
                                }
                                for tc in tcs
                            ],
                        }
                    )

                    for tc in tcs:
                        exec_res = await swarm_tools.execute_tool_call(
                            name=tc["name"],
                            raw_arguments=tc["arguments"],
                            working_dir=working_dir,
                            mode=tools_mode,
                        )
                        try:
                            args_obj = json.loads(tc["arguments"]) if tc["arguments"] else {}
                        except Exception:
                            args_obj = tc["arguments"]
                        result_text = json.dumps(
                            {k: v for k, v in exec_res.items() if k != "ms"},
                            ensure_ascii=False,
                        )
                        raw_preview = str(exec_res.get("output") or exec_res.get("error") or "")
                        raw_preview = " ".join(raw_preview.split())
                        if len(raw_preview) > 260:
                            raw_preview = raw_preview[:257] + "..."
                        trace_entry = {
                            "turn": turn,
                            "name": tc["name"],
                            "args_preview": swarm_tools.format_args_preview(args_obj),
                            "ok": bool(exec_res.get("ok")),
                            "ms": int(exec_res.get("ms") or 0),
                            "result_preview": raw_preview,
                        }
                        tool_trace.append(trace_entry)
                        publisher.emit_event(
                            {
                                "kind": "worker_tool",
                                "id": task_id,
                                "tool": trace_entry,
                                "ts": time.time(),
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "name": tc["name"],
                                "content": result_text,
                            }
                        )

                    if turn == max_turns:
                        hit_limit_with_tools = True

                if retry_outer:
                    continue

                if hit_limit_with_tools:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Tool turn limit reached. Provide your final answer now based on the tool outputs above.",
                        }
                    )
                    wrap_payload = _build_payload(
                        engine=engine,
                        api_model_id=api_model_id,
                        messages=messages,
                        thinking=thinking,
                        tool_schemas=None,
                        json_schema=json_schema,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    wrap_res = await _stream_chat_turn(
                        client=client,
                        endpoint_url=endpoint_url,
                        payload=wrap_payload,
                        publisher=publisher,
                        task_id=task_id,
                        turn=turns_used + 1,
                        base_tokens=total_completion_tokens,
                    )
                    if wrap_res["ok"]:
                        turns_used += 1
                        total_prompt_tokens += int(wrap_res["prompt_tokens"])
                        total_completion_tokens += (
                            int(wrap_res["completion_tokens"])
                            if wrap_res["completion_tokens"] is not None
                            else int(wrap_res["est_tokens"])
                        )
                        final_content = wrap_res["content"]
                        finish_reason = wrap_res["finish_reason"]
                        if wrap_res["reasoning"]:
                            all_reasoning.append(wrap_res["reasoning"])
                        if wrap_res["predicted_tps"] is not None and wrap_res["predicted_tps"] > 0:
                            last_pred_tps = wrap_res["predicted_tps"]

                parsed = None
                if json_schema is not None:
                    parsed = _extract_json_or_none(final_content)
                    if parsed is None:
                        if final_content:
                            messages.append({"role": "assistant", "content": final_content})
                        messages.append(
                            {
                                "role": "user",
                                "content": "Format your final answer strictly according to the required JSON schema.",
                            }
                        )
                        fmt_payload = _build_payload(
                            engine=engine,
                            api_model_id=api_model_id,
                            messages=messages,
                            thinking=False,
                            tool_schemas=None,
                            json_schema=json_schema,
                            max_tokens=max_tokens,
                            temperature=0.0,
                        )
                        fmt_res = await _stream_chat_turn(
                            client=client,
                            endpoint_url=endpoint_url,
                            payload=fmt_payload,
                            publisher=publisher,
                            task_id=task_id,
                            turn=turns_used + 1,
                            base_tokens=total_completion_tokens,
                        )
                        if fmt_res["ok"]:
                            turns_used += 1
                            total_prompt_tokens += int(fmt_res["prompt_tokens"])
                            total_completion_tokens += (
                                int(fmt_res["completion_tokens"])
                                if fmt_res["completion_tokens"] is not None
                                else int(fmt_res["est_tokens"])
                            )
                            final_content = fmt_res["content"]
                            finish_reason = fmt_res["finish_reason"]
                            parsed = _extract_json_or_none(final_content)

                lat = round(time.monotonic() - t0, 3)
                tps_final = (
                    round(last_pred_tps, 1)
                    if last_pred_tps is not None and last_pred_tps > 0
                    else round(total_completion_tokens / max(0.05, lat), 1)
                )
                reasoning_joined = "\n\n".join(all_reasoning).strip()

                if json_schema is not None and parsed is None:
                    last_error = f"Invalid JSON output (finish={finish_reason}): {final_content[:200]}"
                    res = _emit_worker_fail(
                        publisher,
                        task_id,
                        last_error,
                        attempt,
                        lat,
                        content=final_content,
                        reasoning=reasoning_joined if (thinking and reasoning_joined) else None,
                        tokens=total_completion_tokens,
                        prompt_tokens=total_prompt_tokens,
                        tps=tps_final,
                        tool_calls=tool_trace,
                        turns=turns_used,
                        finish_reason=finish_reason,
                    )
                    await on_done(task_id, total_completion_tokens)
                    return res

                result = {
                    "id": task_id,
                    "ok": True,
                    "content": final_content,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "finish_reason": finish_reason,
                    "attempts": attempt,
                    "latency_s": lat,
                    "turns": turns_used,
                    "tool_calls": tool_trace,
                }
                if json_schema is not None:
                    result["parsed_json"] = parsed
                if thinking and reasoning_joined:
                    result["reasoning"] = reasoning_joined

                publisher.emit_event(
                    {
                        "kind": "worker_done",
                        "id": task_id,
                        "ok": True,
                        "content": final_content,
                        "reasoning": reasoning_joined if (thinking and reasoning_joined) else None,
                        "parsed_json": parsed if json_schema is not None else None,
                        "tokens": total_completion_tokens,
                        "prompt_tokens": total_prompt_tokens,
                        "tps": tps_final,
                        "latency_s": lat,
                        "attempts": attempt,
                        "tool_calls": tool_trace,
                        "ts": time.time(),
                    }
                )
                await on_done(task_id, total_completion_tokens)
                return result
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < attempts:
                    await asyncio.sleep(0.4 * attempt)
                    continue
                lat = round(time.monotonic() - t0, 3)
                res = _emit_worker_fail(
                    publisher,
                    task_id,
                    last_error,
                    attempt,
                    lat,
                    tool_calls=[] if use_tools else None,
                )
                await on_done(task_id, 0)
                return res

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
    tools: str = "none",
    working_dir: str | None = None,
    max_turns: int = 8,
    label: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run many independent prompts concurrently against the selected local-swarm tier."""
    tools_mode = (tools or "none").strip().lower()
    if tools_mode not in swarm_tools.VALID_TOOL_MODES:
        raise ValueError(
            f"Unknown tools mode '{tools}'. Valid modes: {', '.join(swarm_tools.VALID_TOOL_MODES)}"
        )
    eff_max_turns = max(1, min(int(max_turns), 30))
    eff_working_dir = Path(working_dir).expanduser().resolve() if working_dir else Path.cwd().resolve()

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
                "tools": tools_mode,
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
    eff_timeout = float(
        timeout_seconds
        if timeout_seconds is not None
        else (300.0 if (engine == "magnitude" or tools_mode != "none") else 180.0)
    )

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
            "tool_calls": [],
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
            "tools": tools_mode,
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
                    tools_mode=tools_mode,
                    working_dir=eff_working_dir,
                    max_turns=eff_max_turns,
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
        "tools": tools_mode,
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
    tools: str = "none",
    working_dir: str | None = None,
    max_turns: int = 8,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Fan out one instruction across many files in parallel."""
    resolved = _expand_paths(paths)
    inferred_cwd = working_dir
    if inferred_cwd is None and resolved:
        try:
            inferred_cwd = os.path.commonpath([str(p.parent) for p in resolved])
        except ValueError:
            inferred_cwd = str(Path.cwd().resolve())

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
        tools=tools,
        working_dir=inferred_cwd,
        max_turns=max_turns,
        label=f"[{tier}] map_files ({len(tasks)} files)",
        on_progress=on_progress,
    )
    if skipped:
        out["skipped"] = skipped
        out["stats"]["skipped_files"] = len(skipped)
    return out
