"""The agent loop: call model -> run requested tools -> feed results back, with guardrails."""
from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from .tools import Tool
from .tracing import Tracer


@dataclass
class Guardrails:
    max_steps: int = 8                 # hard cap on model calls
    max_total_tokens: int = 20_000     # token budget across the run
    max_seconds: float = 120.0         # wall-clock budget
    max_repeat_calls: int = 2          # identical (tool, args) allowed this many times
    max_tool_output_chars: int = 4_000 # truncate tool output before it re-enters the context
    allowed_tools: set[str] | None = None  # None = all registered tools


@dataclass
class AgentResult:
    answer: str | None
    messages: list[dict]
    steps: int
    total_tokens: int
    stop_reason: str  # final | max_steps | token_budget | timeout | repeated_call
    tool_calls: list[dict] = field(default_factory=list)


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def run_agent(client, model: str, messages: list[dict], tools: Sequence[Tool],
              guardrails: Guardrails | None = None, tracer: Tracer | None = None,
              temperature: float = 0.0) -> AgentResult:
    g = guardrails or Guardrails()
    tracer = tracer or Tracer(None)
    registry = {t.name: t for t in tools if g.allowed_tools is None or t.name in g.allowed_tools}
    specs = [t.spec() for t in registry.values()]
    messages = list(messages)
    seen: dict[str, int] = {}
    calls: list[dict] = []
    tokens, start = 0, time.monotonic()

    for step in range(1, g.max_steps + 1):
        if time.monotonic() - start > g.max_seconds:
            return AgentResult(None, messages, step - 1, tokens, "timeout", calls)
        if tokens > g.max_total_tokens:
            return AgentResult(None, messages, step - 1, tokens, "token_budget", calls)

        with tracer.span("llm_call", model=model, step=step) as sp:
            kwargs: dict[str, Any] = dict(model=model, messages=messages, temperature=temperature)
            if specs:
                kwargs["tools"] = specs
            resp = client.chat.completions.create(**kwargs)
            usage = getattr(resp, "usage", None)
            used = getattr(usage, "total_tokens", 0) or 0
            tokens += used
            sp["tokens"] = used
        msg = resp.choices[0].message
        entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            entry["tool_calls"] = [{"id": c.id, "type": "function",
                                    "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                   for c in msg.tool_calls]
        messages.append(entry)

        if not msg.tool_calls:
            return AgentResult(msg.content, messages, step, tokens, "final", calls)

        for c in msg.tool_calls:
            name, raw = c.function.name, c.function.arguments or "{}"
            key = f"{name}:{raw}"
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > g.max_repeat_calls:
                return AgentResult(None, messages, step, tokens, "repeated_call", calls)
            with tracer.span("tool_call", tool=name, args=raw) as sp:
                try:
                    if name not in registry:
                        raise ValueError(f"unknown or disallowed tool '{name}'")
                    out = registry[name].call(json.loads(raw))
                    result = out if isinstance(out, str) else json.dumps(out, default=str)
                except Exception as e:  # return errors to the model so it can self-correct
                    result = f"ERROR: {type(e).__name__}: {e}"
                    sp["error"] = result
            calls.append({"tool": name, "args": raw, "result": result[:200]})
            messages.append({"role": "tool", "tool_call_id": c.id,
                             "content": _truncate(result, g.max_tool_output_chars)})

    return AgentResult(None, messages, g.max_steps, tokens, "max_steps", calls)
