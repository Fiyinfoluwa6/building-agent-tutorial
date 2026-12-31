"""Stateless HTTP API around the agent. State lives in the checkpoint store, so any replica can serve any thread.

Run: uvicorn app.server:app --port 8080
"""
import json
import os
import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agentkit import DEFAULT_MODEL, Guardrails, SqliteCheckpointer, Tracer, make_client, run_agent, tool

app = FastAPI(title="support-agent")
client = make_client()
cp = SqliteCheckpointer(os.getenv("STATE_DB", "support.sqlite"))  # swap for Postgres when running >1 replica
TRACE_PATH = os.getenv("TRACE_PATH", "traces.jsonl")

SYSTEM = ("You are a support triage agent. Use lookup_order for order ids and escalate_to_human for legal, "
          "safety or unclear cases. Never promise refunds yourself.")


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status (stub)."""
    return json.dumps({"order_id": order_id, "status": "shipped", "eta_days": 2})


@tool
def escalate_to_human(reason: str) -> str:
    """Hand the conversation to a human agent."""
    return "escalated"


class ChatIn(BaseModel):
    thread_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    message: str = Field(min_length=1, max_length=4000)


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": DEFAULT_MODEL}


@app.post("/chat")
def chat(body: ChatIn):
    msgs = cp.load(body.thread_id) or [{"role": "system", "content": SYSTEM}]
    msgs.append({"role": "user", "content": body.message})
    r = run_agent(client, DEFAULT_MODEL, msgs, [lookup_order, escalate_to_human],
                  Guardrails(max_steps=5, max_total_tokens=8000, max_seconds=60),
                  Tracer(TRACE_PATH))
    if r.stop_reason != "final":
        raise HTTPException(status_code=422, detail=f"agent stopped: {r.stop_reason}")
    cp.save(body.thread_id, r.messages)
    return {"answer": r.answer, "steps": r.steps, "tokens": r.total_tokens}
