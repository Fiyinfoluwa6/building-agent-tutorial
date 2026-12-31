import json
from types import SimpleNamespace as NS

from agentkit import Guardrails, SqliteCheckpointer, Tracer, run_agent, run_python, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def reply(content=None, calls=None, tokens=10):
    tc = [NS(id=f"c{i}", function=NS(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(calls or [])]
    msg = NS(content=content, tool_calls=tc or None)
    return NS(choices=[NS(message=msg)], usage=NS(total_tokens=tokens))


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.chat = NS(completions=NS(create=lambda **kw: next(self.replies)))


def test_tool_schema():
    s = add.spec()["function"]
    assert s["parameters"]["required"] == ["a", "b"]
    assert s["parameters"]["properties"]["a"]["type"] == "integer"


def test_loop_final_answer():
    c = FakeClient([reply(calls=[("add", {"a": 2, "b": 3})]), reply("5")])
    r = run_agent(c, "m", [{"role": "user", "content": "2+3"}], [add], tracer=Tracer(None))
    assert r.answer == "5" and r.stop_reason == "final" and r.steps == 2
    assert r.messages[2]["content"] == "5"  # tool result


def test_bad_args_returned_to_model():
    c = FakeClient([reply(calls=[("add", {"a": "x", "b": 1})]), reply("sorry")])
    r = run_agent(c, "m", [], [add], tracer=Tracer(None))
    assert "ERROR" in r.messages[1]["content"]


def test_max_steps_and_repeat():
    forever = [reply(calls=[("add", {"a": i, "b": 1})]) for i in range(20)]
    r = run_agent(FakeClient(forever), "m", [], [add], Guardrails(max_steps=3), Tracer(None))
    assert r.stop_reason == "max_steps"
    same = [reply(calls=[("add", {"a": 1, "b": 1})]) for _ in range(10)]
    r = run_agent(FakeClient(same), "m", [], [add], Guardrails(max_repeat_calls=2), Tracer(None))
    assert r.stop_reason == "repeated_call"


def test_token_budget_and_allowlist():
    c = FakeClient([reply(calls=[("add", {"a": 1, "b": 2})], tokens=500)] * 5)
    r = run_agent(c, "m", [], [add], Guardrails(max_total_tokens=100), Tracer(None))
    assert r.stop_reason == "token_budget"
    c = FakeClient([reply(calls=[("add", {"a": 1, "b": 2})]), reply("done")])
    r = run_agent(c, "m", [], [add], Guardrails(allowed_tools=set()), Tracer(None))
    assert "disallowed" in r.messages[1]["content"]


def test_sandbox(monkeypatch):
    assert run_python("print(1+1)") == "2"
    out = run_python("while True: pass", timeout=1)
    assert "timed out" in out or "exit code" in out  # killed by timeout or CPU rlimit
    monkeypatch.setenv("SECRET_TOKEN", "hunter2")
    assert "hunter2" not in run_python("import os; print(dict(os.environ))")


def test_checkpoint(tmp_path):
    cp = SqliteCheckpointer(str(tmp_path / "s.sqlite"))
    assert cp.load("t") == []
    cp.save("t", [{"role": "user", "content": "a"}])
    cp.save("t", [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert len(cp.load("t")) == 2 and len(cp.load("t", seq=1)) == 1
