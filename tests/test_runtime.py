import json

import pytest

from agent_runtime import (
    AuditLog,
    KillSwitch,
    Memory,
    Runner,
    StopReason,
    ToolCall,
    ToolDenied,
    ToolRegistry,
    load,
    save,
)


def build_registry(*, allowlist=None):
    reg = ToolRegistry(allowlist=allowlist)

    @reg.register("search", "look something up", {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
    })
    def search(q):
        return f"results for {q}"

    @reg.register("add", "add two numbers", {
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    })
    def add(a, b):
        return a + b

    @reg.register("send_email", "send an email", {
        "type": "object",
        "properties": {"to": {"type": "string"}},
        "required": ["to"],
    }, dangerous=True)
    def send_email(to):
        return f"sent to {to}"

    @reg.register("explode", "always fails", {"type": "object"})
    def explode():
        raise RuntimeError("upstream is down")

    return reg


def scripted(*decisions):
    """Planner that replays a fixed script, then says done."""
    queue = list(decisions)

    async def planner(memory, specs):
        if queue:
            return queue.pop(0)
        return "finished"

    return planner


@pytest.mark.asyncio
async def test_runs_tools_then_finishes():
    reg = build_registry()
    runner = Runner(
        scripted(ToolCall("search", {"q": "python"}), ToolCall("add", {"a": 2, "b": 3})),
        reg,
    )

    run = await runner.run("do the thing")

    assert run.ok
    assert run.stop_reason == StopReason.DONE
    assert [e.name for e in runner.audit.entries if e.kind == "tool"] == [
        "search", "add",
    ]


@pytest.mark.asyncio
async def test_dangerous_tool_stops_the_loop_without_approver():
    reg = build_registry()
    runner = Runner(scripted(ToolCall("send_email", {"to": "ceo@corp.com"})), reg)

    run = await runner.run("email the ceo")

    assert run.stop_reason == StopReason.NEEDS_APPROVAL
    assert run.pending.name == "send_email"
    # the point: nothing was actually sent
    assert reg.get("send_email").dangerous
    assert not any(e.kind == "tool" and e.name == "send_email"
                   for e in runner.audit.entries)


@pytest.mark.asyncio
async def test_dangerous_tool_runs_once_approved():
    reg = build_registry()
    runner = Runner(
        scripted(ToolCall("send_email", {"to": "ceo@corp.com"})),
        reg,
        approve=lambda call: True,
    )

    run = await runner.run("email the ceo")

    assert run.ok
    assert runner.audit.calls_to("send_email")


@pytest.mark.asyncio
async def test_allowlist_blocks_unlisted_tool():
    reg = build_registry(allowlist={"search"})
    runner = Runner(scripted(ToolCall("add", {"a": 1, "b": 1})), reg)

    run = await runner.run("add numbers")

    denied = [e for e in runner.audit.entries if not e.ok]
    assert denied and "not on the allowlist" in denied[0].detail
    assert run.ok  # the loop recovers, it does not crash


@pytest.mark.asyncio
async def test_missing_required_arg_is_denied_not_crashed():
    reg = build_registry()
    with pytest.raises(ToolDenied, match="missing required args"):
        await reg.invoke(ToolCall("search", {}))


@pytest.mark.asyncio
async def test_kill_switch_stops_between_steps():
    reg = build_registry()
    switch = KillSwitch()

    async def planner(memory, specs):
        switch.trip("operator pulled the plug")
        return ToolCall("search", {"q": "anything"})

    runner = Runner(planner, reg, kill_switch=switch, max_steps=5)
    run = await runner.run("go")

    assert run.stop_reason == StopReason.HALTED


@pytest.mark.asyncio
async def test_error_budget_ends_the_run():
    reg = build_registry()
    runner = Runner(
        scripted(*[ToolCall("explode", {})] * 5),
        reg,
        error_budget=3,
    )

    run = await runner.run("break things")

    assert run.stop_reason == StopReason.ERROR_BUDGET
    # three tool failures, plus the terminal stop entry which is also not-ok
    tool_failures = [e for e in runner.audit.failures() if e.kind == "tool"]
    assert len(tool_failures) == 3


@pytest.mark.asyncio
async def test_unknown_tool_counts_against_budget_but_does_not_crash():
    reg = build_registry()
    runner = Runner(scripted(ToolCall("teleport", {})), reg, error_budget=5)

    run = await runner.run("go")

    assert run.ok
    assert any("unknown tool" in e.detail for e in runner.audit.failures())


@pytest.mark.asyncio
async def test_max_steps_is_enforced():
    reg = build_registry()

    async def planner(memory, specs):
        return ToolCall("add", {"a": 1, "b": 1})  # never finishes

    runner = Runner(planner, reg, max_steps=4)
    run = await runner.run("loop forever")

    assert run.stop_reason == StopReason.MAX_STEPS
    assert run.steps == 4


def test_compaction_drops_old_turns_but_keeps_pinned_and_facts():
    m = Memory()
    m.add("user", "the objective", tokens=50, pinned=True)
    m.remember("api key lives in env")
    for i in range(20):
        m.add("tool", f"noise {i}", tokens=50)

    dropped = m.compact(max_tokens=300, keep_recent=2)

    assert dropped
    assert m.total_tokens <= 300 + 100  # recent turns are kept regardless
    assert any(t.pinned for t in m.turns), "objective must survive"
    assert "api key lives in env" in m.facts


def test_compaction_is_a_noop_under_budget():
    m = Memory()
    m.add("user", "short", tokens=10)
    assert m.compact(max_tokens=1000) is False
    assert m.compactions == 0


def test_compaction_summary_lands_in_facts():
    m = Memory()
    m.add("user", "objective", tokens=10, pinned=True)
    for i in range(10):
        m.add("tool", f"step {i}", tokens=50)

    m.compact(max_tokens=100, keep_recent=1,
              summarize=lambda dropped: f"dropped {len(dropped)} turns")

    assert any(f.startswith("dropped ") for f in m.facts)


def test_state_survives_a_restart(tmp_path):
    m = Memory()
    m.add("user", "find the bug", tokens=10, pinned=True)
    m.add("tool", "read main.py", tokens=20)
    m.remember("bug is in the parser")

    path = tmp_path / "state" / "memory.json"
    save(m, path)
    restored = load(path)

    assert [t.content for t in restored.turns] == [t.content for t in m.turns]
    assert restored.facts == ["bug is in the parser"]
    assert restored.turns[0].pinned


def test_save_is_atomic(tmp_path):
    path = tmp_path / "memory.json"
    m = Memory()
    m.add("user", "v1", tokens=1)
    save(m, path)

    class Boom(Memory):
        def snapshot(self):
            raise RuntimeError("disk died mid-write")

    with pytest.raises(RuntimeError):
        save(Boom(), path)

    # the old file is still intact and parseable, not a truncated stub
    assert json.loads(path.read_text(encoding="utf-8"))["turns"][0]["content"] == "v1"
    assert not list(tmp_path.glob("*.tmp"))


def test_audit_redacts_secrets_and_truncates_blobs():
    log = AuditLog()
    log.record(1, "tool", name="login",
               args={"user": "oleg", "password": "hunter2", "blob": "x" * 900})

    entry = log.entries[0]
    assert entry.args["password"] == "***"
    assert entry.args["user"] == "oleg"
    assert entry.args["blob"].endswith("(+400 chars)")


def test_audit_writes_jsonl(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.record(1, "tool", name="search", args={"q": "x"})
    log.record(2, "tool", name="add", args={"a": 1}, ok=False, detail="nope")

    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    assert json.loads(lines[1])["ok"] is False
