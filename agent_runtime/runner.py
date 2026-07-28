import logging

from .audit import AuditLog
from .memory import Memory
from .tools import ToolCall, ToolDenied, ToolNotFound, ToolResult

log = logging.getLogger(__name__)


class StopReason:
    DONE = "done"
    MAX_STEPS = "max_steps"
    HALTED = "halted"
    NEEDS_APPROVAL = "needs_approval"
    ERROR_BUDGET = "error_budget"


class KillSwitch:
    """Trips once and stays tripped. Checked before every tool call, so an
    operator can stop a running agent between steps rather than killing the
    process and losing the trace."""

    def __init__(self):
        self._tripped = False
        self.reason = ""

    def trip(self, reason="operator stop"):
        self._tripped = True
        self.reason = reason

    @property
    def tripped(self):
        return self._tripped


class AgentRun:
    def __init__(self, stop_reason, steps, memory, audit, pending=None):
        self.stop_reason = stop_reason
        self.steps = steps
        self.memory = memory
        self.audit = audit
        self.pending = pending  # ToolCall awaiting human approval

    @property
    def ok(self):
        return self.stop_reason == StopReason.DONE


class Runner:
    """Drives plan -> act -> observe until the planner says done.

    The planner is injected: it takes (memory, tool_specs) and returns either
    a ToolCall or a final string. Keeping the model out of this class is what
    makes the loop testable without an API key.
    """

    def __init__(self, planner, registry, *, memory=None, audit=None,
                 max_steps=20, max_tokens=4000, kill_switch=None,
                 approve=None, error_budget=3):
        self.planner = planner
        self.registry = registry
        self.memory = memory or Memory()
        self.audit = audit or AuditLog()
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.kill_switch = kill_switch or KillSwitch()
        self.approve = approve
        self.error_budget = error_budget

    def _finish(self, reason, step, pending=None):
        self.audit.record(step, "stop", detail=reason,
                          ok=reason == StopReason.DONE)
        return AgentRun(reason, step, self.memory, self.audit, pending)

    async def run(self, objective):
        self.memory.add("user", objective, tokens=len(objective.split()),
                        pinned=True)
        self.audit.record(0, "start", detail=objective)
        errors = 0

        for step in range(1, self.max_steps + 1):
            if self.kill_switch.tripped:
                return self._finish(StopReason.HALTED, step)

            self.memory.compact(
                max_tokens=self.max_tokens,
                summarize=lambda dropped: (
                    f"compacted {len(dropped)} earlier turns"
                ),
            )

            decision = await self.planner(self.memory, self.registry.specs())

            if isinstance(decision, str):
                self.memory.add("assistant", decision,
                                tokens=len(decision.split()))
                self.audit.record(step, "final", detail=decision)
                return self._finish(StopReason.DONE, step)

            call = decision
            tool = None
            try:
                tool = self.registry.get(call.name)
            except ToolNotFound as e:
                errors += 1
                self.audit.record(step, "tool", name=call.name, args=call.args,
                                  ok=False, detail=str(e))
                self.memory.add("tool", f"error: {e}", tokens=8)
                if errors >= self.error_budget:
                    return self._finish(StopReason.ERROR_BUDGET, step)
                continue

            if tool.dangerous:
                verdict = self.approve(call) if self.approve else False
                if not verdict:
                    self.audit.record(step, "gate", name=call.name,
                                      args=call.args, ok=False,
                                      detail="awaiting human approval")
                    return self._finish(StopReason.NEEDS_APPROVAL, step,
                                        pending=call)
                self.audit.record(step, "gate", name=call.name, args=call.args,
                                  detail="approved")

            try:
                value = await self.registry.invoke(call)
            except ToolDenied as e:
                errors += 1
                self.audit.record(step, "tool", name=call.name, args=call.args,
                                  ok=False, detail=f"denied: {e}")
                self.memory.add("tool", f"denied: {e}", tokens=8)
                if errors >= self.error_budget:
                    return self._finish(StopReason.ERROR_BUDGET, step)
                continue
            except Exception as e:
                errors += 1
                self.audit.record(step, "tool", name=call.name, args=call.args,
                                  ok=False, detail=f"{type(e).__name__}: {e}")
                self.memory.add("tool", f"error: {e}", tokens=8)
                if errors >= self.error_budget:
                    return self._finish(StopReason.ERROR_BUDGET, step)
                continue

            result = ToolResult(call.call_id, call.name, True, value)
            self.audit.record(step, "tool", name=call.name, args=call.args)
            self.memory.add("tool", f"{call.name} -> {result.value}",
                            tokens=len(str(result.value).split()))

        return self._finish(StopReason.MAX_STEPS, self.max_steps)
