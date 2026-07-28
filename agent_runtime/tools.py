import inspect
from dataclasses import dataclass


class ToolDenied(Exception):
    """Raised when policy blocks a call. Never means the tool itself failed."""


class ToolNotFound(Exception):
    pass


@dataclass
class ToolCall:
    name: str
    args: dict
    call_id: str = ""


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    value: object = None
    error: str = ""


@dataclass
class Tool:
    name: str
    description: str
    fn: object
    schema: dict
    # Tools that touch the outside world in a way you cannot take back.
    # These stop the loop and wait for a human unless explicitly pre-approved.
    dangerous: bool = False


class ToolRegistry:
    def __init__(self, *, allowlist=None):
        self._tools = {}
        self._allowlist = set(allowlist) if allowlist is not None else None

    def register(self, name, description, schema, *, dangerous=False):
        def decorator(fn):
            self._tools[name] = Tool(name, description, fn, schema, dangerous)
            return fn
        return decorator

    def add(self, tool):
        self._tools[tool.name] = tool

    def get(self, name):
        if name not in self._tools:
            raise ToolNotFound(f"unknown tool {name!r}")
        return self._tools[name]

    def specs(self):
        return [
            {"name": t.name, "description": t.description, "input_schema": t.schema}
            for t in self._tools.values()
        ]

    def check_allowed(self, name):
        if self._allowlist is not None and name not in self._allowlist:
            raise ToolDenied(f"{name!r} is not on the allowlist")

    async def invoke(self, call):
        tool = self.get(call.name)
        self.check_allowed(call.name)

        missing = [
            k for k in tool.schema.get("required", []) if k not in call.args
        ]
        if missing:
            raise ToolDenied(f"{call.name}: missing required args {missing}")

        result = tool.fn(**call.args)
        if inspect.isawaitable(result):
            result = await result
        return result
