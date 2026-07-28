import json
import os
import time
from dataclasses import asdict, dataclass, field


@dataclass
class AuditEntry:
    step: int
    kind: str
    name: str = ""
    args: dict = field(default_factory=dict)
    ok: bool = True
    detail: str = ""
    ts: float = 0.0


class AuditLog:
    """Append-only trace of what the agent did. Written as JSONL so a crashed
    run still leaves everything up to the crash readable."""

    REDACT_KEYS = {"password", "token", "api_key", "secret", "authorization"}

    def __init__(self, path=None, *, clock=time.time):
        self.path = path
        self.entries = []
        self._clock = clock
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".",
                        exist_ok=True)

    @classmethod
    def _redact(cls, args):
        out = {}
        for k, v in (args or {}).items():
            if k.lower() in cls.REDACT_KEYS:
                out[k] = "***"
            elif isinstance(v, str) and len(v) > 500:
                out[k] = v[:500] + f"...(+{len(v) - 500} chars)"
            else:
                out[k] = v
        return out

    def record(self, step, kind, *, name="", args=None, ok=True, detail=""):
        entry = AuditEntry(step, kind, name, self._redact(args), ok, detail,
                           self._clock())
        self.entries.append(entry)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        return entry

    def failures(self):
        return [e for e in self.entries if not e.ok]

    def calls_to(self, name):
        return [e for e in self.entries if e.name == name and e.kind == "tool"]
