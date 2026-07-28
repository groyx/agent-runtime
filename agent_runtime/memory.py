import json
import os
import tempfile
from dataclasses import asdict, dataclass, field


@dataclass
class Turn:
    role: str
    content: str
    tokens: int = 0
    pinned: bool = False


@dataclass
class Memory:
    """Working context plus a facts list that survives compaction.

    Compaction drops old turns, so anything the agent must not forget has to
    live outside the turn list. That is what `facts` is for.
    """
    turns: list = field(default_factory=list)
    facts: list = field(default_factory=list)
    compactions: int = 0

    def add(self, role, content, tokens=0, pinned=False):
        self.turns.append(Turn(role, content, tokens, pinned))

    def remember(self, fact):
        if fact not in self.facts:
            self.facts.append(fact)

    @property
    def total_tokens(self):
        return sum(t.tokens for t in self.turns)

    def compact(self, *, max_tokens, keep_recent=4, summarize=None):
        """Drop the oldest unpinned turns once the budget is blown.

        Returns True if anything was dropped. Pinned turns and facts are never
        touched, so the agent keeps its objective and its findings.
        """
        if self.total_tokens <= max_tokens:
            return False

        recent = self.turns[-keep_recent:] if keep_recent else []
        recent_ids = {id(t) for t in recent}
        candidates = [
            t for t in self.turns
            if not t.pinned and id(t) not in recent_ids
        ]
        if not candidates:
            return False

        dropped = []
        for turn in candidates:
            if self.total_tokens <= max_tokens:
                break
            self.turns.remove(turn)
            dropped.append(turn)

        if dropped and summarize is not None:
            summary = summarize(dropped)
            if summary:
                self.remember(summary)

        self.compactions += 1
        return bool(dropped)

    def snapshot(self):
        return {
            "turns": [asdict(t) for t in self.turns],
            "facts": list(self.facts),
            "compactions": self.compactions,
        }

    @classmethod
    def restore(cls, data):
        m = cls()
        m.turns = [Turn(**t) for t in data.get("turns", [])]
        m.facts = list(data.get("facts", []))
        m.compactions = data.get("compactions", 0)
        return m


def save(memory, path):
    """Atomic write: a crash mid-save must not leave a truncated file behind."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(memory.snapshot(), f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load(path):
    with open(path, encoding="utf-8") as f:
        return Memory.restore(json.load(f))
