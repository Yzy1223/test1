from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass
class ConversationTurn:
    """One user/assistant turn stored in short-term memory."""

    user: str
    assistant: str


class RecentConversationMemory:
    """In-memory conversation store that keeps the latest N turns per session."""

    def __init__(self, max_turns: int = 5) -> None:
        """Configure the maximum number of turns retained for each session."""
        self.max_turns = max_turns
        self._store: defaultdict[str, deque[ConversationTurn]] = defaultdict(lambda: deque(maxlen=max_turns))

    def get_history(self, session_id: str) -> list[ConversationTurn]:
        """Return recent turns for a session in chronological order."""
        return list(self._store[session_id])

    def add_turn(self, session_id: str, user: str, assistant: str) -> None:
        """Append a completed user/assistant turn to memory."""
        self._store[session_id].append(ConversationTurn(user=user, assistant=assistant))

    def render(self, session_id: str) -> str:
        """Render recent memory as compact text for the answer prompt."""
        turns = self.get_history(session_id)
        if not turns:
            return "无"
        lines: list[str] = []
        for index, turn in enumerate(turns, start=1):
            lines.append(f"第 {index} 轮用户：{turn.user}")
            lines.append(f"第 {index} 轮助手：{turn.assistant}")
        return "\n".join(lines)

    def count(self, session_id: str) -> int:
        """Return how many turns are currently stored for a session."""
        return len(self._store[session_id])
