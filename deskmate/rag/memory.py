"""Short-term conversation memory: keep only the last N user/assistant turns.

A sliding window keeps prompts small (cheaper, faster, fits small local
models' context windows) while still letting follow-ups like "it still
doesn't work" make sense.
"""

from collections import defaultdict, deque


class ConversationMemory:
    def __init__(self, max_turns: int = 4):
        # One turn = one user message + one assistant reply = 2 messages.
        self.max_messages = max_turns * 2
        self._sessions: dict[str, deque] = defaultdict(lambda: deque(maxlen=self.max_messages))

    def history(self, session_id: str) -> list[dict]:
        """Messages for this session, oldest first."""
        return list(self._sessions[session_id])

    def add(self, session_id: str, user: str, assistant: str) -> None:
        """Store one exchange; deque(maxlen) silently drops the oldest messages."""
        self._sessions[session_id].append({"role": "user", "content": user})
        self._sessions[session_id].append({"role": "assistant", "content": assistant})

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
