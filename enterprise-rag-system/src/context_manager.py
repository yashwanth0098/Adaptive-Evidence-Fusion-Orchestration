"""Stage 1: Conversation Context Manager.

Aggregates recent turns + user profile into a Context State Representation,
and records new turns once a response is finalized. Also derives a soft
"focus_domain" hint (the domain of the most recent turn) that stage 3
(Evidence Fusion Engine) uses as its context-relevance signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import config
from src.stores.conversation_store import ConversationStore


@dataclass
class ContextState:
    session_id: str
    recent_turns: list[dict] = field(default_factory=list)
    user_profile: dict = field(default_factory=dict)
    focus_domain: str | None = None
    role: str | None = None

    def as_prompt_snippet(self) -> str:
        if not self.recent_turns:
            return "(no prior conversation this session)"
        lines = []
        for turn in self.recent_turns:
            lines.append(f"User asked ({turn['domain']}): {turn['query']}")
            lines.append(f"Assistant answered: {turn['answer'][:300]}")
        return "\n".join(lines)


class ConversationContextManager:
    def __init__(self, store: ConversationStore | None = None) -> None:
        self._store = store or ConversationStore()

    def build_context(self, session_id: str, role: str | None = None) -> ContextState:
        if role:
            self._store.set_user_profile(session_id, {"role": role})

        recent_turns = self._store.get_recent_turns(session_id)
        focus_domain = recent_turns[-1]["domain"] if recent_turns else None
        user_profile = self._store.get_user_profile(session_id)
        return ContextState(
            session_id=session_id,
            recent_turns=recent_turns,
            user_profile=user_profile,
            focus_domain=focus_domain,
            role=role or user_profile.get("role"),
        )

    def record_turn(self, session_id: str, query: str, domain: str, answer: str) -> None:
        self._store.add_turn(session_id, query, domain, answer)
