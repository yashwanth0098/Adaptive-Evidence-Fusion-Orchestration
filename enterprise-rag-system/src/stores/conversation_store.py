"""Stage 1 backing store: Conversation History Store.

Holds per-session turns (query, routed domain, answer, timestamp) plus a
minimal user profile stub, as shown in the Conversation Context Manager box
of the architecture.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import config
from src.stores._json_utils import load_json, save_json


class ConversationStore:
    def __init__(self) -> None:
        self._path = config.CONVERSATION_STORE_PATH
        self._sessions: dict[str, dict[str, Any]] = load_json(self._path, {})

    def _ensure_session(self, session_id: str) -> dict[str, Any]:
        if session_id not in self._sessions:
            self._sessions[session_id] = {
                "user_profile": {},
                "turns": [],
            }
        return self._sessions[session_id]

    def add_turn(self, session_id: str, query: str, domain: str, answer: str) -> None:
        session = self._ensure_session(session_id)
        session["turns"].append(
            {
                "query": query,
                "domain": domain,
                "answer": answer,
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            }
        )
        save_json(self._path, self._sessions)

    def get_recent_turns(self, session_id: str, limit: int = config.MAX_CONTEXT_TURNS) -> list[dict]:
        session = self._sessions.get(session_id)
        if not session:
            return []
        return session["turns"][-limit:]

    def get_user_profile(self, session_id: str) -> dict:
        return self._sessions.get(session_id, {}).get("user_profile", {})

    def set_user_profile(self, session_id: str, profile: dict[str, Any]) -> None:
        session = self._ensure_session(session_id)
        session["user_profile"].update(profile)
        save_json(self._path, self._sessions)
