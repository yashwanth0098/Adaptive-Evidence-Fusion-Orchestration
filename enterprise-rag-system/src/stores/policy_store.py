"""Stage 4 backing store: Policy Store (Routing Policies, Weights, Constraints).

Seeds from config.DEFAULT_FUSION_WEIGHTS and per-domain running stats, then
gets nudged by the Human-in-the-Loop feedback loop (stage 6 -> stage 4 red
dashed "Feedback / Learning Flow" in the architecture) — this is the
"continuous learning" part of the pipeline, implemented as a simple
exponential moving average rather than a trained model, per the
"simplified" scope decision in CLAUDE.md.
"""

from __future__ import annotations

import config
from src.stores._json_utils import load_json, save_json

_LEARNING_RATE = 0.15


def _default_state() -> dict:
    return {
        "fusion_weights": dict(config.DEFAULT_FUSION_WEIGHTS),
        "domain_stats": {
            domain: {"historical_success": 0.5, "failure_rate": 0.0, "observations": 0}
            for domain in config.DOMAINS
        },
    }


class PolicyStore:
    def __init__(self) -> None:
        self._path = config.POLICY_STORE_PATH
        self._state = load_json(self._path, None) or _default_state()
        # Guard against a stale file missing newly-added domains or signals.
        for domain in config.DOMAINS:
            self._state["domain_stats"].setdefault(
                domain, {"historical_success": 0.5, "failure_rate": 0.0, "observations": 0}
            )
        for signal, weight in config.DEFAULT_FUSION_WEIGHTS.items():
            self._state["fusion_weights"].setdefault(signal, weight)

    def fusion_weights(self) -> dict[str, float]:
        return dict(self._state["fusion_weights"])

    def domain_stats(self, domain: str) -> dict:
        return dict(self._state["domain_stats"][domain])

    def apply_feedback(self, domain: str, overall_score: float, was_negative: bool) -> None:
        """Nudge the domain's running historical-success / failure-rate stats
        towards this observation's outcome (EMA update)."""
        stats = self._state["domain_stats"][domain]
        stats["historical_success"] = (
            1 - _LEARNING_RATE
        ) * stats["historical_success"] + _LEARNING_RATE * overall_score
        target_failure = 1.0 if was_negative else 0.0
        stats["failure_rate"] = (1 - _LEARNING_RATE) * stats["failure_rate"] + _LEARNING_RATE * target_failure
        stats["observations"] += 1
        save_json(self._path, self._state)
