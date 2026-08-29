"""Loads the role -> domain affinity table from docs/role_domain_mapping.csv.

This is the piece that lets the Fusion Engine (stage 3) disambiguate a
query like "what is the risk management process?" differently depending on
who's asking, per the requester-identity gap identified 2026-08-29 (see
CLAUDE.md). Kept as a plain CSV so it's editable without touching code and
usable as a small evaluation dataset for the paper.
"""

from __future__ import annotations

import csv

import config

_cache: dict[str, str | None] | None = None


def load_role_domain_map() -> dict[str, str | None]:
    global _cache
    if _cache is not None:
        return _cache

    mapping: dict[str, str | None] = {}
    with open(config.ROLE_DOMAIN_MAP_PATH, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            role = row["role"].strip().lower()
            domain = row["domain"].strip().lower()
            mapping[role] = domain if domain in config.DOMAINS else None

    _cache = mapping
    return mapping
