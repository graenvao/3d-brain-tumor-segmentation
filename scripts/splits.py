"""Explicit patient-level split manifest handling (no implicit fallbacks)."""
from __future__ import annotations
import json
from pathlib import Path

ROLES = ("train", "checkpoint_selection", "test")

def load_splits(path: str | Path) -> dict[str, list[str]]:
    data = json.loads(Path(path).read_text())
    splits = {role: list(data.get(role, [])) for role in ROLES}
    validate_splits(splits)
    return splits

def validate_splits(splits: dict[str, list[str]]) -> None:
    seen: dict[str, str] = {}
    for role in ROLES:
        cases = splits.get(role, [])
        if len(cases) != len(set(cases)):
            raise ValueError(f"Duplicate case inside split '{role}'")
        for case in cases:
            if case in seen:
                raise ValueError(f"Case {case} appears in both '{seen[case]}' and '{role}'")
            seen[case] = role
    if not splits.get("train"):
        raise ValueError("Split manifest has no training cases")

def cases_for(splits: dict[str, list[str]], role: str) -> list[str]:
    if role not in ROLES:
        raise ValueError(f"Unknown split role: {role}")
    cases = splits[role]
    if not cases:
        raise ValueError(f"Split '{role}' is empty; refusing implicit fallback")
    return cases
