"""Plate text normalisation and format validation (configurable regex patterns)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_CLEAN = re.compile(r"[^A-Z0-9]")


def normalize(text: str) -> str:
    """Upper-case and strip everything that is not A-Z / 0-9 (spaces, dashes, dots)."""
    return _CLEAN.sub("", (text or "").upper())


@dataclass
class ValidationResult:
    valid: bool
    pattern: str | None
    rank: int | None = None  # index in the pattern list (0 = most specific / preferred)


class PlateValidator:
    """Patterns are tried in order; list the most specific (your country's) format first."""

    def __init__(self, patterns: Iterable):
        self.patterns: list[tuple[str, re.Pattern]] = []
        for p in patterns:
            name = p.name if hasattr(p, "name") else p["name"]
            rx = p.regex if hasattr(p, "regex") else p["regex"]
            self.patterns.append((name, re.compile(rx)))

    def validate(self, text: str) -> ValidationResult:
        t = normalize(text)
        if not t:
            return ValidationResult(False, None)
        for i, (name, rx) in enumerate(self.patterns):
            if rx.match(t):
                return ValidationResult(True, name, i)
        return ValidationResult(False, None)
