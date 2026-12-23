"""Grounding check: an LLM can cite a rule it was never shown, or quote words the video never
said. Both are dropped here, before anything reaches the report."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .models import PolicyClause, Severity, VideoContent, Violation

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s%₹$]")


def normalize(text: str) -> str:
    return _WS.sub(" ", _PUNCT.sub(" ", text.lower())).strip()


def quote_is_grounded(quote: str, haystack: str, threshold: float = 0.85) -> bool:
    """True if `quote` appears in `haystack` exactly, or nearly (small transcription differences)."""
    q, h = normalize(quote), normalize(haystack)
    if not q:
        return False
    if q in h:
        return True
    # Slide a window of the quote's length over the text and keep the best fuzzy match.
    n, step = len(q), max(1, len(q) // 4)
    best = 0.0
    for i in range(0, max(1, len(h) - n + 1), step):
        best = max(best, SequenceMatcher(None, q, h[i:i + n]).ratio())
        if best >= threshold:
            return True
    return False


def ground(violations: list[Violation], video: VideoContent,
           clauses: list[PolicyClause]) -> tuple[list[Violation], list[Violation]]:
    """Split violations into (kept, rejected)."""
    allowed = {c.rule_id: c for c in clauses}
    full_text = " ".join(s.text for s in video.transcript + video.ocr)
    kept, rejected = [], []
    seen: set[tuple[str, str]] = set()
    for v in violations:
        key = (v.rule_id, normalize(v.evidence))
        if v.rule_id not in allowed or not quote_is_grounded(v.evidence, full_text) or key in seen:
            rejected.append(v)
            continue
        seen.add(key)
        # Severity comes from the policy, not from the model.
        kept.append(v.model_copy(update={"severity": Severity(allowed[v.rule_id].severity)}))
    return kept, rejected
