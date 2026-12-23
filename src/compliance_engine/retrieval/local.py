from __future__ import annotations

import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from ..models import PolicyClause
from .base import load_policies

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with "
            "you your we our they their".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class LocalBM25Retriever:
    """Keyword retrieval over the policy clauses. No external service, so it is the default for
    development and tests; Azure AI Search (hybrid keyword + vector) is the production option."""

    def __init__(self, policies_dir: str | Path) -> None:
        self._clauses = load_policies(policies_dir)
        self._bm25 = BM25Okapi([tokenize(f"{c.title} {c.title} {c.text}") for c in self._clauses])

    def search(self, query: str, k: int) -> list[PolicyClause]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self._clauses)), key=lambda i: scores[i], reverse=True)
        return [self._clauses[i] for i in ranked[:k] if scores[i] > 0]

    def all_clauses(self) -> list[PolicyClause]:
        return list(self._clauses)
