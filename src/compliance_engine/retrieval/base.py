from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from ..models import PolicyClause

# Each rule in policies/*.md starts with:  ## RULE-ID | Title | severity [| always]
# "always" marks rules about something MISSING from a video (e.g. no "sponsored" label). Similarity
# search cannot retrieve a rule for content that is absent, so these are checked on every video.
_HEADING = re.compile(
    r"^##\s+([A-Z]{2,5}-\d{2})\s*\|\s*(.+?)\s*\|\s*(low|medium|high)\s*(\|\s*always\s*)?$", re.M)


def load_policies(policies_dir: str | Path) -> list[PolicyClause]:
    """Split the policy documents into one clause per rule (the unit we retrieve and cite)."""
    clauses: list[PolicyClause] = []
    for path in sorted(Path(policies_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        matches = list(_HEADING.finditer(text))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[m.end():end].strip()
            clauses.append(PolicyClause(rule_id=m.group(1), title=m.group(2), severity=m.group(3),
                                        text=body, source=path.name, always=bool(m.group(4))))
    ids = [c.rule_id for c in clauses]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate rule ids in policies: {sorted(dupes)}")
    return clauses


class PolicyRetriever(Protocol):
    def search(self, query: str, k: int) -> list[PolicyClause]: ...

    def all_clauses(self) -> list[PolicyClause]: ...
