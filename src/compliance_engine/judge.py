"""LLM judge: reads the video's transcript and on-screen text next to the retrieved policy
clauses and returns violations as strict JSON.

The judge asks for JSON and parses it itself (instead of relying on tool calling), so it works
with any chat deployment and with fake models in tests.
"""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from .models import JudgeVerdict, PolicyClause, Usage, VideoContent

SYSTEM_PROMPT = """You are a strict advertising compliance reviewer.
You receive (1) the spoken transcript and on-screen text of a video ad, each line prefixed with
its timestamp in seconds, and (2) the policy rules that may apply.

Report a violation only when the video clearly breaks one of the GIVEN rules.
For every violation:
- rule_id: one of the given rule ids, exactly as written
- severity: the severity of that rule (low, medium or high)
- timestamp: seconds where the problem occurs
- evidence: an exact, verbatim quote copied from the transcript or on-screen text (no paraphrase)
- source: "transcript" or "ocr", where the evidence comes from
- explanation: one sentence on why it breaks the rule

If nothing breaks a rule, return no violations. Do not invent rules or quotes.
Answer with JSON only, in exactly this shape:
{"violations": [{"rule_id": "...", "severity": "...", "timestamp": 0.0, "evidence": "...", "source": "transcript", "explanation": "..."}]}"""


def format_content(video: VideoContent) -> str:
    lines = [f"VIDEO: {video.name or video.video_id} ({video.duration:.0f}s)", "", "TRANSCRIPT:"]
    lines += [f"[{s.start:.1f}s] {s.text}" for s in video.transcript] or ["(none)"]
    lines += ["", "ON-SCREEN TEXT:"]
    lines += [f"[{s.start:.1f}s] {s.text}" for s in video.ocr] or ["(none)"]
    if video.labels:
        lines += ["", "VISUAL LABELS: " + ", ".join(video.labels[:30])]
    return "\n".join(lines)


def format_policies(clauses: list[PolicyClause]) -> str:
    return "\n\n".join(f"[{c.rule_id}] {c.title} (severity: {c.severity})\n{c.text}" for c in clauses)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def parse_verdict(text: str) -> JudgeVerdict:
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Judge did not return JSON: {text[:200]}")
    try:
        return JudgeVerdict.model_validate(json.loads(cleaned[start:end + 1]))
    except (json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"Judge returned invalid JSON: {e}") from e


def usage_of(message: Any) -> Usage:
    meta = getattr(message, "usage_metadata", None) or {}
    return Usage(input_tokens=int(meta.get("input_tokens", 0)), output_tokens=int(meta.get("output_tokens", 0)))


class LLMJudge:
    def __init__(self, model: BaseChatModel, max_retries: int = 1) -> None:
        self.model = model
        self.max_retries = max_retries

    def assess(self, video: VideoContent, clauses: list[PolicyClause]) -> tuple[JudgeVerdict, Usage]:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"POLICY RULES:\n{format_policies(clauses)}\n\n{format_content(video)}"),
        ]
        usage = Usage()
        last_error: Exception | None = None
        for _ in range(self.max_retries + 1):
            reply: AIMessage = self.model.invoke(messages)
            usage = usage + usage_of(reply)
            try:
                return parse_verdict(str(reply.content)), usage
            except ValueError as e:  # malformed output: ask once more, showing the error
                last_error = e
                messages = messages + [reply, HumanMessage(content=f"{e}. Reply with valid JSON only.")]
        raise ValueError(f"Judge failed after retries: {last_error}")
