from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Segment(BaseModel):
    """A piece of text from the video with its time range in seconds."""

    text: str
    start: float = 0.0
    end: float = 0.0


class VideoContent(BaseModel):
    """What the pipeline knows about a video: speech, on-screen text and metadata."""

    video_id: str
    name: str = ""
    duration: float = 0.0
    transcript: list[Segment] = Field(default_factory=list)
    ocr: list[Segment] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.transcript and not self.ocr


class PolicyClause(BaseModel):
    rule_id: str
    title: str
    severity: str
    text: str
    source: str = ""
    always: bool = False  # checked on every video, not only when retrieved


class Severity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Violation(BaseModel):
    rule_id: str
    severity: Severity = Severity.medium
    timestamp: Optional[float] = Field(None, description="Seconds into the video")
    evidence: str = Field(..., description="Verbatim quote from the transcript or on-screen text")
    source: str = Field("transcript", description="transcript or ocr")
    explanation: str = ""


class JudgeVerdict(BaseModel):
    """Raw output expected from the LLM judge."""

    violations: list[Violation] = Field(default_factory=list)


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(input_tokens=self.input_tokens + other.input_tokens,
                     output_tokens=self.output_tokens + other.output_tokens)


class ComplianceReport(BaseModel):
    video_id: str
    name: str = ""
    status: str  # PASS | FAIL | ERROR
    violations: list[Violation] = Field(default_factory=list)
    rejected: list[Violation] = Field(default_factory=list, description="Dropped by the grounding check")
    policies_checked: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)
    cost_usd: Optional[float] = None
