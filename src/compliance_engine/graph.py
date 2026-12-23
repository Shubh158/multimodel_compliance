"""The compliance workflow as a LangGraph state machine.

    ingest ──(no content)──────────────────────────────────────► report
       │
       ▼
    retrieve_policies ──► assess (LLM judge) ──► ground (drop hallucinations) ──► report
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .grounding import ground
from .ingestion import VideoIndexerClient, load_fixture
from .judge import LLMJudge
from .models import ComplianceReport, PolicyClause, Usage, VideoContent, Violation
from .retrieval import PolicyRetriever


class AuditState(TypedDict, total=False):
    # input: exactly one of these
    video_url: str
    file_path: str
    fixture_path: str
    name: str
    # working state
    video: VideoContent
    clauses: list[PolicyClause]
    candidates: list[Violation]
    kept: list[Violation]
    rejected: list[Violation]
    usage: Usage
    timings_ms: dict[str, float]
    error: str
    report: ComplianceReport


@dataclass
class Pipeline:
    retriever: PolicyRetriever
    judge: LLMJudge
    indexer: Optional[VideoIndexerClient] = None
    top_k: int = 4
    max_clauses: int = 10
    price_input_per_1m: Optional[float] = None
    price_output_per_1m: Optional[float] = None


def query_windows(video: VideoContent, max_chars: int = 400) -> list[str]:
    """Split everything the video says or shows into ~400-character windows; each becomes one
    retrieval query, so a rule relevant to minute 3 is found even if minute 1 is about something else."""
    texts = [s.text for s in sorted(video.transcript + video.ocr, key=lambda s: s.start)]
    windows, current = [], ""
    for t in texts:
        if current and len(current) + len(t) > max_chars:
            windows.append(current)
            current = ""
        current = f"{current} {t}".strip()
    if current:
        windows.append(current)
    return windows


def _timed(name: str, state: AuditState, start: float) -> dict[str, float]:
    timings = dict(state.get("timings_ms", {}))
    timings[name] = round((time.perf_counter() - start) * 1000, 1)
    return timings


def build_graph(p: Pipeline):
    def ingest(state: AuditState) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            if state.get("fixture_path"):
                video = load_fixture(state["fixture_path"])
            elif state.get("video_url") or state.get("file_path"):
                if p.indexer is None:
                    raise RuntimeError("Video Indexer is not configured (see .env.example)")
                video = p.indexer.index_video(
                    name=state.get("name") or "video",
                    video_url=state.get("video_url"),
                    file_path=Path(state["file_path"]) if state.get("file_path") else None,
                )
            else:
                raise ValueError("Provide video_url, file_path or fixture_path")
        except Exception as e:  # report the failure instead of crashing the workflow
            return {"error": f"ingest: {e}", "timings_ms": _timed("ingest", state, t0)}
        if video.is_empty():
            return {"video": video, "error": "No speech or on-screen text found in the video",
                    "timings_ms": _timed("ingest", state, t0)}
        return {"video": video, "timings_ms": _timed("ingest", state, t0)}

    def retrieve_policies(state: AuditState) -> dict[str, Any]:
        t0 = time.perf_counter()
        found: dict[str, PolicyClause] = {c.rule_id: c for c in p.retriever.all_clauses() if c.always}
        for q in query_windows(state["video"]):
            for clause in p.retriever.search(q, p.top_k):
                found.setdefault(clause.rule_id, clause)
        clauses = list(found.values())[: p.max_clauses]
        return {"clauses": clauses, "timings_ms": _timed("retrieve", state, t0)}

    def assess(state: AuditState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not state["clauses"]:
            return {"candidates": [], "usage": Usage(), "timings_ms": _timed("assess", state, t0)}
        try:
            verdict, usage = p.judge.assess(state["video"], state["clauses"])
        except Exception as e:
            return {"error": f"assess: {e}", "candidates": [], "usage": Usage(),
                    "timings_ms": _timed("assess", state, t0)}
        return {"candidates": verdict.violations, "usage": usage, "timings_ms": _timed("assess", state, t0)}

    def ground_node(state: AuditState) -> dict[str, Any]:
        t0 = time.perf_counter()
        kept, rejected = ground(state.get("candidates", []), state["video"], state["clauses"])
        return {"kept": kept, "rejected": rejected, "timings_ms": _timed("ground", state, t0)}

    def report(state: AuditState) -> dict[str, Any]:
        video = state.get("video")
        usage = state.get("usage", Usage())
        cost = None
        if p.price_input_per_1m is not None and p.price_output_per_1m is not None:
            cost = round(usage.input_tokens / 1e6 * p.price_input_per_1m
                         + usage.output_tokens / 1e6 * p.price_output_per_1m, 6)
        kept = sorted(state.get("kept", []), key=lambda v: (v.timestamp is None, v.timestamp or 0))
        status = "ERROR" if state.get("error") else ("FAIL" if kept else "PASS")
        return {"report": ComplianceReport(
            video_id=video.video_id if video else "",
            name=(video.name if video else "") or state.get("name", ""),
            status=status,
            violations=kept,
            rejected=state.get("rejected", []),
            policies_checked=[c.rule_id for c in state.get("clauses", [])],
            error=state.get("error"),
            timings_ms=state.get("timings_ms", {}),
            usage=usage,
            cost_usd=cost,
        )}

    def after_ingest(state: AuditState) -> str:
        return "report" if state.get("error") else "retrieve_policies"

    def after_assess(state: AuditState) -> str:
        return "report" if state.get("error") else "ground"

    g = StateGraph(AuditState)
    g.add_node("ingest", ingest)
    g.add_node("retrieve_policies", retrieve_policies)
    g.add_node("assess", assess)
    g.add_node("ground", ground_node)
    g.add_node("report", report)
    g.add_edge(START, "ingest")
    g.add_conditional_edges("ingest", after_ingest, {"report": "report", "retrieve_policies": "retrieve_policies"})
    g.add_edge("retrieve_policies", "assess")
    g.add_conditional_edges("assess", after_assess, {"report": "report", "ground": "ground"})
    g.add_edge("ground", "report")
    g.add_edge("report", END)
    return g.compile()


def run_audit(graph, **inputs: str) -> ComplianceReport:
    t0 = time.perf_counter()
    state = graph.invoke({k: v for k, v in inputs.items() if v})
    report: ComplianceReport = state["report"]
    report.timings_ms["total"] = round((time.perf_counter() - t0) * 1000, 1)
    return report
