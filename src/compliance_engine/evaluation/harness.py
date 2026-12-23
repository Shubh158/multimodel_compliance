"""Evaluation: run the workflow over a labeled set of videos and measure accuracy (rule-level
precision, recall, F1), latency and token cost, the numbers you need to compare prompts,
models and retrieval settings."""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from ..graph import run_audit
from ..models import ComplianceReport


@dataclass
class ItemResult:
    fixture: str
    expected: set[str]
    predicted: set[str]
    status: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    rejected: int

    @property
    def tp(self) -> int: return len(self.expected & self.predicted)
    @property
    def fp(self) -> int: return len(self.predicted - self.expected)
    @property
    def fn(self) -> int: return len(self.expected - self.predicted)


@dataclass
class EvalResult:
    items: list[ItemResult] = field(default_factory=list)
    price_input_per_1m: float | None = None
    price_output_per_1m: float | None = None

    def summary(self) -> dict:
        tp, fp, fn = (sum(getattr(i, a) for i in self.items) for a in ("tp", "fp", "fn"))
        p, r, f1 = score(tp, fp, fn)
        lat = sorted(i.latency_ms for i in self.items) or [0.0]
        tin = sum(i.input_tokens for i in self.items)
        tout = sum(i.output_tokens for i in self.items)
        clean = [i for i in self.items if not i.expected]
        out = {
            "videos": len(self.items),
            "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "clean_videos_passed": sum(1 for i in clean if not i.predicted),
            "clean_videos": len(clean),
            "errors": sum(1 for i in self.items if i.status == "ERROR"),
            "hallucinations_rejected": sum(i.rejected for i in self.items),
            "latency_p50_ms": round(statistics.median(lat), 1),
            "latency_p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1),
            "tokens_in": tin, "tokens_out": tout,
        }
        if self.price_input_per_1m is not None and self.price_output_per_1m is not None and self.items:
            cost = tin / 1e6 * self.price_input_per_1m + tout / 1e6 * self.price_output_per_1m
            out["cost_usd_total"] = round(cost, 5)
            out["cost_usd_per_video"] = round(cost / len(self.items), 6)
        return out

    def to_markdown(self) -> str:
        s = self.summary()
        lines = ["# Evaluation report", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in s.items()]
        lines += ["", "| Video | Expected | Predicted | Status | Latency ms |", "|---|---|---|---|---|"]
        for i in self.items:
            lines.append(f"| {Path(i.fixture).stem} | {', '.join(sorted(i.expected)) or '-'} | "
                         f"{', '.join(sorted(i.predicted)) or '-'} | {i.status} | {i.latency_ms:.0f} |")
        return "\n".join(lines) + "\n"


def score(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate(graph, dataset_path: str | Path, root: str | Path = ".",
             price_input_per_1m: float | None = None, price_output_per_1m: float | None = None) -> EvalResult:
    result = EvalResult(price_input_per_1m=price_input_per_1m, price_output_per_1m=price_output_per_1m)
    for line in Path(dataset_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        report: ComplianceReport = run_audit(graph, fixture_path=str(Path(root) / row["fixture"]))
        result.items.append(ItemResult(
            fixture=row["fixture"], expected=set(row["expected"]),
            predicted={v.rule_id for v in report.violations}, status=report.status,
            latency_ms=report.timings_ms.get("total", 0.0),
            input_tokens=report.usage.input_tokens, output_tokens=report.usage.output_tokens,
            rejected=len(report.rejected),
        ))
    return result
