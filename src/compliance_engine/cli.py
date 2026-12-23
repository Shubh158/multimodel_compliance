"""Command line:

    compliance audit --fixture data/fixtures/vid04_phone_launch.json
    compliance audit --url https://.../ad.mp4
    compliance evaluate                    # labeled set -> reports/eval_report.md
    compliance index-policies              # push policies to Azure AI Search
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ROOT, get_settings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="compliance")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="check one video")
    src = a.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="public video URL (sent to Azure Video Indexer)")
    src.add_argument("--file", help="local video file (uploaded to Azure Video Indexer)")
    src.add_argument("--fixture", help="pre-extracted content JSON")
    a.add_argument("--name", default=None)
    e = sub.add_parser("evaluate", help="run the labeled evaluation set")
    e.add_argument("--dataset", default=str(ROOT / "data/eval/dataset.jsonl"))
    e.add_argument("--out", default=str(ROOT / "reports"))
    sub.add_parser("index-policies", help="create/update the Azure AI Search index from policies/")
    args = ap.parse_args(argv)

    settings = get_settings()

    if args.cmd == "index-policies":
        from .factory import embedder
        from .retrieval.azure_search import build_index

        embed = embedder(settings)
        dims = len(embed("dimension probe"))
        n = build_index(settings.azure_search_endpoint, settings.azure_search_api_key, settings.azure_search_index,
                        embed, settings.policies_dir, dims)
        print(f"Indexed {n} policy clauses into '{settings.azure_search_index}' ({dims}-dim vectors)")
        return 0

    from .factory import build_pipeline
    from .graph import build_graph, run_audit

    graph = build_graph(build_pipeline(settings))

    if args.cmd == "audit":
        report = run_audit(graph, video_url=args.url, file_path=args.file, fixture_path=args.fixture, name=args.name)
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        return 0 if report.status != "ERROR" else 1

    from .evaluation import evaluate

    result = evaluate(graph, args.dataset, root=ROOT, price_input_per_1m=settings.price_input_per_1m,
                      price_output_per_1m=settings.price_output_per_1m)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_report.md").write_text(result.to_markdown(), encoding="utf-8")
    (out / "eval_summary.json").write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")
    print(json.dumps(result.summary(), indent=2))
    print(f"\nFull report: {out / 'eval_report.md'}")
    return 0


def run() -> int:
    try:
        return main()
    except RuntimeError as e:  # missing configuration and similar: one clear line, no traceback
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(run())
