import pytest

from compliance_engine.graph import query_windows, run_audit
from compliance_engine.ingestion import load_fixture
from compliance_engine.judge import parse_verdict
from conftest import ROOT, violations_json


def test_parse_verdict_handles_code_fences_and_rejects_garbage():
    v = parse_verdict('```json\n{"violations": [{"rule_id": "FIN-01", "evidence": "x"}]}\n```')
    assert v.violations[0].rule_id == "FIN-01"
    assert parse_verdict('{"violations": []}').violations == []
    with pytest.raises(ValueError):
        parse_verdict("I think it is fine.")


def test_query_windows_cover_all_text():
    video = load_fixture(ROOT / "data/fixtures/vid03_influencer_skincare.json")
    windows = query_windows(video, max_chars=120)
    assert len(windows) > 1
    joined = " ".join(windows)
    assert all(s.text in joined for s in video.transcript + video.ocr)


def test_violation_found_and_hallucination_rejected(make_graph, fixture_path):
    def respond(messages):
        prompt = messages[-1].content
        assert "[FIN-01]" in prompt and "guaranteed 20% monthly returns" in prompt
        return violations_json(
            {"rule_id": "FIN-01", "severity": "high", "timestamp": 5,
             "evidence": "guaranteed 20% monthly returns with zero risk", "source": "transcript",
             "explanation": "Promises guaranteed returns."},
            {"rule_id": "FIN-01", "evidence": "returns are certified by the RBI", "explanation": "invented"},
        )

    graph, model, _ = make_graph(respond, price_input_per_1m=0.15, price_output_per_1m=0.60)
    report = run_audit(graph, fixture_path=fixture_path("vid02_trading_app"))
    assert report.status == "FAIL"
    assert [v.rule_id for v in report.violations] == ["FIN-01"]
    assert len(report.rejected) == 1
    assert "FIN-01" in report.policies_checked and "DSC-01" in report.policies_checked  # always-checked rule
    assert report.usage.input_tokens == 1000 and report.cost_usd == pytest.approx(0.00018)
    assert {"ingest", "retrieve", "assess", "ground", "total"} <= set(report.timings_ms)


def test_clean_video_passes(make_graph, fixture_path):
    graph, _, _ = make_graph(lambda m: violations_json())
    assert run_audit(graph, fixture_path=fixture_path("vid11_clean_shoes")).status == "PASS"


def test_malformed_json_is_retried_once(make_graph, fixture_path):
    replies = iter(["Sure! The ad looks risky.", violations_json()])
    graph, model, _ = make_graph(lambda m: next(replies))
    report = run_audit(graph, fixture_path=fixture_path("vid11_clean_shoes"))
    assert report.status == "PASS" and model.calls == 2 and report.usage.input_tokens == 2000


def test_empty_video_skips_the_llm(make_graph, tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text('{"video_id": "v0", "transcript": [], "ocr": []}')
    graph, model, _ = make_graph(lambda m: violations_json())
    report = run_audit(graph, fixture_path=str(empty))
    assert report.status == "ERROR" and "No speech" in report.error and model.calls == 0


def test_llm_failure_becomes_error_report(make_graph, fixture_path):
    def boom(messages):
        raise RuntimeError("Azure OpenAI timeout")

    graph, _, _ = make_graph(boom)
    report = run_audit(graph, fixture_path=fixture_path("vid01_supplement"))
    assert report.status == "ERROR" and "timeout" in report.error


def test_url_without_video_indexer_is_a_clear_error(make_graph):
    graph, _, _ = make_graph(lambda m: violations_json())
    report = run_audit(graph, video_url="https://example.com/ad.mp4")
    assert report.status == "ERROR" and "Video Indexer is not configured" in report.error
