import json

from fastapi.testclient import TestClient

from compliance_engine.api import create_app
from compliance_engine.evaluation import evaluate, score
from compliance_engine.ingestion import load_fixture
from conftest import ROOT, violations_json

DATASET = ROOT / "data/eval/dataset.jsonl"


def _oracle():
    """Answers with the labeled rules for whichever video is in the prompt, quoting real text."""
    rows = [json.loads(l) for l in DATASET.read_text().splitlines() if l.strip()]
    by_name = {}
    for r in rows:
        v = load_fixture(ROOT / r["fixture"])
        by_name[v.name] = (r["expected"], v.transcript[1].text)

    def respond(messages):
        prompt = messages[-1].content
        for name, (expected, quote) in by_name.items():
            if f"VIDEO: {name} " in prompt:
                return violations_json(*[{"rule_id": rid, "evidence": quote} for rid in expected])
        raise AssertionError("unknown video in prompt")
    return respond


def test_api_audit_lifecycle(make_graph):
    _, _, pipeline = make_graph(lambda m: violations_json(
        {"rule_id": "PRC-01", "evidence": "Get the StreamBox device absolutely free today."}))
    client = TestClient(create_app(pipeline))
    assert client.get("/health").json() == {"status": "ok", "video_indexer": False}
    assert len(client.get("/policies").json()) == 9

    job = client.post("/audits", json={"fixture": "data/fixtures/vid05_streaming_free.json"})
    assert job.status_code == 202
    result = client.get(f"/audits/{job.json()['id']}").json()  # TestClient runs background tasks first
    assert result["status"] == "done"
    assert result["report"]["status"] == "FAIL"
    assert result["report"]["violations"][0]["rule_id"] == "PRC-01"

    assert client.get("/audits/nope").status_code == 404
    assert client.post("/audits", json={}).status_code == 422
    assert client.post("/audits", json={"fixture": "x", "video_url": "y"}).status_code == 422
    outside = client.post("/audits", json={"fixture": "../../etc/passwd"}).json()
    assert client.get(f"/audits/{outside['id']}").json()["status"] == "failed"


def test_score():
    assert score(8, 2, 0) == (0.8, 1.0, 0.8 * 2 / 1.8)
    assert score(0, 0, 0) == (1.0, 1.0, 1.0)


def test_evaluation_harness_end_to_end(make_graph):
    graph, _, _ = make_graph(_oracle(), price_input_per_1m=0.15, price_output_per_1m=0.60)
    result = evaluate(graph, DATASET, root=ROOT, price_input_per_1m=0.15, price_output_per_1m=0.60)
    s = result.summary()
    assert s["videos"] == 12 and s["errors"] == 0
    assert (s["precision"], s["recall"], s["f1"]) == (1.0, 1.0, 1.0)  # retrieval surfaces every labeled rule
    assert s["clean_videos_passed"] == s["clean_videos"] == 3
    assert s["tokens_in"] == 12_000 and s["cost_usd_per_video"] == round((1000 * 0.15 + 50 * 0.60) / 1e6, 6)
    assert "| vid03_influencer_skincare | DSC-01 | DSC-01 | FAIL |" in result.to_markdown()
