import json

import httpx
import pytest

from compliance_engine.ingestion import VideoIndexerClient, VideoIndexerError, load_fixture, parse_index
from compliance_engine.ingestion.video_indexer import parse_timestamp
from conftest import ROOT

SAMPLE = ROOT / "data" / "samples" / "video_indexer_index.json"


def test_parse_timestamp():
    assert parse_timestamp("0:00:12.5") == pytest.approx(12.5)
    assert parse_timestamp("1:02:03.25") == pytest.approx(3723.25)
    assert parse_timestamp("0:00:07.8800000") == pytest.approx(7.88)
    assert parse_timestamp(None) == 0.0


def test_parse_index_extracts_transcript_ocr_and_labels():
    video = parse_index(json.loads(SAMPLE.read_text()))
    assert video.video_id == "a1b2c3d4e5"
    assert video.duration == 21
    assert [s.text for s in video.transcript] == ["Introducing the Nova X.",
                                                  "It is simply the best phone in the world, guaranteed."]
    assert video.transcript[1].start == pytest.approx(3.1)
    # "NOVA X" appears twice on screen: one segment per appearance, sorted by time
    assert [(s.text, s.start) for s in video.ocr] == [("NOVA X", 0.0), ("NOVA X", 15.5), ("Pre-book now", 16.0)]
    assert video.labels == ["phone", "stage"]


def test_load_fixture_accepts_raw_index_and_own_format():
    assert load_fixture(SAMPLE).video_id == "a1b2c3d4e5"
    assert load_fixture(ROOT / "data/fixtures/vid01_supplement.json").name == "ImmunoMax supplement ad"


def _client(handler, **kw):
    return VideoIndexerClient("sub", "rg", "acct-name", "acct-id", "eastus",
                              arm_token_provider=lambda: "arm-token",
                              http=httpx.Client(transport=httpx.MockTransport(handler)), poll_seconds=0, **kw)


def test_client_uploads_polls_and_parses():
    index = json.loads(SAMPLE.read_text())
    states = iter(["Uploaded", "Processing", "Processed"])
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.host, req.url.path))
        if req.url.host == "management.azure.com":
            assert req.headers["Authorization"] == "Bearer arm-token"
            assert json.loads(req.content) == {"permissionType": "Contributor", "scope": "Account"}
            return httpx.Response(200, json={"accessToken": "vi-token"})
        assert req.url.params["accessToken"] == "vi-token"
        if req.method == "POST":
            assert req.url.path == "/eastus/Accounts/acct-id/Videos"
            assert req.url.params["videoUrl"] == "https://example.com/ad.mp4"
            return httpx.Response(200, json={"id": "a1b2c3d4e5"})
        return httpx.Response(200, json={**index, "state": next(states)})

    video = _client(handler).index_video("ad", video_url="https://example.com/ad.mp4")
    assert video.video_id == "a1b2c3d4e5" and len(video.transcript) == 2
    assert sum(1 for m, *_ in seen if m == "GET") == 3          # polled until Processed
    assert sum(1 for _, host, _ in seen if host == "management.azure.com") == 1  # token cached


def test_client_reports_failed_indexing_and_http_errors():
    def failed(req):
        if req.url.host == "management.azure.com":
            return httpx.Response(200, json={"accessToken": "t"})
        if req.method == "POST":
            return httpx.Response(200, json={"id": "v1"})
        return httpx.Response(200, json={"state": "Failed"})

    with pytest.raises(VideoIndexerError, match="failed"):
        _client(failed).index_video("ad", video_url="https://x/ad.mp4")

    with pytest.raises(VideoIndexerError, match="401"):
        _client(lambda r: httpx.Response(401, text="unauthorized")).access_token()
