"""Azure AI Video Indexer client (ARM-based accounts).

Flow: get an account access token from Azure Resource Manager, upload the video (by URL or
file), poll until indexing finishes, then read the index and keep the parts the compliance
check needs: transcript and on-screen text (OCR), each with timestamps.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from ..models import Segment, VideoContent

VI_API = "https://api.videoindexer.ai"
ARM_API = "https://management.azure.com"
ARM_API_VERSION = "2024-01-01"


class VideoIndexerError(RuntimeError):
    pass


def parse_timestamp(value: str | float | int | None) -> float:
    """Video Indexer times look like '0:00:12.34' (sometimes with 7 fractional digits)."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    parts = value.split(":")
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + float(p)
    return seconds


def _segments(items: list[dict[str, Any]]) -> list[Segment]:
    out: list[Segment] = []
    for item in items or []:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        instances = item.get("instances") or [{}]
        for inst in instances:
            out.append(Segment(text=text, start=parse_timestamp(inst.get("start")),
                               end=parse_timestamp(inst.get("end"))))
    out.sort(key=lambda s: s.start)
    return out


def parse_index(index: dict[str, Any]) -> VideoContent:
    """Convert a Video Indexer index JSON into VideoContent."""
    videos = index.get("videos") or []
    insights = videos[0].get("insights", {}) if videos else {}
    ocr = _segments(insights.get("ocr", []))
    # OCR repeats the same caption on every frame it appears in: keep one per text+start.
    seen: set[tuple[str, float]] = set()
    ocr = [s for s in ocr if not ((s.text, s.start) in seen or seen.add((s.text, s.start)))]
    labels = [lbl.get("name", "") for lbl in insights.get("labels", []) if lbl.get("name")]
    return VideoContent(
        video_id=str(index.get("id") or (videos[0].get("id") if videos else "")),
        name=index.get("name", ""),
        duration=float((index.get("durationInSeconds") or 0)),
        transcript=_segments(insights.get("transcript", [])),
        ocr=ocr,
        labels=labels,
    )


class VideoIndexerClient:
    def __init__(
        self,
        subscription_id: str,
        resource_group: str,
        account_name: str,
        account_id: str,
        location: str,
        arm_token_provider: Optional[Callable[[], str]] = None,
        http: Optional[httpx.Client] = None,
        poll_seconds: int = 10,
        timeout_seconds: int = 1800,
    ) -> None:
        self.subscription_id = subscription_id
        self.resource_group = resource_group
        self.account_name = account_name
        self.account_id = account_id
        self.location = location
        self._arm_token_provider = arm_token_provider or _default_arm_token
        self._http = http or httpx.Client(timeout=60)
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds
        self._token: Optional[str] = None
        self._token_time = 0.0

    # -------------------------------------------------------------- auth
    def access_token(self) -> str:
        # Account tokens are valid for one hour; refresh a little early.
        if self._token and time.time() - self._token_time < 50 * 60:
            return self._token
        url = (f"{ARM_API}/subscriptions/{self.subscription_id}/resourceGroups/{self.resource_group}"
               f"/providers/Microsoft.VideoIndexer/accounts/{self.account_name}/generateAccessToken")
        r = self._http.post(url, params={"api-version": ARM_API_VERSION},
                            headers={"Authorization": f"Bearer {self._arm_token_provider()}"},
                            json={"permissionType": "Contributor", "scope": "Account"})
        _raise(r, "generate access token")
        self._token = r.json()["accessToken"]
        self._token_time = time.time()
        return self._token

    def _base(self) -> str:
        return f"{VI_API}/{self.location}/Accounts/{self.account_id}"

    # -------------------------------------------------------------- upload + index
    def upload(self, name: str, video_url: Optional[str] = None, file_path: Optional[Path] = None) -> str:
        params = {"accessToken": self.access_token(), "name": name, "privacy": "Private",
                  "indexingPreset": "Default"}
        if video_url:
            params["videoUrl"] = video_url
            r = self._http.post(f"{self._base()}/Videos", params=params)
        elif file_path:
            with open(file_path, "rb") as fh:
                r = self._http.post(f"{self._base()}/Videos", params=params,
                                    files={"file": (Path(file_path).name, fh)}, timeout=600)
        else:
            raise ValueError("Provide video_url or file_path")
        _raise(r, "upload video")
        return r.json()["id"]

    def get_index(self, video_id: str) -> dict[str, Any]:
        r = self._http.get(f"{self._base()}/Videos/{video_id}/Index",
                           params={"accessToken": self.access_token()})
        _raise(r, "get index")
        return r.json()

    def wait_for_index(self, video_id: str, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
        deadline = time.time() + self.timeout_seconds
        while True:
            index = self.get_index(video_id)
            state = index.get("state")
            if state == "Processed":
                return index
            if state == "Failed":
                raise VideoIndexerError(f"Indexing failed for video {video_id}")
            if time.time() > deadline:
                raise VideoIndexerError(f"Timed out waiting for video {video_id} (state {state})")
            sleep(self.poll_seconds)

    def index_video(self, name: str, video_url: Optional[str] = None,
                    file_path: Optional[Path] = None) -> VideoContent:
        video_id = self.upload(name, video_url=video_url, file_path=file_path)
        return parse_index(self.wait_for_index(video_id))


def _raise(r: httpx.Response, what: str) -> None:
    if r.status_code >= 400:
        raise VideoIndexerError(f"Video Indexer: failed to {what}: HTTP {r.status_code} {r.text[:300]}")


def _default_arm_token() -> str:
    from azure.identity import DefaultAzureCredential  # imported lazily: only needed with Azure

    return DefaultAzureCredential().get_token(f"{ARM_API}/.default").token
