"""Load pre-extracted video content from JSON, so the pipeline and the evaluation set can run
without uploading videos. Accepts either our VideoContent format or a raw Video Indexer index."""
from __future__ import annotations

import json
from pathlib import Path

from ..models import VideoContent
from .video_indexer import parse_index


def load_fixture(path: str | Path) -> VideoContent:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "videos" in data:  # raw Video Indexer index
        return parse_index(data)
    return VideoContent.model_validate(data)
