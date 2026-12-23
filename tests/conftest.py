from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from compliance_engine.graph import Pipeline, build_graph
from compliance_engine.judge import LLMJudge
from compliance_engine.retrieval import LocalBM25Retriever

ROOT = Path(__file__).resolve().parents[1]


class ScriptedChatModel(BaseChatModel):
    """Chat model stand-in: `respond` maps the prompt messages to the reply text."""

    respond: Callable[[list[BaseMessage]], str]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        self.calls += 1
        msg = AIMessage(content=self.respond(messages),
                        usage_metadata={"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def violations_json(*items: dict) -> str:
    return json.dumps({"violations": list(items)})


@pytest.fixture
def retriever() -> LocalBM25Retriever:
    return LocalBM25Retriever(ROOT / "policies")


@pytest.fixture
def make_graph(retriever):
    def _make(respond: Callable[[list[BaseMessage]], str], **kw):
        model = ScriptedChatModel(respond=respond)
        pipeline = Pipeline(retriever=retriever, judge=LLMJudge(model), **kw)
        return build_graph(pipeline), model, pipeline
    return _make


@pytest.fixture
def fixture_path():
    return lambda name: str(ROOT / "data" / "fixtures" / f"{name}.json")
