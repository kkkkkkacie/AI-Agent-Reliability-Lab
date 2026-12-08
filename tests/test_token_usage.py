"""Token 用量记录测试：代理未返回时必须为 null，不得填 0 或估算。"""

from __future__ import annotations

import tempfile
from types import SimpleNamespace

from src.agent import BasicAgent
from src.llm_client import BaseLLMClient, LLMResponse, LiveLLMClient, MockLLMClient
from src.logger import TraceLogger


def test_extract_tokens() -> None:
    assert LiveLLMClient._extract_tokens(SimpleNamespace(usage=SimpleNamespace(total_tokens=17))) == 17
    assert LiveLLMClient._extract_tokens(SimpleNamespace(usage=None)) is None
    assert LiveLLMClient._extract_tokens(SimpleNamespace(usage=SimpleNamespace(total_tokens=None))) is None


def test_mock_mode_token_usage_is_none() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        agent = BasicAgent(llm=MockLLMClient(), logger=TraceLogger(tmpdir))
        trace = agent.run("计算 1+1")
        assert trace["token_usage"] is None


class _CountingLLM(BaseLLMClient):
    """模拟会累计 token 的客户端，用于验证单任务增量。"""

    def __init__(self) -> None:
        self.tokens = 0

    @property
    def mode(self) -> str:
        return "live"

    @property
    def total_tokens_used(self) -> int | None:
        return self.tokens

    def chat(self, messages: list[dict[str, object]]) -> LLMResponse:
        self.tokens += 12
        return LLMResponse(content="工具返回：5", total_tokens=12)


def test_token_usage_is_per_task_delta() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        llm = _CountingLLM()
        agent = BasicAgent(llm=llm, logger=TraceLogger(tmpdir))
        first = agent.run("计算 2+3")
        second = agent.run("计算 4+5")
        assert first["token_usage"] == 12
        assert second["token_usage"] == 12
        assert llm.total_tokens_used == 24
