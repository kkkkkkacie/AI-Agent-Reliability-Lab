"""可插拔 LLM 客户端。

两种模式：
- live：调用真实 OpenAI 兼容 API，使用 function calling。
- mock：无需 API Key，用规则驱动工具调用，保证 Week 1 全流程可离线验证。

切换方式：环境变量 AGENT_MODE=live 或 mock（见 .env.example）。
Week 1 目标不是研究模型能力，而是验证 Agent 能调用工具并记录轨迹，
因此 mock 模式足以完成本周验收，真实 API 留待配置 Key 后启用。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from .tools import TOOL_SCHEMAS


@dataclass
class LLMResponse:
    """统一封装 LLM 的一次响应。"""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class BaseLLMClient:
    """LLM 客户端基类，定义统一接口。"""

    def chat(self, messages: list[dict[str, Any]]) -> LLMResponse:
        raise NotImplementedError

    @property
    def mode(self) -> str:
        raise NotImplementedError


class MockLLMClient(BaseLLMClient):
    """规则驱动的模拟 LLM。

    根据最新用户消息中的关键词，产生一次工具调用，随后在拿到工具结果后
    给出最终答案。行为确定、可复现，用于验证执行循环与日志。
    """

    def __init__(self) -> None:
        self._awaiting_result = False

    @property
    def mode(self) -> str:
        return "mock"

    def chat(self, messages: list[dict[str, Any]]) -> LLMResponse:
        latest = messages[-1]

        # 收到工具结果 -> 输出最终答案
        if latest.get("role") == "tool":
            self._awaiting_result = False
            return LLMResponse(content=f"工具返回：{latest.get('content', '')}")

        # 否则根据任务关键词产生工具调用
        user_text = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_text = str(msg.get("content", ""))
                break

        if any(op in user_text for op in ["+", "-", "*", "/", "计算", "算", "多少"]):
            expr = self._extract_expression(user_text)
            return LLMResponse(
                content="需要计算，调用 calculate。",
                tool_calls=[{"name": "calculate", "arguments": {"expression": expr}}],
            )

        # 默认走搜索
        query = user_text.strip() or "agent"
        return LLMResponse(
            content="需要查询资料，调用 search_data。",
            tool_calls=[{"name": "search_data", "arguments": {"query": query}}],
        )

    @staticmethod
    def _extract_expression(text: str) -> str:
        """从自然语言中提取数学表达式。

        支持中文运算符（加上/减去/乘以/除以）转为符号，
        提取失败则回退为简单算式。这是 mock 的启发式逻辑，
        真实 API 模式下由模型负责理解，不经过此处。
        """
        import re

        normalized = (
            text.replace("加上", "+")
            .replace("加", "+")
            .replace("减去", "-")
            .replace("乘以", "*")
            .replace("乘", "*")
            .replace("除以", "/")
        )
        # 去掉空格后提取连续的数字与算术符号，避免空格切断表达式
        normalized = normalized.replace(" ", "")
        matches = re.findall(r"[\d+\-*/().]+", normalized)
        for candidate in matches:
            if any(op in candidate for op in "+-*/") and any(c.isdigit() for c in candidate):
                return candidate
        return "1+1"


class LiveLLMClient(BaseLLMClient):
    """调用真实 OpenAI 兼容 API，使用 function calling。"""

    def __init__(
        self,
        api_key: str,
        base_url: str | None,
        model: str,
        max_retries: int = 3,
    ) -> None:
        from openai import OpenAI

        self._model = model
        self._max_retries = max_retries
        self._client = OpenAI(api_key=api_key, base_url=base_url or None)

    @property
    def mode(self) -> str:
        return "live"

    def chat(self, messages: list[dict[str, Any]]) -> LLMResponse:
        """调用 API，失败时重试。

        真实中转代理（如 LiteLLM）对 function calling 请求偶发 404，
        重试可提高稳定性。这是工程容错，Week 3 将研究更系统的故障恢复。
        """
        import time

        from openai import APIError

        last_error: Exception | None = None
        response = None
        for attempt in range(self._max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,  # type: ignore[arg-type]
                    tools=TOOL_SCHEMAS,  # type: ignore[arg-type]
                    tool_choice="auto",
                    timeout=60,
                )
                break
            except APIError as exc:
                last_error = exc
                if attempt < self._max_retries - 1:
                    # 退避：中转代理会在多个下游模型实例间轮询，
                    # 立即重试易连续命中不支持 tools 的实例，等待后路由可能变化
                    time.sleep(2 * (attempt + 1))

        if response is None:
            # 降级策略：tools 调用持续失败时，退化为不带 tools 的普通调用。
            # 这保证 Agent 仍能产出答案（而非整体失败），但不会调用工具。
            # Week 3+ 会把这类降级纳入正式的故障恢复实验。
            assert last_error is not None
            print(f"[警告] 工具调用连续 {self._max_retries} 次失败，降级为无工具模式：{last_error}")
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
                timeout=60,
            )

        message = response.choices[0].message
        tool_calls: list[dict[str, Any]] = []
        if message.tool_calls:
            import json

            for call in message.tool_calls:
                tool_calls.append(
                    {
                        "name": call.function.name,
                        "arguments": json.loads(call.function.arguments),
                    }
                )
        return LLMResponse(content=message.content or "", tool_calls=tool_calls)


def build_client() -> BaseLLMClient:
    """按环境变量构造客户端。未配置 Key 时自动降级为 mock。"""
    mode = os.getenv("AGENT_MODE", "mock").strip().lower()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if mode == "live" and api_key and api_key != "your-api-key-here":
        return LiveLLMClient(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        )

    if mode == "live":
        print("[提示] AGENT_MODE=live 但 API Key 未配置，自动降级为 mock 模式。")

    return MockLLMClient()
