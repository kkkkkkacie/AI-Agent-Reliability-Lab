"""基础 Agent 执行循环（Week 1 版本）。

流程：任务 -> LLM 决策 -> 工具调用 -> 结果反馈 -> 输出答案。
这是四组实验中最基础的 A 组（Baseline）雏形。
Week 4 将在此之上扩展 B/C/D 三组策略。
"""

from __future__ import annotations

import time
from typing import Any

from .llm_client import BaseLLMClient, LLMResponse
from .logger import TraceLogger
from .tools import run_tool

MAX_STEPS = 6  # 防止无限循环；Week 6 将用"安全终止"策略替代固定上限


class BasicAgent:
    """最小可运行的 Agent：能调用工具、记录完整轨迹。"""

    def __init__(self, llm: BaseLLMClient, logger: TraceLogger) -> None:
        self.llm = llm
        self.logger = logger

    def run(self, task: str) -> dict[str, Any]:
        """执行一个任务，返回最终轨迹记录。"""
        trace = self.logger.new_trace(task, self.llm.mode)

        # 初始用户消息
        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        final_answer = "（未产生最终答案）"

        for _ in range(MAX_STEPS):
            # 1. LLM 决策
            response: LLMResponse = self.llm.chat(messages)
            self.logger.add_step(
                trace,
                {
                    "type": "llm_response",
                    "content": response.content,
                    "tool_calls": response.tool_calls,
                },
            )

            # 2. 无工具调用 -> 任务结束
            if not response.has_tool_calls:
                final_answer = response.content
                break

            # 3. 记录 assistant 的 tool_calls 消息（OpenAI function calling 多轮规范要求）
            #    tool 消息的 tool_call_id 必须与这里的 id 严格对应。
            import json

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": call.get("id") or f"call_{index}",
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                            },
                        }
                        for index, call in enumerate(response.tool_calls)
                    ],
                }
            )

            # 4. 执行工具调用（逐个）
            for index, call in enumerate(response.tool_calls):
                name = call["name"]
                arguments = call["arguments"]
                call_id = call.get("id") or f"call_{index}"
                result = run_tool(name, arguments)
                self.logger.add_step(
                    trace,
                    {
                        "type": "tool_call",
                        "tool": name,
                        "arguments": arguments,
                        "result": result,
                        "timestamp": time.time(),
                    },
                )
                # 将工具结果作为 tool 消息反馈给 LLM
                messages.append(
                    {
                        "role": "tool",
                        "name": name,
                        "content": result,
                        "tool_call_id": call_id,
                    }
                )

        self.logger.finalize(trace, final_answer)
        return trace
