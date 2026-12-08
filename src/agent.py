"""基础 Agent 执行循环（Week 1 版本）。

流程：任务 -> LLM 决策 -> 工具调用 -> 结果反馈 -> 输出答案。
这是四组实验中最基础的 A 组（Baseline）雏形。
Week 3 起接受可选 FaultInjector，把故障事件写入轨迹（不改变执行策略本身）。
Week 4 将在此之上扩展 B/C/D 三组策略。
"""

from __future__ import annotations

import time
from typing import Any

from .faults import FaultInjector, execute_with_faults
from .llm_client import BaseLLMClient, LLMResponse
from .logger import TraceLogger

MAX_STEPS = 6  # 防止无限循环；Week 6 将用"安全终止"策略替代固定上限


class BasicAgent:
    """最小可运行的 Agent：能调用工具、记录完整轨迹。"""

    def __init__(
        self,
        llm: BaseLLMClient,
        logger: TraceLogger,
        injector: FaultInjector | None = None,
    ) -> None:
        self.llm = llm
        self.logger = logger
        self.injector = injector

    def run(
        self,
        task: str,
        task_id: str = "manual",
        preferred_fault: str | None = None,
    ) -> dict[str, Any]:
        """执行一个任务，返回最终轨迹记录。"""
        trace = self.logger.new_trace(task, self.llm.mode)
        call_counts: dict[str, int] = {}
        tokens_before = getattr(self.llm, "total_tokens_used", None)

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
                call_index = call_counts.get(name, 0)
                call_counts[name] = call_index + 1
                result, fault_event = execute_with_faults(
                    name, arguments, self.injector, task_id, call_index, preferred_fault
                )
                self.logger.add_step(
                    trace,
                    {
                        "type": "tool_call",
                        "tool": name,
                        "arguments": arguments,
                        "result": result,
                        "fault": fault_event.to_dict() if fault_event else None,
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

        tokens_after = getattr(self.llm, "total_tokens_used", None)
        trace["token_usage"] = (
            tokens_after - tokens_before
            if tokens_before is not None and tokens_after is not None
            else None
        )
        self.logger.finalize(trace, final_answer)
        return trace


REACT_SYSTEM_PROMPT = """你是一个 ReAct 智能体，按「思考—行动—观察」循环工作。
每一轮请先用一句话写下 Thought（分析现状、规划下一步），然后通过工具调用（Action）执行。
工具的返回结果会作为 Observation 反馈给你。重复这个循环，直到可以给出完整答案。
可以调用的工具：search_data / calculate / read_file / query_api / verify_result。
当你能直接回答时，不要再调用工具，直接输出最终答案，并简要说明依据。"""


class ReActAgent:
    """ReAct 风格执行器：显式记录 Thought / Action / Observation。

    与 BasicAgent 的区别：
    - 加入 system prompt 引导显式推理；
    - 轨迹中每一轮都记录 thought、action、observation 三类步骤；
    - 保留完整消息序列，便于后续做失败归因（Week 5 主题）。

    这是 Week 2 的学习实现，不是最终 D 组策略（Week 4 才会实现诊断与恢复）。
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        logger: TraceLogger,
        max_steps: int = 8,
        injector: FaultInjector | None = None,
    ) -> None:
        self.llm = llm
        self.logger = logger
        self.max_steps = max_steps
        self.injector = injector

    def run(
        self,
        task: str,
        task_id: str = "manual",
        preferred_fault: str | None = None,
    ) -> dict[str, Any]:
        """执行任务，返回包含 ReAct 轨迹的记录。"""
        import json

        trace = self.logger.new_trace(task, self.llm.mode)
        trace["agent_strategy"] = "react"
        call_counts: dict[str, int] = {}
        tokens_before = getattr(self.llm, "total_tokens_used", None)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": REACT_SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        final_answer = "（未产生最终答案）"

        for step_index in range(1, self.max_steps + 1):
            response: LLMResponse = self.llm.chat(messages)

            # Thought：模型的自然语言推理
            thought = response.content or ""
            self.logger.add_step(
                trace,
                {"type": "thought", "step": step_index, "content": thought},
            )

            # 无工具调用 = 任务完成
            if not response.has_tool_calls:
                final_answer = thought
                break

            # Action：把 assistant 的 tool_calls 写回消息序列（OpenAI 规范要求）
            messages.append(
                {
                    "role": "assistant",
                    "content": thought,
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

            # Observation：执行工具并记录
            for index, call in enumerate(response.tool_calls):
                name = call["name"]
                call_id = call.get("id") or f"call_{index}"
                call_index = call_counts.get(name, 0)
                call_counts[name] = call_index + 1
                result, fault_event = execute_with_faults(
                    name, call["arguments"], self.injector, task_id, call_index, preferred_fault
                )
                self.logger.add_step(
                    trace,
                    {
                        "type": "observation",
                        "step": step_index,
                        "action": name,
                        "arguments": call["arguments"],
                        "result": result,
                        "fault": fault_event.to_dict() if fault_event else None,
                        "timestamp": time.time(),
                    },
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": name,
                        "content": result,
                        "tool_call_id": call_id,
                    }
                )
        else:
            final_answer = f"（达到最大步数 {self.max_steps}，未产生最终答案）"

        tokens_after = getattr(self.llm, "total_tokens_used", None)
        trace["token_usage"] = (
            tokens_after - tokens_before
            if tokens_before is not None and tokens_after is not None
            else None
        )
        self.logger.finalize(trace, final_answer)
        return trace
