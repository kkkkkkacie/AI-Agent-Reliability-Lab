"""A/B/C/D 四组实验策略（Week 4）。

四组共用同一任务集、工具环境、故障计划与 LLM；唯一变量是工具结果的处理策略：

- A Baseline：直接使用工具结果，无恢复机制。
- B Fixed Retry：结果无效时固定重试同一工具同一参数（最多 max_retries 次）。
- C Result Verification：每次调用后调用 verify_result 检查；无效则重试并复核。
- D Adaptive Recovery：按故障类型选择恢复动作；无法可靠恢复时安全终止。

边界：D 组是 Week 4 的**规则驱动初始版**，不是 Week 5–6 的 LLM 自主诊断模块。
所有恢复动作都写入轨迹 `strategy_actions`，供 Week 7 分析可靠性—成本权衡。
"""

from __future__ import annotations

import json
import time
from typing import Any

from .faults import FaultInjector, execute_with_faults
from .llm_client import BaseLLMClient
from .logger import TraceLogger
from .observability import classify_fault_result
from .tasks import is_valid_tool_result

STRATEGIES: tuple[str, ...] = ("A", "B", "C", "D")

FALLBACK_TOOL: dict[str, str] = {
    "search_data": "read_file",
    "read_file": "query_api",
    "query_api": "search_data",
    "calculate": "search_data",
}


def _fix_arguments(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """F02 参数错误的简化修正规则（Week 4 初始版）。"""
    if tool == "search_data":
        query = str(arguments.get("query", "")).strip()
        return {"query": query.split()[0] if query else "agent"}
    if tool == "calculate":
        return {"expression": str(arguments.get("expression", "")).replace(" ", "")}
    if tool == "read_file":
        return {"path": "notes/react.txt"}
    if tool == "query_api":
        return {"endpoint": "system_health"}
    return dict(arguments)


class StrategyAgent:
    """统一执行器：按 strategy 决定工具结果的处理方式。"""

    def __init__(
        self,
        llm: BaseLLMClient,
        logger: TraceLogger,
        strategy: str = "A",
        injector: FaultInjector | None = None,
        max_retries: int = 2,
        max_steps: int = 8,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"未知策略 {strategy}，可选 {STRATEGIES}")
        self.llm = llm
        self.logger = logger
        self.strategy = strategy
        self.injector = injector
        self.max_retries = max_retries
        self.max_steps = max_steps

    def _call_tool(
        self,
        trace: dict[str, Any],
        tool: str,
        arguments: dict[str, Any],
        task_id: str,
        call_index: int,
        preferred_fault: str | None,
    ) -> tuple[str, dict[str, Any] | None]:
        """执行一次工具调用并写入轨迹；返回（结果, 故障事件字典）。"""
        result, event = execute_with_faults(
            tool, arguments, self.injector, task_id, call_index, preferred_fault
        )
        self.logger.add_step(
            trace,
            {
                "type": "tool_call",
                "tool": tool,
                "arguments": arguments,
                "result": result,
                "fault": event.to_dict() if event else None,
                "timestamp": time.time(),
            },
        )
        return result, event.to_dict() if event else None

    def _record_action(self, trace: dict[str, Any], action: str, **fields: Any) -> None:
        trace["strategy_actions"].append({"action": action, **fields})

    def _apply_strategy(
        self,
        trace: dict[str, Any],
        result: str,
        tool: str,
        arguments: dict[str, Any],
        event: dict[str, Any] | None,
        task_id: str,
        call_index: int,
        preferred_fault: str | None,
    ) -> str:
        """按策略处理工具结果，返回写回 LLM 消息的内容。"""
        if self.strategy == "A":
            return result

        if self.strategy == "B":
            if is_valid_tool_result(result):
                return result
            current = result
            for attempt in range(1, self.max_retries + 1):
                current, _ = self._call_tool(
                    trace, tool, arguments, task_id, call_index + attempt, preferred_fault
                )
                self._record_action(
                    trace, "fixed_retry", tool=tool, attempt=attempt,
                    valid=is_valid_tool_result(current),
                )
                if is_valid_tool_result(current):
                    break
            return current

        if self.strategy == "C":
            verified, _ = self._call_tool(
                trace, "verify_result", {"result": result}, task_id, call_index, None
            )
            self._record_action(trace, "verify", outcome=verified[:40])
            current = result
            if not is_valid_tool_result(result):
                current, _ = self._call_tool(
                    trace, tool, arguments, task_id, call_index + 1, preferred_fault
                )
                self._record_action(
                    trace, "retry_after_invalid", tool=tool, valid=is_valid_tool_result(current)
                )
                verified, _ = self._call_tool(
                    trace, "verify_result", {"result": current}, task_id, call_index + 1, None
                )
                self._record_action(trace, "verify_after_retry", outcome=verified[:40])
            return f"{verified}\n工具结果：{current}"

        # D 组：按故障类型选择恢复动作
        if is_valid_tool_result(result):
            verified, _ = self._call_tool(
                trace, "verify_result", {"result": result}, task_id, call_index, None
            )
            self._record_action(trace, "verify_before_use", outcome=verified[:40])
            return f"{verified}\n{result}"

        fault_type = event["fault_type"] if event else classify_fault_result(result)
        current = result
        if fault_type == "F01":
            current, _ = self._call_tool(
                trace, tool, arguments, task_id, call_index + 1, preferred_fault
            )
            self._record_action(trace, "retry_after_timeout", valid=is_valid_tool_result(current))
            if not is_valid_tool_result(current):
                fallback = FALLBACK_TOOL.get(tool)
                if fallback:
                    current, _ = self._call_tool(
                        trace, fallback, _fix_arguments(fallback, arguments),
                        task_id, call_index + 2, preferred_fault,
                    )
                    self._record_action(
                        trace, "switch_tool", to=fallback, valid=is_valid_tool_result(current)
                    )
        elif fault_type == "F02":
            fixed = _fix_arguments(tool, arguments)
            current, _ = self._call_tool(
                trace, tool, fixed, task_id, call_index + 1, preferred_fault
            )
            self._record_action(trace, "fix_arguments", fixed=fixed, valid=is_valid_tool_result(current))
        elif fault_type in ("F03", "F04"):
            fallback = FALLBACK_TOOL.get(tool, tool)
            current, _ = self._call_tool(
                trace, fallback, _fix_arguments(fallback, arguments),
                task_id, call_index + 1, preferred_fault,
            )
            self._record_action(
                trace, "switch_key_or_tool", to=fallback, valid=is_valid_tool_result(current)
            )
        elif fault_type == "F05":
            verified, _ = self._call_tool(
                trace, "verify_result", {"result": result}, task_id, call_index, None
            )
            self._record_action(trace, "cross_check", outcome=verified[:40])
            current = verified
        else:
            self._record_action(trace, "safe_termination", reason="unknown_fault")
            return "SAFE_TERMINATION: 无法可靠验证工具结果，停止执行并报告不确定性"

        if not is_valid_tool_result(current):
            self._record_action(trace, "safe_termination", reason="recovery_failed")
            return "SAFE_TERMINATION: 恢复尝试后仍无有效结果，停止执行并报告不确定性"
        return current

    def run(
        self,
        task: str,
        task_id: str = "manual",
        preferred_fault: str | None = None,
    ) -> dict[str, Any]:
        """执行一个任务，返回带 strategy_actions 的完整轨迹。"""
        trace = self.logger.new_trace(task, self.llm.mode)
        trace["agent_strategy"] = self.strategy.lower()
        trace["strategy_config"] = {
            "strategy": self.strategy,
            "max_retries": self.max_retries,
            "max_steps": self.max_steps,
        }
        trace["strategy_actions"] = []
        tokens_before = getattr(self.llm, "total_tokens_used", None)
        call_counts: dict[str, int] = {}
        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        final_answer = "（未产生最终答案）"

        for _ in range(self.max_steps):
            response = self.llm.chat(messages)
            self.logger.add_step(
                trace,
                {"type": "llm_response", "content": response.content, "tool_calls": response.tool_calls},
            )
            if not response.has_tool_calls:
                final_answer = response.content
                break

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

            for index, call in enumerate(response.tool_calls):
                tool = call["name"]
                arguments = call["arguments"]
                call_index = call_counts.get(tool, 0)
                call_counts[tool] = call_index + 1
                result, event = self._call_tool(
                    trace, tool, arguments, task_id, call_index, preferred_fault
                )
                final_result = self._apply_strategy(
                    trace, result, tool, arguments, event, task_id, call_index, preferred_fault
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": tool,
                        "content": final_result,
                        "tool_call_id": call.get("id") or f"call_{index}",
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
