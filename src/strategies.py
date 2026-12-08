"""实验策略执行器（Week 4 四组；Week 5 按 Amendment v1.1 增 C′/D′ 消融组）。

各组共用同一任务集、工具环境、故障计划与 LLM；唯一变量是工具结果的处理策略：

- A Baseline：直接使用工具结果，无恢复机制。
- B Fixed Retry：结果无效时固定重试同一工具同一参数（最多 max_retries 次）。
- C Verify（确定性外部验证）：每次调用后 verify_result 检查；无效则重试并复核。
- C′ Self-Check（消融）：把 C 的确定性验证器换成**LLM 自我检查**（self_check），
      检验 H1 的边界——去掉外部可验证信号后验证是否仍有效。除验证器外与 C 完全一致。
- D Adaptive：按故障类型选择恢复动作；无法可靠恢复时安全终止。
- D′ Signal-Only（消融）：只给「有异常」的信号、不给诊断结论，由控制器用统一策略恢复；
      与 D 的唯一差异是**是否提供诊断结果**，隔离诊断信息本身的贡献。

边界：
- D/D′ 目前是**规则驱动版**，不是 Week 6 的 LLM 自主诊断模块；这正好用于
  在 mock 下验证消融组逻辑，不代表真实 LLM 诊断能力（Amendment §8.5）。
- 所有恢复动作写入 `strategy_actions`，诊断写入 `diagnosis`（与 GT 分离）。
- C′/D′ 资源预算与 A/B/C/D 一致；额外调用（如 self_check）计入成本分析。
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from .diagnoser import diagnose_step
from .evidence import build_structured_signal
from .faults import FaultInjector, execute_with_faults
from .llm_client import BaseLLMClient
from .llm_diagnoser import LLMDiagnoser, LLMDiagnosisResult
from .logger import TraceLogger
from .observability import classify_fault_result
from .tasks import is_valid_tool_result

# Week 4 四组（历史）：保持不变，保证旧结果语义不变。
STRATEGIES: tuple[str, ...] = ("A", "B", "C", "D")
# Amendment v1.1 六组（Week 5 起）：新增两个消融组。
STRATEGIES_V11: tuple[str, ...] = ("A", "B", "C", "Cprime", "D", "Dprime")
ALL_STRATEGIES: tuple[str, ...] = STRATEGIES_V11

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
        evidence_mode: str = "natural",
        llm_diagnoser: LLMDiagnoser | None = None,
    ) -> None:
        if strategy not in ALL_STRATEGIES:
            raise ValueError(f"未知策略 {strategy}，可选 {ALL_STRATEGIES}")
        if evidence_mode not in ("structured", "natural"):
            raise ValueError("evidence_mode 必须是 structured 或 natural")
        self.evidence_mode = evidence_mode  # EQ1：结构化证据 vs 自然语言
        self.llm = llm
        self.logger = logger
        self.strategy = strategy
        self.injector = injector
        self.max_retries = max_retries
        self.max_steps = max_steps
        # Week 6：可选 LLM 诊断器。提供时 D 组用真实 LLM 诊断替换规则桥接；
        # 不提供则沿用规则诊断（mock 与历史对照），保证旧结果语义不变。
        self.llm_diagnoser = llm_diagnoser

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
        event_dict = event.to_dict() if event else None

        # Week 5 诊断分层：规则/结构化诊断是"预测"，与注入事件的 ground_truth_fault 分开保存。
        # Week 6：structured 模式从环境生成可验证信号（不含 GT）；D/D′ 组可用真实 LLM 诊断。
        step_index = len(trace["steps"])
        source_health = (
            event_dict.get("observable_source_health", "healthy") if event_dict else "healthy"
        )
        structured_signal = (
            build_structured_signal(tool, arguments, result, source_health=source_health)
            if self.evidence_mode == "structured" else None
        )

        diag_dict: dict[str, Any]
        llm_meta: dict[str, Any] | None = None
        use_llm = self.llm_diagnoser is not None and self.strategy in ("D", "Dprime")
        if use_llm:
            llm_result: LLMDiagnosisResult = self.llm_diagnoser.diagnose(  # type: ignore[union-attr]
                result, step_index,
                evidence_mode=self.evidence_mode,
                structured_signal=structured_signal,
            )
            diag_dict = llm_result.diagnosis.to_dict()
            llm_meta = llm_result.to_dict()
        else:
            diag = diagnose_step(
                result, step_index,
                evidence_mode=self.evidence_mode,
                structured_signal=structured_signal,
            )
            diag_dict = diag.to_dict()

        # 把诊断写入故障事件（供结果文件统计 Diagnosis Accuracy），但保持 GT 独立字段。
        if event_dict is not None:
            event_dict["diagnosis"] = diag_dict
            if llm_meta is not None:
                event_dict["llm_diagnosis"] = llm_meta  # 原始响应与 parse_error 单独留痕

        self.logger.add_step(
            trace,
            {
                "type": "tool_call",
                "tool": tool,
                "arguments": arguments,
                "result": result,
                "fault": event_dict,
                "diagnosis": diag_dict,  # 逐步诊断，独立于 GT
                "structured_signal": structured_signal,  # 可验证信号（Week 6）
                "llm_diagnosis": llm_meta,  # LLM 诊断元数据（Week 6）
                "timestamp": time.time(),
            },
        )
        return result, event_dict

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

        if self.strategy in ("C", "Cprime"):
            # C：确定性外部验证器 verify_result；C′：LLM 自我检查 self_check。
            # 两者唯一差异是验证器，用于检验 H1 边界（外部可验证信号是否必要）。
            verifier = "verify_result" if self.strategy == "C" else "self_check"
            action_tag = "verify" if self.strategy == "C" else "self_check"
            verified, _ = self._call_tool(
                trace, verifier, {"result": result}, task_id, call_index, None
            )
            self._record_action(trace, action_tag, outcome=verified[:40])
            current = result
            if not is_valid_tool_result(result):
                current, _ = self._call_tool(
                    trace, tool, arguments, task_id, call_index + 1, preferred_fault
                )
                self._record_action(
                    trace, "retry_after_invalid", tool=tool, valid=is_valid_tool_result(current)
                )
                verified, _ = self._call_tool(
                    trace, verifier, {"result": current}, task_id, call_index + 1, None
                )
                self._record_action(trace, f"{action_tag}_after_retry", outcome=verified[:40])
            return f"{verified}\n工具结果：{current}"

        # D′ 消融组：只给「有异常」的信号，不给诊断结论；控制器用统一策略恢复。
        # 与 D 的唯一差异：不按故障类型选动作（隔离诊断信息本身的贡献）。
        if self.strategy == "Dprime":
            anomaly_signal = (event is not None) or (classify_fault_result(result) is not None)
            self._record_action(trace, "anomaly_signal_only", detected=anomaly_signal)
            if not anomaly_signal:
                return result
            current = result
            # 统一策略（不看 fault_type）：同工具重试一次 → 换工具一次 → 安全终止
            current, _ = self._call_tool(
                trace, tool, arguments, task_id, call_index + 1, preferred_fault
            )
            self._record_action(trace, "uniform_retry", valid=is_valid_tool_result(current))
            if not is_valid_tool_result(current):
                fallback = FALLBACK_TOOL.get(tool, tool)
                current, _ = self._call_tool(
                    trace, fallback, _fix_arguments(fallback, arguments),
                    task_id, call_index + 2, preferred_fault,
                )
                self._record_action(trace, "uniform_switch", to=fallback,
                                    valid=is_valid_tool_result(current))
            if not is_valid_tool_result(current):
                self._record_action(trace, "safe_termination", reason="uniform_recovery_failed")
                return "SAFE_TERMINATION: 统一恢复后仍无有效结果，停止执行并报告不确定性"
            return current

        # D 组：按故障类型选择恢复动作（使用诊断结论 = event.fault_type）
        if is_valid_tool_result(result):
            verified, _ = self._call_tool(
                trace, "verify_result", {"result": result}, task_id, call_index, None
            )
            self._record_action(trace, "verify_before_use", outcome=verified[:40])
            return f"{verified}\n{result}"

        fault_type = event["fault_type"] if event else classify_fault_result(result)
        # Amendment v1.1：F03a/F03b 归到空结果类处理；F06 重新读取规格（用修正参数模拟）。
        fault_type_norm = "F03" if fault_type in ("F03a", "F03b") else fault_type
        current = result
        if fault_type_norm == "F01":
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
        elif fault_type_norm == "F02":
            fixed = _fix_arguments(tool, arguments)
            current, _ = self._call_tool(
                trace, tool, fixed, task_id, call_index + 1, preferred_fault
            )
            self._record_action(trace, "fix_arguments", fixed=fixed, valid=is_valid_tool_result(current))
        elif fault_type_norm in ("F03", "F04"):
            fallback = FALLBACK_TOOL.get(tool, tool)
            current, _ = self._call_tool(
                trace, fallback, _fix_arguments(fallback, arguments),
                task_id, call_index + 1, preferred_fault,
            )
            self._record_action(
                trace, "switch_key_or_tool", to=fallback, valid=is_valid_tool_result(current)
            )
        elif fault_type_norm == "F05":
            # Week 6（P14）：真正的多来源交叉核验，替代 Week 5 的回显冲突。
            # 用两个独立来源（API + 虚拟文件）取回结果，再交给 cross_check_sources 判定。
            source_a, _ = self._call_tool(
                trace, "query_api", {"endpoint": "paper_status"}, task_id, call_index, None
            )
            # Week 7 P21：LAB_F05_CONSISTENT=1 时第二来源改用与 API 内容逐字一致的
            # 虚拟文件，验证 CONSISTENT 分支。这是显式实验开关，默认行为不变。
            secondary_path = (
                "notes/paper_status.txt"
                if os.getenv("LAB_F05_CONSISTENT") == "1"
                else "notes/react.txt"
            )
            source_b, _ = self._call_tool(
                trace, "read_file", {"path": secondary_path}, task_id, call_index, None
            )
            verified, _ = self._call_tool(
                trace, "cross_check_sources",
                {"primary": source_a, "secondary": source_b}, task_id, call_index, None,
            )
            self._record_action(
                trace, "independent_cross_check",
                source_a=source_a[:40], source_b=source_b[:40], outcome=verified[:80],
            )
            if verified.startswith("CONSISTENT"):
                current = verified
            else:
                # 保留冲突，不任意挑选来源——安全终止（H4）
                self._record_action(trace, "safe_termination", reason="cross_check_unresolved")
                return f"SAFE_TERMINATION: 多来源核验未解决冲突（{verified[:60]}），停止执行"
        elif fault_type_norm == "F06":
            # 规格漂移：按新规格修正参数重试；不确认则安全终止（Amendment §9.4）
            fixed = _fix_arguments(tool, arguments)
            current, _ = self._call_tool(
                trace, tool, fixed, task_id, call_index + 1, preferred_fault
            )
            self._record_action(trace, "reload_spec_retry", fixed=fixed,
                                valid=is_valid_tool_result(current))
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
            "evidence_mode": self.evidence_mode,
            "protocol_version": "v1.1",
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
