"""真正的 LLM 自主诊断器（Week 6，接入 P16）。

与 Week 5 的 RuleDiagnoser（diagnose_step，规则桥接）严格区分：
- 本模块**调用真实 LLM**，让它基于「Agent 可见的工具返回 + 外部可验证信号」
  输出结构化诊断 JSON；source 恒为 `llm`，不冒充规则检测器或 GT。
- 诊断输出是**预测**，与注入事件的 ground_truth_fault 分开保存；
  诊断器不自行宣布任务恢复（那是 Verifier 职责）。

证据边界（关键，防止作弊）：
- natural 模式：只给工具返回文本；LLM 无法区分 F03a/F03b 时须如实输出 unknown。
- structured 模式：给「外部可验证信号」——查询是否在知识库词表、返回是否符合 schema、
  数据源健康检查状态等**环境可观测事实**；**绝不注入 ground_truth_fault 或
  fault_type 标签**。F03a/F03b 的区分依据是这些信号，而非 GT 泄露。

接口约束：
- 每次诊断都是一次独立 LLM 请求（复用 LiveLLMClient 的「每次新建连接」约定）。
- plain 输出需预留足够 max_tokens：实测 qwen125b 的 reasoning 会占用较多 token，
  过小（如 50）会导致 content 为空。这里默认 512。
- LLM 输出非法 JSON 或字段缺失时，降级为 fault_type=None 的诊断，source 仍为 `llm`，
  并如实记录 parse_error，不得伪装成规则诊断或 GT。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .diagnoser import DIAGNOSIS_TYPES, Diagnosis, _parse_llm_diagnosis
from .llm_client import BaseLLMClient

# 系统提示词：要求输出可校验 JSON，明确禁止把「故障编号」当作已知标签照抄。
# 版本化以便 Week 7 固定 prompt 版本（可复现性要求）。
DIAGNOSIS_PROMPT_VERSION = "diag-v1"

SYSTEM_PROMPT = """你是一个工具调用故障诊断器。你的任务是根据工具返回结果和可验证的环境信号，判断这一步是否异常、异常类型和原因。

严格约束：
1. 只输出一个 JSON 对象，不要输出解释、Markdown 或代码块标记。
2. JSON 字段：fault_detected(bool)、fault_type(string|null)、failure_step(integer)、root_cause_hypothesis(string)、evidence(string[])、recommended_action(string)。
3. fault_type 只能取：F01(超时)、F02(参数错误)、F03a(合法空结果：查询有效但确实无匹配)、F03b(异常数据缺失：服务异常导致空结果)、F04(格式错误)、F05(多来源冲突)、F06(规格漂移)、unknown(无法判断)。
4. 如果证据不足，必须输出 fault_type: "unknown"，不要猜测。这是硬性要求。
5. 区分 F03a 与 F03b 只能依据提供的「外部可验证信号」（如 query_known/schema_ok/source_health），不能凭空臆断。
6. recommended_action 建议值：bounded_backoff_retry / fix_arguments_by_schema / accept_empty_and_report / check_status_retry_or_switch / schema_validate_and_reparse / independent_cross_check / reload_spec_and_revalidate / report_uncertainty。
7. 你的输出是诊断预测，不是事实真相；不要声称任务已恢复。
"""


def build_diagnosis_user_prompt(
    result: str,
    step_index: int,
    structured_signal: dict[str, Any] | None,
    evidence_mode: str,
) -> str:
    """构造诊断输入。structured 模式只提供环境可观测信号，不泄露 GT。"""
    parts = [
        f"工具返回结果（Agent 可见文本）：\n{result if result else '<空字符串>'}",
        f"步骤编号：{step_index}",
        f"证据模式：{evidence_mode}",
    ]
    if evidence_mode == "structured" and structured_signal:
        # 白名单过滤：只传可验证的环境信号，防止调用方误把 GT 塞进 prompt。
        allowed = (
            "query_known", "schema_ok", "source_health", "tool_status",
            "result_count", "expected_field", "actual_field",
        )
        safe = {k: v for k, v in structured_signal.items() if k in allowed}
        parts.append("外部可验证信号（环境事实，非故障标签）：\n" + json.dumps(safe, ensure_ascii=False))
    parts.append("请只输出诊断 JSON。")
    return "\n\n".join(parts)


@dataclass
class LLMDiagnosisResult:
    """LLM 诊断的完整返回，含诊断对象与调用元数据。"""

    diagnosis: Diagnosis
    raw_response: str
    prompt_version: str = DIAGNOSIS_PROMPT_VERSION
    model: str = ""
    parse_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnosis": self.diagnosis.to_dict(),
            "raw_response": self.raw_response[:500],
            "prompt_version": self.prompt_version,
            "model": self.model,
            "parse_error": self.parse_error,
        }


class LLMDiagnoser:
    """调用真实 LLM 的结构化诊断器（五层架构的 Diagnoser 层）。

    Args:
        llm: 已构造的 LLM 客户端；仅支持 live 模式（mock 请用 RuleDiagnoser）。
        max_tokens: plain 输出预算；默认 512，避免 reasoning 模型耗尽预算后 content 为空。
    """

    def __init__(self, llm: BaseLLMClient, max_tokens: int = 1024) -> None:
        if getattr(llm, "mode", None) != "live":
            raise ValueError("LLMDiagnoser 需要 live 客户端；mock 模式请用 diagnose_step（规则桥接）")
        self.llm = llm
        self.max_tokens = max_tokens

    def diagnose(
        self,
        result: str,
        step_index: int,
        *,
        evidence_mode: str = "natural",
        structured_signal: dict[str, Any] | None = None,
    ) -> LLMDiagnosisResult:
        """对单步工具返回做 LLM 诊断。"""
        if evidence_mode not in ("structured", "natural"):
            raise ValueError("evidence_mode 必须是 structured 或 natural")

        user_prompt = build_diagnosis_user_prompt(
            result, step_index, structured_signal, evidence_mode
        )
        raw = self._plain_chat(SYSTEM_PROMPT, user_prompt)
        diagnosis = _parse_llm_diagnosis(raw, step_index, evidence_mode)
        parse_error = None
        if diagnosis.fault_type is None and "unknown" not in raw.lower():
            # 输出无法解析为有效诊断；不伪造，记录原因。
            parse_error = "LLM 输出未产生可识别故障类型"

        return LLMDiagnosisResult(
            diagnosis=diagnosis,
            raw_response=raw,
            model=str(getattr(self.llm, "model", "")),
            parse_error=parse_error,
        )

    def _plain_chat(self, system: str, user: str) -> str:
        """无 tools 的纯文本请求；每次新建 client，遵循连接复用缺陷规避约定。"""
        from openai import APIError, OpenAI

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        if not api_key:
            return ""

        client = OpenAI(api_key=api_key, base_url=base_url)
        try:
            last_content = ""
            for attempt in range(2):  # 空 content 重试一次（reasoning 模型偶发耗尽预算）
                response = client.chat.completions.create(
                    model=str(getattr(self.llm, "model", "")),
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=self.max_tokens,
                    timeout=60,
                )
                last_content = (response.choices[0].message.content or "").strip()
                if last_content:
                    return last_content
            # 两次都空：如实降级，不伪造诊断。
            return json.dumps({
                "fault_detected": False, "fault_type": "unknown",
                "root_cause_hypothesis": "empty_llm_response",
                "evidence": ["content empty after retry"],
                "recommended_action": "report_uncertainty",
            }, ensure_ascii=False)
        except APIError as exc:
            # 调用失败时如实降级：返回空串让解析器给出 unknown，不抛异常中断实验。
            return json.dumps({
                "fault_detected": False,
                "fault_type": "unknown",
                "failure_step": 0,
                "root_cause_hypothesis": "llm_call_failed",
                "evidence": [f"api_error: {type(exc).__name__}"],
                "recommended_action": "report_uncertainty",
            }, ensure_ascii=False)
        finally:
            client.close()
