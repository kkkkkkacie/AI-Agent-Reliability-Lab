"""故障诊断模块（Week 5，按 Amendment v1.1 §5 五层架构）。

职责边界（务必遵守，Amendment §5.2）：
- Diagnoser 只回答「异常是什么、原因是什么、证据在哪里、关键失败步骤在哪」；
- **不自行宣布任务已恢复**（那是 Verifier 的事）；
- **诊断输出是模型/规则预测，不是 Ground Truth**，必须与注入事件的 ground_truth_fault 分开保存；
- 与规则检测器（observability.classify_fault_result）分层：本模块是更高层的诊断，
  规则检测是评估用 oracle 标签，二者不得混为一个「检测率」。

两种数据源（EvidenceMode）：
- "structured"：使用结构化故障信号（错误码、GT 类别的可见部分、schema 校验结果）；
  对应探索性问题 EQ1「结构化证据 vs 自然语言异常描述」。
- "natural"：只使用自然语言异常描述（工具返回文本）。

实现层级：
- MockLLM 阶段：规则桥接诊断器 RuleDiagnoser——依据文本标记 + 上下文给出结构化诊断。
  它验证接口与轨迹字段，不代表真实 LLM 诊断能力（Amendment §8.5）。
- Live 阶段：LLMDiagnoser（预留）——用 LLM 输出可校验 JSON；Week 6 接入。
  LLM 诊断结果需与独立标注的真实类别比较。
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .observability import classify_fault_result

# 诊断输出允许的类型（与注入 GT 对齐，但预测可能落空 -> None / unknown）
DIAGNOSIS_TYPES: tuple[str, ...] = ("F01", "F02", "F03a", "F03b", "F04", "F05", "F06", "unknown")


@dataclass
class Diagnosis:
    """结构化诊断结果（Amendment §9.3）。字段含义为预测，不是测量真值。"""

    fault_detected: bool
    fault_type: str | None  # 预测类型；无法判断为 None
    failure_step: int | None
    root_cause_hypothesis: str
    evidence: list[str] = field(default_factory=list)
    recommended_action: str = ""
    confidence: float | None = None  # 不是校准概率；规则桥接下为 None
    evidence_mode: str = "natural"  # structured / natural
    source: str = "rule"  # rule / llm；标明来源，不冒充

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# 规则桥接：从可见文本推断「建议恢复动作」（不宣称诊断正确）
_RECOMMENDED: dict[str, str] = {
    "F01": "bounded_backoff_retry",
    "F02": "fix_arguments_by_schema",
    "F03": "check_status_then_retry_or_switch_source",  # 规则层无法细分 a/b
    "F04": "schema_validate_and_reparse",
    "F05": "independent_cross_check",
    "F06": "reload_spec_and_revalidate",
    "unknown": "report_uncertainty",
}


def diagnose_step(
    result: Any,
    step_index: int,
    *,
    evidence_mode: str = "natural",
    structured_signal: dict[str, Any] | None = None,
    llm_text: str | None = None,
    source: str = "rule",
) -> Diagnosis:
    """对一个工具返回步骤做结构化诊断。

    Args:
        result: Agent 可见的工具返回文本。
        step_index: 该步骤在轨迹中的编号（用于关键失败步骤定位）。
        evidence_mode: structured=使用结构化信号；natural=仅自然语言。
        structured_signal: 结构化证据（如 tool_status、schema_ok、context_hint），
            仅在 structured 模式下使用；不得直接注入 GT 类别（那会作弊）。
        llm_text: Live 阶段 LLM 输出的 JSON 字符串；提供时优先解析为诊断。
        source: 诊断来源标记（rule / llm）。

    返回:
        Diagnosis。诊断是预测；调用方须与 GT 分开保存。
    """
    if evidence_mode not in ("structured", "natural"):
        raise ValueError("evidence_mode 必须是 structured 或 natural")

    # Live 阶段：解析 LLM 输出（Week 6 真正接入；此处提供接口）
    if llm_text:
        return _parse_llm_diagnosis(llm_text, step_index, evidence_mode)

    text = str(result or "").strip()
    evidence: list[str] = []
    fault_type: str | None = None
    detected = False

    # 规则桥接：基于可见文本标记
    label = classify_fault_result(text)
    if label:
        detected = True
        fault_type = label
        evidence.append(f"rule_label={label}")
    elif not text:
        detected = True
        fault_type = "F03"  # 空结果只能到合并类，细分留待结构化信号/LLM
        evidence.append("empty_result")

    # structured 模式：使用结构化信号补充（仍不含 GT）
    if evidence_mode == "structured" and structured_signal:
        if structured_signal.get("tool_status") == "error":
            detected = True
            evidence.append("tool_status=error")
        if structured_signal.get("schema_ok") is False:
            fault_type = "F04"
            evidence.append("schema_check_failed")
        hint = structured_signal.get("context_hint")
        if hint in ("legitimate_empty_query", "abnormal_missing_data"):
            # 结构化上下文提示可细为空结果子类——这是「外部可验证信号」，
            # 与 GT 字段分开：GT 是注入真相，hint 是任务提供的可观测线索。
            fault_type = "F03a" if hint == "legitimate_empty_query" else "F03b"
            evidence.append(f"context_hint={hint}")

    effective = fault_type or "unknown"
    return Diagnosis(
        fault_detected=detected,
        fault_type=fault_type,
        failure_step=step_index if detected else None,
        root_cause_hypothesis=effective,
        evidence=evidence,
        recommended_action=_RECOMMENDED.get(effective, "report_uncertainty"),
        confidence=None,  # 规则桥接不输出置信度，避免伪装成校准概率
        evidence_mode=evidence_mode,
        source=source,
    )


def _parse_llm_diagnosis(llm_text: str, step_index: int, evidence_mode: str) -> Diagnosis:
    """解析 LLM 输出的可校验 JSON；非法/缺字段时降级为 unknown。"""
    try:
        data = json.loads(llm_text)
    except (ValueError, TypeError):
        data = {}
    ftype = str(data.get("fault_type", "")).upper().strip()
    # 规范化：允许 F01_TIMEOUT / TIMEOUT / F01 等多种写法（取 F 编号或关键词）
    import re

    match = re.match(r"^(F0[1-6])", ftype)  # 优先取 F01–F06 编号
    if match:
        ftype = match.group(1)
    else:
        alias = {"TIMEOUT": "F01", "PARAM": "F02", "EMPTY": "F03", "FORMAT": "F04",
                 "CONFLICT": "F05", "DRIFT": "F06"}
        ftype = alias.get(ftype, ftype)
    if ftype not in DIAGNOSIS_TYPES:
        ftype = "unknown"
    return Diagnosis(
        fault_detected=bool(data.get("fault_detected", ftype not in ("unknown", ""))),
        fault_type=None if ftype == "unknown" else ftype,
        failure_step=int(data.get("failure_step")) if str(data.get("failure_step", "")).isdigit() else step_index,
        root_cause_hypothesis=str(data.get("root_cause_hypothesis", ftype)),
        evidence=[str(x) for x in data.get("evidence", [])],
        recommended_action=str(data.get("recommended_action", "report_uncertainty")),
        confidence=None,  # 即使 LLM 给了 confidence 也不当作校准概率，留作扩展
        evidence_mode=evidence_mode,
        source="llm",
    )


def locate_critical_step(
    steps: list[dict[str, Any]],
    diagnoses: list[Diagnosis],
) -> dict[str, Any]:
    """关键失败步骤定位（Amendment §5.4，供标注对照；本函数是自动预测）。

    first_anomalous_step：首个被诊断出异常的步骤；
    critical_failure_step：首个「异常之后仍把无效结果继续传递」的步骤——
      即最早导致任务偏离的步骤，而非最终失败步。
    root_cause_category：首个异常的诊断类型（预测，不是 GT）。
    """
    # 兼容 Diagnosis 对象与 to_dict() 后的字典（logger 传入的是后者）
    def _get(d: Any, key: str) -> Any:
        return d.get(key) if isinstance(d, dict) else getattr(d, key)

    first_anomalous: int | None = None
    critical: int | None = None
    for idx, (_step, diag) in enumerate(zip(steps, diagnoses)):
        detected = bool(_get(diag, "fault_detected"))
        if detected and first_anomalous is None:
            first_anomalous = idx
        # 关键错误：异常步骤之后仍有后续异常/工具调用，最早异常即为潜在关键步。
        if detected and first_anomalous is not None and idx > first_anomalous:
            if critical is None:
                critical = first_anomalous
    return {
        "first_anomalous_step": first_anomalous,
        "critical_failure_step": critical if critical is not None else first_anomalous,
        "downstream_failure_steps": [
            idx for idx, d in enumerate(diagnoses)
            if idx > (first_anomalous if first_anomalous is not None else -1)
            and bool(_get(d, "fault_detected"))
        ],
        "root_cause_category": (
            _get(diagnoses[first_anomalous], "fault_type") if first_anomalous is not None else None
        ),
        "supporting_evidence": (
            _get(diagnoses[first_anomalous], "evidence") if first_anomalous is not None else []
        ),
        "note": "自动预测，须与人工标注（annotation-guidelines-v1.md）对照，不等于 GT",
    }
