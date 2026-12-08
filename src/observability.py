"""故障检测与恢复行为观察（Week 4 提前实现，用于填充实验字段）。

边界声明（务必遵守）：
- `detected` 是**规则检测器**对工具返回文本的判定，作为评估用的 oracle 标签；
  它不代表 Agent 的自主诊断能力。Week 5 的真正诊断模块将与此对照。
- `recovery_action` 是从轨迹中**自动观察**到的后续工具行为，不解释动机、不判断优劣。
- 本模块不写「是否诊断正确」「策略是否更好」等结论（→ Final Report）。
"""

from __future__ import annotations

from typing import Any

FAULT_MARKERS: dict[str, tuple[str, ...]] = {
    "F01": ("TIMEOUT (F01)",),
    "F02": ("PARAMETER_ERROR (F02)",),
    "F04": ("truncated",),
    "F05": ("CONFLICT (F05)",),
    "F06": ("SPECIFICATION_DRIFT (F06)",),
}


def classify_fault_result(result: Any) -> str | None:
    """按工具返回文本判定故障类型（规则检测器，评估用 oracle 标签）。

    Amendment v1.1 边界：
    - 空结果只能判为 'F03'（合并类），规则检测器**无法**区分 F03a/F03b——
      因为两者对 Agent 的文本相同。区分合法空/异常缺失是 LLM Diagnoser 与人工标注的任务。
      因此返回 'F03' 是诚实的「无法细分」标签，不得伪装成 F03a 或 F03b。
    """
    text = str(result or "").strip()
    if not text:
        return "F03"  # 空结果：规则层无法细分为 F03a/F03b
    for fault_type, markers in FAULT_MARKERS.items():
        if any(marker in text for marker in markers):
            return fault_type
    return None


def observe_recovery(steps: list[dict[str, Any]], fault_step_index: int) -> str:
    """观察故障发生之后的工具调用序列（只看行为，不推断意图）。"""
    if fault_step_index < 0 or fault_step_index >= len(steps):
        return "invalid_step_index"
    fault_tool = steps[fault_step_index].get("tool") or steps[fault_step_index].get("action")
    actions: list[str] = []
    for step in steps[fault_step_index + 1:]:
        if step.get("type") not in ("tool_call", "observation"):
            continue
        tool = step.get("tool") or step.get("action")
        if tool == "verify_result":
            actions.append("verify")
        elif tool == fault_tool:
            actions.append("retry")
        else:
            actions.append(f"switch:{tool}")
    return "+".join(actions) if actions else "no_followup_tool_call"
