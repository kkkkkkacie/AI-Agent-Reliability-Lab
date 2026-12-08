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
}


def classify_fault_result(result: Any) -> str | None:
    """按工具返回文本判定故障类型；无法判定返回 None。"""
    text = str(result or "").strip()
    if not text:
        return "F03"  # 空结果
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
