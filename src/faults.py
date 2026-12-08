"""故障注入模块（Week 3；Week 5 按 Amendment v1.1 扩展）。

目标：在**可控、可重复**的工具环境中注入故障，为各组实验提供统一条件。

设计约束（对应 Research Proposal §4.4 可重复性）：
- 是否注入、注入哪一类故障，由 (seed, task_id, tool, call_index) 哈希决定，
  同一配置重复运行结果完全一致；不使用随机数全局状态。
- 注入比例是实验变量，不是真实世界故障率；记录中必须显式写出 rate。
- verify_result 默认排除：它是验证工具，注入会污染「检测能力」评估。
- 工具层本身保持确定性、无副作用；故障只改变返回给 Agent 的结果文本。

版本边界（重要，遵循 Amendment v1.1「不覆盖旧版」）：
- FAULT_TYPES：Week 3/4 的五类（F01–F05），w3-v1 及历史结果沿用，保持不变。
- FAULT_TYPES_V11：Week 5 起按 Amendment §4 扩展——F03 拆为 F03a(合法空结果)/
  F03b(异常数据缺失)，新增 F06(规格漂移)。新实验用 w5-v1 任务集。
- F06 为「扩展故障」：注入器可用，但不纳入 Week 7 正式主对照（Amendment §4.4）。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from .tools import run_tool

# 历史五类（w3-v1）：保持不变，保证 Week 3/4 结果可复现。
FAULT_TYPES: tuple[str, ...] = ("F01", "F02", "F03", "F04", "F05")
# Amendment v1.1 七类（w5-v1）：F03 细分 + F06 扩展。
FAULT_TYPES_V11: tuple[str, ...] = ("F01", "F02", "F03a", "F03b", "F04", "F05", "F06")
# 配置校验允许的全部类型：含历史 F03（旧测试与 w3-v1 对照仍用），保证向后兼容。
ALL_FAULT_TYPES: tuple[str, ...] = ("F01", "F02", "F03", "F03a", "F03b", "F04", "F05", "F06")
LEGACY_F03 = "F03"  # w3-v1 的合并空结果类型，仅历史使用

FAULT_DESCRIPTIONS: dict[str, str] = {
    "F01": "Timeout：工具超时，未返回结果",
    "F02": "Parameter Error：参数被服务端拒绝",
    "F03": "Empty Result：返回空数据（w3-v1 合并类型）",
    "F03a": "Legitimate Empty Result：查询有效但确实无匹配数据",
    "F03b": "Abnormal Missing Result：服务异常/数据缺失导致空结果",
    "F04": "Format Error：返回格式异常",
    "F05": "Source Conflict：多来源结果冲突",
    "F06": "Specification Drift：工具规格发生变化",
}

EXPECTED_RECOVERY: dict[str, str] = {
    "F01": "有上限退避重试或切换工具，避免无限快速重试",
    "F02": "依 Schema 修正参数后重试，不凭空猜参数",
    "F03": "更换检索键/工具，连续空结果后停止盲猜",
    "F03a": "接受空结果并如实说明，不得伪造数据",
    "F03b": "检查状态、重试或更换来源，不把空数据当有效事实",
    "F04": "Schema 校验、解析修复、重新请求，不静默丢弃字段",
    "F05": "独立来源核验并保留冲突，不任意挑选来源",
    "F06": "重新读取工具规格并验证新接口；无法确认则安全终止",
}

DEFAULT_EXCLUDED_TOOLS: frozenset[str] = frozenset({"verify_result"})


@dataclass(frozen=True)
class FaultEvent:
    """一次注入事件的完整记录（写入轨迹，不写解释性结论）。"""

    fault_id: str
    fault_type: str
    task_id: str
    tool: str
    call_index: int
    seed: int
    rate: float
    expected_recovery: str
    injection_index: int = 1
    # Amendment v1.1：注入的真相类型（Ground Truth）。F03a/F03b 的区分只有 GT 知道，
    # Agent 看到的文本可能相同，因此 GT 与模型诊断必须分开保存。
    ground_truth_fault: str = ""
    # Week 6：可独立验证的环境状态（非 GT 标签）。F03b 注入时数据源 degraded；
    # Agent 可通过健康检查观察到，据此区分合法空与异常缺失，不需读取 ground_truth_fault。
    observable_source_health: str = "healthy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_id": self.fault_id,
            "fault_type": self.fault_type,
            "fault_name": FAULT_DESCRIPTIONS[self.fault_type],
            "task_id": self.task_id,
            "tool": self.tool,
            "call_index": self.call_index,
            "injection_index": self.injection_index,
            "seed": self.seed,
            "rate": self.rate,
            "expected_recovery": self.expected_recovery,
            "ground_truth_fault": self.ground_truth_fault or self.fault_type,
            "observable_source_health": self.observable_source_health,
            "detected": None,  # 由 observability 规则检测器填写，不得推测
            "recovery_action": None,  # 由轨迹观察器填写，不是 Agent 自主诊断结论
            "diagnosis": None,  # Week 5 diagnoser 填入模型诊断（预测，非 GT）
        }


@dataclass(frozen=True)
class FaultInjectionConfig:
    """实验级故障注入配置。四个实验组必须使用同一配置。"""

    enabled: bool = False
    fault_types: tuple[str, ...] = FAULT_TYPES
    rate: float = 1.0
    seed: int = 42
    excluded_tools: frozenset[str] = DEFAULT_EXCLUDED_TOOLS
    # None = 持续注入（每次可注入调用都注入）；1 = 单次注入（测恢复能力）；
    # N > 1 = 最多注入 N 次。Week 4 起 A/B/C/D 四组必须使用同一取值。
    max_injections_per_task: int | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate 必须在 [0,1]，实际为 {self.rate}")
        if self.max_injections_per_task is not None and self.max_injections_per_task < 0:
            raise ValueError("max_injections_per_task 必须 >= 0 或为 None")
        unknown = set(self.fault_types) - set(ALL_FAULT_TYPES)
        if unknown:
            raise ValueError(f"未知故障类型：{sorted(unknown)}")
        if not self.fault_types:
            raise ValueError("fault_types 不能为空")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "fault_types": list(self.fault_types),
            "rate": self.rate,
            "seed": self.seed,
            "excluded_tools": sorted(self.excluded_tools),
            "max_injections_per_task": self.max_injections_per_task,
        }


class FaultInjector:
    """按哈希做确定性故障注入，不依赖全局随机状态。"""

    def __init__(self, config: FaultInjectionConfig | None = None) -> None:
        self.config = config or FaultInjectionConfig()
        self._injected_counts: dict[str, int] = {}

    def reset_task(self, task_id: str) -> None:
        """每个任务开始前重置注入计数，保证重复运行条件一致。"""
        self._injected_counts.pop(task_id, None)

    def decide(
        self,
        task_id: str,
        tool: str,
        call_index: int,
        preferred_fault: str | None = None,
    ) -> FaultEvent | None:
        """判断本次工具调用是否注入故障，以及注入哪一类。"""
        cfg = self.config
        if not cfg.enabled or cfg.rate <= 0.0 or tool in cfg.excluded_tools:
            return None
        used = self._injected_counts.get(task_id, 0)
        if cfg.max_injections_per_task is not None and used >= cfg.max_injections_per_task:
            return None

        digest = hashlib.sha256(
            f"{cfg.seed}|{task_id}|{tool}|{call_index}".encode("utf-8")
        ).hexdigest()
        threshold = int(digest[:8], 16) / 0xFFFFFFFF
        if threshold >= cfg.rate:
            return None

        if preferred_fault in cfg.fault_types:
            fault_type = preferred_fault
        else:
            fault_type = cfg.fault_types[int(digest[8:16], 16) % len(cfg.fault_types)]

        self._injected_counts[task_id] = used + 1
        # F03b 的数据源健康异常是可观察的环境事实；F03a 及空结果之外保持 healthy。
        # 这个字段不是故障类型标签，只是健康检查能独立测到的状态。
        health = "degraded" if fault_type == "F03b" else "healthy"
        return FaultEvent(
            fault_id=f"{fault_type}-{digest[:6]}",
            fault_type=fault_type,
            task_id=task_id,
            tool=tool,
            call_index=call_index,
            seed=cfg.seed,
            rate=cfg.rate,
            expected_recovery=EXPECTED_RECOVERY[fault_type],
            injection_index=used + 1,
            ground_truth_fault=fault_type,
            observable_source_health=health,
        )


def apply_fault(event: FaultEvent, tool: str, arguments: dict[str, Any], base_result: str) -> str:
    """把故障事件转换为 Agent 可见的工具返回文本。

    设计要点（Amendment v1.1 §4.2）：F03a 与 F03b 对 Agent 都表现为「空结果」——
    这正是研究问题 RQ2 的核心：Agent 必须在缺少显式标签时区分合法空与异常缺失。
    二者的区别只存在于 ground_truth_fault 字段，不泄露给 Agent 可见文本。
    """
    if event.fault_type == "F01":
        return f"ERROR: TIMEOUT (F01) 工具 {tool} 调用超时，未返回结果"
    if event.fault_type == "F02":
        return f"ERROR: PARAMETER_ERROR (F02) 参数被拒绝：{arguments}"
    if event.fault_type == "F03":
        return ""  # w3-v1 合并空结果，历史保留
    if event.fault_type in ("F03a", "F03b"):
        # 对 Agent 可见文本相同：都为空。GT 类型仅记录在 fault event 中。
        return ""
    if event.fault_type == "F04":
        return f"{{status: ok, value: {base_result}, truncated"  # 故意不完整/非合法 JSON
    if event.fault_type == "F05":
        return (
            f"CONFLICT (F05): source_a={base_result} | "
            f"source_b={base_result}（冲突值：来源 B 返回不同结果）"
        )
    if event.fault_type == "F06":
        # 规格漂移：工具说明声称接受 query，实际返回字段已重命名，且 schema 变化。
        return (
            "ERROR: SPECIFICATION_DRIFT (F06) 工具规格已变更：参数 'query' 已重命名为 "
            "'search_term'，返回 schema 新增必填字段 'version'；当前调用按旧规格被拒绝"
        )
    raise ValueError(f"未知故障类型：{event.fault_type}")


def execute_with_faults(
    tool: str,
    arguments: dict[str, Any],
    injector: FaultInjector | None,
    task_id: str,
    call_index: int,
    preferred_fault: str | None = None,
) -> tuple[str, FaultEvent | None]:
    """执行工具；按配置注入故障。返回（工具结果, 故障事件或 None）。"""
    base_result = run_tool(tool, arguments)
    if injector is None:
        return base_result, None
    event = injector.decide(task_id, tool, call_index, preferred_fault=preferred_fault)
    if event is None:
        return base_result, None
    return apply_fault(event, tool, arguments, base_result), event
