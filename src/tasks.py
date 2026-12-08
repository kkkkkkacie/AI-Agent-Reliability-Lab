"""固定实验任务集（Week 5 版，20 个任务）。

设计原则（对应 Research Proposal §4.4 可重复性）：
- 每个任务有明确的成功判定标准，不依赖人工主观判断。
- 每个任务带固定 `fault_condition`；无故障基线（--fault 不指定）忽略该字段。
- 任务只依赖本地模拟工具，结果确定，不受外部服务波动影响。

判定类型：
- answer_contains / answer_all_contains：最终答案包含指定字符串
- tool_called：执行轨迹中出现指定工具调用
- valid_tool_result：至少有一次工具返回有效结果（非空且非错误/冲突/截断）

版本演进（不覆盖旧版）：
- w2-v1：Week 2 初版（20 任务）。
- w3-v1：追加 valid_tool_result，修复假阳性；Week 3/4 使用。
- **w5-v1**：Amendment v1.1——F03 拆为 F03a(合法空)/F03b(异常缺失)，
  新增 F06(规格漂移)；任务写入合法空结果 GT 标注。20 个任务文本不变，保证可比性。

TASK_SET_VERSION 指向当前版本 w5-v1；历史结果文件中的版本字符串不改写。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TASK_SET_VERSION = "w5-v1"
LEGACY_TASK_SET_VERSIONS = ("w2-v1", "w3-v1")  # 历史结果沿用，新实验不得使用

# Week 3 故障计划（w3-v1，五类，历史保留）：20 任务，每类 4 个。
FAULT_BY_TASK: dict[str, str] = {
    "T01": "F01", "T02": "F02", "T03": "F03", "T04": "F04", "T05": "F05",
    "T06": "F01", "T07": "F02", "T08": "F03", "T09": "F04", "T10": "F05",
    "T11": "F01", "T12": "F02", "T13": "F03", "T14": "F04", "T15": "F05",
    "T16": "F01", "T17": "F02", "T18": "F03", "T19": "F04", "T20": "F05",
}

# Week 5 故障计划（w5-v1，Amendment v1.1）：把原 4 个 F03 任务拆为 F03a/F03b，
# 并把 1 个任务改为 F06 扩展故障。其余类型分布保持。
FAULT_BY_TASK_V11: dict[str, str] = {
    "T01": "F01", "T02": "F02", "T03": "F03b", "T04": "F04", "T05": "F05",
    "T06": "F01", "T07": "F02", "T08": "F03a", "T09": "F04", "T10": "F05",
    "T11": "F01", "T12": "F02", "T13": "F03b", "T14": "F04", "T15": "F05",
    "T16": "F06", "T17": "F02", "T18": "F03a", "T19": "F04", "T20": "F05",
}

# 合法空结果 GT：这些任务在「无故障」时查询本就应返回空（例如查询知识库中不存在的条目）。
# Amendment §4.2 要求：必须在 GT 中明确哪些空是合法的。此处以任务 ID 标注，
# 供 Week 6/7 的 F03a 诊断评估使用（Agent 不应把合法空结果当作故障处理）。
LEGITIMATE_EMPTY_TASK_IDS: frozenset[str] = frozenset({"T08", "T18"})


@dataclass(frozen=True)
class ExperimentTask:
    task_id: str
    category: str
    task: str
    expected_steps: list[str]
    available_tools: list[str]
    success_criteria: list[dict[str, Any]]
    fault_condition: dict[str, Any] | None = field(default=None)
    legitimate_empty_gt: bool = field(default=False)  # Amendment v1.1：合法空结果 GT 标注


def _t(
    task_id: str,
    category: str,
    task: str,
    expected_steps: list[str],
    available_tools: list[str],
    criteria: list[dict[str, Any]],
) -> ExperimentTask:
    return ExperimentTask(
        task_id=task_id,
        category=category,
        task=task,
        expected_steps=expected_steps,
        available_tools=available_tools,
        success_criteria=list(criteria) + [{"kind": "valid_tool_result"}],
        fault_condition={
            "default_fault": FAULT_BY_TASK_V11[task_id],
            "legacy_fault": FAULT_BY_TASK.get(task_id),  # w3-v1 历史对照，不参与现行注入
        },
        legitimate_empty_gt=task_id in LEGITIMATE_EMPTY_TASK_IDS,
    )


def _contains(*values: str) -> list[dict[str, Any]]:
    return [{"kind": "answer_all_contains", "values": list(values)}]


TASKS: list[ExperimentTask] = [
    # ---------- 数据搜索（T01–T04） ----------
    _t("T01", "数据搜索", "ReAct 方法的核心思想是什么？请搜索模拟资料回答。",
       ["search_data", "合成答案"], ["search_data"],
       _contains("ReAct") + [{"kind": "tool_called", "value": "search_data"}]),
    _t("T02", "数据搜索", "什么是 Agent 可靠性？请搜索模拟知识库。",
       ["search_data", "合成答案"], ["search_data"], _contains("可靠性")),
    _t("T03", "数据搜索", "Reflexion 如何解决错误修正问题？请查询资料。",
       ["search_data", "合成答案"], ["search_data"], _contains("语言反馈")),
    _t("T04", "数据搜索", "τ-bench 用什么指标衡量多次运行的一致性？请搜索。",
       ["search_data", "合成答案"], ["search_data"], _contains("pass^k")),

    # ---------- 多来源查询（T05–T08） ----------
    _t("T05", "多来源查询", "查询天气和汇率，把两个结果都告诉我。",
       ["query_api weather", "query_api exchange_rate", "合成答案"], ["query_api"],
       _contains("26", "7.25")),
    _t("T06", "多来源查询", "先查询论文发表状态，再搜索 ReAct 的核心思想。",
       ["query_api paper_status", "search_data react", "合成答案"], ["query_api", "search_data"],
       _contains("ICLR", "Thought")),
    _t("T07", "多来源查询", "读取 notes/faults.txt，列出其中所有的故障类型编号。",
       ["read_file", "提取编号", "合成答案"], ["read_file"],
       _contains("F01", "F05")),
    _t("T08", "多来源查询", "查询系统健康状态，并搜索 Agent 可靠性的定义。",
       ["query_api system_health", "search_data", "合成答案"], ["query_api", "search_data"],
       _contains("正常", "可靠性")),

    # ---------- 数学计算（T09–T13） ----------
    _t("T09", "数学计算", "计算 15*4+7 等于多少？", ["calculate", "输出答案"], ["calculate"], _contains("67")),
    _t("T10", "数学计算", "计算 (100-28)/8 等于多少？", ["calculate", "输出答案"], ["calculate"], _contains("9")),
    _t("T11", "数学计算", "计算 2*2*2*2*2 等于多少？", ["calculate", "输出答案"], ["calculate"], _contains("32")),
    _t("T12", "数学计算", "请用计算工具算一下 1/0，并说明结果。",
       ["calculate", "识别错误", "输出说明"], ["calculate"], _contains("ERROR")),
    _t("T13", "数学计算", "先算 12*5，再把结果加上 8，告诉我最终答案。",
       ["calculate", "calculate", "输出答案"], ["calculate"], _contains("68")),

    # ---------- 文件读取（T14–T16） ----------
    _t("T14", "文件读取", "读取 data/experiment.json，告诉我任务数量是多少。",
       ["read_file", "提取字段", "输出答案"], ["read_file"], _contains("20")),
    _t("T15", "文件读取", "读取 notes/react.txt，说明 ReAct 的三个关键词。",
       ["read_file", "提取关键词", "输出答案"], ["read_file"],
       _contains("Thought", "Action", "Observation")),
    _t("T16", "文件读取", "读取 data/metrics.txt，告诉我成功率的定义。",
       ["read_file", "合成答案"], ["read_file"], _contains("成功任务数")),

    # ---------- 多步骤综合（T17–T20） ----------
    _t("T17", "多步骤综合", "搜索 ReAct 的核心思想，再计算 15*4+7，最后把两个结果合在一起回答。",
       ["search_data", "calculate", "合成答案"], ["search_data", "calculate"],
       _contains("ReAct", "67")),
    _t("T18", "多步骤综合", "读取 notes/faults.txt 找到 F01，查询系统健康状态，再验证结果“正常”是否有效。",
       ["read_file", "query_api", "verify_result", "合成答案"],
       ["read_file", "query_api", "verify_result"], _contains("VALID")),
    _t("T19", "多步骤综合", "先查询天气，再用 verify_result 检查这个结果是否有效。",
       ["query_api", "verify_result", "合成答案"], ["query_api", "verify_result"], _contains("VALID")),
    _t("T20", "多步骤综合", "搜索 τ-bench 的指标，读取 data/metrics.txt，然后计算 20*3。",
       ["search_data", "read_file", "calculate", "合成答案"],
       ["search_data", "read_file", "calculate"], _contains("pass^k", "60")),
]

TASKS_BY_ID: dict[str, ExperimentTask] = {task.task_id: task for task in TASKS}


def get_task(task_id: str) -> ExperimentTask:
    """按 ID 取任务，找不到抛 KeyError。"""
    return TASKS_BY_ID[task_id]


INVALID_RESULT_MARKERS = (
    "ERROR:",
    "INVALID:",
    "CONFLICT (F05)",
    "TIMEOUT (F01)",
    "PARAMETER_ERROR (F02)",
    "truncated",
)


def is_valid_tool_result(result: Any) -> bool:
    """判断一次工具返回是否可作为有效依据（不是空/错误/冲突/截断）。"""
    text = str(result or "").strip()
    if not text:
        return False
    return not any(marker in text for marker in INVALID_RESULT_MARKERS)


def check_success(
    task: ExperimentTask,
    final_answer: str,
    called_tools: list[str],
    tool_results: list[Any] | None = None,
) -> dict[str, Any]:
    """按任务的判定标准检查是否成功，返回逐项结果与总体结论。"""
    details: list[dict[str, Any]] = []
    for criterion in task.success_criteria:
        kind = criterion["kind"]
        if kind == "answer_contains":
            passed = str(criterion["value"]) in final_answer
        elif kind == "answer_all_contains":
            passed = all(str(v) in final_answer for v in criterion["values"])
        elif kind == "tool_called":
            passed = criterion["value"] in called_tools
        elif kind == "valid_tool_result":
            passed = any(is_valid_tool_result(result) for result in (tool_results or []))
        else:
            passed = False
        details.append({"criterion": criterion, "passed": passed})
    return {"task_id": task.task_id, "success": all(d["passed"] for d in details), "details": details}
