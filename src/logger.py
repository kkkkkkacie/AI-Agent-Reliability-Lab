"""执行轨迹日志记录器。

Week 1：记录基础字段（任务、工具调用、结果、时间）。
Week 3 起：扩展故障注入、检测、恢复等实验字段（见 03-Experiment-Log/README.md）。
所有记录以 JSONL 追加写入，每行一条完整轨迹。
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from .diagnoser import locate_critical_step
from .observability import classify_fault_result, observe_recovery


class TraceLogger:
    """将 Agent 执行轨迹写入 JSONL 文件。"""

    def __init__(self, log_dir: str | Path = "logs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "traces.jsonl"

    def new_trace(self, task: str, mode: str) -> dict[str, Any]:
        """创建一条新轨迹的初始记录。"""
        return {
            "experiment_id": f"EXP-{uuid.uuid4().hex[:8]}",
            "task": task,
            "agent_strategy": "baseline",
            "model_mode": mode,
            "task_set_version": os.getenv("LAB_TASK_SET"),
            "commit_hash": os.getenv("LAB_COMMIT"),
            "start_time": time.time(),
            "steps": [],
        }

    def add_step(self, trace: dict[str, Any], step: dict[str, Any]) -> None:
        """向轨迹追加一个执行步骤。"""
        trace["steps"].append(step)

    def finalize(self, trace: dict[str, Any], final_answer: str) -> None:
        """补全轨迹末尾字段并写入文件。"""
        trace["end_time"] = time.time()
        trace["execution_time"] = round(trace["end_time"] - trace["start_time"], 4)
        trace["final_answer"] = final_answer
        steps = trace["steps"]
        tool_indices = [
            index for index, step in enumerate(steps)
            if step.get("type") in ("tool_call", "observation")
        ]
        trace["tool_calls"] = len(tool_indices)

        # 规则检测器：为每次工具调用打标签；对注入事件填充 detected / recovery_action。
        # 这些是观察/评估字段，不是 Agent 自主诊断结论。
        for index in tool_indices:
            step = steps[index]
            label = classify_fault_result(step.get("result", ""))
            step["rule_fault_label"] = label
            if step.get("fault"):
                fault = step["fault"]
                fault["detected"] = label == fault["fault_type"]
                fault["recovery_action"] = observe_recovery(steps, index)

        fault_events = [step["fault"] for step in steps if step.get("fault")]
        trace["fault_events"] = fault_events
        trace["fault_injected"] = len(fault_events)
        trace["fault_types"] = sorted({event["fault_type"] for event in fault_events})

        # Week 5（Amendment v1.1）：关键失败步骤定位（自动预测，须与人工标注对照）。
        # 逐步诊断由 StrategyAgent 写入 step["diagnosis"]；老轨迹（BasicAgent/ReActAgent）
        # 可能没有该字段，用规则标签兜底构造，只作预测不冒充 GT。
        from .diagnoser import Diagnosis

        diagnoses: list[Any] = []
        for index in tool_indices:
            step = steps[index]
            diag = step.get("diagnosis")
            if diag is None:
                diag = Diagnosis(
                    fault_detected=bool(step.get("rule_fault_label")),
                    fault_type=step.get("rule_fault_label"),
                    failure_step=index,
                    root_cause_hypothesis=step.get("rule_fault_label") or "none",
                    evidence=[f"rule_label={step.get('rule_fault_label')}"],
                    source="rule_fallback",
                ).to_dict()
            diagnoses.append(diag)
        trace["critical_step_detection"] = locate_critical_step(steps, diagnoses)

        trace["rule_detection"] = {
            "evaluated_calls": len(tool_indices),
            "flagged_calls": sum(1 for index in tool_indices if steps[index]["rule_fault_label"]),
            "note": "规则检测器标签，仅作评估参照，不代表 Agent 自主诊断能力",
        }
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
