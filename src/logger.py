"""执行轨迹日志记录器。

Week 1：记录基础字段（任务、工具调用、结果、时间）。
Week 3 起：扩展故障注入、检测、恢复等实验字段（见 03-Experiment-Log/README.md）。
所有记录以 JSONL 追加写入，每行一条完整轨迹。
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any


class TraceLogger:
    """将 Agent 执行轨迹写入 JSONL 文件。"""

    def __init__(self, log_dir: str | Path = "logs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "traces.jsonl"

    def new_trace(self, task: str, mode: str) -> dict[str, Any]:
        """创建一条新轨迹的初始记录。"""
        return {
            "experiment_id": f"W1-{uuid.uuid4().hex[:8]}",
            "task": task,
            "agent_strategy": "baseline",
            "model_mode": mode,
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
        trace["tool_calls"] = sum(
            1 for step in trace["steps"]
            if step.get("type") in ("tool_call", "observation")
        )
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
