"""批量运行固定任务集，统计成功率（Week 2 基础版）。

用法（在 code/ 目录下）：
    python run_tasks.py --strategy react --limit 5
    python run_tasks.py --strategy baseline --mode mock --limit 20
    python run_tasks.py --strategy react --model glm-5.3-flash --ids T01 T05 T17

结果保存为 logs/results_<strategy>_<timestamp>.jsonl，每行一条。
执行轨迹仍由 TraceLogger 写入 logs/traces.jsonl，二者通过 experiment_id 关联。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from src.agent import BasicAgent, ReActAgent
from src.llm_client import build_client
from src.logger import TraceLogger
from src.tasks import TASK_SET_VERSION, TASKS, check_success


def load_env() -> None:
    """加载 .env（优先 python-dotenv，缺失时用标准库兜底）。"""
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
    except ImportError:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="运行固定任务集并统计成功率")
    parser.add_argument("--strategy", choices=["baseline", "react"], default="baseline")
    parser.add_argument("--mode", choices=["live", "mock"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--ids", nargs="*", default=None)
    args = parser.parse_args()

    load_env()
    if args.mode:
        os.environ["AGENT_MODE"] = args.mode

    llm = build_client(model=args.model)
    logger = TraceLogger(Path(__file__).parent / "logs")
    if args.strategy == "react":
        agent: Any = ReActAgent(llm=llm, logger=logger)
    else:
        agent = BasicAgent(llm=llm, logger=logger)

    tasks = [t for t in TASKS if (args.ids is None or t.task_id in args.ids)][: args.limit]
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    result_path = Path(__file__).parent / "logs" / f"results_{args.strategy}_{timestamp}.jsonl"

    print(f"任务集版本：{TASK_SET_VERSION} | 策略：{args.strategy} | 模式：{llm.mode} | "
          f"模型：{getattr(llm, 'model', 'mock')} | 任务数：{len(tasks)}")
    print("-" * 70)

    records: list[dict[str, Any]] = []
    for task in tasks:
        started = time.time()
        trace = agent.run(task.task)
        called_tools = [
            step.get("action") or step.get("tool")
            for step in trace["steps"]
            if step.get("type") in ("tool_call", "observation")
        ]
        verdict = check_success(task, trace["final_answer"], called_tools)
        record = {
            "experiment_id": trace["experiment_id"],
            "task_id": task.task_id,
            "category": task.category,
            "strategy": args.strategy,
            "mode": llm.mode,
            "model": getattr(llm, "model", "mock"),
            "task_set_version": TASK_SET_VERSION,
            "success": verdict["success"],
            "criteria_details": verdict["details"],
            "final_answer": trace["final_answer"][:500],
            "tool_calls": trace["tool_calls"],
            "called_tools": called_tools,
            "execution_time": round(time.time() - started, 3),
        }
        records.append(record)
        print(f"{task.task_id} {'✅' if verdict['success'] else '❌'} "
              f"工具 {record['tool_calls']} 次 | {record['final_answer'][:60]}", flush=True)

    with result_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    successes = sum(r["success"] for r in records)
    print("-" * 70)
    print(f"成功率：{successes}/{len(records)} = {successes / len(records):.1%}" if records else "无任务")
    print(f"平均工具调用：{sum(r['tool_calls'] for r in records) / len(records):.1f}" if records else "")
    print(f"结果文件：{result_path}")


if __name__ == "__main__":
    main()
