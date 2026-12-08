"""批量运行固定任务集，统计成功率（Week 3：支持故障注入）。

用法（在 code/ 目录下）：
    python run_tasks.py --strategy react --limit 5
    python run_tasks.py --strategy baseline --mode mock --limit 20
    python run_tasks.py --strategy react --model glm-5.3-flash --ids T01 T05 T17
    python run_tasks.py --strategy baseline --fault all --mode mock
    python run_tasks.py --strategy react --fault F03 --fault-rate 1.0 --seed 42 --ids T01 T04

--fault 取值：
    （不传）  无故障基线
    F01–F05   只注入指定类型
    all       按每个任务的 fault_condition 注入（F01–F05 各 4 个任务）

结果保存为 logs/results_<strategy>_<fault_tag>_<YYYY-MM-DD_HHMMSS>.jsonl，每行一条。
执行轨迹写入 logs/traces.jsonl；两者通过 experiment_id 关联。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from src.agent import BasicAgent, ReActAgent
from src.faults import ALL_FAULT_TYPES, FaultInjectionConfig, FaultInjector
from src.llm_client import build_client
from src.llm_diagnoser import DIAGNOSIS_PROMPT_VERSION, LLMDiagnoser
from src.logger import TraceLogger
from src.strategies import ALL_STRATEGIES, StrategyAgent
from src.tasks import TASK_SET_VERSION, TASKS, check_success, is_valid_tool_result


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


def current_commit() -> str | None:
    """取当前代码 commit 短 hash，写入轨迹以保证可复现。"""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _diagnosis_accuracy(fault_events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """计算诊断准确率：模型预测 vs Ground Truth（Amendment v1.1 指标 A）。

    只统计有 diagnosis 的事件。F03a/F03b 的 GT 细分 vs 规则诊断只能到 F03，
    如实记为不匹配（体现「规则层无法细分」的边界），不伪造匹配。
    """
    evaluated = [e for e in fault_events if e.get("diagnosis")]
    if not evaluated:
        return None
    correct = 0
    for event in evaluated:
        gt = event.get("ground_truth_fault") or event.get("fault_type")
        pred = event["diagnosis"].get("fault_type")
        if pred == gt:
            correct += 1
    return {
        "evaluated": len(evaluated),
        "correct": correct,
        "accuracy": round(correct / len(evaluated), 4),
        "note": "诊断预测 vs 注入 GT；规则诊断无法细分 F03a/F03b，按不匹配计",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="运行固定任务集并统计成功率")
    parser.add_argument(
        "--strategy", choices=[*ALL_STRATEGIES, "baseline", "react"], default="A",
        help="A/B/C/Cprime/D/Dprime 六组（v1.1）；baseline/react 为旧执行器别名",
    )
    parser.add_argument("--max-retries", type=int, default=2, help="B 组固定重试上限（默认 2）")
    parser.add_argument(
        "--evidence-mode", choices=["structured", "natural"], default="natural",
        help="EQ1：诊断证据模式，structured=结构化信号，natural=自然语言（默认）",
    )
    parser.add_argument("--mode", choices=["live", "mock"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--fault", choices=["all", *ALL_FAULT_TYPES], default=None)
    parser.add_argument("--fault-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--llm-diagnosis", action="store_true",
        help="Week 6：D/D′ 组启用真实 LLM 诊断器（需 live 模式）；默认关闭=规则桥接",
    )
    parser.add_argument(
        "--max-injections", type=int, default=None,
        help="每个任务最多注入几次（1=单次故障测恢复；不传=持续注入测安全终止）",
    )
    parser.add_argument(
        "--run-tag", default=None,
        help="Week 7：可复现运行标签（如 D_rep1），写入结果文件名，便于配对重复汇总",
    )
    args = parser.parse_args()

    load_env()
    if args.mode:
        os.environ["AGENT_MODE"] = args.mode

    commit = current_commit()
    os.environ["LAB_COMMIT"] = commit or ""
    os.environ["LAB_TASK_SET"] = TASK_SET_VERSION

    if args.fault:
        fault_types = ALL_FAULT_TYPES if args.fault == "all" else (args.fault,)
        fault_config = FaultInjectionConfig(
            enabled=True,
            fault_types=fault_types,
            rate=args.fault_rate,
            seed=args.seed,
            max_injections_per_task=args.max_injections,
        )
        injector: FaultInjector | None = FaultInjector(fault_config)
    else:
        fault_config = FaultInjectionConfig(enabled=False, rate=0.0, seed=args.seed)
        injector = None

    llm = build_client(model=args.model)
    logger = TraceLogger(Path(__file__).parent / "logs")
    llm_diagnoser = LLMDiagnoser(llm) if args.llm_diagnosis and llm.mode == "live" else None
    if args.llm_diagnosis and llm.mode != "live":
        print("[提示] --llm-diagnosis 需要 live 模式（mock 无真实 LLM），已忽略。")
    if args.strategy in ALL_STRATEGIES:
        agent: Any = StrategyAgent(
            llm=llm,
            logger=logger,
            strategy=args.strategy,
            injector=injector,
            max_retries=args.max_retries,
            evidence_mode=args.evidence_mode,
            llm_diagnoser=llm_diagnoser,
        )
    elif args.strategy == "react":
        agent = ReActAgent(llm=llm, logger=logger, injector=injector)
    else:
        agent = BasicAgent(llm=llm, logger=logger, injector=injector)

    tasks = [t for t in TASKS if (args.ids is None or t.task_id in args.ids)][: args.limit]
    # 加毫秒后缀，避免同一秒内重复运行覆盖上一份结果。
    timestamp = f"{time.strftime('%Y-%m-%d_%H%M%S')}-{int(time.time() * 1000) % 1000:03d}"
    fault_tag = args.fault or "nofault"
    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    result_path = (
        Path(__file__).parent / "logs"
        / f"results_{args.strategy}_{fault_tag}{tag_suffix}_{timestamp}.jsonl"
    )

    print(f"任务集版本：{TASK_SET_VERSION} | 策略：{args.strategy} | 模式：{llm.mode} | "
          f"模型：{getattr(llm, 'model', 'mock')} | 任务数：{len(tasks)} | commit：{commit}")
    print(f"故障注入：{fault_config.to_dict()}")
    print("-" * 70)

    records: list[dict[str, Any]] = []
    for task in tasks:
        started = time.time()
        if injector is not None:
            injector.reset_task(task.task_id)
        preferred_fault = (
            task.fault_condition.get("default_fault") if args.fault == "all" and task.fault_condition
            else None
        )
        trace = agent.run(task.task, task_id=task.task_id, preferred_fault=preferred_fault)
        tool_steps = [
            step for step in trace["steps"]
            if step.get("type") in ("tool_call", "observation")
        ]
        called_tools = [step.get("action") or step.get("tool") for step in tool_steps]
        tool_results = [step.get("result", "") for step in tool_steps]
        verdict = check_success(task, trace["final_answer"], called_tools, tool_results)
        record = {
            "experiment_id": trace["experiment_id"],
            "task_id": task.task_id,
            "category": task.category,
            "strategy": args.strategy,
            "agent_strategy": trace.get("agent_strategy"),
            "strategy_config": trace.get("strategy_config"),
            "strategy_actions": trace.get("strategy_actions", []),
            "mode": llm.mode,
            "model": getattr(llm, "model", "mock"),
            "task_set_version": TASK_SET_VERSION,
            "commit_hash": commit,
            "run_tag": args.run_tag,
            "fault_config": fault_config.to_dict(),
            "fault_condition": task.fault_condition,
            "fault_injected": trace["fault_injected"],
            "fault_events": trace["fault_events"],
            "rule_detection": trace["rule_detection"],
            "critical_step_detection": trace.get("critical_step_detection"),
            "diagnosis_accuracy": _diagnosis_accuracy(trace["fault_events"]),
            "diagnosis_source": (
                "llm" if llm_diagnoser and args.strategy in ("D", "Dprime") else "rule"
            ),
            "diagnosis_prompt_version": DIAGNOSIS_PROMPT_VERSION,
            "evidence_mode": args.evidence_mode,
            "success": verdict["success"],
            "criteria_details": verdict["details"],
            "final_answer": trace["final_answer"][:500],
            "tool_calls": trace["tool_calls"],
            "called_tools": called_tools,
            "valid_tool_results": sum(1 for result in tool_results if is_valid_tool_result(result)),
            "token_usage": trace.get("token_usage"),
            "execution_time": round(time.time() - started, 3),
        }
        records.append(record)
        fault_mark = f" | 故障 {'/'.join(trace['fault_types']) or '无'}" if args.fault else ""
        print(f"{task.task_id} {'✅' if verdict['success'] else '❌'} "
              f"工具 {record['tool_calls']} 次{fault_mark} | {record['final_answer'][:60]}", flush=True)

    with result_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    successes = sum(r["success"] for r in records)
    print("-" * 70)
    print(f"成功率：{successes}/{len(records)} = {successes / len(records):.1%}" if records else "无任务")
    print(f"平均工具调用：{sum(r['tool_calls'] for r in records) / len(records):.1f}" if records else "")
    if records:
        print(f"注入故障事件：{sum(r['fault_injected'] for r in records)} 次")
    print(f"结果文件：{result_path}")


if __name__ == "__main__":
    main()
