"""执行轨迹分析（Week 2 版）。

从 logs/traces.jsonl 读取轨迹，统计：
- 步骤结构完整性（thought / observation 覆盖）
- 平均工具调用次数
- 重复动作率（同一工具+相同参数连续重复，ReAct 论文中的 loop 问题）
- 过多调用的任务（>5 次工具调用）

用法：
    python analyze_traces.py                 # 分析全部轨迹
    python analyze_traces.py --strategy react # 只看 ReAct 策略
    python analyze_traces.py --last 5         # 只看最近 5 条
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_traces(path: Path, strategy: str | None, last: int | None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    traces = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if strategy:
        traces = [t for t in traces if t.get("agent_strategy") == strategy]
    if last:
        traces = traces[-last:]
    return traces


def repeated_actions(trace: dict[str, Any]) -> int:
    """统计相邻重复的 (工具, 参数) 组合次数。"""
    actions = [
        (step.get("action") or step.get("tool"), json.dumps(step.get("arguments", {}), sort_keys=True, ensure_ascii=False))
        for step in trace.get("steps", [])
        if step.get("type") in ("observation", "tool_call")
    ]
    return sum(1 for a, b in zip(actions, actions[1:]) if a == b)


def fruitless_results(trace: dict[str, Any]) -> int:
    """统计空结果与工具错误次数——ReAct 论文中的 search result error 对应指标。"""
    count = 0
    for step in trace.get("steps", []):
        if step.get("type") not in ("observation", "tool_call"):
            continue
        result = str(step.get("result", "")).strip()
        if not result or result.startswith("ERROR:") or result.startswith("INVALID:"):
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="分析 Agent 执行轨迹")
    parser.add_argument("--strategy", choices=["baseline", "react", "all"], default="all")
    parser.add_argument("--last", type=int, default=None)
    args = parser.parse_args()

    log_path = Path(__file__).parent / "logs" / "traces.jsonl"
    traces = load_traces(log_path, None if args.strategy == "all" else args.strategy, args.last)

    if not traces:
        print("未找到轨迹记录。")
        return

    print(f"轨迹总数：{len(traces)} | 来源：{log_path}")
    print("-" * 78)

    by_strategy: dict[str, list[dict[str, Any]]] = {}
    for trace in traces:
        by_strategy.setdefault(trace.get("agent_strategy", "unknown"), []).append(trace)

    for strategy, group in sorted(by_strategy.items()):
        n = len(group)
        tool_calls = [t.get("tool_calls", 0) for t in group]
        thoughts = [sum(1 for s in t["steps"] if s.get("type") == "thought") for t in group]
        obs = [sum(1 for s in t["steps"] if s.get("type") == "observation") for t in group]
        repeats = [repeated_actions(t) for t in group]
        fruitless = [fruitless_results(t) for t in group]
        print(f"\n[{strategy}] 轨迹 {n} 条")
        print(f"  平均工具调用：{sum(tool_calls)/n:.2f}  平均 Thought：{sum(thoughts)/n:.2f}  "
              f"平均 Observation：{sum(obs)/n:.2f}")
        print(f"  含重复动作轨迹：{sum(1 for r in repeats if r > 0)}/{n}  "
              f"平均重复次数：{sum(repeats)/n:.2f}")
        print(f"  含空结果/错误轨迹：{sum(1 for r in fruitless if r > 0)}/{n}  "
              f"平均无效结果：{sum(fruitless)/n:.2f}")
        print(f"  工具调用分布：{dict(sorted(Counter(tool_calls).items()))}")

    print("\n=== 高工具调用轨迹（>5 次，疑似循环）===")
    heavy = [t for t in traces if t.get("tool_calls", 0) > 5]
    if not heavy:
        print("无")
    for trace in heavy[-10:]:
        print(f"  {trace.get('experiment_id')} | 工具 {trace.get('tool_calls')} 次 | "
              f"无效结果 {fruitless_results(trace)} 次 | 任务：{trace.get('task', '')[:50]}")


if __name__ == "__main__":
    main()
