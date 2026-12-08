#!/usr/bin/env python3
"""标注辅助工具：按 experiment_id 回放执行轨迹，供人工标注时查看。

用法（在 code/ 目录下）：
    python view_trace.py EXP-112c07cc           # 按轨迹 ID 查看
    python view_trace.py W7-A01 --batch ../03-Experiment-Log/annotations/annotation-batch-week7-v1.csv
        # 按标注表 sample_id 自动定位轨迹并对照显示

输出内容：
- 任务、策略、注入的故障事件（GT，标注完成后由汇总脚本用于评分）
- 逐步骤回放：编号 / 类型 / 工具与参数 / 返回结果 / 故障标记 / 诊断预测
- 策略动作序列与自动预测（critical_step_detection），明确标注「仅供参考，不是 GT」

注意：本工具只读轨迹，不做任何判断；标注结论请填入人工评审 CSV。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
TRACES = CODE_DIR / "logs" / "traces.jsonl"


def load_trace(experiment_id: str) -> dict | None:
    if not TRACES.exists():
        print(f"轨迹文件不存在: {TRACES}")
        return None
    for line in TRACES.read_text(encoding="utf-8").splitlines():
        if line.strip() and experiment_id in line:
            rec = json.loads(line)
            if rec.get("experiment_id") == experiment_id:
                return rec
    return None


def resolve_sample(sample_id: str, batch_csv: Path) -> tuple[str, dict] | tuple[None, None]:
    """从标注表按 sample_id 找 experiment_id。"""
    with batch_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("sample_id") == sample_id:
                return row.get("experiment_id", ""), row
    return None, None


def fmt_result(text: str, width: int = 110) -> str:
    text = str(text or "").replace("\n", " ⏎ ")
    return text[:width] + ("…" if len(text) > width else "")


def print_trace(trace: dict, batch_row: dict | None) -> None:
    print("=" * 100)
    print(f"轨迹 ID: {trace.get('experiment_id')}")
    print(f"任务:    {str(trace.get('task', ''))[:120]}")
    print(f"策略:    {trace.get('agent_strategy')} | 模式: {trace.get('model_mode')} | "
          f"任务集: {trace.get('task_set_version')} | commit: {trace.get('commit_hash')}")

    events = trace.get("fault_events", [])
    if events:
        print("-" * 100)
        print("注入的故障事件（GT 参考——标注时先独立判断，再看这里核对）:")
        for e in events:
            diag = e.get("diagnosis") or {}
            print(f"  call#{e.get('call_index')} GT={e.get('ground_truth_fault')} "
                  f"表面类型={e.get('fault_type')} 诊断预测={diag.get('fault_type')} "
                  f"(source={diag.get('source')})")

    print("-" * 100)
    print("逐步回放:")
    for idx, step in enumerate(trace.get("steps", [])):
        stype = step.get("type", "?")
        if stype == "llm_response":
            content = fmt_result(step.get("content", ""), 90)
            calls = step.get("tool_calls") or []
            call_txt = " ".join(
                f"{c.get('name')}({json.dumps(c.get('arguments', {}), ensure_ascii=False)[:60]})"
                for c in calls
            )
            print(f"  step{idx:<3} [LLM]    {content}")
            if call_txt:
                print(f"        └─ 调用: {call_txt}")
        elif stype == "tool_call":
            fault = step.get("fault") or {}
            mark = f" ⚡{fault.get('fault_type')}" if fault else ""
            print(f"  step{idx:<3} [TOOL]   {step.get('tool')}({json.dumps(step.get('arguments', {}), ensure_ascii=False)[:80]}){mark}")
            print(f"        └─ 结果: {fmt_result(step.get('result', ''))}")
        elif stype == "final":
            print(f"  step{idx:<3} [FINAL]  {fmt_result(step.get('content', ''), 160)}")
        else:
            print(f"  step{idx:<3} [{stype}] {fmt_result(json.dumps(step, ensure_ascii=False), 90)}")

    print("-" * 100)
    actions = trace.get("strategy_actions", [])
    if actions:
        print("策略动作序列:")
        for a in actions:
            extra = {k: v for k, v in a.items() if k != "action"}
            print(f"  {a.get('action')}  {json.dumps(extra, ensure_ascii=False)[:110]}")

    csd = trace.get("critical_step_detection") or {}
    if csd:
        print("\n自动预测（仅供参考，不是 GT，不要直接抄）:")
        print(f"  first_anomalous={csd.get('first_anomalous_step')} "
              f"critical={csd.get('critical_failure_step')} "
              f"root_cause={csd.get('root_cause_category')} evidence={csd.get('supporting_evidence')}")

    if batch_row:
        print("\n标注表对应行:")
        for k, v in batch_row.items():
            if v:
                print(f"  {k} = {v[:100] if isinstance(v, str) else v}")
    print("=" * 100)


def main() -> int:
    parser = argparse.ArgumentParser(description="按 ID 回放轨迹供人工标注")
    parser.add_argument("target", help="experiment_id（EXP-xxxx）或标注表 sample_id（W7-Axx / W7-Fxx）")
    parser.add_argument("--batch", default=None, help="标注表 CSV 路径（传 sample_id 时必填）")
    args = parser.parse_args()

    target = args.target.strip()
    batch_row = None
    if args.batch and (target.startswith("W7-")):
        eid, batch_row = resolve_sample(target, Path(args.batch))
        if not eid:
            print(f"标注表中未找到 {target}")
            return 1
    else:
        eid = target

    trace = load_trace(eid)
    if trace is None:
        print(f"traces.jsonl 中未找到 {eid}")
        return 1
    print_trace(trace, batch_row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
