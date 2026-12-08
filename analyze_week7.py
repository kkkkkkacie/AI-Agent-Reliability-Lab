#!/usr/bin/env python3
"""Week 7 正式实验分析器（按 metrics-v1.1）。

读取一个 runs 目录的结果 JSONL，按策略/重复配对汇总：
- 任务成功率（task-level）
- pass_all_k（k 次全部成功；等同 v1 的 pass^k，k=3）
- Wilson 95% 置信区间（小样本，不夸大显著性）
- Diagnosis Accuracy（LLM 诊断 vs GT，按故障类型分层）
- Unnecessary Recovery Rate（无故障基线：正常调用被误触发恢复）
- Recovery Regression Rate（恢复动作使正确→错误）
- Verification False Acceptance / False Rejection（C 组验证器）
- Rule Detection Recall / False Positive Rate（评估标签，非 Agent 能力）
- 平均工具调用 / Token / 执行时间

用法：
    python analyze_week7.py --runs ../03-Experiment-Log/runs/2026-12-08-week-07 \
        --out ../03-Experiment-Log/week7-analysis-v1.json

边界（metrics-v1.1 §7）：
- mock 只验证流程与策略逻辑，不作模型能力结论；
- 失败运行与安全终止同样计入；
- 规则检测与 LLM 诊断分开统计；
- 人工标注/Fabrication 抽检不在此脚本内，另见工作表。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

FIXED_VERSION = "w5-v1"


def wilson_interval(success: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval，适合小样本比例。"""
    if total == 0:
        return (0.0, 0.0)
    p = success / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def load_records(runs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("results_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rec["_source_file"] = path.name
                rows.append(rec)
    return rows


def classify_group(rec: dict[str, Any]) -> str:
    if rec.get("run_tag", "").startswith("nofault"):
        return "nofault"
    if "f05-consistent" in rec.get("run_tag", ""):
        return "f05-consistent"
    if rec.get("run_tag", "").startswith("live"):
        return "live"
    return "mock"


def strategy_of(rec: dict[str, Any]) -> str:
    return rec.get("strategy") or rec.get("agent_strategy") or "unknown"


def rate(numer: int, denom: int) -> float | None:
    return round(numer / denom, 4) if denom else None


def analyze_success(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """按 group × strategy 计算成功率、pass_all_k 与置信区间。"""
    # key = (group, strategy, run_tag) -> {task_id: success}
    per_run: dict[tuple[str, str, str], dict[str, bool]] = defaultdict(dict)
    for r in rows:
        group = classify_group(r)
        strategy = strategy_of(r)
        run_tag = r.get("run_tag") or r.get("_source_file", "single")
        per_run[(group, strategy, run_tag)][r["task_id"]] = bool(r.get("success"))

    out: dict[str, Any] = {}
    by_gs: dict[tuple[str, str], list[tuple[str, dict[str, bool]]]] = defaultdict(list)
    for (group, strategy, run_tag), tasks in per_run.items():
        by_gs[(group, strategy)].append((run_tag, tasks))

    for (group, strategy), runs in sorted(by_gs.items()):
        runs.sort(key=lambda x: x[0])
        all_records = [t for _, tasks in runs for t in tasks.values()]
        success = sum(all_records)
        total = len(all_records)
        lo, hi = wilson_interval(success, total)

        # pass_all_k：同一 task_id 在 k 次重复中全部成功
        task_ids = sorted({tid for _, tasks in runs for tid in tasks})
        k = len(runs)
        all_k = 0
        for tid in task_ids:
            outcomes = [tasks.get(tid) for _, tasks in runs]
            if k > 1 and all(o is True for o in outcomes):
                all_k += 1

        tool_calls = [r.get("tool_calls", 0) for r in rows
                      if classify_group(r) == group and strategy_of(r) == strategy]
        tokens = [r.get("token_usage") for r in rows
                  if classify_group(r) == group and strategy_of(r) == strategy
                  and isinstance(r.get("token_usage"), (int, float))]
        times = [r.get("execution_time", 0) for r in rows
                 if classify_group(r) == group and strategy_of(r) == strategy]

        out.setdefault(group, {})[strategy] = {
            "runs": k,
            "success": success,
            "total": total,
            "success_rate": rate(success, total),
            "ci95_wilson": [round(lo, 4), round(hi, 4)],
            "pass_all_k": rate(all_k, len(task_ids)) if k > 1 else None,
            "pass_all_k_def": f"{k} 次重复全部成功的任务比例" if k > 1 else "单次运行，不适用",
            "avg_tool_calls": round(sum(tool_calls) / len(tool_calls), 2) if tool_calls else None,
            "avg_tokens": round(sum(tokens) / len(tokens), 2) if tokens else None,
            "token_samples": len(tokens),
            "avg_execution_time": round(sum(times) / len(times), 3) if times else None,
        }
    return out


def analyze_diagnosis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """诊断准确率：LLM 诊断 vs GT，与规则检测分开统计。按故障类型分层。"""
    by_source: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "correct": 0, "by_type": defaultdict(lambda: [0, 0])}
    )
    for r in rows:
        for event in r.get("fault_events", []):
            diag = event.get("diagnosis") or {}
            if not diag:
                continue
            source = diag.get("source") or "unknown"
            gt = event.get("ground_truth_fault") or event.get("fault_type")
            pred = diag.get("fault_type")
            bucket = by_source[source]
            bucket["total"] += 1
            if pred == gt:
                bucket["correct"] += 1
                bucket["by_type"][gt][0] += 1
            bucket["by_type"][gt][1] += 1

    result: dict[str, Any] = {}
    for source, bucket in by_source.items():
        result[source] = {
            "total": bucket["total"],
            "correct": bucket["correct"],
            "accuracy": rate(bucket["correct"], bucket["total"]),
            "by_fault_type": {
                gt: {"correct": c[0], "total": c[1], "accuracy": rate(c[0], c[1])}
                for gt, c in sorted(bucket["by_type"].items())
            },
        }
    return result


def analyze_recovery(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """不必要恢复率 + 恢复回归率（按 metrics-v1.1 §4.C/D）。"""
    out: dict[str, Any] = {}
    by_strategy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_strategy[strategy_of(r)].append(r)

    for strategy, recs in sorted(by_strategy.items()):
        nofault = [r for r in recs if classify_group(r) == "nofault"]
        injected = [r for r in recs if classify_group(r) in ("mock", "live")]

        # 不必要恢复：无故障任务里，正常调用被触发恢复的次数 / 无故障任务数
        unnecessary = sum(
            1 for r in nofault
            if any(a.get("action") not in (None, "") for a in r.get("strategy_actions", []))
        )
        # 恢复回归：注入任务里，出现「初始有效但恢复后失败」的动作（valid=False 且最终未成功）
        regression = sum(
            1 for r in injected
            if not r.get("success")
            and any(a.get("valid") is False for a in r.get("strategy_actions", []))
        )
        recoveries = sum(
            1 for r in injected
            if any(a.get("valid") is False for a in r.get("strategy_actions", []))
        )
        out[strategy] = {
            "unnecessary_recovery": unnecessary,
            "nofault_tasks": len(nofault),
            "unnecessary_recovery_rate_per_task": rate(unnecessary, len(nofault)),
            "recovery_regression_actions": regression,
            "recovery_actions_with_invalid_result": recoveries,
            "note": "回归率是代理口径（动作 valid=False 且最终失败），不等同人工判定的状态翻转；Week 8 需抽检",
        }
    return out


def analyze_verification(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """验证器误接受/误拒绝（C/C′ 组），按 metrics-v1.1 §4.E。"""
    out: dict[str, Any] = {}
    for strategy in ("C", "Cprime"):
        recs = [r for r in rows if strategy_of(r) == strategy and classify_group(r) in ("mock", "live")]
        # 代理口径：final answer 含 VALID 但最终判定失败 → 疑似误接受；
        # 轨迹里 verify 结果为 INVALID 但最终成功 → 疑似误拒绝。
        false_accept = sum(
            1 for r in recs
            if "VALID" in str(r.get("final_answer", "")) and not r.get("success")
        )
        false_reject = sum(
            1 for r in recs
            if r.get("success") and any(
                "INVALID" in str(a.get("outcome", "")) for a in r.get("strategy_actions", [])
            )
        )
        out[strategy] = {
            "verifier_decisions": len(recs),
            "suspected_false_accept": false_accept,
            "suspected_false_reject": false_reject,
            "note": "基于结果字段的代理指标；精确 FA/FR 需逐动作 GT 标注（Week 8）",
        }
    return out


def analyze_rule_detection(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """规则检测：评估标签，非 Agent 能力。"""
    evaluated = flagged = 0
    for r in rows:
        rd = r.get("rule_detection") or {}
        evaluated += int(rd.get("evaluated_calls") or 0)
        flagged += int(rd.get("flagged_calls") or 0)
    return {
        "evaluated_calls": evaluated,
        "flagged_calls": flagged,
        "flag_rate": rate(flagged, evaluated),
        "note": "规则检测器标签，仅作评估参照，不代表 Agent 自主诊断能力",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Week 7 正式实验分析")
    parser.add_argument("--runs", required=True, help="runs 目录（含 results_*.jsonl）")
    parser.add_argument("--out", required=True, help="输出 JSON 路径")
    args = parser.parse_args()

    runs_dir = Path(args.runs)
    rows = load_records(runs_dir)
    if not rows:
        print(f"未在 {runs_dir} 找到结果文件")
        return 1

    versions = {r.get("task_set_version") for r in rows}
    report = {
        "analysis_version": "week7-v1",
        "metrics_version": "metrics-v1.1",
        "task_set_versions": sorted(v for v in versions if v),
        "record_count": len(rows),
        "fixed_version_ok": versions <= {FIXED_VERSION, None},
        "success_and_pass_all_k": analyze_success(rows),
        "diagnosis": analyze_diagnosis(rows),
        "recovery": analyze_recovery(rows),
        "verification": analyze_verification(rows),
        "rule_detection": analyze_rule_detection(rows),
        "boundary_notes": [
            "mock 只验证流程与策略逻辑，不作模型能力结论（metrics-v1.1 §7.4）",
            "失败运行与安全终止已计入统计，未选择性裁剪",
            "规则检测与 LLM 诊断分开统计",
            "人工关键步骤标注与 Fabrication 抽检未完成，见独立工作表",
        ],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"记录数: {len(rows)} | 任务集版本: {sorted(v for v in versions if v)} | 固定版本OK: {report['fixed_version_ok']}")
    for group, strategies in report["success_and_pass_all_k"].items():
        print(f"\n[{group}]")
        for strategy, m in sorted(strategies.items()):
            print(f"  {strategy:8} 成功率 {m['success']}/{m['total']}={m['success_rate']} "
                  f"CI95={m['ci95_wilson']} pass_all_k={m['pass_all_k']} "
                  f"工具={m['avg_tool_calls']}")
    print("\n诊断:")
    for source, m in report["diagnosis"].items():
        print(f"  {source}: {m['correct']}/{m['total']}={m['accuracy']}")
    print(f"\n报告已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
