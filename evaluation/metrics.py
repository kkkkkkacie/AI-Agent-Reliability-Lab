#!/usr/bin/env python3
"""从公开数据集复算论文核心结果。

用法：
    python evaluation/metrics.py
    python evaluation/metrics.py --dataset dataset --json out.json

设计约束（与论文口径一致）：
1. 统计单位是**独立任务**（n=20），不是 task-run。rep1/rep2/rep3 是同一批任务
   的重复运行，用于检验复现性，不能当 60 个独立样本做显著性检验。
2. 成功率主口径 = 任务在**全部重复**中都通过（pass_all_k）；同时报告
   逐次运行口径（per-run）以便对照。
3. 置信区间用 Wilson score interval（小样本比例），不对组间差异做显著性宣称。
4. Live 端到端成绩用 live_complete_ledger.csv：结果文件缺失但终端日志已打印的任务
   会被回收，未跑到的任务单列，不混同为「任务失败」。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

REPLICATES = ["rep1", "rep2", "rep3"]
ARM_ORDER = ["A", "B", "C", "Cprime", "D", "Dprime"]
ARM_LABEL = {
    "A": "A Baseline（不恢复）",
    "B": "B Fixed Retry（固定重试）",
    "C": "C Deterministic Verification（确定性校验）",
    "Cprime": "C′ LLM Self-check（消融：去掉外部验证器）",
    "D": "D Adaptive Recovery（按故障类型自适应）",
    "Dprime": "D′ Signal-only（消融：仅结构化信号，无策略）",
}


def wilson_interval(success: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval，适合小样本比例。"""
    if total == 0:
        return (0.0, 0.0)
    p = success / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_int(v, default=0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def to_float(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def success_table(rows: list[dict], replicates: list[str] | None = None) -> dict:
    """按 strategy × replicate 汇总，并给出 pass_all_k（任务级）与 per-run 两种口径。"""
    if replicates is None:
        replicates = sorted({r["replicate"] for r in rows})
    # (strategy, replicate) -> {task_id: success}
    by_cell: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for r in rows:
        by_cell[(r["strategy"], r["replicate"])][r["task_id"]] = to_int(r["success"])

    table = {}
    for arm in ARM_ORDER:
        cells = {rep: by_cell.get((arm, rep), {}) for rep in replicates}
        task_ids = sorted(set().union(*[set(c) for c in cells.values()])) if any(cells.values()) else []
        if not task_ids:
            continue
        # pass_all_k：所有重复均成功才算成功
        passed = [t for t in task_ids if all(cells[rep].get(t, 0) == 1 for rep in replicates if cells[rep])]
        k = len(passed)
        n = len(task_ids)
        lo, hi = wilson_interval(k, n)
        runs_total = sum(len(c) for c in cells.values())
        runs_success = sum(sum(c.values()) for c in cells.values())
        # 平均工具调用（任务级，跨重复取均值）
        calls = [to_float(r["tool_calls"]) for r in rows if r["strategy"] == arm]
        table[arm] = {
            "label": ARM_LABEL[arm],
            "pass_all_k": f"{k}/{n}",
            "pass_all_k_rate": round(k / n, 4) if n else None,
            "ci95_wilson": [round(lo, 4), round(hi, 4)],
            "per_run": f"{runs_success}/{runs_total}",
            "per_run_rate": round(runs_success / runs_total, 4) if runs_total else None,
            "mean_tool_calls": round(sum(calls) / len(calls), 2) if calls else None,
            "n_independent_tasks": n,
            "n_runs": runs_total,
        }
    return table


def diagnosis_table(rows: list[dict]) -> dict:
    """规则诊断 vs 注入 GT 的准确率，按故障类型拆分。"""
    per_fault: dict[str, dict] = defaultdict(lambda: {"evaluated": 0, "correct": 0})
    for r in rows:
        ft = (r.get("fault_type") or "unknown").strip() or "unknown"
        ev, co = to_int(r.get("diagnosis_evaluated")), to_int(r.get("diagnosis_correct"))
        per_fault[ft]["evaluated"] += ev
        per_fault[ft]["correct"] += co
    out = {}
    tot_ev = tot_co = 0
    for ft in sorted(per_fault):
        ev, co = per_fault[ft]["evaluated"], per_fault[ft]["correct"]
        tot_ev += ev
        tot_co += co
        out[ft] = {"evaluated": ev, "correct": co, "accuracy": round(co / ev, 4) if ev else None}
    return {"overall": {"evaluated": tot_ev, "correct": tot_co,
                        "accuracy": round(tot_co / tot_ev, 4) if tot_ev else None},
            "by_fault_type": out}


def live_ledger(rows: list[dict]) -> dict:
    """Live 端到端台账：把「结果文件缺失但终端日志已打印」与「根本没跑到」的任务分开记账。

    这是论文 v1.3 相对 v1.2 的关键修正：超时进程内已完成的任务不在结果文件里，
    若不回收就会低估 D/D′。end_to_end_success 以「未跑到」计为失败（端到端口径）。
    """
    by_arm: dict[str, dict] = defaultdict(lambda: {
        "end_to_end": 0, "total": 0, "from_results_file": 0,
        "recovered_from_log": 0, "not_reached": 0,
    })
    for r in rows:
        arm = r["strategy"]
        b = by_arm[arm]
        b["total"] += 1
        b["end_to_end"] += to_int(r.get("end_to_end_success"))
        ev = r.get("evidence", "")
        if ev == "results_file":
            b["from_results_file"] += 1
        elif ev == "terminal_log_recovered":
            b["recovered_from_log"] += 1
        elif ev == "missing_process_timed_out":
            b["not_reached"] += 1
    return {
        arm: {**v, "rate": round(v["end_to_end"] / v["total"], 4) if v["total"] else None}
        for arm, v in by_arm.items()
    }


def process_status(rows: list[dict]) -> dict:
    """进程退出状态（与任务成功率严格区分）。"""
    by_arm: dict[str, dict] = defaultdict(lambda: {"exit_0": 0, "exit_124": 0, "other": 0, "total": 0})
    for r in rows:
        arm = r["strategy"]
        code = (r.get("process_exit_code") or "").strip()
        by_arm[arm]["total"] += 1
        if code == "0":
            by_arm[arm]["exit_0"] += 1
        elif code == "124":
            by_arm[arm]["exit_124"] += 1
        else:
            by_arm[arm]["other"] += 1
    tot = {"exit_0": 0, "exit_124": 0, "other": 0, "total": 0}
    for v in by_arm.values():
        for k in tot:
            tot[k] += v[k]
    return {"overall": tot, "by_strategy": dict(by_arm),
            "note": "exit=0 表示进程正常结束，不代表任务成功；exit=124 为超时被终止。"}


def main() -> int:
    ap = argparse.ArgumentParser(description="从公开数据集复算论文核心结果")
    ap.add_argument("--dataset", default="dataset", help="dataset 目录")
    ap.add_argument("--json", default=None, help="把结果写到 JSON")
    args = ap.parse_args()

    ds = Path(args.dataset)
    mock = load_csv(ds / "mock_results.csv")
    live = load_csv(ds / "live_results.csv")
    proc = load_csv(ds / "live_process_status.csv")
    ledger = load_csv(ds / "live_complete_ledger.csv")
    ann = json.loads((ds / "annotation_summary.json").read_text(encoding="utf-8"))

    # 主表口径：注入故障 + 三次重复（rep1/rep2/rep3），与论文表 1 一致。
    # nofault（无故障对照）与 f05-consistent（单点补充实验）另行报告，不混入主表均值。
    mock_faulted = [
        r for r in mock
        if to_int(r.get("fault_injected")) == 1 and r.get("replicate") in REPLICATES
    ]
    mock_nofault = [
        r for r in mock
        if to_int(r.get("fault_injected")) == 0 and r.get("replicate") == "nofault"
    ]

    result = {
        "mock_success": success_table(mock_faulted),
        "mock_nofault_success": success_table(mock_nofault),
        "mock_diagnosis": diagnosis_table(mock_faulted),
        "live_process": process_status(proc),
        "live_arms_disk_only": success_table(live),
        "live_ledger_end_to_end": live_ledger(ledger),
        "localization_vs_consensus": ann["adjudication"]["localization_auto_vs_consensus"],
        "annotation_agreement": {
            "step_kappa": ann["step_agreement"]["cohens_kappa"],
            "root_cause_kappa": ann["root_cause_agreement"]["cohens_kappa"],
        },
        "fabrication": ann["fabrication"],
    }

    print("=" * 74)
    print("表 1 · Mock 六组对照（统计单位：独立任务 n=20；3 次重复仅检验复现性）")
    print("=" * 74)
    print(f"{'策略':<8}{'pass_all_k':>12}{'95% CI':>22}{'逐次运行':>12}{'平均调用':>10}")
    for arm, m in result["mock_success"].items():
        ci = f"[{m['ci95_wilson'][0]*100:.1f}, {m['ci95_wilson'][1]*100:.1f}]%"
        print(f"{arm:<8}{m['pass_all_k']:>12}{ci:>22}{m['per_run']:>12}{m['mean_tool_calls']:>10}")

    print()
    print("=" * 74)
    print("表 1b · 无故障对照（rate=0，检验策略在没有故障时的额外代价）")
    print("=" * 74)
    print(f"{'策略':<8}{'pass_all_k':>12}{'平均调用':>10}")
    for arm, m in result["mock_nofault_success"].items():
        print(f"{arm:<8}{m['pass_all_k']:>12}{m['mean_tool_calls']:>10}")

    print()
    print("=" * 74)
    print("表 2 · 规则诊断 vs 注入 GT（mock，按故障类型）")
    print("=" * 74)
    ov = result["mock_diagnosis"]["overall"]
    print(f"总体: {ov['correct']}/{ov['evaluated']} = {ov['accuracy']:.2%}")
    for ft, m in result["mock_diagnosis"]["by_fault_type"].items():
        acc = f"{m['accuracy']:.1%}" if m["accuracy"] is not None else "n/a"
        print(f"  {ft:<6}{m['correct']:>4}/{m['evaluated']:<5}{acc:>8}")

    print()
    print("=" * 74)
    print("表 3 · Live 进程级退出状态（≠ 任务成功率）")
    print("=" * 74)
    po = result["live_process"]["overall"]
    print(f"总进程 {po['total']} 次: exit=0 {po['exit_0']} 次, exit=124(超时) {po['exit_124']} 次, 其他 {po['other']} 次")
    for arm, v in sorted(result["live_process"]["by_strategy"].items()):
        print(f"  {arm:<8} 总 {v['total']:>2} | exit0 {v['exit_0']:>2} | exit124 {v['exit_124']:>2}")

    print()
    print("=" * 74)
    print("表 4 · 关键步骤定位：规则自动定位 vs 人工裁决共识")
    print("=" * 74)
    loc = result["localization_vs_consensus"]
    print(f"n={loc['n']}  Exact={loc['exact_step_match']:.0%}  WithinOne={loc['within_one_step']:.0%}  根因命中={loc['root_cause_match_via_auto_diagnosis']:.0%}")
    print(f"标注者一致性: 步骤 κ={result['annotation_agreement']['step_kappa']}  根因 κ={result['annotation_agreement']['root_cause_kappa']}")

    print()
    print("=" * 74)
    print("表 5 · Live 端到端台账（单模型 qwen125b，9 个任务位/策略，探索性）")
    print("=" * 74)
    print(f"{'策略':<8}{'端到端':>9}{'结果文件':>10}{'日志回收':>10}{'未跑到':>8}")
    for arm, m in result["live_ledger_end_to_end"].items():
        print(f"{arm:<8}{str(m['end_to_end'])+'/'+str(m['total']):>9}"
              f"{m['from_results_file']:>10}{m['recovered_from_log']:>10}{m['not_reached']:>8}")
    print("  注：未跑到 = 进程超时前未执行到该任务，端到端口径计为失败，不等同于「任务失败」")

    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n结果已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
