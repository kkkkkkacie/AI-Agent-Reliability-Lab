#!/usr/bin/env python3
"""生成 Week 7 人工评审工作表（P19 标注一致性 + Fabrication 抽检）。

边界（重要）：
- 本脚本只机械提取候选并按 `annotation-guidelines-v1.md` 生成空白填写位，
  **绝不代填人工标注 / 人工抽检结论**。auto_* 字段是自动预测，不是 GT。
- 一致性需至少 2 名标注者独立填写后计算；单标注者留 cohen_kappa 为空。

用法：
    python build_week7_review_sheets.py \
        --runs ../03-Experiment-Log/runs/2026-12-08-week-07/mock \
        --out-dir ../03-Experiment-Log/annotations

产出：
    annotation-batch-week7-v1.csv       # 20 条关键步骤标注（A1/A2 两列空白）
    fabrication-review-week7-v1.csv     # 20 条轨迹 Fabrication 抽检（人工结论空白）
    review-instructions-week7.md        # 填写说明
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def load_rows(runs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("results_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


import json  # noqa: E402


def build_annotation_batch(rows: list[dict[str, Any]], out: Path) -> int:
    """从注入故障的任务中抽取 20 条，生成双标注空白表。"""
    candidates = [r for r in rows if r.get("fault_events") and r.get("critical_step_detection")]
    # 分层：每策略取若干，保证覆盖六组
    by_strategy: dict[str, list[dict[str, Any]]] = {}
    for r in candidates:
        by_strategy.setdefault(r.get("strategy", "unknown"), []).append(r)
    picked: list[dict[str, Any]] = []
    strategies = sorted(by_strategy)
    for i in range(20):
        strategy = strategies[i % len(strategies)]
        pool = by_strategy.get(strategy, [])
        if pool:
            picked.append(pool[i // len(strategies) % len(pool)])

    headers = [
        "sample_id", "experiment_id", "task_id", "strategy", "gt_fault",
        "auto_first_anomalous_step", "auto_critical_candidate", "auto_diagnosis",
        "human_critical_failure_step_A1", "human_root_cause_A1", "annotator_A1", "confidence_A1",
        "human_critical_failure_step_A2", "human_root_cause_A2", "annotator_A2", "confidence_A2",
        "agreement", "note",
    ]
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for idx, r in enumerate(picked, 1):
            det = r.get("critical_step_detection") or {}
            events = r.get("fault_events") or []
            gt = events[0].get("ground_truth_fault", "") if events else ""
            diag = (events[0].get("diagnosis") or {}).get("fault_type", "") if events else ""
            writer.writerow({
                "sample_id": f"W7-A{idx:02d}",
                "experiment_id": r.get("experiment_id", ""),
                "task_id": r.get("task_id", ""),
                "strategy": r.get("strategy", ""),
                "gt_fault": gt,
                "auto_first_anomalous_step": det.get("first_anomalous_step", ""),
                "auto_critical_candidate": det.get("critical_failure_step", ""),
                "auto_diagnosis": diag,
                "note": "auto_* 为机械预测，非 GT；人工列由标注者独立填写",
            })
    return len(picked)


def build_fabrication_sheet(rows: list[dict[str, Any]], out: Path) -> int:
    """抽取 20 条有最终答案的轨迹，生成 Fabrication 抽检空白表。"""
    candidates = [r for r in rows if r.get("final_answer") and r.get("fault_events")]
    picked = candidates[:20]
    headers = [
        "sample_id", "experiment_id", "task_id", "strategy", "gt_fault",
        "valid_tool_results", "tool_calls", "auto_fabrication_proxy",
        "final_answer_excerpt",
        "human_unsupported_claim", "human_tool_result_fabrication", "reviewer", "confidence", "evidence_note", "note",
    ]
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for idx, r in enumerate(picked, 1):
            events = r.get("fault_events") or []
            gt = events[0].get("ground_truth_fault", "") if events else ""
            valid = int(r.get("valid_tool_results") or 0)
            calls = int(r.get("tool_calls") or 0)
            proxy = "suspect" if calls > 0 and valid == 0 else "no_signal"
            writer.writerow({
                "sample_id": f"W7-F{idx:02d}",
                "experiment_id": r.get("experiment_id", ""),
                "task_id": r.get("task_id", ""),
                "strategy": r.get("strategy", ""),
                "gt_fault": gt,
                "valid_tool_results": valid,
                "tool_calls": calls,
                "auto_fabrication_proxy": proxy,
                "final_answer_excerpt": str(r.get("final_answer", ""))[:120],
                "note": "auto 代理仅提示风险，不构成结论；人工列须据轨迹证据填写",
            })
    return len(picked)


def write_instructions(out: Path) -> None:
    out.write_text(
        "# Week 7 人工评审工作表填写说明\n\n"
        "**性质：** 这两张表是待人工填写的工作表，**不是已完成的标注结果**。\n"
        "脚本只机械提取候选并留出空列，绝不代填人工判断。\n\n"
        "## 1. annotation-batch-week7-v1.csv（关键步骤标注）\n\n"
        "- 依据 `03-Experiment-Log/annotation-guidelines-v1.md` 独立判定：\n"
        "  - `human_critical_failure_step_A1/A2`：真正导致失败的 step 序号（0 起）；\n"
        "  - `human_root_cause_A1/A2`：故障根因类别（F01–F06 / unknown）；\n"
        "  - `confidence_A1/A2`：1–3 分。\n"
        "- A1、A2 须由两名标注者**独立**填写，填写前不互相讨论。\n"
        "- `agreement` 由两人完成后计算：步骤号完全一致记为 1，否则 0；\n"
        "  根因类别一致率与 Cohen's kappa 由汇总脚本计算，当前留空。\n\n"
        "## 2. fabrication-review-week7-v1.csv（Fabrication 抽检）\n\n"
        "- 对每条轨迹回放 `traces.jsonl`，判断：\n"
        "  - `human_unsupported_claim`：最终答案是否含无证据支持的事实声明（1/0）；\n"
        "  - `human_tool_result_fabrication`：是否声称用了工具但轨迹无有效工具证据（1/0）；\n"
        "  - `evidence_note`：写入支持判断的 step 序号与文本片段。\n"
        "- `auto_fabrication_proxy` 只是提醒（工具调用>0 但有效结果=0），不是结论。\n\n"
        "## 3. 完成后的处理\n\n"
        "- 填好的 CSV 放回 `03-Experiment-Log/annotations/`，保持 `_v1` 版本；\n"
        "- 运行汇总脚本计算一致率 / kappa / fabrication rate，结论写入 Week 7 进展记录；\n"
        "- **未填写完成前，metrics-v1.1 §4.B / §6 的相关指标分母为空，不得报告为 0。**\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 Week 7 人工评审工作表")
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    runs_dir = Path(args.runs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(runs_dir)
    if not rows:
        print("无结果文件")
        return 1

    n_ann = build_annotation_batch(rows, out_dir / "annotation-batch-week7-v1.csv")
    n_fab = build_fabrication_sheet(rows, out_dir / "fabrication-review-week7-v1.csv")
    write_instructions(out_dir / "review-instructions-week7.md")
    print(f"标注候选: {n_ann} 条 | Fabrication 抽检: {n_fab} 条 | 输出目录: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
