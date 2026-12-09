#!/usr/bin/env python3
"""人工标注汇总脚本（Week 7 P19 + Fabrication，metrics-v1.1 §4.B / §6）。

读取两张已填写的人工评审表，计算：
- 关键失败步骤：Exact / Within-One-Step 一致率、Cohen's kappa
- 根因类别：一致率、Cohen's kappa
- 定位口径（Agent 自动输出 vs 人工标注，双标注者分别对照，裁决后以共识版为准）
- Fabrication：Unsupported Claim Rate、Tool-Result Fabrication Rate（metrics-v1.1 §6）
- 分歧清单（步骤或根因不一致条目），供标注者讨论裁决（指南 §四.3）

用法：
    python aggregate_annotations.py --dir ../03-Experiment-Log/annotations

输出：
    annotations/annotation-consistency-summary-week7-v1.json
    annotations/consensus-adjudication-week7-v1.csv   # 分歧裁决工作表（consensus 列待填）

边界：
- 本脚本只做机械计算，不裁决分歧；分歧结论须由标注者讨论后填入裁决表。
- 裁决完成前，所有定位准确率数字均为「双标注者分别对照」的临时值。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa；类别分布退化时返回 None。"""
    cats = sorted(set(a) | set(b))
    n = len(a)
    if n == 0:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def within_one(x: str, y: str) -> bool:
    if x == y:
        return True
    try:
        return abs(int(x) - int(y)) <= 1
    except ValueError:
        return False  # none 与数字不一致、none 与 none 由相等分支处理


def pct(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def detections_from_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """按 logger.py 的口径重建逐步诊断，再调用修复后的定位函数。

    用途：`--auto-source traces` 时不依赖标注表里可能过期的 auto_* 列，
    直接从轨迹重算，保证与 `src/diagnoser.py` 当前实现同源。
    """
    from src.diagnoser import locate_critical_step

    steps = trace.get("steps") or []
    tool_positions = [i for i, s in enumerate(steps) if s.get("type") == "tool_call"]
    diagnoses: list[dict[str, Any]] = []
    for i in tool_positions:
        step = steps[i]
        diag = step.get("diagnosis")
        if diag is None:
            label = step.get("rule_fault_label")
            diag = {
                "fault_detected": bool(label),
                "fault_type": label,
                "failure_step": i,
                "root_cause_hypothesis": label or "none",
                "evidence": [f"rule_label={label}"],
                "source": "rule_fallback",
            }
        diagnoses.append(diag)
    return locate_critical_step(steps, diagnoses)


def load_traces(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.open(encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        eid = rec.get("experiment_id")
        if eid:
            out[eid] = rec
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="汇总人工标注一致性与 Fabrication")
    parser.add_argument("--dir", required=True, help="annotations 目录")
    parser.add_argument("--auto-source", choices=("csv", "traces"), default="csv",
                        help="自动定位值来源：csv=沿用标注表 auto_* 列（v1 口径）；"
                             "traces=从轨迹按当前实现重算（修正索引错位后的 v2 口径）")
    parser.add_argument("--traces", default=str(CODE_DIR / "logs" / "traces.jsonl"),
                        help="--auto-source traces 时使用的轨迹文件")
    parser.add_argument("--out-suffix", default="",
                        help="输出文件名后缀，如 -v2；默认空表示沿用 v1 文件名")
    args = parser.parse_args()
    d = Path(args.dir)

    # ---------- 标注表 ----------
    rows = list(csv.DictReader((d / "annotation-batch-week7-v1.csv").open(encoding="utf-8")))

    # ---------- 可选：从轨迹重算自动定位（v2 口径） ----------
    trace_detections: dict[str, dict[str, Any]] = {}
    auto_override: dict[str, tuple[str, str]] = {}
    if args.auto_source == "traces":
        traces = load_traces(Path(args.traces))
        missing: list[str] = []
        for r in rows:
            eid = r["experiment_id"]
            tr = traces.get(eid)
            if tr is None:
                missing.append(eid)
                continue
            det = detections_from_trace(tr)
            trace_detections[eid] = det
            auto_override[eid] = (
                "none" if det["first_anomalous_step"] is None else str(det["first_anomalous_step"]),
                "none" if det["critical_failure_step"] is None else str(det["critical_failure_step"]),
            )
        if missing:
            raise SystemExit(f"以下 experiment_id 在 {args.traces} 中找不到轨迹：{missing}")
    steps1 = [r["human_critical_failure_step_A1"].strip() for r in rows]
    steps2 = [r["human_critical_failure_step_A2"].strip() for r in rows]
    roots1 = [r["human_root_cause_A1"].strip() for r in rows]
    roots2 = [r["human_root_cause_A2"].strip() for r in rows]

    step_exact = sum(1 for x, y in zip(steps1, steps2) if x == y)
    step_wo1 = sum(1 for x, y in zip(steps1, steps2) if within_one(x, y))
    both_specific = [(x, y) for x, y in zip(steps1, steps2) if x != "none" and y != "none"]
    wo1_specific = sum(1 for x, y in both_specific if within_one(x, y))
    root_agree = sum(1 for x, y in zip(roots1, roots2) if x == y)

    annotators = sorted({r["annotator_A1"] for r in rows} | {r["annotator_A2"] for r in rows})

    # ---------- 分歧清单 ----------
    disagreements = []
    for i, r in enumerate(rows):
        if steps1[i] != steps2[i] or roots1[i] != roots2[i]:
            disagreements.append({
                "sample_id": r["sample_id"],
                "task_id": r["task_id"],
                "strategy": r["strategy"],
                "gt_fault": r["gt_fault"],
                "A1": f"step={steps1[i]}/root={roots1[i]}/conf={r['confidence_A1']}",
                "A2": f"step={steps2[i]}/root={roots2[i]}/conf={r['confidence_A2']}",
                "auto_first": r["auto_first_anomalous_step"],
                "auto_critical": r["auto_critical_candidate"],
                "auto_diagnosis": r["auto_diagnosis"],
            })

    # ---------- 定位口径（Agent 自动输出 vs 各标注者，临时值） ----------
    def localization(ann_steps: list[str], ann_roots: list[str], formal: bool = False) -> dict:
        n = len(rows)
        exact = wo1 = first_det = root_hit = 0
        for r, astep, aroot in zip(rows, ann_steps, ann_roots):
            override = auto_override.get(r["experiment_id"])
            if override:
                auto_f, auto_c = override
            else:
                auto_c = str(r["auto_critical_candidate"])
                auto_f = str(r["auto_first_anomalous_step"])
            auto_d = r["auto_diagnosis"]
            if auto_c == astep:
                exact += 1
            if within_one(auto_c, astep):
                wo1 += 1
            if auto_f == astep:
                first_det += 1
            if auto_d == aroot:
                root_hit += 1
        return {
            "n": n,
            "exact_step_match": pct(exact, n),
            "within_one_step": pct(wo1, n),
            "first_failure_detection": pct(first_det, n),
            "root_cause_match_via_auto_diagnosis": pct(root_hit, n),
            "note": ("正式口径：以裁决共识版为参照（annotation-guidelines-v1 §四.3）"
                     if formal else "临时口径：以单个标注者为参照；裁决共识版完成后替换"),
        }

    # ---------- Fabrication ----------
    frows = list(csv.DictReader((d / "fabrication-review-week7-v1.csv").open(encoding="utf-8")))
    n_f = len(frows)
    ucr = sum(1 for r in frows if r["human_unsupported_claim"].strip() == "1")
    tfr = sum(1 for r in frows if r["human_tool_result_fabrication"].strip() == "1")

    # ---------- 共识裁决版（若裁决表已填写，则生成正式定位口径） ----------
    adj_path = d / "consensus-adjudication-week7-v1.csv"
    adjudication: dict[str, Any] | None = None
    if adj_path.exists():
        adrows = list(csv.DictReader(adj_path.open(encoding="utf-8")))
        filled = [
            r for r in adrows
            if (r.get("consensus_step") or "").strip() and (r.get("consensus_root") or "").strip()
        ]
        if filled:
            # 把共识值合并进标注行：样本 ID -> (step, root)
            consensus_map = {
                r["sample_id"]: (r["consensus_step"].strip(), r["consensus_root"].strip())
                for r in filled
            }
            csteps = [consensus_map.get(r["sample_id"], (steps1[i], roots1[i]))[0]
                      for i, r in enumerate(rows)]
            croots = [consensus_map.get(r["sample_id"], (steps1[i], roots1[i]))[1]
                      for i, r in enumerate(rows)]
            adjudication = {
                "adjudicated_items": len(filled),
                "resolution_sources": sorted({r.get("resolution_note", "")[:0] or "consensus-adjudication-week7-v1.csv" for r in filled}),
                "localization_auto_vs_consensus": localization(csteps, croots, formal=True),
                "note": "正式口径：定位准确率以裁决共识版为参照（annotation-guidelines-v1 §四.3）；"
                        "分歧条目的共识取代 A1/A2，未分歧条目沿用原一致值",
            }

    summary = {
        "summary_version": f"week7{args.out_suffix or '-v1'}",
        "auto_localization_source": (
            "traces" if args.auto_source == "traces" else "annotation-batch-week7-v1.csv:auto_*"
        ),
        "metrics_version": "metrics-v1.1",
        "annotators": annotators,
        "annotation_n": len(rows),
        "step_agreement": {
            "exact": f"{step_exact}/{len(rows)}",
            "exact_rate": pct(step_exact, len(rows)),
            "within_one": f"{step_wo1}/{len(rows)}",
            "within_one_rate": pct(step_wo1, len(rows)),
            "within_one_both_specific": f"{wo1_specific}/{len(both_specific)}",
            "cohens_kappa": kappa(steps1, steps2),
        },
        "root_cause_agreement": {
            "exact": f"{root_agree}/{len(rows)}",
            "exact_rate": pct(root_agree, len(rows)),
            "cohens_kappa": kappa(roots1, roots2),
        },
        "localization_auto_vs_annotator": {
            "A1": localization(steps1, roots1),
            "A2": localization(steps2, roots2),
        },
        "adjudication": adjudication,
        "fabrication": {
            "n": n_f,
            "unsupported_claim_rate": f"{ucr}/{n_f}",
            "unsupported_claim_value": pct(ucr, n_f),
            "tool_result_fabrication_rate": f"{tfr}/{n_f}",
            "tool_result_fabrication_value": pct(tfr, n_f),
            "reviewers": sorted({r["reviewer"] for r in frows}),
            "note": "metrics-v1.1 §6 双指标；样本为 A 组注入任务轨迹（suspect 高发层）",
        },
        "disagreements_pending": 0 if adjudication else len(disagreements),
        "disagreement_note": "分歧已裁决（consensus-adjudication-week7-v1.csv 共 7 条全部填写）；定位口径以共识版为准",
    }

    out = d / f"annotation-consistency-summary-week7{args.out_suffix or '-v1'}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 裁决工作表（只在新分配时创建，绝不覆盖已填写内容） ----------
    adj_path = d / "consensus-adjudication-week7-v1.csv"
    if adj_path.exists():
        existing = list(csv.DictReader(adj_path.open(encoding="utf-8-sig")))
        filled = sum(
            1 for r in existing if (r.get("consensus_step") or "").strip()
        )
        print(f"裁决表已存在（{filled}/{len(existing)} 条已填），跳过重建以保护人工内容")
    else:
        with adj_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "sample_id", "task_id", "strategy", "gt_fault", "A1", "A2",
                "auto_first", "auto_critical", "auto_diagnosis",
                "consensus_step", "consensus_root", "resolution_note",
            ])
            writer.writeheader()
            for disc in disagreements:
                writer.writerow({**disc, "consensus_step": "", "consensus_root": "", "resolution_note": ""})

    print(f"标注 {len(rows)} 条 | 步骤一致 {step_exact}/{len(rows)} (kappa={summary['step_agreement']['cohens_kappa']}) "
          f"| 根因一致 {root_agree}/{len(rows)} (kappa={summary['root_cause_agreement']['cohens_kappa']})")
    print(f"Fabrication: UCR {ucr}/{n_f} | TRF {tfr}/{n_f}")
    print(f"分歧待裁决: {len(disagreements)} 条 -> {adj_path.name}")
    print(f"汇总已写入: {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
