"""从 Week 5 轨迹生成关键失败步骤标注对照样本（Week 6）。

用途：为 annotation-guidelines-v1.md 的标注流程提供**可复核的候选**。
本脚本只做机械提取与事实陈述，不做研究结论：
- 从 traces.jsonl 提取每条轨迹的首个异常步骤与诊断预测；
- 结合 results_*.jsonl 的 GT 故障类型，生成候选标注文件；
- 标注者的判定（critical_failure_step 等）仍需人工复核填写，
  本脚本的 auto_* 字段明确标记为自动预测，不是人工 GT。

输出：../03-Experiment-Log/annotations/critical-step-candidates-v1.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent.parent  # 项目根目录
RUNS = ROOT / "03-Experiment-Log" / "runs" / "2026-12-08-week-05"
OUT = ROOT / "03-Experiment-Log" / "annotations" / "critical-step-candidates-v1.jsonl"

ERROR_MARKERS = ("ERROR:", "INVALID:", "CONFLICT", "truncated", "SAFE_TERMINATION")


def _is_anomalous(step: dict[str, Any]) -> bool:
    if step.get("type") != "tool_call":
        return False
    result = str(step.get("result", ""))
    if not result.strip():
        return True
    event = step.get("fault") or {}
    if isinstance(event, dict) and event.get("fault_type"):
        return True
    return any(m in result for m in ERROR_MARKERS)


def main() -> None:
    trace_path = RUNS / "traces.jsonl"
    if not trace_path.exists():
        print(f"轨迹文件不存在：{trace_path}")
        return

    # 读结果文件，建立 experiment_id -> (GT 故障类型, task_id, 策略) 映射。
    # 只处理 Week 5 结果对应的轨迹——traces.jsonl 是 Week 1–5 累积文件，
    # 直接全量提取会混入历史轨迹（Week 1 等），导致 GT 与 task_id 为空。
    gt_by_id: dict[str, str] = {}
    meta_by_id: dict[str, dict[str, str]] = {}
    for result_file in sorted(RUNS.glob("results_*.jsonl")):
        for line in result_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            events = rec.get("fault_events") or []
            if events:
                gt_by_id[rec["experiment_id"]] = events[0].get("ground_truth_fault", "")
            meta_by_id[rec["experiment_id"]] = {
                "task_id": rec.get("task_id", ""),
                "strategy": rec.get("strategy", ""),
            }

    candidates: list[dict[str, Any]] = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        trace = json.loads(line)
        if trace["experiment_id"] not in meta_by_id:
            continue  # 跳过非 Week 5 的历史轨迹
        steps = trace.get("steps", [])
        anomalous = [i for i, step in enumerate(steps) if _is_anomalous(step)]
        if not anomalous:
            continue
        first = anomalous[0]
        # 关键步骤候选：首个异常之后的第一个工具调用（是否错误处理异常需人工判定）
        followups = [
            i for i, step in enumerate(steps)
            if i > first and step.get("type") == "tool_call"
        ]
        diag = steps[first].get("diagnosis") or {}
        meta = meta_by_id[trace["experiment_id"]]
        candidates.append({
            "experiment_id": trace["experiment_id"],
            "task_id": meta["task_id"],
            "strategy": meta["strategy"] or trace.get("agent_strategy"),
            "gt_fault": gt_by_id.get(trace["experiment_id"], ""),
            "auto_first_anomalous_step": first,
            "auto_critical_candidate": followups[0] if followups else first,
            "auto_diagnosis": diag.get("fault_type"),
            "auto_diagnosis_source": diag.get("source"),
            "supporting_evidence": [
                str(steps[i].get("result", ""))[:120] for i in anomalous[:3]
            ],
            "human_critical_failure_step": None,  # 待人工填写
            "human_root_cause_category": None,
            "annotator": None,
            "confidence": None,
            "note": "auto_* 为机械提取的候选，非人工 GT；human_* 字段须按标注指南填写",
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for cand in candidates:
            f.write(json.dumps(cand, ensure_ascii=False) + "\n")
    print(f"已生成 {len(candidates)} 条标注候选：{OUT}")


if __name__ == "__main__":
    main()
