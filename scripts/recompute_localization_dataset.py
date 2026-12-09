#!/usr/bin/env python3
"""按修复后的定位函数重算公开数据集的两列（离线，不重跑实验）。

背景（见 ERRATA.md / 2026-12-09）
--------------------------------
`src/diagnoser.py:locate_critical_step` 旧实现在压缩后的诊断列表上 enumerate，
输出的编号是「tool_call 序号」而非 trace 记录下标，与人工标注口径错一位。
因此 `dataset/mock_results.csv` 的 `first_anomalous_step` / `critical_failure_step`
两列在全部有故障运行上塌缩为 0。

本脚本从既有 trace 重算这两列，只改这两列，其余列逐字节保持原样。

用法：
    python scripts/recompute_localization_dataset.py --dry-run
    python scripts/recompute_localization_dataset.py --write

校验：
- 覆盖率：每条有故障的记录都必须能找到轨迹，否则整批中止（不静默跳过）。
- 只改两列：写出后比较其余列的哈希。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.diagnoser import locate_critical_step  # noqa: E402

TARGET_COLS = ("first_anomalous_step", "critical_failure_step")


def detections_from_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """与 src/logger.py 相同口径重建诊断，再交给修复后的定位函数。"""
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


def load_traces(paths: list[Path]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        for line in path.open(encoding="utf-8", errors="ignore"):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            eid = rec.get("experiment_id")
            if not eid:
                continue
            if eid not in out or len(rec.get("steps") or []) > len(out[eid].get("steps") or []):
                out[eid] = rec
    return out


def fingerprint(rows: list[dict], cols: list[str]) -> str:
    payload = [[r.get(c, "") for c in cols] for r in rows]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description="重算数据集两列（离线）")
    ap.add_argument("--dataset", default=str(CODE_DIR / "dataset" / "mock_results.csv"))
    ap.add_argument("--traces", nargs="*", default=None, help="轨迹文件；默认 logs/traces.jsonl 与各周 runs")
    ap.add_argument("--write", action="store_true", help="写回数据集；默认只做 dry-run")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    trace_paths = [Path(p) for p in args.traces] if args.traces else [
        CODE_DIR / "logs" / "traces.jsonl",
        *sorted((CODE_DIR.parent / "课题一-基于执行监控与自我修正机制的LLM-Agent可靠性提升研究"
                 / "03-Experiment-Log" / "runs").glob("*/traces.jsonl")),
    ]
    traces = load_traces(trace_paths)

    with dataset.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    missing_cols = [c for c in TARGET_COLS if c not in fieldnames]
    if missing_cols:
        raise SystemExit(f"数据集缺少列：{missing_cols}")

    missing_traces: list[str] = []
    changed: list[tuple[str, str, str, str, str]] = []   # record_id, col, old, new, fault_type
    new_rows: list[dict] = []

    for r in rows:
        rec = dict(r)
        rid = r.get("record_id", "")
        tr = traces.get(rid)
        if tr is None:
            missing_traces.append(rid)
            new_rows.append(rec)
            continue
        det = detections_from_trace(tr)
        for col in TARGET_COLS:
            val = det[col]
            new_val = "" if val is None else str(val)
            if (r.get(col, "") or "") != new_val:
                changed.append((rid, col, r.get(col, ""), new_val, r.get("fault_type", "")))
            rec[col] = new_val
        new_rows.append(rec)

    other_cols = [c for c in fieldnames if c not in TARGET_COLS]
    others_unchanged = fingerprint(rows, other_cols) == fingerprint(new_rows, other_cols)

    print(f"数据集 {dataset.name}：{len(rows)} 行｜轨迹匹配 {len(rows) - len(missing_traces)}｜缺轨迹 {len(missing_traces)}")
    if missing_traces:
        print(f"  缺轨迹示例：{missing_traces[:5]}")
    print(f"改动单元格 {len(changed)} 个｜其余列哈希不变：{others_unchanged}")

    old_vals = sorted({(r.get(c) or "") for r in rows for c in TARGET_COLS})
    new_vals = sorted({(r.get(c) or "") for r in new_rows for c in TARGET_COLS})
    print(f"取值集合：{old_vals} -> {new_vals}")

    if missing_traces:
        raise SystemExit("存在无法匹配的记录，已中止（不静默跳过）。")
    if not others_unchanged:
        raise SystemExit("非目标列发生变化，已中止。")

    if args.write:
        with dataset.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(new_rows)
        print(f"已写回：{dataset}")
    else:
        for rid, col, old, new, ft in changed[:8]:
            print(f"  {rid} {col}: {old or '(空)'} -> {new or '(空)'} [{ft}]")
        print("dry-run，未写回。加 --write 生效。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
