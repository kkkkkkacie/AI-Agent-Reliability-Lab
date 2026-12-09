"""Week 5 诊断模块测试：结构化输出、证据模式、GT 分离、关键步骤定位。"""

from __future__ import annotations

import json

from src.diagnoser import Diagnosis, diagnose_step, locate_critical_step
from src.faults import FaultInjectionConfig, FaultInjector, apply_fault, execute_with_faults


def test_diagnosis_structured_output() -> None:
    diag = diagnose_step("ERROR: TIMEOUT (F01)", 2, evidence_mode="natural")
    data = diag.to_dict()
    for key in ("fault_detected", "fault_type", "failure_step", "root_cause_hypothesis",
                "evidence", "recommended_action", "confidence", "evidence_mode", "source"):
        assert key in data
    assert diag.fault_detected is True
    assert diag.fault_type == "F01"
    assert diag.failure_step == 2
    assert diag.recommended_action == "bounded_backoff_retry"
    assert diag.confidence is None
    assert diag.source == "rule"


def test_empty_result_cannot_be_split_by_rule() -> None:
    """规则诊断对空结果只能给合并类 F03，不得伪装成 F03a/F03b。"""
    diag = diagnose_step("", 0, evidence_mode="natural")
    assert diag.fault_type == "F03"


def test_structured_mode_can_use_context_hint() -> None:
    """结构化模式用外部可验证信号细分空结果（EQ1），hint 不等于 GT。"""
    diag = diagnose_step(
        "", 0, evidence_mode="structured",
        structured_signal={"context_hint": "legitimate_empty_query", "tool_status": "ok"},
    )
    assert diag.fault_type == "F03a"
    assert any("context_hint" in e for e in diag.evidence)
    diag_b = diagnose_step(
        "", 0, evidence_mode="structured",
        structured_signal={"context_hint": "abnormal_missing_data"},
    )
    assert diag_b.fault_type == "F03b"


def test_evidence_mode_validation() -> None:
    try:
        diagnose_step("x", 0, evidence_mode="bogus")
    except ValueError:
        return
    raise AssertionError("非法 evidence_mode 应抛 ValueError")


def test_llm_diagnosis_parsing() -> None:
    payload = {
        "fault_detected": True,
        "fault_type": "F01_TIMEOUT",
        "failure_step": 3,
        "root_cause_hypothesis": "tool_timeout",
        "evidence": ["tool_status=timeout"],
        "recommended_action": "backoff_retry",
        "confidence": 0.86,
    }
    diag = diagnose_step("ERROR: TIMEOUT", 3, llm_text=json.dumps(payload))
    assert diag.source == "llm"
    assert diag.fault_type == "F01"
    # 即使 LLM 给了 confidence，也不当作校准概率
    assert diag.confidence is None


def test_llm_parsing_preserves_f03a_f03b_suffix() -> None:
    """Week 6 回归：F03a/F03b 不得因 upper()+截断被误变为 F03。"""
    payload = {"fault_detected": True, "fault_type": "F03b"}
    diag = diagnose_step("", 0, llm_text=json.dumps(payload))
    assert diag.fault_type == "F03b"
    diag_a = diagnose_step("", 0, llm_text=json.dumps({"fault_type": "F03a"}))
    assert diag_a.fault_type == "F03a"
    # 大写写法也应规范化到细分类型
    diag_upper = diagnose_step("", 0, llm_text=json.dumps({"fault_type": "F03A"}))
    assert diag_upper.fault_type == "F03a"


def test_llm_parsing_handles_markdown_and_trailing_text() -> None:
    """Week 6 回归：LLM 常在 JSON 外包代码块或加说明，不能误判为 unknown。"""
    payload = {"fault_detected": True, "fault_type": "F03b", "evidence": ["x"]}
    body = json.dumps(payload, ensure_ascii=False)
    for wrapped in (
        f"```json\n{body}\n```",
        body + "\n\n以上为诊断结果。",
        f"诊断如下：{body}",
    ):
        diag = diagnose_step("", 0, llm_text=wrapped)
        assert diag.fault_type == "F03b", f"解析失败：{wrapped[:40]}"


def test_llm_parsing_salvages_truncated_json() -> None:
    """Week 6 回归：max_tokens 截断的 JSON 仍能提取已输出的 fault_type。"""
    truncated = '{"fault_detected":true,"fault_type":"F03b","failure_step":1,"evidence":["tool_stat'
    diag = diagnose_step("", 1, llm_text=truncated)
    assert diag.fault_type == "F03b"


def test_llm_diagnosis_invalid_json_degrades() -> None:
    diag = diagnose_step("x", 1, llm_text="not json")
    assert diag.fault_type is None
    assert diag.source == "llm"
    assert diag.recommended_action == "report_uncertainty"


def test_locate_critical_step() -> None:
    steps = [{"type": "tool_call"}, {"type": "tool_call"}, {"type": "tool_call"}]
    diags = [
        Diagnosis(True, None, 0, "none", source="rule_fallback"),
        Diagnosis(True, "F03", 1, "F03", source="rule"),
        Diagnosis(True, None, 2, "none", source="rule_fallback"),
    ]
    result = locate_critical_step(steps, diags)
    assert result["first_anomalous_step"] == 0
    assert result["critical_failure_step"] == 0
    assert result["root_cause_category"] is None  # 首个异常没有明确类型
    assert "不等于 GT" in result["note"]


def test_locate_critical_step_uses_record_index() -> None:
    """编号必须是 trace 记录下标，而不是压缩后的 tool_call 序号。

    回归用例（2026-12-09）：旧实现用 enumerate(zip(steps, diagnoses))，
    而 diagnoses 只覆盖 tool_call 步，导致首个 tool_call（记录下标 1）
    被报成 0。上一条用例的三个 step 全是 tool_call，压缩列表与原列表等长，
    因此覆盖不到这个错位——必须用 llm_response 与 tool_call 交替的形状。
    """
    steps = [
        {"type": "llm_response"},   # 0 提出调用
        {"type": "tool_call"},      # 1 注入故障，被诊断出异常
        {"type": "llm_response"},   # 2 复述错误
        {"type": "tool_call"},      # 3 重试，再次异常
        {"type": "llm_response"},   # 4 终答
    ]
    diags = [
        Diagnosis(True, "F01", 1, "F01", source="rule"),
        Diagnosis(True, "F01", 3, "F01", source="rule"),
    ]
    result = locate_critical_step(steps, diags)
    assert result["first_anomalous_step"] == 1
    assert result["critical_failure_step"] == 1
    assert result["downstream_failure_steps"] == [3]
    assert result["root_cause_category"] == "F01"


def test_locate_critical_step_anchors_by_failure_step() -> None:
    """诊断自带 failure_step 时以它为准，不依赖调用方传入的顺序。"""
    steps = [
        {"type": "llm_response"},
        {"type": "tool_call"},
        {"type": "tool_call"},
    ]
    # 故意乱序传入
    diags = [
        Diagnosis(False, None, 2, "none", source="rule_fallback"),
        Diagnosis(True, "F04", 1, "F04", source="rule"),
    ]
    result = locate_critical_step(steps, diags)
    assert result["first_anomalous_step"] == 1
    assert result["downstream_failure_steps"] == []


def test_locate_critical_step_no_anomaly() -> None:
    steps = [{"type": "llm_response"}, {"type": "tool_call"}, {"type": "llm_response"}]
    diags = [Diagnosis(False, None, 1, "none", source="rule_fallback")]
    result = locate_critical_step(steps, diags)
    assert result["first_anomalous_step"] is None
    assert result["critical_failure_step"] is None
    assert result["downstream_failure_steps"] == []
    assert result["root_cause_category"] is None


def test_gt_not_exposed_to_agent_text() -> None:
    """F03a 与 F03b 的 Agent 可见文本一致，GT 分离在 event 中。"""
    inj_a = FaultInjector(FaultInjectionConfig(enabled=True, fault_types=("F03a",), rate=1.0))
    inj_b = FaultInjector(FaultInjectionConfig(enabled=True, fault_types=("F03b",), rate=1.0))
    ra, ea = execute_with_faults("search_data", {}, inj_a, "T08", 0)
    rb, eb = execute_with_faults("search_data", {}, inj_b, "T03", 0)
    assert ra == rb == ""
    assert ea is not None and eb is not None
    assert ea.ground_truth_fault != eb.ground_truth_fault
