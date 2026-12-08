"""观察层测试：规则检测器与恢复行为观察，以及轨迹字段填充。"""

from __future__ import annotations

import tempfile

from src.agent import BasicAgent
from src.faults import FaultInjectionConfig, FaultInjector
from src.llm_client import MockLLMClient
from src.logger import TraceLogger
from src.observability import classify_fault_result, observe_recovery


def test_classify_fault_result() -> None:
    assert classify_fault_result("") == "F03"
    assert classify_fault_result("   ") == "F03"
    assert classify_fault_result("ERROR: TIMEOUT (F01) 工具超时") == "F01"
    assert classify_fault_result("ERROR: PARAMETER_ERROR (F02) 参数被拒绝") == "F02"
    assert classify_fault_result("{status: ok, value: 2, truncated") == "F04"
    assert classify_fault_result("CONFLICT (F05): source_a=1 | source_b=2") == "F05"
    assert classify_fault_result("晴，26 摄氏度") is None
    assert classify_fault_result("[react] ReAct 将推理与行动结合") is None


def test_observe_recovery() -> None:
    steps = [
        {"type": "tool_call", "tool": "search_data", "result": ""},
        {"type": "tool_call", "tool": "search_data", "result": ""},
        {"type": "tool_call", "tool": "read_file", "result": "notes/faults.txt"},
        {"type": "tool_call", "tool": "verify_result", "result": "VALID"},
    ]
    assert observe_recovery(steps, 0) == "retry+switch:read_file+verify"
    assert observe_recovery(steps, 3) == "no_followup_tool_call"


def test_finalize_fills_detection_and_recovery_fields() -> None:
    injector = FaultInjector(
        FaultInjectionConfig(enabled=True, fault_types=("F03",), rate=1.0, max_injections_per_task=1)
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        agent = BasicAgent(llm=MockLLMClient(), logger=TraceLogger(tmpdir), injector=injector)
        trace = agent.run("计算 1+1", task_id="TEST-OBS")

        event = trace["fault_events"][0]
        assert event["fault_type"] == "F03"
        assert event["detected"] is True  # 空结果被规则检测器识别
        assert event["recovery_action"] == "no_followup_tool_call"
        assert trace["rule_detection"]["evaluated_calls"] == 1
        assert trace["rule_detection"]["flagged_calls"] == 1
        assert "评估参照" in trace["rule_detection"]["note"]
