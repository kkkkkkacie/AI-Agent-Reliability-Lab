"""Week 4 四组策略测试：策略差异可观测，实验条件保持一致。"""

from __future__ import annotations

import tempfile

from src.faults import FaultInjectionConfig, FaultInjector
from src.llm_client import MockLLMClient
from src.logger import TraceLogger
from src.strategies import STRATEGIES, STRATEGIES_V11, StrategyAgent


def _run(
    strategy: str,
    fault: str | None = None,
    max_retries: int = 2,
    max_injections: int | None = 1,
) -> dict:
    injector = (
        FaultInjector(FaultInjectionConfig(
            enabled=True,
            fault_types=(fault,),
            rate=1.0,
            seed=42,
            max_injections_per_task=max_injections,
        ))
        if fault
        else None
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        agent = StrategyAgent(
            llm=MockLLMClient(),
            logger=TraceLogger(tmpdir),
            strategy=strategy,
            injector=injector,
            max_retries=max_retries,
        )
        return agent.run("计算 2+3", task_id="T-TEST", preferred_fault=fault)


def test_all_four_strategies_registered() -> None:
    assert STRATEGIES == ("A", "B", "C", "D")  # 历史四组不变
    assert STRATEGIES_V11 == ("A", "B", "C", "Cprime", "D", "Dprime")  # v1.1 六组


def test_group_a_has_no_recovery() -> None:
    trace = _run("A", fault="F03")
    assert trace["tool_calls"] == 1
    assert trace["strategy_actions"] == []


def test_group_b_fixed_retry() -> None:
    trace = _run("B", fault="F03", max_retries=2, max_injections=None)
    assert trace["tool_calls"] == 3  # 首次 + 2 次固定重试
    actions = [a["action"] for a in trace["strategy_actions"]]
    assert actions == ["fixed_retry", "fixed_retry"]
    assert all(a["tool"] == "calculate" for a in trace["strategy_actions"])


def test_group_c_verifies_and_retries() -> None:
    trace = _run("C", fault="F03")
    actions = [a["action"] for a in trace["strategy_actions"]]
    assert actions == ["verify", "retry_after_invalid", "verify_after_retry"]
    assert trace["tool_calls"] == 4


def test_group_d_adapts_to_fault_type() -> None:
    timeout = _run("D", fault="F01")
    assert [a["action"] for a in timeout["strategy_actions"]] == ["retry_after_timeout"]

    param = _run("D", fault="F02")
    assert [a["action"] for a in param["strategy_actions"]] == ["fix_arguments"]

    empty = _run("D", fault="F03")
    assert [a["action"] for a in empty["strategy_actions"]] == ["switch_key_or_tool"]

    # Week 6（P14）：F05 改为真正的多来源交叉核验（query_api + read_file +
    # cross_check_sources）。模拟来源不一致 → CONFLICT_UNRESOLVED → 安全终止。
    conflict = _run("D", fault="F05")
    actions = [a["action"] for a in conflict["strategy_actions"]]
    assert actions[0] == "independent_cross_check"
    assert actions[-1] == "safe_termination"
    assert conflict["strategy_actions"][0]["outcome"].startswith("CONFLICT_UNRESOLVED")


def test_group_d_terminates_safely_under_sustained_faults() -> None:
    sustained = _run("D", fault="F01", max_injections=None)
    actions = [a["action"] for a in sustained["strategy_actions"]]
    assert actions[-1] == "safe_termination"
    assert "switch_tool" in actions


def test_same_conditions_across_groups() -> None:
    traces = [_run(s, fault="F03") for s in STRATEGIES]
    for trace in traces:
        assert trace["task_set_version"] or trace["task_set_version"] is None
        assert trace["fault_injected"] == 1
        assert trace["strategy_config"]["max_retries"] == 2
        assert trace["strategy_config"]["max_steps"] == 8
        assert trace["fault_events"][0]["detected"] is True


# ---------- Amendment v1.1：C′/D′ 消融组 + 诊断分层 ----------

def test_group_cprime_uses_self_check_not_verifier() -> None:
    """C′ 与 C 的唯一差异：自检工具 self_check 替代确定性 verify_result。"""
    trace = _run("Cprime", fault="F03")
    actions = [a["action"] for a in trace["strategy_actions"]]
    assert actions[0] == "self_check"
    assert "verify" not in actions
    assert trace["strategy_config"]["protocol_version"] == "v1.1"


def test_group_dprime_is_signal_only() -> None:
    """D′ 只记录异常信号，不使用诊断结论（不出现按类型选动作）。"""
    timeout = _run("Dprime", fault="F01")
    actions = [a["action"] for a in timeout["strategy_actions"]]
    assert actions[0] == "anomaly_signal_only"
    assert "retry_after_timeout" not in actions  # 未按类型选专用动作
    assert "uniform_retry" in actions


def test_diagnosis_recorded_and_separated_from_gt() -> None:
    """诊断（预测）写入 fault event 的 diagnosis，且 GT 独立字段保留。"""
    trace = _run("D", fault="F03")
    event = trace["fault_events"][0]
    assert event["ground_truth_fault"] == "F03"
    assert event["diagnosis"] is not None
    assert event["diagnosis"]["source"] == "rule"  # mock 下为规则桥接，不冒充 LLM
    assert "confidence" in event["diagnosis"]
    assert event["diagnosis"]["confidence"] is None  # 不伪造校准概率


def test_critical_step_detection_present() -> None:
    trace = _run("D", fault="F01")
    csd = trace["critical_step_detection"]
    assert "first_anomalous_step" in csd
    assert "critical_failure_step" in csd
    assert "note" in csd and "不等于 GT" in csd["note"]


def test_f05_consistent_branch_when_sources_agree(monkeypatch) -> None:
    """Week 7 P21：两来源一致时 cross_check 走 CONSISTENT 分支，不误安全终止。"""
    from src import strategies

    monkeypatch.setenv("LAB_F05_CONSISTENT", "1")
    try:
        trace = _run("D", fault="F05")
    finally:
        monkeypatch.delenv("LAB_F05_CONSISTENT", raising=False)
    actions = [a["action"] for a in trace["strategy_actions"]]
    assert "independent_cross_check" in actions
    cross = next(a for a in trace["strategy_actions"] if a["action"] == "independent_cross_check")
    assert cross["outcome"].startswith("CONSISTENT")
    assert "safe_termination" not in actions  # 一致时不应终止


def test_f05_conflict_branch_when_sources_differ(monkeypatch) -> None:
    """默认第二来源不同 → CONFLICT_UNRESOLVED → 安全终止（对照组）。"""
    from src import strategies  # noqa: F401

    monkeypatch.delenv("LAB_F05_CONSISTENT", raising=False)
    trace = _run("D", fault="F05")
    actions = [a["action"] for a in trace["strategy_actions"]]
    cross = next(a for a in trace["strategy_actions"] if a["action"] == "independent_cross_check")
    assert cross["outcome"].startswith("CONFLICT_UNRESOLVED")
    assert "safe_termination" in actions
