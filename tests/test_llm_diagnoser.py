"""Week 6 测试：LLM 诊断器、结构化证据、F03a/F03b 细分、多来源交叉核验。

边界：这些测试全部离线——用假 LLM 客户端验证接口与解析，不调用真实 API。
真实 LLM 行为由 live 冒烟测试单独验证（见 Week 6 进展记录）。
"""

from __future__ import annotations

import json
import tempfile
from typing import Any

from src.diagnoser import diagnose_step
from src.evidence import build_structured_signal
from src.faults import FaultInjectionConfig, FaultInjector, execute_with_faults
from src.llm_client import BaseLLMClient, LLMResponse
from src.llm_diagnoser import DIAGNOSIS_PROMPT_VERSION, LLMDiagnoser
from src.logger import TraceLogger
from src.strategies import StrategyAgent
from src.tools import cross_check_sources


class FakeLiveClient(BaseLLMClient):
    """模拟 live 客户端：返回预设诊断 JSON，不访问网络。"""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls = 0

    @property
    def mode(self) -> str:
        return "live"

    @property
    def model(self) -> str:
        return "fake-model"

    def chat(self, messages: list[dict[str, Any]]) -> LLMResponse:
        self.calls += 1
        # 首轮发起一次工具调用，让 StrategyAgent 进入工具执行与故障注入循环；
        # 之后（收到 tool 结果）返回最终答案结束循环。
        if messages and messages[-1].get("role") == "tool":
            return LLMResponse(content="已完成")
        return LLMResponse(
            content="调用工具",
            tool_calls=[{"name": "calculate", "arguments": {"expression": "2+3"}, "id": "c1"}],
        )


def _patch_plain_chat(diagnoser: LLMDiagnoser, payload: dict[str, Any] | str) -> None:
    """替换 LLM 诊断器的纯文本请求，返回可控 JSON。"""
    raw = payload if isinstance(payload, str) else json.dumps(payload)

    def fake(system: str, user: str) -> str:
        return raw

    diagnoser._plain_chat = fake  # type: ignore[method-assign]


def test_evidence_signal_has_no_gt_field() -> None:
    """结构化信号只能含环境事实，绝不含 GT/fault_type 标签。"""
    signal = build_structured_signal(
        "search_data", {"query": "react"}, "", source_health="degraded"
    )
    assert signal["query_known"] is True
    assert signal["source_health"] == "degraded"
    for banned in ("ground_truth_fault", "fault_type", "legitimate_empty_gt"):
        assert banned not in signal


def test_structured_signal_splits_f03a_f03b() -> None:
    """可验证信号（query_known + source_health）细分合法空/异常缺失。"""
    signal_a = build_structured_signal(
        "search_data", {"query": "nonexistent_topic"}, "", source_health="healthy"
    )
    signal_b = build_structured_signal(
        "search_data", {"query": "react"}, "", source_health="degraded"
    )
    diag_a = diagnose_step("", 0, evidence_mode="structured", structured_signal=signal_a)
    diag_b = diagnose_step("", 0, evidence_mode="structured", structured_signal=signal_b)
    assert diag_a.fault_type == "F03a"
    assert diag_b.fault_type == "F03b"
    assert diag_a.source == "rule"  # 规则桥接，不是 LLM


def test_observable_health_not_leaked_in_visible_text() -> None:
    """F03a/F03b 对 Agent 可见文本相同；健康状态只在事件元数据里。"""
    inj_a = FaultInjector(FaultInjectionConfig(enabled=True, fault_types=("F03a",), rate=1.0))
    inj_b = FaultInjector(FaultInjectionConfig(enabled=True, fault_types=("F03b",), rate=1.0))
    ra, ea = execute_with_faults("search_data", {"query": "react"}, inj_a, "T08", 0)
    rb, eb = execute_with_faults("search_data", {"query": "react"}, inj_b, "T03", 0)
    assert ra == rb == ""  # Agent 看到的文本仍相同
    assert ea is not None and eb is not None
    assert ea.observable_source_health == "healthy"
    assert eb.observable_source_health == "degraded"
    assert ea.ground_truth_fault != eb.ground_truth_fault


def test_llm_diagnoser_uses_llm_source() -> None:
    """LLM 诊断输出 source=llm，且与 GT 分离。"""
    client = FakeLiveClient({
        "fault_detected": True, "fault_type": "F01_TIMEOUT", "failure_step": 1,
        "root_cause_hypothesis": "tool_timeout", "evidence": ["TIMEOUT marker"],
        "recommended_action": "bounded_backoff_retry",
    })
    diagnoser = LLMDiagnoser(client)
    _patch_plain_chat(diagnoser, {
        "fault_detected": True, "fault_type": "F01", "failure_step": 1,
        "root_cause_hypothesis": "tool_timeout", "evidence": ["TIMEOUT marker"],
        "recommended_action": "bounded_backoff_retry",
    })
    result = diagnoser.diagnose("ERROR: TIMEOUT (F01)", 1)
    assert result.diagnosis.source == "llm"
    assert result.diagnosis.fault_type == "F01"
    assert result.prompt_version == DIAGNOSIS_PROMPT_VERSION
    assert result.parse_error is None


def test_llm_diagnoser_unknown_when_insufficient() -> None:
    """证据不足时诊断器输出 unknown，不猜测 F03a/F03b。"""
    diagnoser = LLMDiagnoser(FakeLiveClient({}))
    _patch_plain_chat(diagnoser, {
        "fault_detected": True, "fault_type": "unknown",
        "evidence": ["empty result without signal"],
    })
    result = diagnoser.diagnose("", 0, evidence_mode="natural")
    assert result.diagnosis.fault_type is None  # unknown -> None（不冒充具体类型）
    assert result.diagnosis.source == "llm"


def test_llm_diagnoser_requires_live() -> None:
    """mock 客户端不得用于 LLM 诊断器（避免伪装诊断来源）。"""
    from src.llm_client import MockLLMClient

    try:
        LLMDiagnoser(MockLLMClient())  # type: ignore[arg-type]
    except ValueError:
        return
    raise AssertionError("mock 客户端应被拒绝")


def test_cross_check_sources_consistency() -> None:
    """多来源交叉核验：一致 / 冲突 / 不可验证三种结果。"""
    assert cross_check_sources("A", "A").startswith("CONSISTENT")
    assert cross_check_sources("A", "B").startswith("CONFLICT_UNRESOLVED")
    assert cross_check_sources("", "B").startswith("UNVERIFIABLE")
    assert cross_check_sources("ERROR: TIMEOUT", "B").startswith("UNVERIFIABLE")


def test_d_group_uses_llm_diagnosis_when_provided() -> None:
    """D 组接入 LLM 诊断器后，事件中的诊断来源标 llm。"""
    client = FakeLiveClient({})
    diagnoser = LLMDiagnoser(client)
    _patch_plain_chat(diagnoser, {
        "fault_detected": True, "fault_type": "F01", "failure_step": 0,
        "evidence": ["timeout marker"],
    })
    injector = FaultInjector(FaultInjectionConfig(enabled=True, fault_types=("F01",), rate=1.0))
    with tempfile.TemporaryDirectory() as tmpdir:
        agent = StrategyAgent(
            llm=client, logger=TraceLogger(tmpdir), strategy="D",
            injector=injector, llm_diagnoser=diagnoser,
        )
        trace = agent.run("计算 2+3", task_id="T-LLM", preferred_fault="F01")
    event = trace["fault_events"][0]
    assert event["diagnosis"]["source"] == "llm"
    assert event["llm_diagnosis"]["prompt_version"] == DIAGNOSIS_PROMPT_VERSION
    assert event["ground_truth_fault"] == "F01"  # GT 独立保存
