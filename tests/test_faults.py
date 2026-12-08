"""Week 3 故障注入层测试：可重复性、五类故障可观测性、任务计划覆盖。"""

from __future__ import annotations

import pytest

from src.faults import (
    FAULT_TYPES,
    FaultInjectionConfig,
    FaultInjector,
    apply_fault,
    execute_with_faults,
)
from src.tasks import FAULT_BY_TASK, TASKS


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        FaultInjectionConfig(rate=1.5)
    with pytest.raises(ValueError):
        FaultInjectionConfig(fault_types=("F99",))
    with pytest.raises(ValueError):
        FaultInjectionConfig(fault_types=())


def test_disabled_and_excluded_tools() -> None:
    injector = FaultInjector(FaultInjectionConfig(enabled=False, rate=1.0, seed=1))
    assert injector.decide("T01", "search_data", 0) is None

    injector_on = FaultInjector(FaultInjectionConfig(enabled=True, rate=1.0, seed=1))
    assert injector_on.decide("T01", "verify_result", 0) is None  # 验证工具默认排除


def test_rate_boundaries() -> None:
    zero = FaultInjector(FaultInjectionConfig(enabled=True, rate=0.0, seed=7))
    one = FaultInjector(FaultInjectionConfig(enabled=True, rate=1.0, seed=7))
    assert zero.decide("T01", "search_data", 0) is None
    for task_id in ("T01", "T02", "T03"):
        assert one.decide(task_id, "search_data", 0) is not None


def test_deterministic_decisions() -> None:
    config = FaultInjectionConfig(enabled=True, fault_types=("F01", "F03"), rate=0.5, seed=42)
    a = FaultInjector(config).decide("T04", "search_data", 2)
    b = FaultInjector(config).decide("T04", "search_data", 2)
    assert a == b
    if a is not None:
        assert a.fault_id == b.fault_id  # type: ignore[union-attr]
        assert a.rate == 0.5 and a.seed == 42


@pytest.mark.parametrize("fault_type", FAULT_TYPES)
def test_each_fault_is_observable(fault_type: str) -> None:
    injector = FaultInjector(
        FaultInjectionConfig(enabled=True, fault_types=(fault_type,), rate=1.0, seed=3)
    )
    event = injector.decide("T01", "calculate", 0)
    assert event is not None
    assert event.fault_type == fault_type
    result = apply_fault(event, "calculate", {"expression": "2+3"}, "5")
    if fault_type == "F01":
        assert "TIMEOUT" in result
    elif fault_type == "F02":
        assert "PARAMETER_ERROR" in result
    elif fault_type == "F03":
        assert result == ""
    elif fault_type == "F04":
        assert "truncated" in result
    else:
        assert "CONFLICT" in result


def test_execute_with_faults_without_injector() -> None:
    result, event = execute_with_faults("calculate", {"expression": "2+3"}, None, "T01", 0)
    assert result == "5"
    assert event is None


def test_execute_with_faults_records_event() -> None:
    injector = FaultInjector(FaultInjectionConfig(enabled=True, fault_types=("F03",), rate=1.0))
    result, event = execute_with_faults("search_data", {"query": "react"}, injector, "T03", 0)
    assert result == ""
    assert event is not None
    assert event.to_dict()["detected"] is None  # 不得推测检测结果


def test_single_injection_mode() -> None:
    """单次故障模式：同一任务只注入一次；不同任务各自独立；重置后可再次注入。"""
    config = FaultInjectionConfig(
        enabled=True, fault_types=("F03",), rate=1.0, seed=9, max_injections_per_task=1
    )
    injector = FaultInjector(config)
    assert injector.decide("T01", "search_data", 0) is not None
    assert injector.decide("T01", "search_data", 1) is None
    assert injector.decide("T01", "read_file", 0) is None
    assert injector.decide("T02", "search_data", 0) is not None  # 另一任务不受影响
    injector.reset_task("T01")
    again = injector.decide("T01", "search_data", 0)
    assert again is not None and again.injection_index == 1


def test_sustained_injection_mode() -> None:
    """持续故障模式（默认）：不设上限时每次可注入调用都被注入。"""
    injector = FaultInjector(FaultInjectionConfig(enabled=True, fault_types=("F01",), rate=1.0))
    assert all(injector.decide("T01", "search_data", i) is not None for i in range(4))


def test_config_rejects_negative_max_injections() -> None:
    with pytest.raises(ValueError):
        FaultInjectionConfig(max_injections_per_task=-1)
    assert FaultInjectionConfig(max_injections_per_task=1).to_dict()["max_injections_per_task"] == 1


def test_task_schedule_covers_all_fault_types() -> None:
    assert len(FAULT_BY_TASK) == 20
    assert set(FAULT_BY_TASK.values()) == set(FAULT_TYPES)
    assert {task.task_id for task in TASKS} == set(FAULT_BY_TASK)
    for task in TASKS:
        assert task.fault_condition == {"default_fault": FAULT_BY_TASK[task.task_id]}
