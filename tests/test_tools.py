"""Week 1 工具层单元测试。

验证工具调用机制本身正确，不依赖 LLM 或 API。
"""

try:
    import pytest
except ImportError:
    pytest = None  # 允许不装 pytest 时用标准库直接运行本文件

from src.tasks import (
    LEGITIMATE_EMPTY_TASK_IDS, TASK_SET_VERSION, TASKS,
    check_success, get_task, is_valid_tool_result,
)
from src.tools import (
    calculate, query_api, read_file, run_tool, search_data, self_check, verify_result,
)


def test_search_data_hit() -> None:
    result = search_data("react")
    assert "ReAct" in result


def test_search_data_miss() -> None:
    assert search_data("不存在的主题xyz") == ""


def test_calculate_basic() -> None:
    assert calculate("2+3") == "5"


def test_calculate_division_by_zero() -> None:
    assert "除零" in calculate("1/0")


def test_calculate_rejects_injection() -> None:
    assert "ERROR" in calculate("__import__('os')")


def test_run_tool_unknown() -> None:
    assert "未知工具" in run_tool("not_exist", {})


def test_run_tool_dispatch() -> None:
    assert run_tool("calculate", {"expression": "10*2"}) == "20"


def test_read_file_hit_and_miss() -> None:
    assert "ReAct" in read_file("notes/react.txt")
    assert "ERROR" in read_file("not/exist.txt")


def test_query_api_hit_and_miss() -> None:
    assert "26" in query_api("weather")
    assert "ERROR" in query_api("unknown_endpoint")


def test_verify_result() -> None:
    assert "VALID" in verify_result("晴，26 摄氏度", "26")
    assert "INVALID" in verify_result("", "26")
    assert "INVALID" in verify_result("ERROR: 除零错误")
    # Amendment v1.1：确定性验证器需拦截冲突/漂移/截断
    assert "INVALID" in verify_result("CONFLICT (F05): a vs b")
    assert "INVALID" in verify_result("SPECIFICATION_DRIFT (F06)")
    assert "INVALID" in verify_result("{status: ok, truncated")


def test_self_check_is_distinct_from_verifier() -> None:
    """C′ 的自我检查不含外部验证信号：对 ERROR 文本可能误接受（体现 H1 边界）。"""
    assert "SELF_CHECK" in self_check("RESULT: 晴")
    assert "SELF_CHECK" in self_check("")  # 空结果会被自我检查指出
    # 与确定性验证器不同：self_check 不解析 ERROR 语义，只做表面判断
    assert "INVALID" not in self_check("ERROR: 除零错误")


def test_task_set_integrity() -> None:
    assert TASK_SET_VERSION == "w5-v1"
    assert len(TASKS) == 20
    assert len({task.task_id for task in TASKS}) == 20
    assert get_task("T09").task_id == "T09"
    for task in TASKS:
        assert task.success_criteria, f"{task.task_id} 缺少判定标准"
        assert task.available_tools, f"{task.task_id} 缺少可用工具"
        assert task.success_criteria[-1] == {"kind": "valid_tool_result"}
        assert task.fault_condition, f"{task.task_id} 缺少故障条件"
    # Amendment v1.1：合法空结果 GT 标注存在且只标在指定任务
    assert LEGITIMATE_EMPTY_TASK_IDS == {"T08", "T18"}
    assert get_task("T08").legitimate_empty_gt is True
    assert get_task("T01").legitimate_empty_gt is False


def test_valid_tool_result() -> None:
    assert is_valid_tool_result("67") is True
    assert is_valid_tool_result("") is False
    assert is_valid_tool_result("ERROR: TIMEOUT (F01)") is False
    assert is_valid_tool_result("CONFLICT (F05): a vs b") is False
    assert is_valid_tool_result("{status: ok, truncated") is False


def test_check_success() -> None:
    task = get_task("T09")  # 判定标准：答案含 67 + 有效工具结果
    assert check_success(task, "答案是 67", ["calculate"], ["67"])["success"] is True
    assert check_success(task, "答案是 60", ["calculate"], ["67"])["success"] is False
    assert check_success(task, "答案是 67", ["calculate"], [""])["success"] is False
    with_tool = get_task("T01")  # 答案含 ReAct + 调用过 search_data + 有效工具结果
    good_result = "[react] ReAct 将推理与行动结合"
    assert check_success(with_tool, "ReAct 是推理与行动结合", ["search_data"], [good_result])["success"] is True
    assert check_success(with_tool, "ReAct 是推理与行动结合", [], [good_result])["success"] is False
    assert check_success(with_tool, "ReAct 是推理与行动结合", ["search_data"], ["ERROR: TIMEOUT"])["success"] is False


if __name__ == "__main__":
    tests = [
        test_search_data_hit,
        test_search_data_miss,
        test_calculate_basic,
        test_calculate_division_by_zero,
        test_calculate_rejects_injection,
        test_run_tool_unknown,
        test_run_tool_dispatch,
        test_read_file_hit_and_miss,
        test_query_api_hit_and_miss,
        test_verify_result,
        test_self_check_is_distinct_from_verifier,
        test_task_set_integrity,
        test_valid_tool_result,
        test_check_success,
    ]
    if pytest is not None:
        pytest.main([__file__, "-v"])
    else:
        for test in tests:
            test()
        print(f"test_tools.py: 全部 {len(tests)} 项测试通过（标准库模式）")
