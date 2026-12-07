"""Week 1 工具层单元测试。

验证工具调用机制本身正确，不依赖 LLM 或 API。
"""

try:
    import pytest
except ImportError:
    pytest = None  # 允许不装 pytest 时用标准库直接运行本文件

from src.tools import calculate, run_tool, search_data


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


if __name__ == "__main__":
    if pytest is not None:
        pytest.main([__file__, "-v"])
    else:
        tests = [
            test_search_data_hit,
            test_search_data_miss,
            test_calculate_basic,
            test_calculate_division_by_zero,
            test_calculate_rejects_injection,
            test_run_tool_unknown,
            test_run_tool_dispatch,
        ]
        for test in tests:
            test()
        print(f"test_tools.py: 全部 {len(tests)} 项测试通过（标准库模式）")
