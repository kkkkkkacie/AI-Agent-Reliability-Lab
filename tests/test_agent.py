"""Week 1 端到端测试：验证 Agent 执行循环与日志完整性。

使用标准库即可运行（python tests/test_agent.py），不强制依赖 pytest。
"""

import json
import tempfile
from pathlib import Path

from src.agent import BasicAgent
from src.llm_client import MockLLMClient
from src.logger import TraceLogger


def test_agent_calls_tool_and_logs() -> None:
    """Agent 应调用工具、产生结果，并把完整轨迹写入 JSONL。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        agent = BasicAgent(llm=MockLLMClient(), logger=TraceLogger(tmpdir))
        trace = agent.run("计算 15*4 加上 7")

        # 轨迹结构完整
        assert trace["model_mode"] == "mock"
        assert trace["task"] == "计算 15*4 加上 7"
        assert trace["tool_calls"] >= 1
        assert "final_answer" in trace
        assert "67" in trace["final_answer"]

        # 步骤顺序：LLM 决策 -> 工具调用 -> LLM 输出
        types = [s["type"] for s in trace["steps"]]
        assert "tool_call" in types
        assert types.index("tool_call") > types.index("llm_response")

        # 日志已落盘且为合法 JSONL
        log_file = Path(tmpdir) / "traces.jsonl"
        assert log_file.exists()
        lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        saved = json.loads(lines[0])
        assert saved["experiment_id"] == trace["experiment_id"]
        assert saved["tool_calls"] == trace["tool_calls"]


def test_search_task() -> None:
    """搜索类任务应走 search_data 工具。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        agent = BasicAgent(llm=MockLLMClient(), logger=TraceLogger(tmpdir))
        trace = agent.run("介绍 Reflexion 方法")
        tool_calls = [s for s in trace["steps"] if s["type"] == "tool_call"]
        assert len(tool_calls) >= 1
        assert tool_calls[0]["tool"] == "search_data"


if __name__ == "__main__":
    test_agent_calls_tool_and_logs()
    test_search_task()
    print("test_agent.py: 全部 2 项测试通过")
