"""外部可验证信号生成器（Week 6，服务于 EQ1 与 F03a/F03b 细分）。

设计原则（Amendment §5 / §7）：
- 只提供**环境可观测事实**：查询词是否在知识库词表、返回是否符合 schema、
  数据源健康状态。这些都是可以独立于注入 GT 复核的事实。
- **绝不读取 ground_truth_fault / fault_type / legitimate_empty_gt 等 GT 字段**，
  否则诊断变成作弊，指标失去意义。
- 生成过程确定性、无随机，保证可复现。

F03a vs F03b 的可验证依据：
- F03a（合法空）：查询词在词表内（query_known=true），数据源健康（healthy），
  空结果是真实查询结果。
- F03b（异常缺失）：查询词同样在词表内，但数据源健康异常（degraded），
  空结果是服务问题导致。
- 关键：healthy/degraded 来自独立健康检查，不是注入标签。
"""

from __future__ import annotations

from typing import Any

from .tools import MOCK_DATA, QUERY_ALIASES


def build_structured_signal(
    tool: str,
    arguments: dict[str, Any],
    result: str,
    *,
    source_health: str = "healthy",
) -> dict[str, Any]:
    """基于环境事实构造诊断证据（不含 GT）。

    Args:
        tool: 工具名。
        arguments: 调用参数（用于词表匹配）。
        result: 工具返回文本（用于 schema 检查）。
        source_health: 数据源健康状态；由独立检查提供，默认 healthy。
            Week 6 的 F03b 通过故障事件传入 degraded，作为可验证环境信号。

    Returns:
        可验证信号字典；字段均在 LLM Diagnoser 白名单内。
    """
    signal: dict[str, Any] = {
        "tool_status": "error" if str(result).startswith("ERROR:") else "ok",
        "source_health": source_health,
    }

    query = str(arguments.get("query") or arguments.get("endpoint") or arguments.get("path") or "")
    key = query.strip().lower()
    for alias, canonical in QUERY_ALIASES.items():
        key = key.replace(alias.lower(), canonical)
    # 词表匹配：精确命中或关键词命中都算 known（与 search_data 的匹配逻辑一致）。
    known = key in MOCK_DATA or any(name in key or key in name for name in MOCK_DATA)
    signal["query_known"] = bool(known)
    signal["result_count"] = 0 if not result else 1

    text = str(result or "").strip()
    # schema_ok 只做基本格式检查：合法 JSON、非空、非截断标记。
    if not text:
        signal["schema_ok"] = None  # 空结果无法判断 schema，不猜测
    elif "truncated" in text or (text.startswith("{") and not text.endswith("}")):
        signal["schema_ok"] = False
    else:
        signal["schema_ok"] = True
    return signal
