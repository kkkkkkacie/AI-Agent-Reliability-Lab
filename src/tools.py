"""模拟工具集。

Week 1 先实现两个工具作为 Agent 调用机制的验证：
- search_data：搜索内置模拟数据
- calculate：执行安全的数学计算

Week 3 将扩展为五个工具（加 read_file / query_api / verify_result）并加入故障注入。
"""

from typing import Any, Callable


# 内置模拟数据集。Week 3 会替换为可控任务集。
MOCK_DATA: dict[str, str] = {
    "agent_reliability": "Agent 可靠性指在工具不稳定时维持任务执行能力的特性。",
    "react": "ReAct 将推理(Reasoning)与行动(Acting)结合，Agent 交替产生思考与工具调用。",
    "reflexion": "Reflexion 通过语言反馈让 Agent 反思错误并修正，无需模型微调。",
}


def search_data(query: str) -> str:
    """搜索内置模拟数据。返回命中条目，未命中返回空字符串。"""
    key = query.strip().lower()
    if key in MOCK_DATA:
        return MOCK_DATA[key]
    for name, content in MOCK_DATA.items():
        if key in name or key in content.lower():
            return f"[{name}] {content}"
    return ""  # Week 1：空结果暂不视为故障；Week 3 将研究如何识别空数据


def calculate(expression: str) -> str:
    """安全执行数学表达式。仅允许数字与算术运算符，禁止访问内置命名空间。"""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "ERROR: 表达式包含不允许的字符"
    try:
        result = eval(expression, {"__builtins__": {}}, {})  # noqa: S307 - 已限制字符集
        return str(result)
    except ZeroDivisionError:
        return "ERROR: 除零错误"
    except Exception as exc:  # noqa: BLE001 - 工具层需捕获所有异常并结构化返回
        return f"ERROR: {type(exc).__name__}: {exc}"


# 工具注册表：工具名 -> 可调用对象
TOOL_REGISTRY: dict[str, Callable[..., Any]] = {
    "search_data": search_data,
    "calculate": calculate,
}


# 工具定义（供 LLM 生成结构化调用时使用，兼容 OpenAI function calling 格式）
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_data",
            "description": "搜索内置模拟知识库，查询 Agent 研究相关主题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式，支持 + - * / 和括号。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式"}
                },
                "required": ["expression"],
            },
        },
    },
]


def run_tool(name: str, arguments: dict[str, Any]) -> str:
    """按工具名分派执行，统一返回字符串结果。"""
    func = TOOL_REGISTRY.get(name)
    if func is None:
        return f"ERROR: 未知工具 {name}"
    try:
        return str(func(**arguments))
    except TypeError as exc:
        return f"ERROR: 参数错误 {exc}"
