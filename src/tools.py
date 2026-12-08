"""模拟工具集（Week 2 版：5 个工具）。

工具：
- search_data：搜索内置模拟知识库
- calculate：安全数学计算
- read_file：读取内置虚拟文件
- query_api：查询模拟 API
- verify_result：检查结果有效性

Week 3 将在本层注入故障（F01–F05）。工具本身保持确定性、无副作用、
不访问真实文件系统或网络——这是实验可重复的前提。
"""

from __future__ import annotations

from typing import Any, Callable


# ---------- 模拟数据源（确定性、可复现） ----------

MOCK_DATA: dict[str, str] = {
    "agent_reliability": "Agent 可靠性指在工具不稳定时维持任务执行能力的特性。",
    "react": "ReAct 将推理与行动结合，Agent 交替产生 Thought、Action 与 Observation。",
    "reflexion": "Reflexion 通过语言反馈让 Agent 反思错误并修正，无需模型微调。",
    "tau_bench": "τ-bench 用 pass^k 衡量 Agent 多次运行的任务一致性。",
    "toolbench_x": "ToolBench-X 工具环境不可靠时，瓶颈在诊断而非恢复动作数量。",
    "fault_injection": "故障注入是在受控环境中人为制造故障，用于测试系统恢复能力。",
    "self_correction": "纯 LLM 自我纠正存在反证，验证需依赖外部可验证信号。",
    "trace": "执行轨迹记录 Agent 每一步的决策、工具调用与返回结果。",
}

VIRTUAL_FILES: dict[str, str] = {
    "notes/react.txt": "ReAct = Reasoning + Acting。 Thought 规划、Action 交互、Observation 反馈。",
    # Week 7 P21：F05「可一致」案例的第二来源。内容与 paper_status API 逐字相同，
    # 用于验证 cross_check_sources 的 CONSISTENT 分支（默认 F05 仍用 react.txt → 冲突）。
    "notes/paper_status.txt": "ReAct: ICLR 2023；Reflexion: NeurIPS 2023",
    "notes/faults.txt": "F01 Timeout, F02 Parameter Error, F03 Empty/F03a Legitimate Empty/F03b Abnormal Missing, F04 Format Error, F05 Source Conflict, F06 Specification Drift.",
    "data/experiment.json": '{"tasks": 20, "strategies": ["A", "B", "C", "Cprime", "D", "Dprime"], "seed": 42}',
    "data/metrics.txt": "成功率 = 成功任务数 / 总任务数；恢复率 = 成功恢复数 / 故障数。",
}

# 查询别名：修复 Week 2 实测发现的设计缺陷——中文/变体写法匹配不上知识库 key，
# 导致模型反复搜索空结果并盲猜文件路径（见 Week-02 进展记录失败案例 F03-obs1）。
QUERY_ALIASES: dict[str, str] = {
    "τ-bench": "tau_bench",
    "τ bench": "tau_bench",
    "taubench": "tau_bench",
    "toolbench": "toolbench_x",
    "工具环境": "toolbench_x",
    "自我修正": "self_correction",
    "执行轨迹": "trace",
}

API_DATA: dict[str, str] = {
    "weather": "晴，26 摄氏度",
    "exchange_rate": "USD/CNY = 7.25",
    "paper_status": "ReAct: ICLR 2023；Reflexion: NeurIPS 2023",
    "system_health": "正常",
}


# ---------- 五个工具实现 ----------


def search_data(query: str) -> str:
    """搜索内置模拟知识库。未命中返回空字符串（Week 3 将研究空结果的识别）。"""
    key = str(query).strip().lower()
    for alias, canonical in QUERY_ALIASES.items():
        key = key.replace(alias.lower(), canonical)
    if key in MOCK_DATA:
        return MOCK_DATA[key]
    for name, content in MOCK_DATA.items():
        # 双向匹配：既支持精确 key，也支持从自然语言提问里识别关键词
        if name in key or key in name or (len(key) >= 3 and key in str(content).lower()):
            return f"[{name}] {content}"
    return ""


def calculate(expression: str) -> str:
    """安全执行数学表达式。仅允许数字与算术运算符，禁止访问内置命名空间。"""
    expression = str(expression)
    allowed = set("0123456789+-*/(). ")
    if not expression or not set(expression) <= allowed:
        return "ERROR: 表达式包含不允许的字符或为空"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - 已限制字符集
    except ZeroDivisionError:
        return "ERROR: 除零错误"
    except Exception as exc:  # noqa: BLE001 - 工具层需捕获所有异常并结构化返回
        return f"ERROR: {type(exc).__name__}: {exc}"


def read_file(path: str) -> str:
    """读取内置虚拟文件（不访问真实文件系统）。"""
    key = str(path).strip()
    if key in VIRTUAL_FILES:
        return VIRTUAL_FILES[key]
    return f"ERROR: 文件不存在 {key}"


def query_api(endpoint: str, params: str = "") -> str:
    """查询模拟 API。endpoint 需在白名单内，避免真实网络访问。"""
    name = str(endpoint).strip().lower().rstrip("/")
    if name.startswith("/"):
        name = name[1:]
    if name.startswith("api/"):
        name = name[4:]
    if name in API_DATA:
        suffix = f" (params={params})" if params else ""
        return f"{API_DATA[name]}{suffix}"
    return f"ERROR: 未知 API 端点 {endpoint}"


def verify_result(result: str, expected: str = "") -> str:
    """检查结果有效性：空结果、工具错误、预期值缺失均判为无效。

    这是**确定性外部验证器**（Amendment §4/§7 中 C 组与 H1 的"外部可验证信号"）。
    """
    text = str(result).strip()
    if not text:
        return "INVALID: 结果为空"
    if text.startswith("ERROR:") or text.startswith("INVALID:"):
        return f"INVALID: 上游结果异常 ({text})"
    if "CONFLICT (F05)" in text or "SPECIFICATION_DRIFT (F06)" in text or "truncated" in text:
        return f"INVALID: 上游结果异常 ({text})"
    if expected and str(expected) not in text:
        return f"INVALID: 未包含预期值 {expected}"
    return f"VALID: {text}"


def cross_check_sources(primary: str, secondary: str) -> str:
    """Week 6（P14）：对两个独立来源的结果做交叉核验，替代 F05 的回显冲突。

    确定性与保守：
    - 两来源都有效且文本一致 → CONSISTENT（可采纳）；
    - 两来源都有效但不一致 → CONFLICT_UNRESOLVED（保留冲突，安全终止）；
    - 任一来源无效 → UNVERIFIABLE（不能判定，安全终止）。
    本工具不选择「更可信」的来源，也不伪造共识——这是 F05 的研究要点。
    """

    def _valid(text: str) -> bool:
        t = str(text or "").strip()
        return bool(t) and not t.startswith(("ERROR:", "INVALID:", "CONFLICT"))

    a, b = str(primary or "").strip(), str(secondary or "").strip()
    if not _valid(a) or not _valid(b):
        return "UNVERIFIABLE: 至少一个来源结果无效，无法交叉核验"
    if a == b:
        return f"CONSISTENT: 两个独立来源一致 → {a}"
    return f"CONFLICT_UNRESOLVED: 来源不一致（A={a} | B={b}），保留冲突"


def self_check(result: str) -> str:
    """LLM 自我检查（C′ 组用，Amendment §6.2）——与确定性验证器的对照。

    重要边界：真实 Live 模式下这应是"同一模型对自己输出的判断"；本 mock 版用
    文本启发式近似（只看是否非空，不校验错误码/schema/多来源），**刻意不具备
    外部可验证信号的严格性**——这正是 H1 要检验的边界条件。它的判定是"预测"，
    不能当作 Ground Truth。Live 接入时替换为真实 LLM 调用，并保留 source 标记。
    """
    text = str(result or "").strip()
    if not text:
        return "SELF_CHECK: 结果为空，似乎不可用"
    # mock 自我检查：只做表面判断，不解析 ERROR/CONFLICT 语义（体现自我检查的局限）
    return f"SELF_CHECK: 这段结果看起来可以用于回答（{text[:40]}）"


# ---------- 注册表与 schema ----------

TOOL_REGISTRY: dict[str, Callable[..., Any]] = {
    "search_data": search_data,
    "calculate": calculate,
    "read_file": read_file,
    "query_api": query_api,
    "verify_result": verify_result,
    "self_check": self_check,
    "cross_check_sources": cross_check_sources,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_data",
            "description": "搜索内置模拟知识库，查询 Agent 研究相关主题。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "搜索关键词"}},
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
                "properties": {"expression": {"type": "string", "description": "数学表达式"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取内置虚拟文件（不会访问真实文件系统）。可选路径见 data/ 与 notes/。",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "虚拟文件路径"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_api",
            "description": "查询模拟 API。可用端点：weather / exchange_rate / paper_status / system_health。",
            "parameters": {
                "type": "object",
                "properties": {
                    "endpoint": {"type": "string", "description": "API 端点名"},
                    "params": {"type": "string", "description": "可选查询参数"},
                },
                "required": ["endpoint"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_result",
            "description": "确定性验证结果是否有效（外部可验证信号）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "result": {"type": "string", "description": "待验证的结果文本"},
                    "expected": {"type": "string", "description": "可选：期望包含的值"},
                },
                "required": ["result"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "self_check",
            "description": "LLM 自我检查结果是否有效（C′ 消融组用，不含外部验证信号）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "result": {"type": "string", "description": "待自我检查的结果文本"},
                },
                "required": ["result"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cross_check_sources",
            "description": "交叉核验两个独立来源结果是否一致（F05 多来源冲突用）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "primary": {"type": "string", "description": "来源 A 的结果文本"},
                    "secondary": {"type": "string", "description": "来源 B 的结果文本"},
                },
                "required": ["primary", "secondary"],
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
    except Exception as exc:  # noqa: BLE001 - 工具层需捕获所有异常并结构化返回
        return f"ERROR: {type(exc).__name__}: {exc}"
