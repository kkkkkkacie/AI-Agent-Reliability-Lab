"""单模型单次请求探针（诊断工具）。

背景：LiteLLM 中转代理表现出「同一进程内只有第一次请求成功」的现象，
因此必须把每个模型 × 每种测试类型放在**独立进程**中执行，才能判断
模型本身是否支持功能，而不被会话级节流污染。

用法：
    python tests/probe_models.py <model> <plain|tools>

输出：单行 JSON，字段包括 ok / tool_calls / content / error / error_type。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

from openai import OpenAI  # noqa: E402

from src.tools import TOOL_SCHEMAS  # noqa: E402


def main() -> None:
    if len(sys.argv) != 3:
        print(json.dumps({"ok": False, "error": "usage: probe_models.py <model> <plain|tools>"}))
        return

    model, kind = sys.argv[1], sys.argv[2].strip().lower()
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY", ""),
        base_url=os.getenv("OPENAI_BASE_URL", ""),
    )

    result: dict[str, object] = {"model": model, "kind": kind}
    try:
        kwargs: dict[str, object] = {
            "model": model,
            "messages": [{"role": "user", "content": "计算 15*4+7 等于多少？请调用计算工具回答。"}],
            "timeout": 40,
        }
        if kind == "tools":
            kwargs["tools"] = TOOL_SCHEMAS
            kwargs["tool_choice"] = "auto"
        else:
            kwargs["max_tokens"] = 50

        response = client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        message = response.choices[0].message
        result["ok"] = True
        result["content"] = message.content
        result["tool_calls"] = [
            {"name": c.function.name, "arguments": c.function.arguments}
            for c in (message.tool_calls or [])
        ]
    except Exception as exc:  # noqa: BLE001 - 诊断工具需要记录任何失败
        result["ok"] = False
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)[:400]
        body = getattr(exc, "body", None)
        if body is not None:
            result["error_body"] = str(body)[:600]

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
