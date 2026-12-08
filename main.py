"""Week 1 演示入口：运行一个多步骤任务并保存执行轨迹。

运行方式（在 code/ 目录下）：
    python main.py "计算 15 * 4 加上 7"

当前为 mock 模式，无需 API Key。配置 Key 并将 AGENT_MODE=live 后自动切换真实 API。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from src.agent import BasicAgent
from src.llm_client import build_client
from src.logger import TraceLogger


def load_env() -> None:
    """加载 .env 到环境变量。优先用 python-dotenv，未安装时用标准库兜底。"""
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
    except ImportError:
        # 标准库兜底：逐行解析 KEY=VALUE，忽略注释与空行
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


load_env()


def main() -> None:
    args = sys.argv[1:]
    model_override: str | None = None
    if "--model" in args:
        index = args.index("--model")
        if index + 1 >= len(args):
            print("错误：--model 后需要指定模型名")
            return
        model_override = args[index + 1]
        args = args[:index] + args[index + 2 :]

    task = args[0] if args else "请介绍 ReAct 方法"
    log_dir = Path(__file__).parent / "logs"

    llm = build_client(model=model_override)
    agent = BasicAgent(llm=llm, logger=TraceLogger(log_dir))

    print(f"模式：{llm.mode} | 模型：{getattr(llm, 'model', 'mock')}")
    print(f"任务：{task}")
    print("-" * 50)

    trace = agent.run(task)

    for step in trace["steps"]:
        if step["type"] == "tool_call":
            print(f"[工具] {step['tool']}({step['arguments']}) -> {step['result']}")
        else:
            print(f"[模型] {step['content']}")

    print("-" * 50)
    print(f"最终答案：{trace['final_answer']}")
    print(f"工具调用：{trace['tool_calls']} 次")
    print(f"执行时间：{trace['execution_time']} 秒")
    print(f"轨迹已保存：{log_dir / 'traces.jsonl'}")


if __name__ == "__main__":
    main()
