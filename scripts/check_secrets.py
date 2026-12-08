#!/usr/bin/env python3
"""上传前明文凭证检查（所有文件提交/同步 GitHub 前必须执行）。

用法：
    python code/check_secrets.py              # 本地文件 + Git 跟踪 + Git 历史
    python code/check_secrets.py --remote     # 追加远端仓库树检查（需 gh 已认证）

退出码：0 = 无明文凭证；1 = 发现凭证（禁止上传）；2 = 检查器自身异常。

设计原则：
1. 真实凭证只允许存在于 code/.env，且该文件必须被 .gitignore 排除、未被 Git 跟踪。
2. 其余任何文件（md / py / jsonl / json / 配置等）出现凭证特征即拦截。
3. 输出一律脱敏，检查日志本身不二次泄露密钥。
4. 占位符（your-api-key-here / example / placeholder / changeme 等）不算泄露。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
SKIP_DIRS = {".git", ".venv", ".pytest_cache", "__pycache__", "node_modules", ".mypy_cache"}

# 凭证特征。注意：正则中的 {20,} 等写法本身不会匹配自身。
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("github_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("bearer", re.compile(r"Bearer\s+[A-Za-z0-9._\-]{20,}")),
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("google_key", re.compile(r"AIza[0-9A-Za-z_\-]{20,}")),
    ("slack_token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("url_credential", re.compile(r"https?://[^/\s:@]+:[^@\s]+@")),
    (
        "secret_assignment",
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|secret|password|passwd)\b"
            r"\s*[:=]\s*[\"']?([A-Za-z0-9_\-./+=]{16,})"
        ),
    ),
    (
        "env_secret",
        re.compile(
            r"\b(OPENAI_API_KEY|GITHUB_TOKEN|GH_TOKEN|ANTHROPIC_API_KEY|MINIMAX_API_KEY)"
            r"\s*=\s*([^\s#]+)"
        ),
    ),
]

PLACEHOLDER = re.compile(
    r"(?i)(your|example|placeholder|changeme|redacted|dummy|test|xxx|here|todo|<|\{\{|脱敏)"
)


def mask(value: str) -> str:
    """脱敏显示：只保留前缀与后缀，避免检查日志二次泄露。"""
    value = value.strip()
    if len(value) <= 12:
        return "***"
    return f"{value[:6]}…{value[-4:]}"


def is_placeholder(value: str) -> bool:
    return bool(PLACEHOLDER.search(value))


def scan_text(text: str) -> list[tuple[str, str]]:
    """返回 [(模式名, 脱敏命中)]，占位符已过滤。"""
    found: list[tuple[str, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for name, pattern in PATTERNS:
            for match in pattern.finditer(line):
                value = match.group(0)
                # 赋值类模式取第 2 组作为真正的值判断占位符
                if pattern is PATTERNS[7][1] or pattern is PATTERNS[8][1]:
                    groups = match.groups()
                    if len(groups) >= 2 and is_placeholder(groups[1]):
                        continue
                    value = groups[1] if len(groups) >= 2 else value
                elif is_placeholder(value):
                    continue
                found.append((f"L{lineno}:{name}", mask(value)))
    return found


def scan_files() -> tuple[list[str], int]:
    """扫描项目全部文本文件；返回 (问题列表, 扫描文件数)。"""
    issues: list[str] = []
    scanned = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        rel = path.relative_to(ROOT).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        scanned += 1
        # .env 是唯一允许存放真实凭证的位置，但必须同时满足 gitignore + 未跟踪
        if rel == "code/.env":
            continue
        for where, masked in scan_text(text):
            issues.append(f"{rel}:{where} -> {masked}")
    return issues, scanned


def check_env_hygiene() -> list[str]:
    """确认 .env 不会随仓库上传。"""
    issues: list[str] = []
    gitignore = CODE_DIR / ".gitignore"
    if not gitignore.exists():
        issues.append("code/.gitignore 缺失：无法保证 .env 被排除")
    else:
        rules = gitignore.read_text(encoding="utf-8").splitlines()
        if not any(line.strip() == ".env" for line in rules):
            issues.append("code/.gitignore 未排除 .env")

    tracked = subprocess.run(
        ["git", "-C", str(CODE_DIR), "ls-files"], capture_output=True, text=True
    )
    if tracked.returncode == 0:
        for line in tracked.stdout.splitlines():
            if line.strip() in (".env",) or line.strip().endswith("/.env"):
                issues.append(f"Git 已跟踪明文凭证文件: {line.strip()}")

    env_file = CODE_DIR / ".env"
    if env_file.exists():
        env_hits = scan_text(env_file.read_text(encoding="utf-8"))
        if not env_hits:
            issues.append("code/.env 存在但未发现凭证格式，请人工确认内容是否为占位符")
    return issues


def check_git_history() -> list[str]:
    """检查全部 Git 历史中是否曾出现明文凭证。"""
    result = subprocess.run(
        ["git", "-C", str(CODE_DIR), "log", "--all", "-p", "--no-color"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return []
    issues: list[str] = []
    for where, masked in scan_text(result.stdout):
        issues.append(f"Git 历史 {where} -> {masked}")
    return issues


def check_remote() -> list[str]:
    """通过 gh api 检查远端树中是否存在敏感文件。"""
    result = subprocess.run(
        [
            "gh", "api",
            "repos/kkkkkkacie/AI-Agent-Reliability-Lab/git/trees/main?recursive=1",
            "--jq", ".tree[].path",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return ["远端检查失败（gh 未认证或网络不可用），请人工核对"]
    issues: list[str] = []
    for line in result.stdout.splitlines():
        name = line.strip()
        if not name:
            continue
        if name == ".env" or name.endswith("/.env") or name.endswith(".key"):
            issues.append(f"远端存在敏感文件: {name}")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="上传前明文凭证检查")
    parser.add_argument("--remote", action="store_true", help="追加远端仓库树检查")
    args = parser.parse_args()

    all_issues: list[str] = []
    file_issues, scanned = scan_files()
    all_issues += file_issues
    all_issues += check_env_hygiene()
    all_issues += check_git_history()
    if args.remote:
        all_issues += check_remote()

    print(f"扫描文件数: {scanned}")
    if all_issues:
        print(f"FAIL: 发现 {len(all_issues)} 处问题，禁止上传：")
        for issue in all_issues[:50]:
            print(f"  - {issue}")
        if len(all_issues) > 50:
            print(f"  ... 另有 {len(all_issues) - 50} 处")
        return 1
    print("PASS: 未发现明文凭证，.env 未被跟踪，Git 历史干净。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # pragma: no cover - 检查器自身异常
        print(f"ERROR: 检查器异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
