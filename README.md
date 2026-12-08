# AI Agent Reliability Lab · 实验代码

LLM Agent 工具调用故障诊断与自主恢复的可重复实验环境。**这是研究代码，不是生产应用**：工具全部为本地模拟，不访问真实文件系统或网络（LLM API 除外）。

项目治理规则、研究计划与实验日志见上一级目录 `../`。本文件只讲「怎么跑起来」。

---

## 1. 环境准备

```bash
# Python 3.10+
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 配置 API（可选；不配置则自动使用 mock 模式）
cp .env.example .env
# 编辑 .env：填入 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL，AGENT_MODE=live
```

**安全：** `.env` 已被 `.gitignore` 排除，绝不提交 API Key。若 Key 曾出现在聊天或公开仓库，请立即在服务商处轮换。

---

## 2. 快速开始

```bash
# 单任务演示（默认按 .env 的模式）
python main.py "计算 15*4 加上 7"

# 离线跑完整任务集（无需 API）
python run_tasks.py --strategy baseline --mode mock --limit 20

# 真实 API（示例：GLM）
python run_tasks.py --strategy react --mode live --model glm-5.3-flash --ids T01 T05 T17

# Week 3：注入全部故障（固定 seed，可复现）
python run_tasks.py --strategy A --fault all --fault-rate 1.0 --seed 42 --limit 20

# Week 4：四组对照（单次故障，条件完全一致）
python run_tasks.py --strategy A --fault all --max-injections 1 --seed 42 --limit 20
python run_tasks.py --strategy B --fault all --max-injections 1 --seed 42 --limit 20
python run_tasks.py --strategy C --fault all --max-injections 1 --seed 42 --limit 20
python run_tasks.py --strategy D --fault all --max-injections 1 --seed 42 --limit 20

# Week 5：六组对照（协议 v1.1，新增 C′/D′ 消融组）
for s in A B C Cprime D Dprime; do
  python run_tasks.py --strategy $s --fault all --max-injections 1 --seed 42 --limit 20
done

# Week 5：EQ1 结构化诊断证据模式
python run_tasks.py --strategy D --fault all --max-injections 1 --evidence-mode structured --seed 42

# 只注入 F03（历史合并类）或新的 F03a/F03b/F06（w5-v1）
python run_tasks.py --strategy react --fault F03 --fault-rate 1.0 --seed 42 --ids T03 T08
python run_tasks.py --strategy D --fault F03a --max-injections 1 --seed 42 --ids T08
```

---

## 3. 命令行参数（`run_tasks.py`）

| 参数 | 取值 | 说明 |
|---|---|---|
| `--strategy` | `A` / `B` / `C` / `Cprime` / `D` / `Dprime` | 六组策略（v1.1）；`baseline` = 旧 A 别名，`react` = Week 2 执行器 |
| `--evidence-mode` | `natural` / `structured` | EQ1：诊断证据模式（自然语言 / 结构化信号），默认 natural |
| `--mode` | `mock` / `live` | 覆盖 `.env` 中的 `AGENT_MODE` |
| `--model` | 模型名 | 覆盖 `OPENAI_MODEL`；需代理支持 function calling |
| `--limit` | 整数 | 从任务集前 N 个任务运行 |
| `--ids` | T01 T02 … | 指定任务 ID，优先级高于 `--limit` |
| `--fault` | `all` / `F01`–`F06`（含 F03a/F03b）/ 不传 | 故障计划 / 单一故障 / 无故障基线 |
| `--fault-rate` | 0.0–1.0 | 每次可注入调用的注入概率（实验变量） |
| `--max-injections` | 整数 | 每任务最多注入几次；`1` = 单次故障测恢复，不传 = 持续故障测安全终止 |
| `--max-retries` | 整数 | B 组固定重试上限，默认 2 |
| `--seed` | 整数 | 确定性注入种子，默认 42 |

**注入比例不是真实世界故障率**，只是受控实验条件。

---

## 4. 目录结构

```
code/
├── main.py                 # 单任务演示
├── run_tasks.py            # 批量运行 + 判定 + 结果落盘
├── analyze_traces.py       # 轨迹统计（工具调用、无效结果、高调用轨迹）
├── requirements.txt
├── .env.example            # 配置模板（真实 .env 不入库）
├── src/
│   ├── llm_client.py       # mock / live 双模式；每次请求新建连接（规避代理 404）
│   ├── agent.py            # BasicAgent（A 组基线）/ ReActAgent
│   ├── tools.py            # 确定性模拟工具（含 verify_result 与 self_check）
│   ├── faults.py           # F01–F06 确定性故障注入（F03a/F03b 细分，Week 5）
│   ├── observability.py    # 规则检测器 + 恢复行为观察（评估标签）
│   ├── diagnoser.py        # 结构化诊断 + 关键步骤定位（Week 5；诊断与 GT 分离）
│   ├── strategies.py       # A/B/C/Cprime/D/Dprime 六组策略（Week 5）
│   ├── tasks.py            # w5-v1 任务集 + 判定 + fault_condition + 合法空结果 GT
│   └── logger.py           # JSONL 轨迹；含故障、诊断、关键步骤、token 与提交字段
├── tests/
│   ├── test_tools.py       # 工具层 / 任务集 / 判定标准
│   ├── test_agent.py       # 端到端
│   ├── test_faults.py      # 故障注入层（七类 + GT 分离）
│   ├── test_observability.py  # 检测与恢复观察
│   ├── test_diagnoser.py   # 诊断模块（Week 5）
│   ├── test_strategies.py  # 六组策略与消融
│   ├── test_token_usage.py # token 统计
│   └── probe_models.py     # 单进程单请求模型探针
└── logs/                   # 运行时工作目录（*.jsonl 被 .gitignore 排除）
    ├── traces.jsonl        # 逐步轨迹
    └── results_*.jsonl     # 每次运行的判定结果
```

---

## 5. 数据输出与归档

- `logs/traces.jsonl`：逐步轨迹（Thought / Action / Observation / tool_call），每行一个完整轨迹。
- `logs/results_<strategy>_<fault_tag>_<YYYY-MM-DD_HHMMSS>.jsonl`：每次运行的结果，含判定明细、故障事件、模型、commit hash、任务集版本。
- 原始数据的**归档副本**在 `../03-Experiment-Log/runs/`，映射关系见 `../03-Experiment-Log/experiment-registry.md`。

常用分析：

```bash
python analyze_traces.py --strategy react --last 20
```

---

## 6. 故障类型（Week 3 五类；Week 5 v1.1 扩展为七类）

| 编号 | 类型 | Agent 可见结果 | 版本 |
|---|---|---|---|
| F01 | Timeout | `ERROR: TIMEOUT (F01)` | w3/w5 |
| F02 | Parameter Error | `ERROR: PARAMETER_ERROR (F02)` | w3/w5 |
| F03 | Empty Result（合并类） | 空字符串 | w3 历史 |
| F03a | Legitimate Empty Result | 空字符串（与 F03b 相同） | w5 |
| F03b | Abnormal Missing Result | 空字符串（与 F03a 相同） | w5 |
| F04 | Format Error | 截断的非合法 JSON | w3/w5 |
| F05 | Source Conflict | `CONFLICT (F05)` | w3/w5 |
| F06 | Specification Drift | `ERROR: SPECIFICATION_DRIFT (F06)` | w5 扩展 |

**F03a/F03b 对 Agent 可见文本相同**（都是空），区别只在 `ground_truth_fault` 字段——这是 RQ2 的研究核心。`detected` / `recovery_action` / `diagnosis` 由规则检测器与诊断模块填写，**诊断是预测、与 GT 分开保存**。`verify_result` 默认排除注入，避免污染验证能力评估。

---

## 7. 可复现性约定

1. 同一批实验必须记录：任务集版本、故障计划版本、seed、模型名、prompt 版本、commit hash。
2. 同一配置的重复运行分别登记，不合并取平均。
3. 失败运行与成功运行同样保留。
4. 不把 `AGENT_MODE=mock` 的结果当作模型能力结论；mock 用于验证流程，live 用于验证行为。

---

**对应实验日志：** `../03-Experiment-Log/2026-12-08-Week-05-进展记录.md`
**指标定义：** `../03-Experiment-Log/metric-definitions-v1.md` + `metric-definitions-v1.1.md`（增量）
**研究协议：** `../01-Research-Proposal/Amendments/Research-Protocol-Amendment-v1.1.md`（用户指定为准）
**更新日期：** 2026-12-08
