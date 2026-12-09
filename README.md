# AI Agent Reliability Lab

Kacie Wong · Independent Researcher · AI Agent Reliability Lab

The reference was produced through annotation and adjudication involving separate model instances, not human experts. The released aggregate reports exact match of 15% (3/20) and within-one-step agreement of 40% (8/20). This metadata correction did not independently recompute the 20 trajectories.

标注与裁决参照来自不同模型实例参与的流程，并非人类专家共识。已发布汇总报告 Exact Match 15%（3/20）、Within-One-Step 40%（8/20）。此次元数据勘误未独立逐条复算这 20 条轨迹。

[Research series / 研究系列：001 → 002 → 003](RESEARCH-SERIES.md)

**LLM Agent 工具调用故障诊断与自主恢复机制研究** — 一项基于外部证据、可复算的实验性研究（8 周，手稿 v1.4.1）

[![Interactive Demo](https://img.shields.io/badge/🤗_Interactive_Demo-agent--reliability--lab-blue)](https://huggingface.co/spaces/kkkkkkacie/agent-reliability-lab)
[![Tests](https://img.shields.io/badge/tests-73_passing-brightgreen)](#复现)
[![License](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Data](https://img.shields.io/badge/data-CC_BY_4.0-lightgrey)](LICENSE-DATA)

> **定位：Open Research, Selective Artifact Release** — 研究结果与可复核数据公开，核心 Prompt 全文、原始运行日志与工程部署细节保留。逐项边界见 [DISCLOSURE.md](DISCLOSURE.md)。

---

## 这个研究在问什么

LLM Agent 发起工具调用通常没问题，真正失效的地方在**调用之后**：工具返回为空，是数据本就不存在，还是数据源坏了？现有基准（BFCL / ToolBench / τ-bench）大多假设工具环境干净。本研究构造一个**故意坏掉、且确定性可复现**的环境，去测「Agent 在故障后能做什么」。

- **20 个独立任务**，覆盖数据搜索 / 多来源查询 / 数学计算 / 文件操作四类
- **7 类故障**确定性注入：F01 超时、F02 参数错误、F03a 合法空结果、F03b 异常缺失、F04 格式错误、F05 来源冲突、F06 规格漂移
- **6 组策略 + 2 组消融**：A 基线 / B 固定重试 / C 确定性校验 / **C′ LLM 自检（去掉外部验证器）** / D 按故障类型自适应 / **D′ 仅结构化信号（去掉策略）**
- 双标注者独立标注 + 7 条分歧逐条裁决；mock 与 live 严格分层报告

## 三个结论（含一个负面结果）

### 1. 结构化可验证信号让「同文不同因」的故障对变得可诊断（机制验证，样本极小）

F03a 与 F03b 对 Agent 来说**文本完全相同**——都是"什么都没返回"。只靠自然语言证据，规则诊断 0/4；引入环境侧结构化信号（`source_health`：healthy / degraded）后，模拟环境 4/4、真实模型 2/2。

**可宣称**：在这个构造出的故障对上，结构化信号使其可诊断。**不可宣称**：跨故障类型的通用诊断能力。样本量 4（模拟）与 2（在线），是概念验证。

### 2. 更复杂的恢复机制并没有带来更高成功率（H2 不支持）

| 策略 | 成功率（pass_all_k） | 95% CI | 逐次运行 | 平均工具调用 |
|---|---|---|---|---|
| A Baseline | 0/20 | [0.0, 16.1]% | 0/60 | 1.00 |
| B Fixed Retry | 5/20 | [11.2, 46.9]% | 15/60 | 2.25 |
| C Deterministic Verification | **6/20** | [14.5, 51.9]% | 18/60 | 4.00 |
| C′ LLM Self-check（消融） | 5/20 | [11.2, 46.9]% | 15/60 | 4.00 |
| D Adaptive Recovery | 2/20 | [2.8, 30.1]% | 6/60 | 2.40 |
| D′ Signal-only（消融） | 5/20 | [11.2, 46.9]% | 15/60 | 2.25 |

按故障类型自适应的 D 组（10%）反而**低于**无脑重试的 B 组（25%）。所有置信区间互相重叠——这是机制层面的排序观察，**不做组间显著性宣称**。上表由 `evaluation/metrics.py` 从 `dataset/mock_results.csv` 直接复算，与论文表 1 逐格一致。

### 3. 定位「让任务失败的那一步」仍然远未解决

规则自动定位 vs 裁决共识：**Exact 15%**、Within-One-Step 40%、根因命中 5%（n=20）。两名标注者之间本身也只有中等一致（步骤 κ=0.517，根因 κ=0.726）。这是一条被量化、未被解决的负面结果。自动定位器还缺弃权出口：对判为"无关键步"的 9 条样本仍强行给出步号。

> 勘误（2026-12-09）：v1.3 报告的 Exact 0% / Within-One 15% 源于定位函数的索引空间错误，已修正并记录于 [ERRATA.md](ERRATA.md)。

## 仓库结构

```
├── paper/                       论文（中/英，手稿 v1.4.1）
│   ├── research_paper_zh.md
│   └── research_paper_en.md
├── dataset/                     可复核的任务级数据（脱敏）
│   ├── mock_results.csv         484 条 task-run（20 独立任务 × 6 策略 × 3 重复 + 无故障对照 + 补充实验）
│   ├── live_results.csv         39 条真实模型运行
│   ├── live_process_status.csv  18 次进程的退出状态（exit=0 ×13 / exit=124 ×5）
│   ├── task_metadata.json       20 个任务的定义、故障映射、成功判据
│   ├── annotation_summary.json  标注一致性、裁决口径、捏造审计
│   └── README.md                字段字典（缺了它数据无法自解释）
├── evaluation/
│   ├── metrics.py               从 dataset/ 复算论文全部核心数字
│   └── evaluation_report.md     复算结果与口径说明
├── experiment/
│   ├── experiment_design.md     实验设计、统计单位、故障分类、指标定义
│   ├── reproduction_guide.md    复现步骤
│   └── progress-logs/           Week 1–2 原始进展记录（已脱敏）
├── src/                         实现（Agent、故障注入、诊断器、策略、工具、可观测性）
├── tests/                       73 个测试
├── scripts/                     分析工具（week7 汇总、标注聚合、轨迹查看、密钥门禁）
└── DISCLOSURE.md                四层披露策略
```

## 复现

```bash
git clone https://github.com/kkkkkkacie/AI-Agent-Reliability-Lab.git
cd AI-Agent-Reliability-Lab
pip install -r requirements.txt

# 1) 跑测试（不需要任何 API Key，Mock 客户端全覆盖）
python -m pytest tests -q          # 73 passed

# 2) 从公开数据复算论文核心结果（不需要联网、不需要模型）
python evaluation/metrics.py

# 3) 重跑 Mock 实验（确定性：同 seed 逐字节可复现，不需要密钥）
for arm in A B C Cprime D Dprime; do
  for rep in 1 2 3; do
    python run_tasks.py --strategy "$arm" --mode mock \
      --fault all --fault-rate 1.0 --seed 42 --max-injections 1 \
      --evidence-mode structured --run-tag "${arm}_rep${rep}"
  done
done

# 4) 真实模型实验（需自备 OpenAI 兼容端点）
cp .env.example .env    # 填入自己的 base_url / api_key / model
python run_tasks.py --strategy C --mode live --ids T03 T05 T08 \
    --fault all --fault-rate 1.0 --seed 42 --run-tag live-rep1
```

详细步骤与踩坑记录见 [experiment/reproduction_guide.md](experiment/reproduction_guide.md)。

Mock 实验**不需要任何密钥**，这是刻意的设计：评审者可以零成本验证整条流水线。

## 这份研究自己承认的边界

- **模拟环境**：mock 只验证流程与策略逻辑，不作模型能力结论
- **注入率是实验变量**，不是现实世界的故障分布（rate=1.0 意味着每个任务都必然挨一次故障）
- **在线实验是单模型（qwen125b）、小样本、聚簇任务**，仅作探索性观察
- **统计单位是 20 个独立任务**；3 次重复检验的是复现性，不能当 60 个独立样本用
- **进程退出状态 ≠ 任务成功率**：18 次进程里 5 次 exit=124 超时，超时进程内完成的任务从终端日志与轨迹回收后才进台账
- **捏造审计仅覆盖 mock 基线组 20 条**，不向在线外推
- 一个数据卫生教训：**超时进程里已完成的任务不会出现在结果文件中**——v1.2 因此低估了 D/D′ 的成绩，v1.3 用完整任务级台账替换

## 引用

```bibtex
@misc{ai_agent_reliability_lab_2026,
  title  = {Diagnosing and Recovering from Tool Failures in LLM Agents: An Evidence-Grounded Experimental Study},
  author = {Wong, Kacie},
  year   = {2026},
  note   = {Manuscript v1.4.1},
  url    = {https://github.com/kkkkkkacie/AI-Agent-Reliability-Lab}
}
```

## 许可

- 代码（`src/` `tests/` `scripts/` `evaluation/`）：[MIT](LICENSE)
- 数据、论文与文档（`dataset/` `paper/` `experiment/`）：[CC BY 4.0](LICENSE-DATA)

数据来自本项目自建的模拟环境与自有模型调用，不含第三方受限数据。


Kacie Wong led the research as a human independent researcher, provided methodological guidance and reviewed the interpretation of findings. The use of separate model instances for the recorded annotation process does not replace or negate that contribution. Research contact: wongkacie0@gmail.com.

本研究由独立研究者 Kacie Wong 主导。她对研究方向和方法提出指导意见，并审查结果解释。定位标注由不同模型实例参与，这一说明不否定研究者本人的贡献，也不表示研究者逐条标注了 20 条轨迹。研究联系：wongkacie0@gmail.com。
