# 复现指南 · Reproduction Guide

三个层次，从最便宜的开始。

---

## 层次 0 · 只复算数字（30 秒，零依赖风险）

```bash
pip install -r requirements.txt   # 其实这一步都可以跳过：只用标准库
python evaluation/metrics.py
```

输出应逐格等于 [../evaluation/evaluation_report.md](../evaluation/evaluation_report.md) 的表 1–表 5。**不需要联网、不需要模型、不需要任何密钥。**

## 层次 1 · 跑测试（15 秒）

```bash
python -m pytest tests -q
# 期望：73 passed
```

覆盖故障注入、策略、诊断器、工具层、可观测性、token 统计。Mock 客户端让全部测试都不需要真实模型。

## 层次 2 · 重跑 Mock 实验

Mock 用规则驱动的确定性客户端，**同 seed 逐字节可复现**，也不需要密钥。

```bash
# 单臂单次
python run_tasks.py --strategy A --mode mock --fault all --fault-rate 1.0 --seed 42 --run-tag A_rep1

# 六臂 × 三次重复（论文表 1 的来源）
for arm in A B C Cprime D Dprime; do
  for rep in 1 2 3; do
    python run_tasks.py \
      --strategy "$arm" --mode mock \
      --fault all --fault-rate 1.0 --seed 42 \
      --max-injections 1 \
      --evidence-mode structured \
      --run-tag "${arm}_rep${rep}"
  done
done
```

关键参数：

| 参数 | 作用 |
|---|---|
| `--fault all` | 启用全部故障类型（不传则默认不注入） |
| `--fault-rate 1.0` | 每个任务必然注入一次故障 |
| `--max-injections 1` | 单次故障测恢复；不传 = 持续注入测安全终止 |
| `--evidence-mode structured` | 使用结构化信号（`natural` 为纯自然语言证据） |
| `--run-tag` | 写入结果文件名，配对重复汇总时靠它 |
| `--llm-diagnosis` | D/D′ 启用真实 LLM 诊断器（需 live 模式） |

结果落在 `logs/results_<strategy>_<fault>_<run-tag>_<timestamp>.jsonl`（`logs/` 已在 `.gitignore` 中，不会误提交）。

```bash
# 汇总
python scripts/analyze_week7.py --runs logs --out week7-analysis.json
```

## 层次 3 · 跑 Live 实验（需要自己的模型端点）

```bash
cp .env.example .env
```

`.env` 里只填自己的值：

```
OPENAI_BASE_URL=https://your-endpoint/v1
OPENAI_API_KEY=your-key
LLM_MODEL=your-model-name
```

**不要**把 `.env` 提交进仓库——`.gitignore` 已排除，`scripts/check_secrets.py` 会拦住。

```bash
python run_tasks.py --strategy C --mode live --ids T03 T05 T08 \
    --fault all --fault-rate 1.0 --seed 42 --max-injections 1 \
    --evidence-mode structured --run-tag live-rep1
```

### Live 实验的三个坑（我们踩过了）

1. **超时会导致数据丢失**：进程被 kill 时，内存里已完成的任务不会写进结果文件。v1.2 就因此低估了 D/D′。
   **对策**：给进程设超时（我们用 `timeout 180`），超时后用 `--run-tag` 重跑并**从终端日志人工回收**已完成的任务，记进 `dataset/live_complete_ledger.csv` 的 `terminal_log_recovered`。
2. **LLM 诊断路径慢**：D/D′ 接真实诊断器后单任务可能超过 40 秒，3 任务 × 3 重复很容易撞超时。超时集中在 D（2/3）与 D′（3/3），这不是偶然。
3. **单模型不等于无偏**：所有 live 结论都只能当"单模型上的探索性观察"，不能外推为策略优劣。

## 层次 4 · 复现标注一致性

```bash
python scripts/build_annotation_sample.py     # 抽样
python scripts/build_week7_review_sheets.py   # 生成复核表
python scripts/aggregate_annotations.py --dir <标注目录>   # 聚合 κ 与定位准确率
```

标注者需独立标注，分歧逐条裁决（见 `experiment_design.md` §6）。原始标注文本不公开。

## 目录约定

| 路径 | 说明 |
|---|---|
| `logs/` | 运行输出（git 忽略） |
| `dataset/` | 已冻结的公开数据快照，**不要用新运行覆盖** |
| `evaluation/metrics.py` | 只读 `dataset/`，不读 `logs/` |

想用自己的运行结果复算，把 `--dataset` 指到自己的目录即可（需同名 CSV 与 JSON）。

## 常见问题

**Q：`--fault-rate 1.0` 但没注入故障？**
A：忘了 `--fault all`。不传 `--fault` 时故障注入整体关闭。

**Q：Mock 结果每次不一样？**
A：Mock 是确定性的，同 seed 必然一致。不一致通常是任务集版本或策略参数变了，检查 `task_set_version` 字段。

**Q：`evaluation/metrics.py` 算出的诊断准确率是 20%，和论文对不上？**
A：论文正文的 0/4 是 F03a/F03b 专项对照的样本，不是这张按类型拆分的表。见 `evaluation_report.md` 表 2 下方说明。
