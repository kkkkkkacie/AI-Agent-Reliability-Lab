# Study 001 · Manuscript correction v1.4.1 / 手稿勘误

Kacie Wong · Independent Researcher · AI Agent Reliability Lab

The reference was produced through annotation and adjudication involving separate model instances, not human experts. The released aggregate reports exact match of 15% (3/20) and within-one-step agreement of 40% (8/20). This metadata correction did not independently recompute the 20 trajectories.

标注与裁决参照来自不同模型实例参与的流程，并非人类专家共识。已发布汇总报告 Exact Match 15%（3/20）、Within-One-Step 40%（8/20）。此次元数据勘误未独立逐条复算这 20 条轨迹。

The historical notice below is reproduced verbatim. Its human-label terminology is superseded by this notice; historical field names are unchanged. 以下旧勘误原样保留，其中“人工”不构成标注者身份依据。

---

# ERRATA — 2026-12-09 关键步骤定位索引修正

**影响版本：** ≤ v1.3（论文 v1.3、数据集首次发布版）
**修正版本：** v1.4（论文）、`dataset/mock_results.csv` 同批重算、`dataset/annotation_summary.json` = week7-v2

---

## 一、错在哪里

`src/diagnoser.py:locate_critical_step` 输出的 `first_anomalous_step` / `critical_failure_step`
**不是 `trace["steps"]` 的记录下标，而是「tool_call 序号」**。

原因：`diagnoses` 只针对 `tool_call` 步构造（`src/logger.py`），长度短于 `steps`；
旧实现用 `enumerate(zip(steps, diagnoses))`，`idx` 是该压缩序列的下标。

后果：在典型轨迹 `[llm_response, tool_call, llm_response]` 中，首个工具调用位于记录 **1**，
却被报成 **0**——系统性差一位，且差值等于首个 tool_call 之前记录的数量。

第二处错误在消费端：`scripts/build_week7_review_sheets.py` 把这个序号当作记录下标
写入标注表，`scripts/aggregate_annotations.py` 再拿它和人工记录下标比较。

## 二、影响范围

| 项目 | 是否受影响 | 说明 |
|---|---|---|
| 关键步骤定位 Exact / Within-One / First-Failure | **是** | 曾报 0% / 15%，实为 15% / 40% |
| `dataset/mock_results.csv` 两列 | **是** | 394 条有故障运行上恒为 0，修正后恒为 1 |
| `dataset/annotation_summary.json` localization 段 | **是** | 已更新为 week7-v2 |
| 人工标注（`human_critical_failure_step_*`） | 否 | 始终为记录下标，口径正确 |
| 双标注一致性（步骤 κ=0.517、根因 κ=0.726） | 否 | 只依赖人工列 |
| 成功率与六组对照（表 1、表 2、表 5） | 否 | 不读该字段 |
| 诊断准确率（5%） | 否 | 标签比较，与索引无关 |
| Fabrication 双指标（0/20） | 否 | 独立人工抽检 |

**结论层面的变化：** RQ3「定位是负面发现」这一判断不变——修正后仍只有 15% / 40%，
且自动方法在 9 条判为「无关键步」的样本上仍强行给出步号（无弃权出口，11 条确有关键步的样本只命中 3 条）。
但 **v1.3 中「我们 0% 与 Who&When 的 14.2% 同向」这句话必须撤下**——那是把管线错误当成了任务难度。

## 三、修了什么

1. `src/diagnoser.py:locate_critical_step`：改为先把每条诊断锚定到它自己的记录下标
   （优先 `Diagnosis.failure_step`，回退到第 k 个 `tool_call`），再排序取首个异常。
   `downstream_failure_steps` 同步改为记录下标。
2. `tests/test_diagnoser.py`：新增 3 个回归用例。原有用例的 fixture 三个 step 全是 `tool_call`，
   压缩列表与原列表等长，**因此 73 个测试一直全绿却覆盖不到这个错位**；新用例使用
   `llm_response` / `tool_call` 交替的形状，并覆盖乱序传入、无异常两种边界。
3. `scripts/aggregate_annotations.py`：新增 `--auto-source traces`，从轨迹按当前实现重算，
   输出 `week7-v2`；`--auto-source csv` 保持 v1 口径（已验证逐字段复现 v1）。
4. `scripts/recompute_localization_dataset.py`：新增。离线重算数据集两列，
   校验「非目标列哈希不变」与「轨迹覆盖 484/484」，不符即中止。
5. 论文 v1.3 → v1.4、`README.md`、`experiment/experiment_design.md`、`dataset/README.md`、
   `DISCLOSURE.md`、`CITATION.cff` 同步。

**未改动的数字：** 人工标注、κ、成功率、诊断准确率、Fabrication、Live 台账，全部与 v1.3 一致。

## 四、如何复核

```bash
# 1) 从轨迹重算标注汇总（v2 口径），与 v1 对比
python scripts/aggregate_annotations.py \
  --dir ../课题一-*/03-Experiment-Log/annotations \
  --auto-source traces --out-suffix=-v2

# 2) 重算数据集两列（默认 dry-run，只打印差异）
python scripts/recompute_localization_dataset.py

# 3) 零依赖复算表 1–表 5
python evaluation/metrics.py
```

期望输出：Exact 15%（3/20）、Within-One-Step 40%（8/20）、根因 5%；
数据集两列取值集合为 `{'', '1'}`（"" = 无故障运行）。

## 五、已知遗留

- `critical_failure_step` 在当前规则实现下**恒等于** `first_anomalous_step`——
  规则层没有「异常之后是否继续传递无效结果」的判据，无法区分「异常」与「关键步」。
  该列保留但已在 `dataset/README.md` 标注为不可当独立指标。
- mock 场景故障恒定注入在 `call_index=0`，所以自动定位在结构上必然指向首个工具调用。
  这个场景无法检验定位能力，只能作为上界参照；真正的定位实验需要把注入位置作为变量。
- `annotation-batch-week7-v1.csv` 的 `auto_*` 两列仍是旧值。该文件是人工标注的原始工作表，
  按「已填写的标注产物不覆盖」原则保留原样；v2 汇总不从这两列取值，改从轨迹重算。
