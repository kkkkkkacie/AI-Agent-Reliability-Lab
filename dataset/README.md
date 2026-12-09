# 数据字典 · Dataset

本目录是论文核心结果的可复核数据。**只有脱敏后的任务级记录**，没有原始日志、没有模型自由文本输出、没有请求标识与本地路径。

统计单位提醒：`mock_results.csv` 有 484 行，但独立任务只有 **20 个**。3 次重复（rep1/rep2/rep3）检验的是复现性，不是 60 个独立样本。

---

## mock_results.csv

配置驱动的确定性模拟环境（MockClient），同 seed 逐字节可复现。共 484 行。

| 字段 | 类型 | 含义 |
|---|---|---|
| `replicate` | str | `rep1`/`rep2`/`rep3` = 主实验三次重复（各 120 行）；`nofault` = 无故障对照组（120 行）；`f05-consistent` = F05 来源冲突单点补充实验（4 行） |
| `record_id` | str | 运行记录 ID（`EXP-xxxxxxxx`，随机生成，不含身份信息） |
| `task_id` | str | 任务 ID，`T01`–`T20` |
| `category` | str | 任务类别：数据搜索 / 多来源查询 / 数学计算 / 文件操作 |
| `strategy` | str | 策略臂：`A` / `B` / `C` / `Cprime` / `D` / `Dprime` |
| `mode` | str | 固定为 `mock` |
| `task_set_version` | str | 任务集版本，`w5-v1` |
| `fault_injected` | 0/1 | 本任务是否注入故障 |
| `fault_type` | str | 注入的故障类型；空 = 无故障 |
| `legitimate_empty_gt` | 0/1 | 环境侧真值：该任务的空结果是"合法空"（1）还是异常缺失（0）。**这是 Agent 看不到的隐藏状态** |
| `success` | 0/1 | 任务是否满足全部成功判据 |
| `tool_calls` | int | 本任务的工具调用次数 |
| `valid_tool_results` | int | 返回有效结果的调用次数 |
| `execution_time_s` | float | 执行时长（秒，mock 下为模拟值） |
| `diagnosis_evaluated` | int | 参与诊断评估的调用数 |
| `diagnosis_correct` | int | 诊断结果与注入真值一致的调用数 |
| `rule_evaluated_calls` | int | 规则检测器评估的调用数 |
| `rule_flagged_calls` | int | 规则检测器标记为异常的调用数（仅作评估参照，不代表 Agent 自主诊断能力） |
| `first_anomalous_step` | int | 首个被诊断为异常的步骤，**`trace["steps"]` 记录下标**（0-based，与人工标注同源） |
| `critical_failure_step` | int | 关键失败步骤，记录下标。**已知局限：当前规则实现无法区分「异常」与「关键步」，该列恒等于 `first_anomalous_step`，不应作为独立指标。**本数据集内故障恒定注入在首个工具调用，故两列恒为 1 |
| `ans_unit` | str | 固定为 `task-run`，提醒统计单位 |

**故障类型**：F01 超时｜F02 参数错误｜F03a 合法空结果｜F03b 异常缺失｜F04 格式错误｜F05 来源冲突｜F06 规格漂移

## live_results.csv

真实模型（qwen125b，经 OpenAI 兼容端点）运行，39 行。单模型、小样本、聚簇任务，**仅作探索性观察**。

| 字段 | 类型 | 含义 |
|---|---|---|
| `replicate` | str | `live-rep1`/`live-rep2`/`live-rep3` |
| `record_id` | str | 记录 ID |
| `task_id` | str | 任务 ID |
| `category` | str | 任务类别 |
| `strategy` | str | 策略臂 |
| `model` | str | 模型标识 |
| `evidence_mode` | str | `natural`（自然语言证据）/ `structured`（含结构化信号） |
| `fault_type` | str | 注入故障类型 |
| `success` | 0/1 | 任务是否成功 |
| `tool_calls` | int | 工具调用次数 |
| `valid_tool_results` | int | 有效结果数 |
| `execution_time_s` | float | 执行时长（秒） |
| `diagnosis_source` | str | 诊断来源（`rule` / `llm`） |
| `diagnosis_evaluated` / `diagnosis_correct` | int | 诊断评估计数 |

## live_complete_ledger.csv

Live 的**完整任务级台账**，54 行 = 6 策略 × 3 重复 × 3 任务位。这是论文 v1.3 相对 v1.2 的关键修正所在。

| 字段 | 类型 | 含义 |
|---|---|---|
| `strategy` | str | 策略臂 |
| `replicate` | str | `rep1`/`rep2`/`rep3` |
| `task_id` | str | `T03`（F03b）/ `T05`（F05）/ `T08`（F03a） |
| `outcome` | str | `success` / `failure` / `not_reached` |
| `end_to_end_success` | 0/1 | 端到端口径成功标记（`not_reached` 计 0） |
| `tool_calls` | int | 工具调用次数（未跑到则为空） |
| `fault_type` | str | 注入故障类型 |
| `evidence` | str | `results_file`（落盘）/ `terminal_log_recovered`（超时进程内完成，从日志回收）/ `missing_process_timed_out`（进程超时前未跑到） |

按策略的端到端成绩：A 9/9、B 8/9、C 9/9、C′ 9/9、**D 5/9、D′ 2/9**。D 与 D′ 分别有 3 条和 7 条来自日志回收与未跑到——只看结果文件会严重低估这两组。

## live_process_status.csv

进程级退出状态。18 行 = 18 次进程调用。**这个文件和任务成功率是两个不同口径，不可互相替代。**

| 字段 | 类型 | 含义 |
|---|---|---|
| `seq` | int | 调用序号（按时间顺序） |
| `strategy` | str | 策略臂 |
| `replicate` | str | 重复编号 |
| `start_time` | str | 进程启动时刻（HH:MM:SS） |
| `process_exit_code` | str | `0` = 正常结束；`124` = 超时被终止 |
| `completed_normally` | 0/1 | 退出码是否为 0 |

分布：exit=0 共 13 次，exit=124 共 5 次。超时集中在 D（2 次）与 D′（3 次）的 LLM 诊断路径。

> **重要**：超时进程内**已完成**的任务不会出现在该进程的结果文件里。论文 v1.3 从终端日志与轨迹记录回收这部分任务，形成完整任务级台账，替换了 v1.2 的低估口径。

## task_metadata.json

20 个任务的定义与故障映射。

| 键 | 含义 |
|---|---|
| `task_set_version` | 任务集版本 `w5-v1` |
| `n_tasks` / `n_independent_tasks` | 任务总数 20 |
| `statistical_unit_note` | 统计单位声明：重复不是独立样本 |
| `legitimate_empty_task_ids` | 环境侧真值为"合法空"的任务（T08、T18） |
| `fault_injection_map_current` | 现行故障注入映射（`FAULT_BY_TASK_V11`）：T03→F03b、T08→F03a 等 |
| `fault_injection_map_legacy_w3` | 历史对照映射（不参与现行注入，保留以解释旧数据） |
| `tasks[]` | 每项含 `task_id`、`category`、`prompt`、`expected_steps`、`available_tools`、`success_criteria`、`fault_condition`、`legitimate_empty_gt` |

## annotation_summary.json

双标注者一致性与裁决结果。

| 键 | 含义 |
|---|---|
| `annotators` | 匿名化为 `annotator_1` / `annotator_2` |
| `annotator_implementation` | 说明：两名独立标注者由不同模型实例承担，非人类专家 |
| `annotation_n` | 标注样本量 20 |
| `step_agreement` | 步骤定位一致率与 Cohen's κ（0.5172） |
| `root_cause_agreement` | 根因判断一致率与 κ（0.726） |
| `localization_auto_vs_annotator` | 规则自动定位 vs 单个标注者（临时口径，已被裁决共识版取代） |
| `adjudication` | **正式口径**：以 7 条分歧的裁决共识为参照的定位准确率（v2：Exact 15%、Within-One 40%） |
| `fabrication` | 捏造双指标：unsupported claim 0/20、tool-result fabrication 0/20（仅 mock 基线组） |

## 不在这里的东西

- 原始 `results_*.jsonl`、`traces.jsonl`、终端日志：含模型自由文本输出与本地路径，**未脱敏不外发**（Level 3）
- 完整 Prompt 全文与内部决策链：保留（Level 3）
- 密钥、令牌、内网地址、个人信息：永不公开（Level 4）

详见 [../DISCLOSURE.md](../DISCLOSURE.md)。
