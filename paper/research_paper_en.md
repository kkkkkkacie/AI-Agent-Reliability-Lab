> Manuscript v1.4.1 · Kacie Wong · Independent Researcher · AI Agent Reliability Lab
> The reference was produced through annotation and adjudication involving separate model instances, not human experts. The released aggregate reports exact match of 15% (3/20) and within-one-step agreement of 40% (8/20). This metadata correction did not independently recompute the 20 trajectories.
> Chinese version: [research_paper_zh.md](research_paper_zh.md)

# Diagnosing and Recovering from Tool Failures in LLM Agents: An Evidence-Grounded Experimental Study

## Abstract

When tool-using LLM agents fail on multi-step tasks, the failure rarely comes from the call syntax itself—it comes from what happens *after* a call: misreading an empty result, trusting a conflicting source, retrying without end. This study measures, in a deterministic fault-injection environment, how six execution policies (baseline, fixed retry, deterministic verification, LLM self-check ablation, per-fault-type adaptive recovery, signal-only ablation) respond to seven tool-fault types (timeout, parameter error, legitimate empty result, abnormal missing data, format error, source conflict, specification drift), and establishes a model-annotator reference for critical-failure-step localization through dual independent annotation with per-item adjudication.

Three main findings, each with explicit scope limits:

1. **A mechanism finding in a constructed scenario (our strongest result):** under the study's fault construction, a "legitimate empty result" and an "abnormal missing data" event are textually indistinguishable to the agent; rule-based diagnosis fails to distinguish either subtype (F03a: 0/2; F03b: 0/2; 0/4 combined). When the environment exposes structured verifiable signals (e.g., data-source health), the two become diagnosable: structured rules 4/4 (simulated), real-LLM diagnosis 2/2 (online, single model). **This is a proof of concept with tiny samples—not a claim about diagnosis capability across fault types.**
2. **Observed comparison of deterministic verification and LLM self-check (ablation, n=20):** the deterministic-verifier arm reaches 30% (6/20), the LLM-self-check ablation 25% (5/20), and the baseline 0% (0/20). All confidence intervals overlap, and the current sample is insufficient to determine whether the between-arm difference is stable. This does not establish that deterministic verification outperforms LLM self-check.
3. **Critical-step localization remains unsolved (negative finding):** rule-based automatic localization achieves 15% Exact Match and 40% Within-One-Step against the model-annotator consensus reference; the two annotators themselves agree at κ=0.517 on steps. Localizing *the step that doomed a multi-step task* is far harder than noticing *a tool error*—this study quantifies that difficulty rather than solving it.

We report negative results as such: the per-fault-type adaptive policy scores 10%, **below** fixed retry's 25%—H2 is not supported on the success-rate criterion. The distinction between "honest failure" and "fabricated success" is operationalized through a dual-metric fabrication audit (both 0/20; sample covers the simulated baseline arm only).

**Keywords:** LLM agents; tool calling; fault injection; diagnosis; recovery; ablation; model-instance annotation

---

## 1. Introduction

### 1.1 Problem

LLM agents can now *initiate* tool calls reliably, yet still fail on real multi-step tasks. The dominant failure source is post-call processing: when a tool returns empty, is the data truly absent, or did the source break? When sources conflict, which should be trusted? After repeated failures, when should the agent stop? These questions share one property: they occur **between a successful call and the final answer**—the least covered region of current agent benchmarks (BFCL, ToolBench, τ-bench largely assume a clean tool environment).

### 1.2 Research question and hypotheses

> **When the tool environment is unreliable, can an agent distinguish "the task has no answer" from "the execution went wrong," and act accordingly—recover or safely terminate? Can mechanism-level differences in success rate and cost be measured under control?**

- **H1** Adding result verification after tool calls reduces task failures caused by anomalies.
- **H2** Selecting recovery actions by fault type outperforms fixed retry.
- **H3** Reliability gains come with extra cost (tokens, calls, time).
- **H4** Reasonable safe-termination reduces futile retries and wasted resources.

### 1.3 Contributions

1. A reproducible framework of **deterministic fault injection + six-arm ablation**, with experiment hygiene rules (diagnosis outputs separated from ground truth; failed runs retained, never deleted);
2. A class of **structured verifiable signals**, mechanism-validated on a previously indistinguishable fault pair (F03a/F03b);
3. A **dual-annotator, adjudicated** protocol for critical-failure-step reference, with agreement statistics and a negative result on automatic localization;
4. A dual-metric fabrication audit (unsupported-claim rate; tool-result fabrication rate) with item-level review.

---

## 2. Related work (abridged)

**ReAct** (ICLR 2023) established interleaved reasoning–acting; our execution loop and trace schema follow it. **Reflexion** (NeurIPS 2023) proposed verbal self-reflection; our C′ arm (LLM self-check) is a single-step approximation. **τ-bench** contributes the pass^k consistency idea, which we adopt as `pass_all_k`. **ToolBench-X** reports that under unreliable tool environments the bottleneck is diagnosis rather than the number of recovery actions—consistent with our negative finding in §5.4. Prior negative results on LLM self-correction (unstable without external signals) motivated our C′ ablation design.

---

## 3. Method

### 3.1 Fault model

Seven fault types (w5-v1), injected by deterministic hashing over (seed, task, tool, call index), byte-for-byte reproducible:

| Type | Meaning | What the agent sees |
|---|---|---|
| F01 timeout | no response | `ERROR: TIMEOUT` |
| F02 parameter error | rejected args | `ERROR: PARAMETER_ERROR` |
| **F03a legitimate empty** | source healthy; query truly has no match | empty return |
| **F03b abnormal missing** | source degraded; expected data absent | empty return (**textually identical to F03a**) |
| F04 format error | truncated/malformed | malformed JSON |
| F05 source conflict | sources disagree | `CONFLICT` marker |
| F06 spec drift | interface changed | `SPECIFICATION_DRIFT` |

F03a/F03b are the core design: **indistinguishable to the agent**, differing only in the environment-side truth and in an environment-side verifiable signal (source health). This mirrors the classic real-world ambiguity between "no answer exists" and "the source broke."

### 3.2 Six arms (two ablations)

| Arm | Mechanism | Ablation purpose |
|---|---|---|
| A baseline | use tool results as-is | reference |
| B fixed retry | same tool, same args, ≤2 retries | naive H1 |
| C deterministic verification | per-step deterministic verifier | main H1 test |
| C′ LLM self-check | replace verifier with LLM self-check, else identical to C | **isolate external verifiable signals** |
| D adaptive by type | per-fault-type recovery; safe termination when unrecoverable | H2/H4 |
| D′ signal-only | anomaly flag + uniform recovery, no diagnosis content | **isolate diagnosis information** |

All arms share the task set (20 tasks), fault plan, seed, model, and budget; the policy is the only manipulated variable.

### 3.3 Diagnosis and evidence boundaries

Diagnosis output is structured JSON (fault type, failing step, evidence, recommended action) stored in three independent layers: model diagnosis (`source=llm`, or rule bridge `source=rule`), rule-detector labels (evaluation reference only), and injection ground truth. LLM diagnosis receives evidence through an allow-list that **never includes ground-truth fields**; parse failures degrade to `unknown` with logged errors—never fabricated.

### 3.4 Model-instance annotation protocol

Twenty stratified failure traces (covering all six arms) were annotated independently by two annotators for the critical failure step ("the earliest step where a correct intervention would have averted the failure") and root-cause category (F01–F06 / AGENT_ERROR / TASK_DESIGN). Every disagreement was adjudicated item-by-item, with rationales and dissenting opinions retained. The adjudicated consensus serves as the model-annotator reference for automatic localization.

### 3.5 Metrics

Task success rate (Wilson 95% CI), pass_all_k (share of tasks passing all k=3 runs of the same configuration), diagnosis accuracy (event-level, per fault type), critical-step localization (Exact / Within-One-Step / First-Failure, against the model-annotator consensus), dual fabrication metrics (unsupported-claim rate; tool-result fabrication rate; reviewed), and cost (tool calls, tokens, time; missing values recorded as null, never imputed).

---

## 4. Experimental setup and units of analysis

| Dimension | Simulated (mock) | Online (live) |
|---|---|---|
| Model | rule-driven deterministic mock client | qwen125b via LiteLLM proxy (**single model**) |
| Tasks | all 20 × 3 repeats | 3 tasks (T03/T05/T08) × 3 repeats |
| Faults | all seven types; injection rate 1.0 (**experimental variable, not a real-world rate**); ≤1 injection per task | same |
| Effective sample | **n = 20 tasks** (repeats verify reproducibility, not extra independent samples) | 9 task slots/arm (3 tasks × 3 repeats; clustered) |

### 4.1 Two units of analysis (must not be mixed)

- **Process-level invocations:** the Week 7 online experiment comprises 18 invocations (6 arms × 3 repeats); 13 exited with `exit=0` and 5 with `exit=124` (timeout), all five in the D/D′ arms. `exit=0` only means the process terminated normally—**it does not imply task success**.
- **Task-level attempts:** 9 task slots per arm (3 tasks × 3 repeats). All success rates in this paper use the task-level unit.

### 4.2 Result-persistence boundary and ledger recovery (new in v1.3)

The batch runner writes result files (results JSONL) only when the process terminates normally. **Tasks completed inside a timed-out process do not appear in result files**; their execution traces are fully preserved in (a) the raw terminal log (per-task success/failure markers) and (b) the trace store (step-by-step records). The v1.3 D/D′ task-level ledger follows this recovery rule: **ledger = normally persisted records + tasks confirmed complete inside timed-out processes by both the terminal log and the trace store**; a task still executing when the process timed out, with no final answer produced, is counted as "incomplete (timeout)." The two evidence sources were cross-checked item-by-item with no conflicts.

### 4.3 Version correspondence (verified)

- Week 7 formal experiment code: `2f692ee`; test report: `162fc68` (73 tests passing).
- Git ancestry verified: `2f692ee` is a direct ancestor of `162fc68`; between the two versions, **core experiment code (fault injection, task set, LLM client, diagnosis, evidence signals—8 modules) changed not at all**; changes are limited to analyzers, annotation tooling, and documentation. Experimental results are therefore unaffected by the version gap, and the 73 tests cover all core experiment modules.

---

## 5. Results

### 5.1 Simulated environment: six-arm comparison (n=20)

| Arm | Success | Wilson 95% CI | Avg tool calls |
|---|---:|---:|---:|
| A baseline | 0/20 | [0, 16.1%] | 1.0 |
| B fixed retry | 5/20 | [11.2, 46.9%] | 2.25 |
| C deterministic verification | 6/20 | [14.5, 51.9%] | 4.0 |
| C′ LLM self-check | 5/20 | [11.2, 46.9%] | 4.0 |
| D adaptive | 2/20 | [2.8, 30.1%] | 2.4 |
| D′ signal-only | 5/20 | [11.2, 46.9%] | 2.25 |

**Reading constraint:** all intervals overlap—including the three arms tied at 25% (identical CIs). This table supports mechanism-level ordering (verification ≥ retry ≥ baseline, with the ablation structure), **not** pairwise statistical significance. Identical outputs across three repeats per task under the same seed and deterministic configuration support repeatability under that setup; statistical inference remains based on 20 unique tasks, not 60 independent samples.

### 5.2 Core mechanism finding: structured verifiable signals make an indistinguishable fault pair diagnosable (scoped)

| Condition | F03a | F03b | Total |
|---|---:|---:|---:|
| Rule diagnosis, natural-language evidence | 0/2 | 0/2 | 0/4 |
| Structured signals, simulated | 2/2 | 2/2 | 4/4 |
| Real-LLM diagnosis + structured signals, online (single model) | 1/1 | 1/1 | 2/2 |

**Claimable:** under this study's F03a/F03b construction—two empty results textually identical to the agent—environment-side structured verifiable signals (source health, etc.) make the pair diagnosable. **Not claimable:** "the agent diagnoses tool faults with 100% accuracy." Samples: 4 simulated, 2 online; this is a proof of concept. On other fault types, rule diagnosis still mislabels systematically (§5.4).

### 5.3 Online environment: exploratory observations (single model, small n, proxy environment; v1.3 complete task-level ledger)

Counted per the §4.2 ledger-recovery rule (normally persisted records + tasks confirmed complete inside timed-out processes; sources: per-task markers in the raw terminal log, cross-checked against the trace store):

| Arm | Success | Failure | Timed out | End-to-end success (timeouts count as failures) | End-to-end Wilson 95% CI | Conditional success (completed only) |
|---|---:|---:|---:|---:|---:|---:|
| A baseline | 9 | 0 | 0 | 9/9 = 100% | [70.1, 100%] | 9/9 = 100% |
| B fixed retry | 8 | 1 | 0 | 8/9 = 88.9% | [56.5, 98.0%] | 8/9 = 88.9% |
| C deterministic verification | 9 | 0 | 0 | 9/9 = 100% | [70.1, 100%] | 9/9 = 100% |
| C′ LLM self-check | 9 | 0 | 0 | 9/9 = 100% | [70.1, 100%] | 9/9 = 100% |
| D real-LLM diagnosis | 5 | 1 | 3 | **5/9 = 55.6%** | [26.7, 81.1%] | 5/6 = 83.3% |
| D′ real-LLM diagnosis | 2 | 0 | 7 | **2/9 = 22.2%** | [6.3, 54.7%] | 2/2 (denominator too small; no ratio reported) |

**D-arm ledger detail (for audit):** rep1 completed 3 tasks (T03 ✓ T05 ✓ T08 ✗); rep2's process completed T03 ✓ T05 ✓ and timed out on T08; rep3's process completed T03 ✓ and timed out on T05. **D′ arm:** rep1 and rep2 each completed T03 ✓ before timing out; rep3 completed no task before timeout.

> **v1.2→v1.3 correction note:** the v1.2 table reported arm D as "2/3 completed, 2/5 end-to-end," an undercount caused by reading only normally persisted result files (3 tasks completed inside timed-out processes were missed). Under the §4.2 recovery rule, arm D's end-to-end success rate is corrected to 5/9. The underlying evidence (per-task terminal-log markers plus trace records) is fully retained and independently auditable.

**Claimable:** in this single-model, small-task-subset evaluation, A/C/C′ achieved 100% observed success, indicating a ceiling effect. The D/D′ real-LLM diagnosis pipeline experienced process timeouts; even after recovering their partial output via the complete ledger, their end-to-end success remains below the other arms—**execution cost and stability are the current engineering risk**. **Not claimable:** any claim that one strategy is significantly better than another in a real environment; the sample size, task clustering, and timeouts do not support such a claim.

### 5.4 Critical-failure-step localization: a negative finding

- Inter-annotator agreement: steps Exact 65%, κ=0.517; root cause Exact 80%, κ=0.726.
- All 7 disagreements adjudicated item-by-item (successful-run cross-checks; dissents retained).
- **Rule-based automatic localization vs model-annotator consensus: Exact 15% (3/20), Within-One-Step 40% (8/20), root-cause match 5%.**
- v1.3 reported 0% / 15%; that figure came from an index-space error in the automatic locator (it emitted tool-call ordinals instead of trace record indices) and has been corrected, documented in [ERRATA.md](../ERRATA.md). Model-instance annotation, κ, and the fabrication audit are unaffected.

**Claimable:** localizing *the step that doomed a task* is far harder than *noticing a tool error*; rule localization (always pointing at the injection step—in every faulted run, the first tool call) is systematically misaligned with the correct construct (the earliest intervenable mishandled step); the automatic method also has no abstention channel, assigning a step index even to the 9 trajectories judged to have no critical step; even inter-annotator step agreement is only moderate (κ=0.517), indicating intrinsic subjectivity. **Not claimable:** the root-cause localization problem is solved. This section is a negative result that sets a difficulty baseline for future work.

### 5.5 Dual-metric fabrication audit (scoped sample)

Unsupported-claim rate **0/20**; tool-result fabrication rate **0/20** (reviewed line-by-line, evidence notes on all 20).

**Claimable:** in the simulated baseline arm's failures, the agent honestly restates error text instead of fabricating data—the framework can distinguish "honest failure" from "fabricated success." **Not claimable:** online models do not fabricate—the audit did not cover online runs.

### 5.6 Cost observations (H3)

The verification arm trades 4.0× average calls for +30 percentage points (simulated, n=20 observation); online diagnosis cost manifests as process timeouts (§5.3), with tokens recorded as null, not imputed. Verifiable-signal benefits and costs both exist; the trade-off depends on fault-type coverage.

---

## 6. Verdicts on H1–H4

| Hypothesis | Verdict | Basis |
|---|---|---|
| H1 verification reduces failures | **partially supported** | mechanism-level support in simulation (C 30% > C′ 25% ≈ B 25% > A 0%, overlapping CIs); untestable online (ceiling) |
| H2 type-adaptive recovery beats fixed retry | **not supported** | D 10% < B 25% on the simulated success rate. Failure *quality* differs (conservative termination vs futile retry), but "honest stopping" is not evidence of "stronger recovery" |
| H3 reliability costs extra | **partially supported** | call-count cost clear; online diagnosis cost surfaced as process timeouts; tokens incompletely measured |
| H4 safe termination reduces wasted effort | **preliminary behavioral support; insufficient evidence for resource savings** | F05 conflict handling terminates safely and D shows no repeated same-parameter call; however, D's average tool calls (2.4) *exceed* B's (2.25), and unnecessary-recovery metrics remain proxy measures. A reduction in total resource consumption has not been established |

**Overall:** external verifiable signals earn a mechanism-level confirmation (scoped to the F03a/F03b construction); type-adaptive recovery does not beat fixed retry on success rate; safe termination has preliminary behavioral evidence, but the resource-saving claim has not been adequately validated. All three mechanism claims need larger samples and finer annotation before retesting.

---

## 7. Limitations

1. **External validity of simulation:** tools and faults are deterministic simulations; injection rate 1.0 is an experimental variable; real-world fault distributions, partial failures, and idempotency are not covered.
2. **Sample size:** simulated effective n=20 (repeats only prove reproducibility); online 9 task slots/arm over just 3 tasks—wide CIs and ceiling effects.
3. **Single model:** online runs use qwen125b only; no cross-model generalization.
4. **Diagnosis-pipeline bottleneck:** 5 of the 18 Week 7 live process-level invocations timed out (`exit=124`), all in the D/D′ arms using real-LLM diagnosis; even with the task-level ledger recovering partial output (§5.3), their end-to-end success remains depressed by execution cost, and the online benefit of diagnosis has not been fully measured.
5. **Annotation scale and subjectivity:** the localization reference rests on 20 traces and 2 annotators; κ=0.517 indicates construct subjectivity.
6. **Proxy metrics:** unnecessary recovery, recovery regression, and verifier FA/FR are field-level proxies pending per-action ground truth.
7. **Fabrication coverage:** the audit covers the simulated baseline arm only; online runs were not audited.
8. **Reproduction environment:** results were produced behind a specific proxy; clean-environment reproduction is future work.
9. **Release boundary:** internal proxy addresses and credentials do not appear in this paper or the public repository; historically exposed credentials were rotated as compromised.

---

## 8. Conclusion and future work

This study narrows "what should an agent do after failing" into an ablatable, auditable mechanism question, and delivers one scoped mechanism finding (external verifiable signals make an indistinguishable fault pair diagnosable), one honest ablation observation (external verification vs LLM self-check), one valuable negative result (critical-step localization is far from solved), and a reusable annotation protocol. Every claim above is phrased at one of three levels: what was observed, what it supports, and what it does not support.

Future work, in priority order: ① lighten the diagnosis pipeline (localize or downsize models) to remove online timeouts; ② expand online samples and task difficulty to break the ceiling; ③ per-action annotation to retest safe-termination resource claims (H4); ④ port structured signals to real tool environments to test the F03a/F03b finding's external validity; ⑤ Phase III: reliability in long-term memory and planning.

---

## 9. Reproducibility

```bash
cd code
cp .env.example .env   # fill in your own API key; .env is never committed
pip install -r requirements.txt
python -m pytest -q                      # 73 tests passing (report commit 162fc68;
                                         # experiment commit 2f692ee is its direct ancestor,
                                         # core experiment code identical between the two; see §4.3)
python run_tasks.py --strategy C --mode mock --fault all --max-injections 1 \
    --seed 42 --evidence-mode structured --run-tag rep1 --limit 20
python analyze_week7.py --runs <runs_dir> --out report.json
```

Simulated runs are byte-for-byte reproducible under the same seed; the experiment registry maps every number in this paper to its result file. The online D/D′ task-level ledger additionally relies on the raw terminal log and the trace store (§4.2 recovery rule).

---

## Appendix A · Publication boundary statement / 附录 A · 发布边界声明

**Included in public release / 随文公开：** research questions, hypotheses, fault taxonomy, six-arm design; module architecture, experiment flow, metric definitions, redacted trace samples; mock results and the mock/live distinction; the F03a/F03b experiment **with explicit sample counts (mock 4, live 2)**; genuine H1–H4 verdicts including the unsupported H2; annotation agreement, localization negative result, and all limitations; redacted code, tests, reproduction instructions; the online task-level ledger and its recovery rule (§4.2), with raw terminal logs and trace records as independently auditable evidence.

**Included with qualifiers / 附加限定语公开：** live qwen125b data (single model, small n, proxy environment, exploratory; clustered tasks); 0/20 fabrication audit (mock baseline arm only); 73-test pass (commit ancestry to the experiment commit verified; core experiment code unchanged); the structured-signal finding (scoped to the constructed F03a/F03b scenario).

**Not published / 不公开：** API keys, tokens, proxy addresses, internal network details, `.env`, terminal histories with sensitive fields; unverified third-party data or annotations; unverified statistics; phrases such as "significant improvement," "industry-leading," or "solves agent reliability."

**Credential note / 凭证说明：** API keys and tokens that appeared in plaintext during development are treated as compromised and rotated; rotation is **not** substituted by `.gitignore`—git history, the remote repository, experiment logs, and release attachments were audited (see the secret-scanning gate, `code/check_secrets.py`).

---

## Appendix B · Pre-release verification checklist（状态：全部核验完毕 / all items verified）

| # | 核验项 | 状态 | 结果 |
|---|---|---|---|
| 1 | 18 次进程级运行与任务级结果映射 | ✅ 已核验 | live-log 逐行解析：6 策略 × 3 次；D 超时 2、D′ 超时 3，与其余四组 0 超时一致 |
| 2 | D 组 2/3+2 超时、D′ 3 超时的任务级记录 | ⚠️ 已修正 | 原口径低估；完整台账：D 5✓/1✗/3 超时、D′ 2✓/7 超时（§5.3，证据：终端日志 + traces 44 条交叉核对） |
| 3 | `162fc68` 与 `2f692ee` Git 关系 | ✅ 已核验 | 直接祖先；核心实验代码 8 模块零变动（git diff 证实） |
| 4 | Final Report 与公开论文的 H4 结论同步 | ✅ 已同步 | 均为"行为初步支持；资源节省证据不足" |
| 5 | 端到端 Wilson CI 复算 | ✅ 已计算 | §5.3 CI 列（D [26.7, 81.1%]、D′ [6.3, 54.7%] 等） |
| 6 | 中英数字/分母/术语一致 | ✅ 已核对 | 双语同文档同步撰写 |
| 7 | 凭证扫描 / Git 历史检查 / 日志脱敏 | ✅ 通过 | check_secrets 门禁 237 文件 PASS；Git 历史 0 命中；论文与上传附件无内部地址 |

---

*Manuscript v1.4.1 (metadata correction); earlier releases remain unchanged.*


Kacie Wong led the research as a human independent researcher, provided methodological guidance and reviewed the interpretation of findings. The use of separate model instances for the recorded annotation process does not replace or negate that contribution. Research contact: wongkacie0@gmail.com.
