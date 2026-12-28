# 单任务解耦与提示词约束边界：全题型实证总结

> **日期**：2026-12-28  
> **模型配置**：生成端 `gemma-4-31B-it-qat`｜独立盲解评审 `Qwen3.8-27B`  
> **关联文档**：[grammar-discovery-taxonomy-anchoring-and-decoupled-architecture.md](grammar-discovery-taxonomy-anchoring-and-decoupled-architecture.md) · [vocabulary-selection-and-distractor-methodology.md](vocabulary-selection-and-distractor-methodology.md) · [listening-functional-dialogue-architecture.md](listening-functional-dialogue-architecture.md) · [cloze-discourse-architecture.md](cloze-discourse-architecture.md) · [reading-discourse-architecture.md](reading-discourse-architecture.md)

---

## 1. 核心结论（非银弹原则）

在按 [GEMINI.md](../GEMINI.md) 第 7 条铁律（单次调用只让小参数本地模型干一件纯粹的事）完成全部题型与提取链路的对照实验后，最关键的经验结论是：

> **多轮拆解与减少提示词限制都不是万能银弹。目前收益最显著、最具有颠覆性的是「开放式语法发现（Grammar Open Discovery）」；而在封闭类句法出题、完形锚点、阅读理解等场景下，过度放松约束或盲目增加轮次反而会退化质量或纯增耗时。**

### 可操作的决策矩阵

| 任务特征 | 典型题型 | 有效策略 | 避免误区 |
|---|---|---|---|
| **开放搜索 / 易被分类表或标签锚定** | Grammar Discovery、Vocab Selection Rerank | **去锚定（抽象、无目录、无例句）+ 发现/分类解耦** | 把 30 条分类表或显式 CEFR/AWL 标签前置塞进提示词 |
| **开放词类生成 / 易被同义词劫持** | Vocabulary MCQ（单词 + 多词短语） | **Stem-First + 抽象 `distractor_plan` + 符号门禁 / `pedlex` 软优先** | 朴素 Stem-First（触发空白补全同义词劫持）或强迫照搬字面短语模板 |
| **多目标输出耦合（文本 + 题目 + 列表）** | Listening Stage 2、Cloze 备选答案 | **按产出物解耦 + 0-token 代码锚定** | 单次调用同时写长对话、出 MCQ、摘表达并保精确 turn 号 |
| **封闭形态句法 / 需防真双解错因** | Pure Grammar MCQ（`-t grammar`） | **保留精准约束（`topic + pattern_formula + common_mistakes`）+ 1-shot 直出** | 去掉 `common_mistakes` / `pattern_formula`，或强拆 2 轮 |
| **已有清晰锚点且属 LLM 原生强项** | Reading Comprehension、Cloze Stage 1 | **维持现有少轮蓝图执行** | 为追求形式上的“拆解”而强拆 3 阶段（零增益，+39% 耗时） |

---

## 2. 全题型对照实验总表

### 2.1 显著正向收益（拆解 / 去锚定生效）

| 模块 | 改造前（耦合 / 强锚定） | 改造后（解耦 / 抽象化） | 关键实测指标 |
|---|---|---|---|
| **Grammar Open Discovery**（**最显著突破**） | 一次喂入 30 条语法 Profile 做匹配 | `grammar_open_discovery`（无目录无例句）→ 逐字校验 → `grammar_span_classify` | 彻底消除 Taxonomy Anchoring Bias，稳定召回 `no sooner ... than`、`however + adj + S + V`、同位语从句等长尾句型 |
| **Vocab Selection Rerank** | 提示词贴显式 CEFR / AWL 标签 | 去除硬标签锚定，回归教学价值排序 | 不再忽略无 CEFR 标签的多词搭配，避免盲目堆砌偏难 C1/C2 词 |
| **Vocabulary MCQ（单词）** | Distractor-First 或朴素 Stem-First | `R1 vocab_stem_and_plan`（含 1 条 OALD 参考例句 + 抽象无举例 `distractor_plan`）→ `R2 vocab_plan_distractors` + 符号门禁 + 轮询选 3 | 朴素 Stem-First `26/30 (L2 80.7)` → v1 `30/30 (L2 90.6)` → v2 对抗集 **`20/20 PASS (L2 91.8, -39% 耗时)`** |
| **Vocabulary MCQ（MWU 多词短语，16 题）** | `pedlex` 静态预计算短语干扰项 | 统一并入 `phrase_plan`（正向完整习语约束 + 语法功能匹配 + target 子串硬门禁 + `pedlex` 软优先） | 基线 `12/16 PASS, 3 REWRITE, 2 真双解, L2 78.9` → v2 **`0 REWRITE, 0 真双解, 16/16 Blind OK, L2 87.1 (+8.2), PedLex 收录率 81%`** |
| **Listening Stage 2** | 单次同时生成对话 + MCQ + 表达 | `2a` 对话 → `2b` MCQ + `2c` 表达 + 0-token `turn` 回填 | `13/15 → 15/15 PASS`，L1 缺陷 `2 → 0`，`key_expressions +26%` |
| **Cloze Stage 2** | 仅靠 Stage 1 给 `accepted_answers` | 新增 `cloze_blind_fill` 挖空盲填补全 | 备选答案召回率 **`12.0% → 100.0%`**（仅 `+2.5–3.4s`） |

### 2.2 边界与反例（去限制或加轮次反而退化 / 无收益）

| 模块 | 实验假设 | 实测结果 | 根因分析 |
|---|---|---|---|
| **Pure Grammar MCQ**（`-t grammar`） | 去掉 `common_mistakes`（`Arm A0`）或再去掉 `pattern_formula`（`Arm A00`），或拆成 2 轮（`Arm B`） | `Arm A (全约束 1-shot)` **`14/14 PASS, 10 high, L2 89.9, 21.8s`** > `A0 (去错因)` `13/14`（倒装坍缩为情态动词双解） > `A00 (仅 topic)` `12/14, 3 high`；`Arm B (2 轮)` 仅 `13/14` 且更慢 | 封闭类形态句法槽没有词汇同义词劫持风险，反而高度依赖精准的句型骨架与错因锚点 |
| **Cloze Stage 1** | 去掉大纲锚点让模型自由选空 | **`29/30` 降至 `27/30`** | 大纲锚点有效约束了考点覆盖面与区分度 |
| **Reading Comprehension** | 将 2 阶段（`preselect` → `reading_quiz.md`）硬拆成 3 阶段（`2a 题干+答案` → `2b 干扰项+解析`） | 15 题 B1/B2/C1：2 阶段 **`15/15 PASS, BlindOK 15/15, L2 92.7, 39.8s`** vs 3 阶段 `15/15 PASS, BlindOK 15/15, L2 93.1, 55.3s`（**+39% 耗时**） | 阅读理解已由 `preselect` 完成核心解耦，且是 LLM 原生强项；再拆纯属增加 RTT |
| **Vocabulary MWU** | 完全放开自由生成 / 或强迫照搬字面模板（`structural shape`） | 诱发假短语与残片：`in the safe of`、`the time of`、`make a mend` | 缺少“正向完整习语”定位与 `pedlex` 软优先时，模型为满足矛盾模板会硬造短语 |

---

## 3. 小参数本地模型（Gemma 4 31B）提示词工程教训

1. **过度服从与矛盾敏感**：Gemma 4 31B 对字面指令极其听话，只要提示词存在**冗余、自相矛盾或“强制凑数”条款**，就会忠实地把错误放大。典型案例：
   - 未标明 `valency_trap` **仅在空格外部存在固定介词 / `to do` / `doing` 时可选使用** → 针对整块在空格里的 `of the order of`，模型强行凑出 `"requires a different prepositional structure to indicate approximation"`，直接诱发真同义双解 `in the ballpark of` / `somewhere around`。
   - 同时写 `using ONLY roles opposite, orthogonal, or valency_trap (NEVER invent a grammatical role)` 与多段重复规则，语义上与 `valency_trap` 产生冲突干扰。
2. **合并总规则 + 正向表述 + 少负面举例**：跨模式共享规则应统一提取到顶部总规则，减少重复段落与一长串 `NO e.g. / NO such as / NO like '...'`；用一句简洁正向要求替代（如 *`Describe each angle abstractly without naming any concrete candidate word or phrase.`* / *`every angle must target complete, self-contained, established English phrases/idioms.`*）。
3. **代码硬门禁只拦 100% 确定性不变量**：`pedlex` 顶层索引（29,617 条）未覆盖所有地道搭配（如 `in the habit of`、`stand in line`、`step by step`），不能一刀切当硬门禁；改为**角度桶内软优先排序**（tier 0 收录 / tier 1 未收录），既把收录率从 `69%` 拉到 `81%`，又不误杀好短语。

---

## 4. 跨级别端到端总验收记录（2026-12-28）

在 `HEAD` `77251ce`（含全部重构与统一 MWU + 单词 Stem-First v2）下，B1 / B2 / C1 三档 **18 / 18 个题型全部 `STATUS: SUCCESS`，0 次 `Rewritten`**：

| 题型 | **B1** `Book_1_Unit_1_Section_A` (`4m38s`) | **B2** `Book_3_Unit_1_Section_A` (`4m48s`) | **C1** `NCE_Book_4_Lesson_17` (`4m30s`, 基线) |
|---|---|---|---|
| **vocabulary** | **`91.0%`**（`10/10 PASS`） | **`93.0%`**（`10/10 PASS`） | **`91.0%`**（`10/10 PASS`） |
| **grammar** | `82.0%`（`Passed=3, Flawed=1`） | **`91.0%`**（`4/4 PASS`，#5 自动跳过） | **`90.0%`**（`5/5 PASS`） |
| **cloze** | L1 **`100.0%`** | L1 **`100.0%`** | L1 **`100.0%`** |
| **reading** | **`85.0%`**（`5/5 PASS`） | **`93.0%`**（`5/5 PASS`） | **`91.0%`**（`5/5 PASS`） |
| **translation** | **`92.0%`**（`5/5 PASS`） | **`97.0%`**（`5/5 PASS`） | **`92.0%`**（`5/5 PASS`） |
| **listening** | **`92.0%`**（`CURED`，拦截 `bootcamp`） | **`90.0%`**（`5/5 PASS`） | **`92.0%`**（`5/5 PASS`） |

> 另加此前专项复测的 C1 `NCE_Book_4_Lesson_14 -t vocabulary`（`91.0%`, `10/10 PASS`），统一 Stem-First v2 词汇线合计 **40 / 40 题全部首次 `PASS`（`91.0%–93.0%`，0 REPAIR / 0 REWRITE）**。
