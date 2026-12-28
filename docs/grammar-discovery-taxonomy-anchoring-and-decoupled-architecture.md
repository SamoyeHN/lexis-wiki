# 句法发现中的“分类目录锚定偏差”与 2-Stage 解耦架构实证报告

> **核心结论（反直觉工程定律）**：在借助大语言模型从真实文本中抽取高价值语法构式时，**发现阶段（Discovery）的提示词不能具体、不能举例、绝不能前置闭集分类目录（Taxonomy），必须保持抽象**。一旦将 38 条固定 `profile_id` 目录前置进发现 Prompt，模型内部目标会从“按语言学价值发现高阶构式”退化为“拿目录框去课文做字面打卡”，诱发严重的 **Taxonomy Anchoring Bias（分类目录锚定偏差 / 易匹配项优先）**，挤压高阶长尾结构。

- **日期**：`2026-12-27`
- **基线模型**：`gemma-4-31B-it-qat`（`llama_cpp`，`wiki_config.json` 生产配置）
- **目录规模**：`38` 条结构化语法档（[grammar_profiles.json](file:///home/byteuser/projects/lexis-wiki/librarian/data/grammar_profiles.json)）
- **生产落地提交**：`6be4710`（`feat(grammar): integrate 2-stage decoupled abstract discovery and span-only profile classification`）
- **相关实现**：[grammar_extractor.py](file:///home/byteuser/projects/lexis-wiki/librarian/linguistics_core/grammar_extractor.py#L1614-L1850) | 回归测试：[test_linguistics.py](file:///home/byteuser/projects/lexis-wiki/tests/test_linguistics.py#L4390-L4467)

---

## 一、问题起源：为什么“不给目录能认，给了目录反而认不出”？

在对 *New Concept English Book 4* 第 18 课 *Porpoises* 进行语法抽取实验时，同一模型（`gemma-4-31B-it-qat`）在**无目录自由发现**与**前置 38 条目录（1-Stage 耦合）**两种设定下表现出反直觉的逆转：

- **不给目录**：模型精准挖出 `however intelligent they may be`、`as has been reported`、`Whether it be bird, fish or beast`、`with the sharks being driven away or killed`、`no sooner recovers his equilibrium than` 等高阶构式。
- **前置 38 条目录**：面对**完全相同的句子**，模型反而丢掉了上述高阶构式，退化去抓取字面最易吻合目录公式的平庸从句。

### 同句劫持逐例对照（`NCE_Book_4_Lesson_18` *Porpoises*）

| 句号 | 1-Stage 耦合（前置 38 目录，被易匹配项劫持） | 2-Stage 解耦（无目录发现 → 仅用 span 归类） | 劫持机理 |
| :-: | :--- | :--- | :--- |
| **S-2** | `it is probably a mistake to credit...`<br>（硬套 `dummy_it_extraposition`） | **`however intelligent they may be`**<br>（`custom_syntax`，让步倒置） | 旧目录 `subordinate_concessive` 公式字面不含 `however`，模型转向字面 100% 匹配的 `It is ... to ...` |
| **S-5** | `If, as has been reported, they have...`<br>（硬套 `conditional_clause_if`） | **`as has been reported`**<br>（`custom_syntax`，插入式比较/评注从句） | `if` 触发器字面显眼，抢走了句内更有教学价值的括号插入结构 |
| **S-8** | `anything that is alive`<br>（硬套 `relative_clause_restrictive`） | **`Whether it be bird, fish or beast`**<br>（`custom_syntax`，虚拟语气无条件让步） | `relative_clause_restrictive` 的 `[NP] + which/that + [VP]` 字面最稳妥，直接覆盖了真正的 C1 虚拟让步 |

---

## 二、受控消融实验：1-Stage 耦合 vs 2-Stage 解耦（`NCE4 L18 / L19 / L20`）

为验证“Discovery 与 Classification 解耦”是否具有跨课文稳定性，在 `NCE_Book_4_Lesson_18`（*Porpoises*）、`Lesson_19`（*The stuff of dreams*）、`Lesson_20`（*Snake poison*）三篇真实课文上执行了受控对照实验（每课 6 题，共 18 题）。

### 2.1 汇总量化指标对比

| 指标 | 1-Stage 耦合（先塞 38 目录） | **2-Stage 解耦（无目录发现 → 仅用 span 归类）** |
| :--- | :---: | :---: |
| **平均耗时** | `6.30s / 课` | `8.07s / 课`（仅增加 **`+1.77s / 课`**） |
| **合法 `profile_id` 率（零幻觉 ID）** | `18/18` (`100.0%`) | **`18/18` (`100.0%`)** |
| **原文保真（`quote_verbatim` & `span_in_quote`）** | `18/18` (`100.0%`) | **`18/18` (`100.0%`)** |
| **L18 四大亮点句型召回率（仅看 `matched_span`）** | `2/4` (`50.0%`) | **`4/4` (`100.0%`)** |
| **L19 S-11 无 `with` 独立主格归类** | ❌ 错标 `with_absolute_adjunct` | ✅ **准确归类 `absolute_construction`** |
| **L20 挖掘出的 C1 真亮点** | 选了 `This, however, means` 等平庸目录项 | **挖出 `by far the more unpleasant is...`（表语倒装）、`Be that as it may`（固定虚拟让步）、`How it came about that...`（主语从句）** |
| **目录覆盖分布** | `18/18` 强制入框（掩盖漏标） | `10/18` 精准入框 + **`8/18` 诚实标为 `custom_syntax`** |

### 2.2 2-Stage 解耦各课完整亮点实录

- **`NCE_Book_4_Lesson_18` (*Porpoises*, `S1=5.92s + S2=2.29s = 8.21s`)**：
  1. `S-2 [C1]` `custom_syntax` → `'however intelligent they may be'`（让步从句）
  2. `S-5 [C1]` `custom_syntax` → `'as has been reported'`（插入评注从句）
  3. `S-7 [C1]` `with_absolute_adjunct` (`trap=True`) → `'with the sharks being driven away or killed'`
  4. `S-8 [C1]` `custom_syntax` → `'Whether it be bird, fish or beast'`（现在虚拟语气）
  5. `S-15 [B2]` `temporal_correlative_clause` → `'no sooner recovers his equilibrium than'`
  6. `S-1 [B2]` `appositive_complement_that` (`trap=True`) → `'that porpoises will save drowning men...'`
- **`NCE_Book_4_Lesson_19` (*The stuff of dreams*, `S1=6.52s + S2=1.96s = 8.48s`)**：
  - `6/6` 全部精准命中现有 `profile_id` 且 `6/6` 具备 `translation_trap`：
    `cleft_focus`、`inverted_conditional_subjunctive`（`were it not for`）、`subordinate_concessive`、**`absolute_construction`**（`some drifting and slow, others jerky and rapid`）、`conditional_clause_if`、`antithesis_parallelism`（`not the disturbance of sleep that mattered, but the disturbance of dreaming`）。
- **`NCE_Book_4_Lesson_20` (*Snake poison*, `S1=5.62s + S2=1.89s = 7.51s`)**：
  1. `S-1 [B2]` `custom_syntax` → `'How it came about that snakes manufactured poison'`（主语从句）
  2. `S-3 [B2]` `custom_syntax` → `'could have caught and lived'`（情态完成表过去可能性）
  3. `S-7 [B2]` `subordinate_concessive` (`trap=True`) → `'though it would be a two-edged weapon'`
  4. `S-9 [C1]` `custom_syntax` → `'with some snakes'`
  5. `S-15 [C1]` `custom_syntax` → `'by far the more unpleasant is the blood poison'`（表语前置倒装）
  6. `S-17 [C1]` `custom_syntax` → `'Be that as it may'`（固定虚拟让步表达）

---

## 三、未见课文泛化验证（`NCE_Book_4_Lesson_14` *The Butterfly Effect*）

在完全未参与调试的 [NCE_Book_4_Lesson_14.md](file:///home/byteuser/projects/lexis-wiki/wiki/NCE_Book_4_Lesson_14/sources/NCE_Book_4_Lesson_14.md) 上直接对比**纯符号通道**与**已合入 `main` 的生产版 2-Stage 解耦通道**：

| 维度 | 纯符号通道（`1.63s`） | 生产 2-Stage 解耦通道（`17.77s`） |
| :--- | :---: | :---: |
| **召回数量** | 仅 **`3/5`** 条（凑不满目标题量） | **`5/5`** 满额（`100%` 原文保真） |
| **同句句型判断力** | 在 `Errors and uncertainties multiply, cascading upward...` 中仅抓到普通定语从句 `eddies that only satellites can see` | 精准抓出 **`cascading upward through a chain of turbulent features`**（`participial_adjunct_post_ving`） |
| **高阶非典型构式** | 全部漏检 | 完整挖出 4 个目录外高价值构式 |

**生产版 5 条完整输出**：
1. **`[custom_syntax]` Parenthetical Appositive Interruption** — `[Main Clause Start] -- [Clarifying/Qualifying Clause] -- [Main Clause End]`
   - Span: `'-- and to a global forecaster, small can mean thunderstorms and blizzards --'`
   - Imit: `The project's budget -- which, in reality, was barely enough for the prototype -- was exhausted in a month.`
2. **`[participial_adjunct_post_ving]` Post-Positioned Present Participial Adjuncts** — `[Main Clause], [Present Participle Phrase]`
   - Span: `'cascading upward through a chain of turbulent features'`
   - Imit（自动复用 `grammar_profiles.json`）: `Longitudinal census records trace demographic shifts across three decades, underscoring the link between housing density and transit equity.`
3. **`[custom_syntax]` Concessive Conjunctive Adverbial** — `[Clause A], and even so, [Clause B]`
   - Span: `'and even so'`
   - Imit: `The team practiced for months, and even so, they were unprepared for the final match.`
4. **`[custom_syntax]` Hypothetical Imperative (Subjunctive Mood)** — `Suppose [Subject] [Past Modal/Subjunctive Verb]...`
   - Span: `'Suppose the earth could be covered with sensors spaced one foot apart'`
   - Imit: `Suppose the government decided to abolish all taxes tomorrow.`
5. **`[custom_syntax]` Summative Noun Phrase Apposition** — `[Main Clause], [Noun Phrase summarizing a previous element]`
   - Span: `'tiny deviations from the average'`
   - Imit: `The company implemented a new policy, a drastic shift from their previous philosophy.`

---

## 四、生产落地架构与确定性门禁（Commit `6be4710`）

```mermaid
flowchart TD
    A["编号课文句池 ([S-1] .. [S-N])"] --> B["Stage 1: 抽象无目录开放发现 (grammar_open_discovery)<br/>禁止前置 38 条目录、禁止举例"]
    B --> C{"确定性原文门禁 (0 token)"}
    C -->|"quote 不在原文 / span 不在 quote / 重复句"| D["直接丢弃"]
    C -->|"100% 原文确认"| E["Stage 2: 仅用 matched_span 归类 (grammar_span_classify)<br/>不传整句原文，彻底阻断同句劫持"]
    E -->|"命中 38 条合法 profile_id"| F["Hydrate grammar_profiles.json<br/>(保留 variants + translation_trap)"]
    E -->|"无贴合项 / 幻觉 ID"| G["安全落为 custom_syntax<br/>(保留 LLM 公式 + 仿写 + fallback 兜底)"]
    F --> H{"数量 < target_count 或 LLM 异常?"}
    G --> H
    H -->|"是"| I["符号规则补齐 (grammar_patterns.py)<br/>或回退至原 veto/rerank 链路"]
    H -->|"否"| J["输出最终教学语法卡片"]
```

### 核心设计原则（可推广至其他神经-符号任务）

1. **Discovery 阶段提示词必须抽象化**：只要任务需要模型做“开放式价值排序/结构发现”，就**不要**在同一步里塞入闭集分类表或具体范例——否则模型会优先迎合“最容易字面匹配目录”的低价值样本。
2. **Classification 阶段必须做上下文遮蔽（Span Masking）**：只把 Stage 1 切出的 `matched_span`（加 `syntax_topic`/`pattern_formula`）送入目录归类，剥离同句的其余从句，从物理上阻断 `If...`、`that is...`、`It is...` 对高阶目标构式的劫持。
3. **宁可诚实标为 `custom_syntax`，绝不强行套框**：38 条目录不可能穷尽所有高阶修辞与长尾句型；保留 `custom_syntax` 让系统既拥有目录命中时的标准化教学资产（`translation_trap`），又保留目录之外的真正高阶教学价值。
4. **0-token 确定性门禁兜底**：`quote_verbatim`、`span_in_quote`、去重、`valid_pids` 集合校验和 `grammar_patterns.py` 符号回填确保生产链路永不产生幻觉引文或非法 `profile_id`。

---

## 五、跨模型 4 组正交因子消融（2026-12-28）：剥离措辞、公式格式与纯目录锚定效应

为验证“无目录开放发现（Open Discovery）”是否适用于不同模型家族，并严格剥离三个潜在混杂因素（**提示词强抽象措辞**、**纯闭集目录锚定**、**COBUILD `pattern_formula` 格式差异**），在本地 `llama.cpp` 上执行了 **3 模型 × 4 正交组 × 4 篇 NCE4 课文 = 48 次调用**的受控因子消融实验。

### 5.1 实验设计

- **跨家族模型**：`gemma-4-31B-it-qat`（Google Gemma 4）、`Qwen3.8-27B`（Alibaba Qwen）、`Mistral-Small-3.2-24B-Instruct-2506`（Mistral）
- **语料与金标**：`NCE_Book_4_Lesson_14 / 17 / 18 / 20`（共 **16 个**预标定 C1 高价值构式锚点）
- **4 组正交对照**（其余 JSON Schema 与规则逐字相同）：
  1. **`A0_open_plain`**：中性平白措辞（仅说选 6 个最有教学价值的构式，**不含** `non-canonical / marked`），无目录；
  2. **`A1_open_strong`**：强抽象措辞（加上 `marked, non-canonical, or complex clause-packaging`），无目录；
  3. **`A2_cat_names`**：与 `A1` 完全相同的强抽象措辞 + 38 条**纯英文类名**（彻底去掉 `pattern_formula`）；
  4. **`A3_cat_formula`**：与 `A1` 完全相同的强抽象措辞 + 38 条 **`pattern_formula`**。

### 5.2 完整 3×4 实验矩阵（Gold Recall@6 与同句劫持率）

| 模型（家族） | **A0: Open-Plain**<br>（平白措辞，无目录） | **A1: Open-Strong**<br>（强抽象词，无目录） | **A2: Catalog-Names**<br>（强措辞 + 38 条纯类名） | **A3: Catalog-Formula**<br>（强措辞 + 38 条公式） | 平均耗时/课 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`gemma-4-31B-it-qat`** | **`13/16` (`81.2%`)**<br>hijack `0.0%` | `12/16` (`75.0%`)<br>hijack `20.0%` | `5/16` (`31.2%`)<br>hijack **`50.0%`** | `6/16` (`37.5%`)<br>hijack `40.0%` | `4.0–5.3s` |
| **`Qwen3.8-27B`** | `10/16` (`62.5%`)<br>hijack `16.7%` | `10/16` (`62.5%`)<br>hijack `16.7%` | `8/16` (`50.0%`)<br>hijack `27.3%` | `10/16` (`62.5%`)<br>hijack `16.7%` | `5.1–5.5s` |
| **`Mistral-Small-3.2-24B-Instruct-2506`** | `7/16` (`43.8%`)<br>hijack `22.2%` | `8/16` (`50.0%`)<br>hijack `11.1%` | **`10/16` (`62.5%`)**<br>hijack `9.1%` | `9/16` (`56.2%`)<br>hijack `18.2%` | `10.8–12.1s` |
| **三模型均值** | **`62.5%`** (hijack `13.0%`) | **`62.5%`** (hijack `15.9%`) | `47.9%` (hijack **`28.8%`**) | `52.1%` (hijack `25.0%`) | — |

> 注：全部 48 次调用 `errors = 0`，`quote_verbatim` 与 `span_in_quote` 均为 `95.8%–100.0%`。

### 5.3 三项独立因果效应（Gold Recall@6 均值差）

| 因果效应 | 跨模型均值变化 | 结论 |
| :--- | :---: | :--- |
| **措辞效应 (`A1 − A0`)**<br>`non-canonical / marked` 等强抽象词 | **`+0.0 pp`** | **不是提示词强措辞驱动**；平白表述与强抽象措辞效果一致（Gemma 上 `A0` 甚至达到 `81.2%` 召回、`0.0%` 劫持）。 |
| **`pattern_formula` 格式效应 (`A2 − A3`)**<br>纯英文类名 vs COBUILD 符号公式 | **`−4.2 pp`** | **不是 COBUILD 公式写法与预训练不匹配导致**；只给类名比给公式退化更严重，公式反而减少了一部分歧义。 |
| **纯闭集目录锚定效应 (`A1 − A2`)**<br>前置 38 条目录本身 | **`+14.6 pp`**<br>（同句劫持率 `15.9% → 28.8%`） | **核心元凶即“前置闭集目录本身”（Taxonomy Anchoring Bias）**，即便彻底移除 `pattern_formula` 仍显著触发。 |

### 5.4 核心副发现：能力依赖型锚定（Capability-Dependent Anchoring）

按模型自身的零样本句法发现直觉（`A0`）排序后，呈现出鲜明的单调反转规律：

- **`gemma-4-31B-it-qat`**（`A0 = 81.2%`，最强）→ 前置纯类名目录暴跌 **`−43.8 pp`**（`75.0% → 31.2%`），同句劫持率从 `0.0%` 飙升至 **`50.0%`**；
- **`Qwen3.8-27B`**（`A0 = 62.5%`，中等）→ 前置纯类名目录下降 **`−12.5 pp`**（`62.5% → 50.0%`），劫持率 `16.7% → 27.3%`；
- **`Mistral-Small-3.2-24B-Instruct-2506`**（`A0 = 43.8%`，较弱）→ 前置纯类名目录反而**上升 `+12.5 pp`**（`50.0% → 62.5%`）。

**解释**：对零样本句法直觉较弱的模型，闭集目录充当了引导搜索的**“拐杖”**；而对自身句法判断力较强的模型，前置闭集目录则沦为限制发现视野的**“紧箍咒”**——越强的模型，从 **2-Stage 解耦（无目录发现 → 仅用 `matched_span` 归类）** 中获益越大。

---

## 六、跨任务验证（2026-12-28）：词汇选择中的“候选表 + CEFR 标签”双重锚定偏差

为检验反锚定定律（Anti-Anchoring Law）是否同样存在于词汇筛选任务（`vocab_selection_rerank`），在同样的 4 篇 NCE4 课文上执行了 **2 模型 × 4 组正交消融 = 32 次调用** 的受控实验。

### 6.1 实验设计

- **跨家族模型**：`gemma-4-31B-it-qat`、`Qwen3.8-27B`
- **语料与金标**：`NCE_Book_4_Lesson_14 / 17 / 18 / 20`（共 **16 个**预标核心多词搭配/习语）
- **4 组正交对照**（均要求选出最多 20 项）：
  1. **`V0_open_plain`**：仅给编号课文——**无候选词表、无任何 `CEFR / C1 / AWL` 字眼与标签、无 5-channel 分类**；
  2. **`V1_cand_notags`**：随机打乱的 42 词候选表（仅含词性），**无 CEFR/AWL 标签与难度指令**；
  3. **`V2_cand_withtags`**：**与 `V1` 完全同序**的 42 词表 + `(CEFR, AWL)` 标签及 `B2–C2/AWL` 优先指令；
  4. **`V3_prod_full`**：完整生产 Prompt（CEFR 排序词表 + 标签 + 5 个 OALD `channel` + `domain_glossary`）。

### 6.2 完整 2×4 实验矩阵

| 模型 | 实验组 | `C1/C2` 单词占比 | `B1/B2` 单词占比 | 多词搭配/课 | **金标搭配召回率** | 原文保真 | 耗时/课 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemma-4-31B-it-qat`** | **`V0: Open-Pure`** | `85.7%` | `14.3%` | **`11.00`** | **`13/16` (`81.2%`)** | **`100.0%`** | **`4.75s`** |
| | `V1: Cand-NoTags` | `69.2%` | `30.8%` | `7.00` | `9/16` (`56.2%`) | `100.0%` | `4.29s` |
| | `V2: Cand-WithTags` | `80.4%` | `19.6%` | `6.00` | `8/16` (`50.0%`) | `100.0%` | `4.56s` |
| | `V3: Prod-Full` | `89.7%` | `10.3%` | `8.00` | `9/16` (`56.2%`) | `100.0%` | `10.01s` |
| **`Qwen3.8-27B`** | **`V0: Open-Pure`** | `80.8%` | `19.2%` | **`5.75`** | **`6/16` (`37.5%`)** | `98.7%` | **`4.82s`** |
| | `V1: Cand-NoTags` | `70.8%` | `29.2%` | `3.75` | `5/16` (`31.2%`) | `97.5%` | `4.79s` |
| | `V2: Cand-WithTags` | `85.5%` | `14.5%` | `2.25` | `3/16` (`18.8%`) | `98.7%` | `4.80s` |
| | `V3: Prod-Full` | `84.1%` | `15.9%` | `2.75` | `2/16` (`12.5%`) | `100.0%` | `11.95s` |
| **双模型均值** | **`V0: Open-Pure`** | `83.2%` | `16.8%` | **`8.38`** | **`59.4%`** | `99.3%` | **`4.79s`** |
| | `V1: Cand-NoTags` | `70.0%` | `30.0%` | `5.38` | `43.7%` | `98.8%` | `4.54s` |
| | `V2: Cand-WithTags` | `83.0%` | `17.1%` | `4.12` | `34.4%` | `99.3%` | `4.68s` |
| | `V3: Prod-Full` | **`86.9%`** | `13.1%` | `5.38` | **`34.4%`** | `100.0%` | **`10.98s`** |

### 6.3 三项独立因果效应（双模型方向完全一致）

| 因果效应 | `C1/C2` 单词占比变化 | 多词搭配数/课 | **金标搭配召回率** | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| **候选词表锚定 (`V1 − V0`)** | `−13.2 pp` | **`−3.00`** | **`−15.6 pp`** | 塞入 42 词候选表后，模型注意力被钉死在表内单词上，多词搭配召回大幅萎缩。 |
| **纯 CEFR 标签锚定 (`V2 − V1`)** | **`+13.0 pp`** | **`−1.26`** | **`−9.3 pp`** | 多词搭配本身缺乏 CEFR 标签或标级偏低；给单词贴 `(C1/C2)` 标签后，两模型均机械偏向高标单词，进一步挤掉黄金搭配。 |
| **多任务过载 + 排序 (`V3 − V2`)** | `+4.0 pp` | `+1.26` | `0.0 pp` | 耗时翻倍（`4.68s → 10.98s`），金标搭配召回零提升。 |

> **方法注记**：实验中 `LE._lexicon_profile(lem)[3]` 并非 `is_awl` 布尔位，因此本报告仅依据准确的 `C1/C2`、`B1/B2`、多词搭配数、金标搭配召回率、原文保真与耗时下结论。

### 6.4 选词质量复核与后续重构方向

- **`V0` 并未因 `C1/C2` 标称占比高而偏离教学目的**：`gemma-4-31B` 在 `V0` 下每课 20 项中约半数（平均 `11.00` 项）为地道多词搭配，其余单词均为课文核心主干词；相比 `V3`（L14 受约束仅输出 13 项），`V0` 额外抓回了 `of the order of`、`at one-foot intervals`、`passed it on`、`out of curiosity`、`by far` 等高教学价值表达，且原文保真仍为 `100.0%`（耗时减半）。
- **`V0` 需由符号层兜底的两点**：
  1. **领域术语分流**：无 `domain_glossary` 分桶时会混入 `dust devils`、`squalls`、`eddies`、`carnivores`、`vertebrates` 等学科词；
  2. **过宽自由片语收敛**：如 `by far the more`、`on a day one month away`，需由符号层查 `pedlex.db` 标准化截齐至词典词条。
- **后续重构方向**：照搬语法 2-Stage 范式——**Stage 1 纯净 `Open Discovery`（无候选表、无 CEFR/AWL 标签，~`4.7s`）→ Stage 2 0-token 符号层查 `pedlex.db` 完成原文校验、词条对齐、短语标准化、`channel` 归类与 `domain_glossary` 分流**。

---

## 7. Pure Grammar 4-Option MCQ 消融实验与 `-t grammar` 落地（2026-12-28）

为验证本地 31B 模型（`gemma-4-31B-it-qat`）生成纯语法 4 选 1 MCQ 的能力边界，在 **14 项硬句法**（非谓语/语态、连接词/关系词/关联结构、倒装/虚拟/强调、比较/对比）+ **2 项负样本**（破折号插入语、尾随同位语修辞）上执行了对照实验，并由独立裁判 **`Qwen3.8-27B`** 盲解评审：

| 方案 | 输入字段 / 架构 | `PASS` | `single_fit` | 盲解一致 | L2 均分 | 干扰项 (`high / med / weak`) | 耗时 (14 题) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A`（胜出，已接入）** | `topic + pattern_formula + common_mistakes`（单次直出） | **`14 / 14`** | **`14 / 14`** | **`14 / 14`** | **`89.9`** | **`9 / 5 / 0`** | `21.8s` |
| **`A0`** | `topic + pattern_formula`（去 `common_mistakes`） | `13 / 14` | `14 / 14` | `13 / 14` | `88.0` | `10 / 3 / 1` | `18.0s` |
| **`A00`** | `topic ONLY`（去 `formula` 与 `mistakes`） | `12 / 14` | `14 / 14` | `14 / 14` | `84.1` | `3 / 9 / 2` | `18.2s` |
| **`B`** | 分流 + `gram_plan` + 最小对立拆解 | `13 / 14` | `13 / 14` | `14 / 14` | `84.5` | — | `36.3s` |

### 关键结论

1. **可测性分流门禁准确率 `16 / 16`（100%）**：`Parenthetical Emdash Interruption`（纯标点）与 `Appositive Noun Phrase`（修辞偏好）被精准拒绝，14 项硬句法全部放行。
2. **封闭句法空间 vs. 开放语义空间的架构分工**：
   - **开放语义（Vocabulary MCQ）**：需用 **Stem-First + 抽象 `distractor_plan` + `avoid_synonyms`** 抑制近义词双解；
   - **封闭句法（Pure Grammar MCQ）**：天然零语义近义词双解，**单次直出（`Arm A`）** 比多层拆解（`Arm B`）更快（`21.8s` vs `36.3s`）、更稳（`14/14` vs `13/14`）。
3. **三字段各司其职**：
   - 去掉 `pattern_formula`：`high` 干扰项从 **`10` 暴跌至 `3`**，退化为 `believing/believed/believe/to believe`、`so/such/too/very` 等送分题，甚至出现双空违反物理不变量。
   - 去掉 `common_mistakes`：语序类考点失去挖空锚点，`Fronted Negative Inversion` 从 **95 分 `high`** 跌至 **45 分 `REWRITE` 双解**（误挖情态动词 `should/will/can/do`）。
4. **生产落地**：新增独立题型 **`lexis quiz <Unit> -t grammar`**（[quiz_grammar_mcq.py](file:///home/byteuser/projects/lexis-wiki/librarian/linguistics_core/quiz_grammar_mcq.py) + [expert_audit_grammar.md](file:///home/byteuser/projects/lexis-wiki/librarian/prompts/expert_audit_grammar.md)），复用 `vocabulary.html` 4 选 1 讲义模板与 `Qwen3.8-27B` 盲解审计。
