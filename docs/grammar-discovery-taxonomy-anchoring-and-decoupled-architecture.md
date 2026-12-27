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
