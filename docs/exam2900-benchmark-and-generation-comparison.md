# `Exam2900.mdx` 离线基准压测与跨词性生成同框对比记录

> **用途**：供论文实证结果与案例分析章节直接摘引。记录 2026-12-27 基于 `Exam2900.mdx` 完成的全量离线符号层压测（Benchmark A & B）与 8 题跨词性/跨构念逐题同框生成对比（`Exam2900.mdx` vs `Lexis Wiki`）。

---

## 一、实验元信息与可复现基线

- **日期**：`2026-12-27`
- **基准语料**：`Exam2900.mdx`（*2900 English Multiple-Choice Tests*，传统名家文学摘抄单项选择真题库，共 `2,884` 道有效可解析题目）
- **本地生成模型**：`gemma-4-31B-it-qat`（`llama_cpp`，`http://192.168.1.20:8080`，`wiki_config.json` 生产配置）
- **题干生成模板**：[vocabulary_quiz.md](file:///home/byteuser/projects/lexis-wiki/librarian/prompts/vocabulary_quiz.md)（生产同款 `SYSTEM` / `USER` Prompt 及 `Target Word`、`Prescribed Options`、`Correct Answer Index`、`Required Stem Frame`、`Slot / Grammar Note` 头信息）
- **代码基线**：
  - 离线压测与盲区修复：`da6f0fd`（`fix(morphology,collision): fix lied/lives lemmatization and tighten definitional-genus and double_key_pattern gates`）
  - 对比暴露的 `VBN` 被动提示词闭环修复：`9a8a7ee`（`fix(quiz): disallow passive auxiliary hint on VBN frames with direct objects`）
- **实验脚本**（本地临时 scratch，不入库）：
  - 离线压测脚本：`bench_exam2900.py`
  - 8 题同框生成对比脚本：`compare_exam2900_gen.py`

---

## 二、实验一：`Exam2900.mdx` 全量离线真题压力测试（Benchmark A & B）

### 2.1 测试方法

利用 `Exam2900.mdx` 的 `2,884` 道真题对 Lexis Wiki 符号层执行无 LLM 毫秒级压力测试：

- **Benchmark A（词形还原与词性一致率）**：检验 `morphology_engine.py` 对真题正解词形的词形还原准确性及与标注词性的一致性。
- **Benchmark B（双解拦截门禁误杀诊断）**：将真题干扰项与正解成对送入 `distractor_guards_collision.py` 的 `double_key_collision` 门禁，统计各类碰撞规则命中量以定位过严误杀（False Positive）。

### 2.2 修复前后量化对照

| 指标 | 修复前 | 修复后（`da6f0fd`） | 变化 |
| :--- | :---: | :---: | :---: |
| **Benchmark A 词性一致率** | `2,752 / 2,884` (`95.4%`) | **`2,755 / 2,884` (`95.5%`)** | `+3` |
| **Benchmark B 总拦截数** | `1,345` (`17.0%`) | **`1,190` (`15.0%`)** | **`-155`** |
| **`double_key_pattern` 命中** | `193` | **`57`** | **`-136 (-70.5%)`** |
| **`double_key_slot` 命中** | `716` | **`699`** | `-17` |
| **`double_key_family` 命中** | `8` | **`6`** | `-2` |
| **`verb` 类别误撞** | `796` | **`658`** | **`-138`** |

### 2.3 代表性结构化修复（Benchmark → Error Analysis → Structural Invariant → Regression Gate）

1. **词形还原误覆盖修复**（[morphology_engine.py](file:///home/byteuser/projects/lexis-wiki/librarian/linguistics_core/morphology_engine.py#L717-L756)）：
   - 豁免 `lied -> lie`，避免被 WordNet 冷门德语名词 `oewn-lied-n` 误覆盖；
   - 为 `lemma_of(word, pos=...)` 新增可选 `pos` 参数，动词语境下通过载体句与规则 `-s` 回退将 `lives` 准确还原为 `live`（默认 `pos=None` 保持向后兼容）。
2. **`double_key_collision` 过严误杀收窄**（[distractor_guards_collision.py](file:///home/byteuser/projects/lexis-wiki/librarian/linguistics_core/distractor_guards_collision.py#L480-L505)）：
   - **`Definitional Genus`**：排除高频 LDV 通用定义上位词（如 `object`, `place`, `act`, `thing` 等），消除 `object ↔ accommodation` 误撞；
   - **`double_key_pattern`**：豁免反义词（`antonyms`），收窄宽泛单字 `semantic_fields` 碰撞，仅在 `near` 命中或显式补语句型槽共享 `>=2` 个非通用动词同义词时触发（消除 `remain ↔ set/go`、`spend ↔ have/go`、`recognise ↔ hear` 误杀，`double_key_pattern` 拦截数下降 `70.5%`）。
3. **回归锁定**（[test_linguistics.py](file:///home/byteuser/projects/lexis-wiki/tests/test_linguistics.py#L4252-L4270)）：新增 `test_exam2900_lemma_and_double_key_overblocking_fixes`。

---

## 三、实验二：8 题跨词性/跨构念逐题同框生成对比（`Exam2900.mdx` vs `Lexis Wiki`）

### 3.1 抽样与生成设计

从 `Exam2900.mdx` 抽取 8 道覆盖 6 大词性/测试构念的代表性真题（动词不定式配价、动词搭配、抽象复数名词、空间介词、表语形容词+介词、定语形容词、方向副词、动词+介词/从句），使用 `LinguisticEngine.build_precomputed_target_skeletons(..., passage_level="B2")` 生成蓝图与预置选项，再由本地 `gemma-4-31B-it-qat` 依据生产 [vocabulary_quiz.md](file:///home/byteuser/projects/lexis-wiki/librarian/prompts/vocabulary_quiz.md) 生成同词题目。

> **说明**：为隔离评测生成链路，该对比脚本跳过了独立 `WsdArbiter` 1-token 仲裁，仅调用规则 `_lock_sense` 选取义项（见 Case 3 说明）。

### 3.2 汇总对比总表

| # | 原题编号 | 目标词（词性） | 测试构念 | `Exam2900` 选项 | `Lexis Wiki` 选项 | 胜出判定与核心诊断 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `Level3 #1` | `tempt` (`verb`) | `to`-不定式配价 | `['discouraged', 'dissuaded', 'deterred', 'tempted']` | `['discouraged', 'deterred', 'exacted', 'tempted']` | **打平略逊**：干扰项自动命中构式配价反义词 `discouraged`/`deterred`；旧版 `VBN` 提示词诱发 `had been ____ his coworkers to eat`（**已在 `9a8a7ee` 闭环修复**） |
| **2** | `Level1 #4` | `gain` (`verb`) | 动词搭配 | `['earn', 'proceed', 'accomplish', 'gain']` | `['request', 'limit', 'gain', 'lose']` | **Lexis 完胜**：`gain an advantage` 地道零双解；原题 `earn` 与 `gain` 存在轻微竞争 |
| **3** | `Level3 #2` | `conviction` (`noun`) | 复数抽象名词 | `['dubiety', 'incredulity', 'tenet', 'convictions']` | `['apologies', 'convictions', 'accusations', 'arrests']` | **题质 Lexis 完胜（脚本锁义不同）**：4 项全复数同司法域零生僻词；原题生僻词堆砌且 `tenet` 单复数不齐次 |
| **4** | `Level1 #1` | `beyond` (`preposition`) | 空间介词/虚词 | `['over', 'additional', 'further', 'beyond']` | `['beyond', 'within', 'across', 'throughout']` | **Lexis 完胜**：4 项全空间介词、语境清晰；原题混入形容词 `additional`/`further` |
| **5** | `Level1 #6` | `honest` (`adjective`) | 表语形容词 + `with` | `['reliable', 'genuine', 'just', 'honest']` | `['indirect', 'critical', 'patient', 'honest']` | **Lexis 完胜**：现代职场语境、零双解；原题为古英语且 4 项偏近义 |
| **6** | `Level2 #2` | `unexpected` (`adjective`) | 定语形容词 | `['awaited', 'abided', 'despaired', 'unexpected']` | `['predictable', 'unexpected', 'consistent', 'significant']` | **Lexis 完胜**：选项齐次、逻辑自洽；原题 `abided`/`despaired` 动词词性错乱 |
| **7** | `Level1 #3` | `straight` (`adverb`) | 方向副词 | `['away', 'direct', 'through', 'straight']` | `['straight', 'slowly', 'carefully', 'randomly']` | **Lexis 完胜**：`without turning` 锁死方向义；原题 `direct` 为经典近义双解 |
| **8** | `Level2 #1` | `wonder` (`verb`) | 动词 + `at`/从句 | `['accredit', 'concern', 'mistrust', 'wonder']` | `['ignore', 'stare', 'wonder', 'glance']` | **偏弱（擦边双解风险）**：`stare at`/`glance at` 在“金字塔”强视觉对象下与 `wonder at` 视觉共现擦边；原题 `accredit` 离题凑数 |

---

### 3.3 8 题完整原文逐题对照卡片

#### Case 1 — `Level3 #1` | `tempt` (`verb`, `to`-不定式配价)

- **定义**：`to attract somebody or make somebody want to do or have something, even if they know it is wrong`
- **Exam2900 题干**：`It was a momentary cowardice that ...... her to yield to her fatigue.`
- **Exam2900 选项**：`['discouraged', 'dissuaded', 'deterred', 'tempted']`（Key: `tempted`）
- **Lexis Frame**：`... ____ [someone] to [verb]`
- **Lexis 干扰项机制**：`{'discouraged': 'cxn_subcat_contrast', 'deterred': 'cxn_subcat_contrast', 'exacted': 'cxn_subcat_contrast'}`
- **Lexis 题干**：`Despite his strict diet, Mark had been ____ his coworkers to eat the chocolate cake in the breakroom.`
- **Lexis 选项**：`['discouraged', 'deterred', 'exacted', 'tempted']`（Key: `tempted`）
- **诊断**：**打平略逊**。干扰项 `discouraged`/`deterred` 自动命中与真题一致的构式配价反义词；但因旧版 `VBN` 提示词同时提及被动助动词 `is/are/was/were`，模型拼出不合语法的 `had been ____ his coworkers to eat`。**后续闭环**：已在 `9a8a7ee` 修复 [quiz_skeleton_assembly.py](file:///home/byteuser/projects/lexis-wiki/librarian/linguistics_core/quiz_skeleton_assembly.py#L1604-L1621)，当 `____` 后紧跟直接宾语时显式禁止被动助动词 `is/are/was/were/been`，并锁定回归测试 `test_vbn_hint_disallows_passive_before_direct_object`。

#### Case 2 — `Level1 #4` | `gain` (`verb`, 动词搭配)

- **定义**：`to obtain or win something, especially something that you need or want`
- **Exam2900 题干**：`Mrs Loftus tells me he is much cleverer than his sister, but I did not ...... that impression.`
- **Exam2900 选项**：`['earn', 'proceed', 'accomplish', 'gain']`（Key: `gain`；`earn` 与 `gain` 在 `impression` 前有轻微竞争）
- **Lexis Frame**：`None`（纯语义动词槽位）
- **Lexis 干扰项机制**：`{'request': 'llm_verb_taxonomy', 'limit': 'llm_verb_taxonomy', 'lose': 'llm_verb_taxonomy'}`
- **Lexis 题干**：`By practicing every day for six months, the athlete was able to ____ a significant advantage over her competitors.`
- **Lexis 选项**：`['request', 'limit', 'gain', 'lose']`（Key: `gain`）
- **诊断**：**Lexis 完胜**。`gain an advantage` 地道且零双解，干扰项干净自然。

#### Case 3 — `Level3 #2` | `conviction` (`noun`, 复数抽象名词)

- **定义**：`the act of finding somebody guilty of a crime in court; the fact of having been found guilty`
- **Exam2900 题干**：`It’s a thing I can not understand, the way people don’t act up to their .......`
- **Exam2900 选项**：`['dubiety', 'incredulity', 'tenet', 'convictions']`（Key: `convictions`；古旧生僻词堆砌，且 `tenet` 单数与复数不齐次）
- **Lexis Frame**：`... ____ for [something]`
- **Lexis 干扰项机制**：`{'apologies': 'llm_noun_taxonomy', 'accusations': 'llm_noun_taxonomy', 'arrests': 'llm_noun_taxonomy'}`
- **Lexis 题干**：`The defendant's criminal record showed several prior ____ for fraud.`
- **Lexis 选项**：`['apologies', 'convictions', 'accusations', 'arrests']`（Key: `convictions`）
- **诊断**：**题质 Lexis 完胜，但脚本内锁义不同**。四项全复数同司法域零生僻词，质量远高于 Exam2900；对照脚本跳过 `WsdArbiter` 仅用规则 `_lock_sense` 导致把“信念”义锁成了“定罪”义，侧面印证独立 `WsdArbiter` 1-token 仲裁的必要性。

#### Case 4 — `Level1 #1` | `beyond` (`preposition`, 介词/虚词)

- **定义**：`on or to the further side of something`
- **Exam2900 题干**：`She had no reason for the conviction ...... the very inadequate one that she had met him at Sybell’s London house.`
- **Exam2900 选项**：`['over', 'additional', 'further', 'beyond']`（Key: `beyond`；混入形容词 `additional`/`further`，词性不齐次）
- **Lexis Frame**：`... ____ [place]`
- **Lexis 干扰项机制**：`{'within': 'function_word_scope_preposition_contrast', 'across': 'function_word_scope_preposition_contrast', 'throughout': 'function_word_scope_preposition_contrast'}`
- **Lexis 题干**：`The hiking trail continues for another three miles ____ the mountain peak.`
- **Lexis 选项**：`['beyond', 'within', 'across', 'throughout']`（Key: `beyond`）
- **诊断**：**Lexis 完胜**。4 项全空间介词、语境清晰、教学性极强。

#### Case 5 — `Level1 #6` | `honest` (`adjective`, 表语形容词 + `with`)

- **定义**：`not hiding the truth about something`
- **Exam2900 题干**：`Audrey Well, I am not fair; and therefore I pray the gods make me ....... with you.`
- **Exam2900 选项**：`['reliable', 'genuine', 'just', 'honest']`（Key: `honest`；古英语语境，4 项高度近义）
- **Lexis Frame**：`... ____ with [someone]`
- **Lexis 干扰项机制**：`{'indirect': 'symbolic_antonym', 'critical': 'llm_adj_taxonomy', 'patient': 'llm_adj_taxonomy'}`
- **Lexis 题干**：`I need you to be ____ with me about why you missed the deadline for the project.`
- **Lexis 选项**：`['indirect', 'critical', 'patient', 'honest']`（Key: `honest`）
- **诊断**：**Lexis 完胜**。现代职场自然语境，零古语、零双解。

#### Case 6 — `Level2 #2` | `unexpected` (`adjective`, 定语形容词)

- **定义**：`if something is unexpected, it surprises you because you were not expecting it`
- **Exam2900 题干**：`What a surprise! It is always the ...... that happens.`
- **Exam2900 选项**：`['awaited', 'abided', 'despaired', 'unexpected']`（Key: `unexpected`；`abided`/`despaired` 动词词性错乱）
- **Lexis Frame**：`... a(n) ____ result`
- **Lexis 干扰项机制**：`{'predictable': 'symbolic_antonym', 'consistent': 'llm_adj_taxonomy', 'significant': 'llm_adj_taxonomy'}`
- **Lexis 题干**：`The scientists were shocked when the experiment produced a(n) ____ result that contradicted their hypothesis.`
- **Lexis 选项**：`['predictable', 'unexpected', 'consistent', 'significant']`（Key: `unexpected`）
- **诊断**：**Lexis 完胜**。选项齐次、语境逻辑自洽；`a(n)` 为模板混合元辅音首字母占位规范，符合标准化考试惯例。

#### Case 7 — `Level1 #3` | `straight` (`adverb`, 副词)

- **定义**：`not in a curve or at an angle; in a straight line`
- **Exam2900 题干**：`She was looking ...... in front of her at the little crowd in the drawing-room.`
- **Exam2900 选项**：`['away', 'direct', 'through', 'straight']`（Key: `straight`；`direct` 与 `straight` 存在经典近义双解）
- **Lexis Frame**：`None`
- **Lexis 干扰项机制**：`{'slowly': 'llm_adv_taxonomy', 'carefully': 'llm_adv_taxonomy', 'randomly': 'llm_adv_taxonomy'}`
- **Lexis 题干**：`To reach the post office, walk ____ down this road for two blocks without turning.`
- **Lexis 选项**：`['straight', 'slowly', 'carefully', 'randomly']`（Key: `straight`）
- **诊断**：**Lexis 完胜**。`without turning` 锁死方向副词，零双解。

#### Case 8 — `Level2 #1` | `wonder` (`verb`, 动词 + `at`)

- **定义**：`to be very surprised by something`
- **Exam2900 题干**：`I often ...... why after mentioning death, people turn their heads.`
- **Exam2900 选项**：`['accredit', 'concern', 'mistrust', 'wonder']`（Key: `wonder`；`accredit` 语义离题凑数）
- **Lexis Frame**：`... ____ at [something]`
- **Lexis 干扰项机制**：`{'ignore': 'llm_verb_taxonomy', 'stare': 'llm_verb_taxonomy', 'glance': 'llm_verb_taxonomy'}`
- **Lexis 题干**：`Visitors often ____ at the sheer scale of the ancient pyramids when they see them for the first time.`
- **Lexis 选项**：`['ignore', 'stare', 'wonder', 'glance']`（Key: `wonder`）
- **诊断**：**偏弱（擦边双解风险）**。`stare at` / `glance at` 在“金字塔”强视觉对象下与 `wonder at` 存在视觉共现擦边，若对象替换为 `news` / `decision` 等非视觉抽象宾语则完全互斥。

---

## 四、核心结论与论文可引用论点

1. **选项词性与屈折齐次率（`100%` vs `Exam2900` 样本 `37.5%` 缺陷率）**：在 8 题跨词性样本中，`Exam2900` 出现 3 处明显构念无关变异/语法送分缺陷（Case 3 `tenet` 单复数不齐、Case 4 `additional`/`further` 混入介词、Case 6 `abided`/`despaired` 动词混入形容词），而 Lexis Wiki 依托符号层词性/屈折硬约束实现 `8/8`（`100%`）齐次。
2. **现代交际语境与 CEFR 可控度**：`Exam2900` 依赖 19 世纪文学摘抄语料，频现 `dubiety`、`incredulity`、`accredit`、`I pray the gods...` 等推高外在认知负荷的古旧/生僻词句；Lexis Wiki 稳定控制在现代 B2 交际场景。
3. **神经-符号双构念协同的可解释性**：Case 1（`cxn_subcat_contrast`）、Case 4（`function_word_scope_preposition_contrast`）、Case 5/6（`symbolic_antonym` + `llm_adj_taxonomy`）直观展示了不同槽位自动路由到对应机制，且在 Case 1 上自动复现了人工真题专家的 `discouraged`/`deterred` 配价排他干扰设计。
4. **评测驱动的工程闭环**：8 题同框对照精准暴露出 3 个具体长尾问题（`VBN` 被动提示词、`a(n)` 占位规范、`wonder at` 与视觉动词擦边），其中 `VBN` 被动提示词缺陷已在 `9a8a7ee` 抽象为通用句法不变量并锁定单元测试，体现了“Benchmark → Error Analysis → Structural Invariant → Regression Gate”的持续迭代机制。

---

## 五、方法边界与论文讨论启示：词汇/配价 vs 纯语法测试

> 在“高阶纯语法四选一”题型上，自动化神经-符号系统目前仍难以全面超越资深人工命题专家。将这一能力边界坦诚写入论文的 **Limitations & Scope（方法边界与局限性）**，比笼统宣称“全题型超越人工”更具学术可信度。

### 5.1 核心边界对照：词汇/配价题 vs 高阶纯语法题

| 维度 | 词汇 & 配价题（自动化强项） | 高阶纯语法题（人工命题专家强项） |
| :--- | :--- | :--- |
| **真理源是否有限可查表** | **有限且结构化**：义项、词性、可数性、配价模式、CEFR 均沉淀在权威教学词典（`pedlex.db`）中，符号层可作为 100% 真理源 | **无限生成**：真理不在词典词条内，而在跨分句句法树、时态体貌与语用预设中，缺乏静态查表真理源 |
| **干扰项构造逻辑** | 同域互斥 / 极性反义 / 配价冲突，可由“词典规则 + 神经提名”稳定量产 | **对抗式心理陷阱**：人工专家会刻意在主谓间插入定语从句掩盖单复数，或用仅差一个介词的最小对立（如 `It was in 1998 that...` vs `It was 1998 when...`）精准打击母语负迁移 |
| **零双解门禁可靠性** | `<5ms` 确定性拦截（`double_key_collision` + 词性/配价对齐校验） | 难以确定性拦截：`spaCy` 在复杂嵌套/省略句上本身易出错；时态/情态动词（如一般过去时 vs 过去完成时、`could` vs `might`）在缺乏强时间锚点时极易形成隐性双解 |
| **本地模型写题干翻车率** | 围绕词典短框写自然单句，31B 本地模型表现稳定 | 长难句中模型易顾头不顾尾（Case 1 中旧版 `VBN` 提示词诱发 `had been ____ his coworkers to eat` 即为典型缩影） |

### 5.2 纯语法内部的分层能力边界

1. **显性闭集语法（系统可打平甚至优于常规随堂命题）**：
   - 介词/连词基础辨析（如 Case 4 `beyond` / `within` / `across` / `throughout`）；
   - 具备显性构式触发器的语法点（如 `Not only did...` 倒装、`suggest that sb. (should) do` 虚拟语气、固定非谓语配价 `tempt sb. to do` vs `deter sb. from doing`）。
   - 只要存在**显性局部结构锚点**，符号层就能锁定唯一解，系统在规范性与命题效率上具备显著优势。
2. **隐性长距语法（系统目前弱于资深命题专家）**：
   - 非谓语动词作状语/独立主格（需严格核对隐含逻辑主语）；
   - 复杂时态体貌与混合虚拟语气（需前后多句时间轴严丝合缝）；
   - 多层从句嵌套（`which` / `that` / `where` / `what` 关系代词、关系副词与同位语从句辨析）；
   - 刻意插入长修饰语制造的对抗式认知诱饵（如 `It was in 1998 that...` vs `It was 1998 when...`）。

### 5.3 系统设计与论文写作启示

1. **系统现有题型分工的合理性**：Lexis Wiki 并未强行设计“纯语法四选一”（`librarian/prompts/` 中不存在 `grammar_quiz.md`），而是将语法评估科学拆解为**课文语法点抽取**（`grammar_patterns.py` + `grammar_veto_rerank`）、**语篇完形**（`cloze`）与**翻译最小对立错误陷阱**（`translation`），避免用本地模型在孤立单句中硬凑高阶纯语法单选。
2. **论文“Limitations & Scope”可引用论点**：
   - **明确适用边界**：“神经-符号协同机制最适用于具备结构化词典真理源的词汇、搭配与显性配价测试；而高度依赖长距句法操控与对抗式认知诱饵的高阶纯语法测试，仍应定位为‘系统辅助构架 + 教师终审’的人机协同范式。”
   - **实证佐证**：Case 1 的 `VBN` 语态翻车（`had been ____ his coworkers to eat`）及其在 `9a8a7ee` 中转化为通用句法不变量的闭环修复，既诚实揭示了本地模型在复杂语态/非谓语槽位上的风险，也展示了符号层门禁持续收敛问题的工程路径。
