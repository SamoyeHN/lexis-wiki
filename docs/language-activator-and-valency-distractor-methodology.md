# Language Activator、OALD Topics 与双构念配价排他干扰项生成架构指南

> **定位**：基于真实高阶单选题库（`2900 English Multiple-Choice Tests`）逆向工程与二语习得（SLA）测评理论，建立 Lexis Wiki 以 `pedlex.db` 为**单一真理源（Single Source of Truth, SSOT）**的下一代**分级双轨制干扰项生成与双构念配价排他（Dual-Construct Valency Gate）架构**。

---

## 1. 历史沿革与问题诊断（Why We Diverged）

### 1.1 三阶段演进的历史妥协
1. **早期（初代 LLM 自由生成）**：允许使用近义词作为干扰项，但由于缺乏形式化语法约束，LLM 经常生成具有模糊双解（Double-Key）的题干与干扰项。
2. **中期（过度防御一刀切）**：为了通过物理门禁（Level-1 Code Gate），将所有与 Target Word 意思相近的词（来自词网或同义词词典）全部打上永久黑名单（`global_synonyms` 强制排除），干扰项一律只从反义词（Antonyms）或形近词（Paronyms）里抓取。
3. **现状与深层缺陷**：
   - **近义词全禁**：导致 LDOCE 本地最精粹的 `Language Activator`（词汇激活器同义辨析库）被降级为“查杀黑名单”，里面的优质同概念近义词（如 `tempt` 对应的 `entice`, `lure`, `persuade`）被彻底封杀。
   - **CEFR 天花板拦截引发降级雪崩**：当牛津大词典（Oxford Thesaurus）提供了高级精准反义词（如 `tempt` 的反义词 `deter`, `dissuade`）时，由于它们在词典中被标记为 C2 级，被系统的 CEFR 天花板拦截代码（`_evaluate_antonym`）生硬切掉。
   - **回退至泛化上位词**：名额不足时被迫向 WordNet 上位词的兄弟节点回退，结果混入了如 `scare`（吓唬）和 `sell`（推销）等语义场发散的基础高频词，拉低了试题质量。

---

## 2. 真实题库（Exam2900）的命题哲学

在分析了 2,897 道源自陀思妥耶夫斯基等名家英译本的高级单选题后，出题专家的核心命题公式被证实为：
$$\textbf{Distractor} = \textbf{Extreme Surface Likeness (Same Concept/Field)} + \textbf{Absolute Syntactic Exclusion (Valency/Word-Order)}$$
**即：表面极像（同一概念场，高迷惑性）＋ 语法物理排他（配价/语序/搭配绝对冲突，保零双解）。**

---

## 3. 五大词性的出题与判定标准

### 3.1 动词（Verb）：非谓语与介词配价互斥（Valency Exclusion）
- **核心逻辑**：选项全部集中在同一心理/行为语用场，通过空格后紧跟的非谓语形式（`to do` vs `from doing`）或固定介词/小品词物理排除其余选项。
- **典型范式**：
  - `... that ______ her to yield ...` $\rightarrow$ 只有 **`tempted sb. to do`** 合法；干扰项 `discouraged / dissuaded / deterred` 全部强制跟 `from doing`，在配价上被秒杀。
  - `... ______ from mentioning ...` $\rightarrow$ 只有 **`refrain from doing`** 合法；干扰项 `deny`（直接加 `doing`，不加 `from`）、`constrain`（加 `sb to do`）物理排他。
  - `... ______ out that ...` $\rightarrow$ 只有 **`point out that`** 合法；干扰项 `refer` / `allude` / `advert` 必须跟介词 `to`（`refer/allude to`），绝不跟 `out that`。

### 3.2 名词（Noun）：外壳介词绑定与微观概念场（Shell & Contextual Field）
- **核心逻辑**：
  1. **惯用介词外壳排他**：选项意思极近，但通过空格前的定冠词或介词锁定唯一成语短语。
     - `... you are saying it on ______!` $\rightarrow$ 选项 `[deliberate, option, purpose, prepense]` $\rightarrow$ 唯一答案 **`on purpose`**（`deliberate` 为形容词，`prepense` 无此类用法）。
     - `... none of my ______!` $\rightarrow$ 选项 `[business, function, duty, role]` $\rightarrow$ 唯一答案 **`none of my business`**。
  2. **并列/转折情感极性对齐（Affective Polarity Alignment）**：
     - `... with ______ and animosity.` $\rightarrow$ 选项 `[hatred, benignity, goodwill, admiration]` $\rightarrow$ 由 `and` 连接强负面词 `animosity`，正面反义词瞬间排除，只有 **`hatred`** 合法。

### 3.3 形容词（Adjective）：表语介词管辖与语序冲突（Prepositional Government & Word-Order）
- **核心逻辑**：
  1. **表语介词管辖（Predicative Government）**：
     - `He was very ______ of making speeches.` $\rightarrow$ 选项 `[fond, attached, partial, keen]`。
     - **语法排他**：只有 **`fond of`**；`keen` 强制接 `on` 或 `to do`；`attached / partial` 强制接 `to`。
  2. **限定词与形容词语序冲突（Predeterminer vs Adjective Word-Order）**：
     - `... to tell the ______ truth?` $\rightarrow$ 选项 `[all, impaired, whole, partial]`。
     - **判定规则**：空格左侧是定冠词 `the`。`all` 属于前置限定词（Predeterminer），只能置于 `the` 之前（`all the`），绝对不能出现在 `the` 之后（`*the all` 语法错误）；只有形容词 **`whole`** 可以合法构成 `the whole truth`。
     - **反义词合围**：牛津大词典官方第一反义词 `partial`（部分/片面的）作为二元极性反向词。

### 3.4 副词（Adverb）：动词共现与半否定极性（Collocation & NPI Polarity）
- **核心逻辑**：
  1. **动词专用方式共现**：
     - `You are not ______ dressed.` $\rightarrow$ 选项 `[justly, properly, fairly, exactly]` $\rightarrow$ 专有搭配 **`properly dressed`**。
     - `... utter this thought ______ .` $\rightarrow$ 选项 `[aloud, silently, noiselessly, quietly]` $\rightarrow$ 发声动词固定搭配 **`utter/read/say aloud`**。
  2. **半否定词与不定代词极性槽位（Negative Polarity Item Gate）**：
     - `There was ______ anything personal ...` $\rightarrow$ 选项 `[scarcely, always, constantly, continuously]` $\rightarrow$ 后接 `anything` 强制要求前置否定环境，瞬间排除所有肯定频度副词，唯有 **`scarcely`**（$\approx$ almost not）兼容。

### 3.5 介词与短语动词（Preposition & Particles）：闭合小品词环（Closed Particle Web）
- **核心逻辑**：
  - `... house which had almost burnt ______ .` $\rightarrow$ 选项 `[up, in, out, down]` $\rightarrow$ 题干描述黑色骨架（black skeleton），只有 **`burn out`**（内部烧空）契合语境，排除 `burn down`（倒塌）与 `burn up`（化为灰烬）。
  - `... revenge myself ______ Versilov.` $\rightarrow$ 选项 `[at, on, by, because]` $\rightarrow$ 固定动词支配 **`revenge oneself on sb.`**。

---

## 4. 高阶干扰项引擎升级与 4 级级联池（Engineering Roadmap）

### 4.1 激活 Language Activator 逆向概念簇及覆盖率兜底级联
实测 `pedlex.db` 全库 38,173 条 `kind='article'` 词条中，`language_activator` 仅覆盖 **9,444 条（24.7%）**，`thesaurus` 仅覆盖 **4,540 条（11.9%）**（例如高频词 `conviction` 的 LLA 数量即为 0）。因此，B2–C2 高阶轨道**不能孤立依赖 LLA**，必须执行以下 **4 级级联候选池**：

1. **Tier 1（首选：LDOCE `language_activator` / `thesaurus`）**：当目标词存在 LLA 概念簇时，按 Locked Sense 释义与 Concept 标题的词元重合度对齐，提取兄弟 Exponents（如 `deliberately` $\rightarrow$ `on purpose`；`persuade` $\rightarrow$ `entice`, `lure`）。
2. **Tier 2（主力补缺：`oxford_thesaurus`）**：当 LLA/Thesaurus 缺失或不足时，无缝回落至 `pedlex.db` 现有的 `oxford_thesaurus` 表（覆盖 3.1 万+ 词条）：
   - `core_synonyms`：在**配价/搭配题**构念下经物理排他门禁放行后晋升为高混淆干扰项；
   - `antonyms`：作为极性对立干扰项的第一真理源。
3. **Tier 3（同场同级：`OALD 10 Oxford Topics`）**：提取同义项、同 POS、同 CEFR 等级的现代语义场同位词。
   - **Tier 3a（开放槽位形近/同缀混淆词：`get_orthographic_confusables`）**：保持 **100% 四词填空（Cloze MCQ）** 题型，不强行将开放槽位词转为释义题，也不要求本地小模型自行编造高难度排他语境；对无绝对句法锁的开放槽位（含通用 `of` / 形容词状语介词 `in`），采用 **「弹性反义词 + 形近/同缀混淆词 + 搭配共现补位」** 策略（不强制要求每个词都具备 CEFR 合规反义词），利用词义正交性在普通例句中天然避免双解。
   - **Tier 3b（分布语义场补全：`pedlex_collocation_peers`）**：针对 OALD 10 未覆盖的跨域/抽象词（如 `freedom`, `ability`, `awareness`, `attention`），基于 `ldoce.collocations`（剔除 `uncertain_ambiguous` 且要求 `shared_cues >= 2` 过滤单线索平局噪声）构建的二分图共现同位词表 `pedlex_collocation_peers`（**181,311** 条同词性排序关系）进行零硬规则语义召回，避免跌入无语义约束的盲兜底池。
4. **Tier 4（安全兜底：动态 8,102 核心词池）**：由 `_ensure_corpus_fallback_index` 提供最后兜底，彻底取代早期 WordNet 上位词兄弟节点遍历。

### 4.2 双构念分流与配价排他准入机制（Dual-Construct Valency Gate）
复用并扩展 [`distractor_guards_valency.py`](file:///home/byteuser/projects/lexis-wiki/librarian/linguistics_core/distractor_guards_valency.py) 中的 `evaluate_syntactic_slot_clash()`，严格区分两种测试构念：
1. **词义辨析题（`semantic_meaning`）**：要求 4 个选项**句法同构**（同可数性、同定/表位置、同及物性），杜绝考生不认识词义仅凭语法线索（如 `*a advice`、`*an awake man`）秒杀的应试送分漏洞（Test-Wiseness Giveaway）；近义词继续按双解黑名单拦截，干扰项依靠语境语义互斥（反义、反极性、同场异义）。
2. **配价/搭配辨析题（`valency_collocation`）**：当题干挖空边界具备强支配锚点（`____ sb to do`、`the ____ noun`、`be ____ of`、`____ anything`）时，允许 `Language Activator` / `oxford_thesaurus` 近义词进入，**当且仅当** `evaluate_syntactic_slot_clash()` 确认存在高混淆配价/语序冲突（介词管辖、非谓语型式、前置限定词、NPI 极性）才评定为 S 级干扰项；语法兼容者（真实双解）坚决拦截，低级冠词/定表送分项亦坚决拦截。
3. **三项物理防穿透不变量**：
   - 通用名词 `of` 后置修饰与形容词状语范围介词（如 `unparalleled in sporting history`）绝不触发伪 `unattested_prepositional_government_clash` 从而豁免近义词（防止 `extraordinary` 穿透双解门禁）。
   - 纯非具象名词在 `is_noun_ontology_compatible` 中强制拦截主含 `concrete_object` 义项的混合词（防止 `gas` 借冷门 `noun.state` 义项穿透抽象名词门禁）。
   - `_is_primarily_adj_or_verb` 拦截主词性为形容词/副词的边缘兼类词（如 `raw`），同时保留高频动名兼类词（如 `ruin`, `crash`）。

### 4.3 权威词典反义词的 CEFR 阶梯有界宽限（Bounded Antonym CEFR Exemption）
- 对于来自 `oxford_thesaurus` 或 LDOCE 原生反义词字段的词汇（如 `deter`, `dissuade`）：
  - **仅当题干语境（Passage Level）处于 B2 或 C1 时**，允许单次向上宽限 **最多 `+1` 个 CEFR 等级**，且**强制要求 `core_level >= 1`**（LDOCE 3000 核心词）；
  - 严禁因无上限豁免而将无星级（`core_level == 0`）的母语/GRE 生僻古僻词（如 `benignity`, `prepense`, `inveigle`）放进 B2 试卷，严格守住 `GEMINI.md` 双轨 CEFR 天花板。

---

## 5. 词典例句适度改动三大纪律原则（Controlled Example Adaptation Protocol）

为平衡“词典真实语料权威性”与“题干上下文排他充分性”，杜绝“孤立单句易双解”与“LLM自由造句失真”的两难困境，系统在例句微调与命题时必须严格执行以下三大纪律原则：

### 原则一：必须改动 —— 补齐排他性语法锚点（Anchor Transplantation）
- **问题根源**：词典原条例句通常仅用于解释词义，往往极短且省略了关键语法管辖成分（如只写 `He was fond.` 或 `He is keen.`），导致代入干扰项时无法在局部形成语法拒斥。
- **改动规范**：
  - 必须完整显式补齐该词在 LDOCE 锁定义项中的 `pattern_bundle` 骨架；
  - 例如将孤立表语改写为带有后置介词支配的完整结构：`He was very ______ of making speeches.`，使 `keen on`、`attached to` 在物理句法层面立刻失效。
  - **红线约束**：改动仅限修饰成分或扩展主谓从句，**严禁破坏或偷换词典锁定的原生搭配介词与补足语框架**。

### 原则二：必须改动 —— 嫁接二元对抗语境（Discourse Contrast Grafting）
- **问题根源**：孤立命题缺乏话语动机，导致反义词或近义词在弱语境下均能自圆其说。
  - 例如朗文原句：`It was months before the whole truth came out.`
  - 此时若直接挖空 `the ______ truth`，考生选用 `partial truth`（部分真相浮出水面）在逻辑上完全成立，产生严重语义双解。
- **改动规范**：
  - 必须前置或后置嫁接一个**具有强极性锚定功能的前提分句（Polarity Anchor Clause）**；
  - 范式重构：`I know everything about that. Do you want me to tell the ______ truth?`
  - 通过 `I know everything`（全知前提），在逻辑话语层面物理击毙 `partial`（部分），使 `whole truth` 成为唯一真理。

### 原则三：绝不改动 —— 核心挖空切片与搭配槽位（SlotFrame Invariance）
- **核心铁律**：题干挖空局部必须直接继承词典原比例句或高阶名家经典译文的局域语法切片（`SlotFrame`）。
  - 例如 `tempt` 锁定的搭配框架是 `... ____ [sb] to do [sth]`；
  - 题干的外围情境无论如何扩展（无论是陀氏的 `momentary cowardice` 还是现代生活语境），**核心的动词-宾语-不定式槽位结构绝对不许改变一个标记符**。
  - 彻底杜绝下游渲染层启发式猜测或重新组合造成的槽位漂移。

---

## 6. 二语习得（SLA）分级双轨制与 `pedlex.db` 单一真理源三支柱收敛架构

### 6.1 痛点诊断：为什么 WordNet 抽象本体分类（`noun.abstract`/`noun.act`）在真实测试中失效？

在早期架构中，系统高度依赖 WordNet 的概念本体树（Ontological Taxonomy，如 `noun.artifact`, `noun.cognition`, `noun.act`）与自建的小类规则来挑选干扰项。在工程实践中暴露出两大根本性缺陷：

1. **同类不同景（场景破碎性）**：
   - WordNet 是哲学概念分类体系，只回答“实体在物理世界属于什么”，完全不考虑人类生活情境（Situational Context）。
   - 在 WordNet 中，同一就医看病场景被割裂为不相通的抽象孤岛：`doctor` 归入 `noun.person`、`hospital` 归入 `noun.artifact`、`operation` 归入 `noun.act`、`medicine` 归入 `noun.substance`。
   - 当在 `hospital` 的空缺里寻找干扰项时，WordNet 的 `noun.artifact` 规则会给出 `bridge`、`computer`、`spoon`；即便收窄到 `medical_building`，抓出来的又往往是 19 世纪死词：`pesthouse`、`lazaretto`、`sanatorium`。
2. **规则补丁臃肿**：
   - 为过滤掉这些抽象层面的“合理荒谬项”，代码库不得不堆叠大量脆弱的硬编码规则，既增加维护负担，又极易在边缘 Case 产生误伤。

### 6.2 SLA 分级双轨制架构（Dual-Track SLA Distractor Architecture）

根据应用语言学与语言测试学（Language Testing）理论，二语考核具有显著的认知分水岭，系统必须实施严格的分级双轨制（全部收敛于唯一真理源 `pedlex.db`）：

```mermaid
flowchart TD
    TargetWord["🎯 目标词 + 锁定义项 (Locked Sense)"] --> CEFRGate{"CEFR 等级判定"}
    
    CEFRGate -->|"A1, A2, B1 (基础认知层)"| TrackA["轨道 A: 现代场景同位词 (Thematic Co-hyponym Track)"]
    CEFRGate -->|"B2, C1, C2 (高阶辨析层)"| TrackB["轨道 B: 近义辨析与双构念配价门禁 (Valency Track)"]
    
    subgraph TrackA_Detail ["A1-B1 基础轨: OALD 10 Oxford Topics (POS + CEFR 过滤)"]
        TrackA --> PickTopic["OALD 10 义项级 Topics (如 Transport by air / a1)"]
        PickTopic --> FilterPOS["强制同 POS + CEFR 天花板过滤"]
        FilterPOS --> CueGate["同位词鉴别线索门禁 + double_key_collision 复核"]
        CueGate --> OutA["输出: clinic, ambulance, subway 等现代同场景同位词"]
    end
    
    subgraph TrackB_Detail ["B2-C2 高阶轨: LLA + Oxford Thesaurus + 双构念门禁"]
        TrackB --> Cascade["4 级候选池: LLA/Thes -> Oxford Thesaurus -> OALD Topics -> 8102 核心词"]
        Cascade --> ValencyGate["Dual-Construct Valency Gate (区分词义辨析 vs 配价搭配)"]
        ValencyGate --> OutB["输出: 语义同构题干(防送分) OR 配价绝对排他(S级高混淆)"]
    end
```

#### 同位词鉴别线索门禁（Discriminative Cue Gate）
**关键纠正**：同位词（Co-hyponyms）**绝非“天然零双解”**。例如：
* *"She went to the ______ to see a doctor."* $\rightarrow$ `hospital` 与 `clinic` 完全双解；
* *"She decided to ______ the chicken for dinner."* $\rightarrow$ `cook / fry / boil / bake / roast / grill / steam` 全员双解。

因此，轨道 A 在选用同位词作为干扰项时，必须同时满足两条硬门禁：
1. **题干鉴别锚点门禁**：题干必须保留至少 1 个仅与目标词高度绑定、而排斥其他同位词的语义或搭配线索（例如测 `bake` 须带 `oven / cake`；测 `hospital` 须带 `emergency surgery / ambulance / overnight ward`）；
2. **后置全量防碰撞**：所有同位词干扰项仍须通过 `double_key_collision` 复核，未通过者退回极性反义词或跨子场主题词。

### 6.3 单一真理源（SSOT）三支柱收敛架构（PedLex v3: OALD 10 主库 + LDOCE 6 补充层）

> **当前生产口径（PedLex v3, `schema_version=3`）**：主词典骨架已切换为 **OALD 10（`oaldpex.mdx`）**（物理表名沿用 `ldoce` 以兼容旧代码），LDOCE 6 仅保留轻量的补充层（`freq_tags`、`S1–S3`/`W1–W3`、`grammar_boxes` 仅用于 Wiki 卡片与 Error Traps，`is_awl`；`language_activator` 在 `pedlex.db` v3 中已为 0 行）。同时，开放词类槽位的语义互斥干扰项已委托给无状态 `LexicalDistractorProposer`，按 `role` 统一组装（纯语义槽位 `2 opposite + 1 orthogonal` + 1-hop 同义词重叠门禁；`prep`/`gerund`/`to_inf` 配价槽位 `1 opposite + 2 valency_trap` 并放行近义异配价陷阱），并统一使用非裸 `Required Stem Frame` 作为 `slot_sentence`（与出题 100% 同源）。

为彻底避免在运行时同时维护 4–5 本词典带来的“多源同步地狱”，全系统放弃运行时接入 LLOCE、CALD 4 SMART 与 Merriam-Webster 2026，将全部语料资产**离线提纯收敛为 `pedlex.db` 内的三支柱单一真理源**：

| 保留支柱 | `pedlex.db` 存储形态 | 唯一正交职责 | 淘汰/退场资源 |
| :--- | :--- | :--- | :--- |
| **1. OALD 10（PedLex v3 核心主库）+ LDOCE 6 补充层** | `ldoce` 表（物理表名沿用：`senses`, `patterns`, `example_fragments`, `collocations`, `synonym_groups`, `OPAL` + LDOCE `freq_tags`/`grammar_boxes`/`is_awl`） | OALD 10 提供核心义项、显性 `patterns`、`example_fragments`、`collocations` 与 `synonym_groups`；LDOCE 6 仅补充 `S1–S3`/`W1–W3` 词频标签、`grammar_boxes`（Wiki 卡片与 Error Traps）与 `is_awl` | **淘汰 MW 2026**（偏母语 GRE，无 CEFR）；**退场 `language_activator`（0 行）**；**不保留 LLOCE 运行时** |
| **2. Oxford Synonyms 2nd** | `oxford_thesaurus` 表（清洗后 ASCII `10,505` 行，`1,590` 行含 `opposites`，按 `group_headword` 义项作用域隔离 + signpost 门控） | 1. 防双解黑名单（`core_synonyms`）<br>2. 极性反义词第一真理源（`antonyms`）<br>3. B2–C2 75% 长尾近义补缺与 MWU 替换池 | — |
| **3. OALD 10 Oxford Topics** | 离线注入 `ldoce.senses[i]["topics"]` 或轻量映射索引 | **A1–B1 现代场景同位词主力池**：覆盖 2026 现代词汇（`internet`, `app`, `recycle`），**原生按义项绑定 + 原生 CEFR 标签（`a1`–`c1`）**，运行时按同 POS + CEFR 过滤 | **淘汰 CALD 4 SMART**（避免维护两套重叠 Topic 体系） |

### 6.4 LLOCE（1981）的真实定位：仅作离线一次性 `syntax_codes` 补盲源，绝不进运行时

1. **为什么 LLOCE 不能作为 A1–B1 主力词表或运行时库？**
   - **时代断层严重**：《朗文多功能分类词典》（LLOCE）是 Tom McArthur 于 **1981 年**编纂的唯一一版（距今 45 年），实测 12 个现代 A1–B1 基础词中 `internet`, `email`, `website`, `laptop`, `smartphone`, `download`, `app`, `recycle`, `stressful`, `online` **10 个完全缺失**，且同一集合混有 C2 冷僻词（如 `E100` 含 `braise`, `baste`）及 MDX 解析串行脏词（如 `E100` 烹饪动词首条误混入名词 `opiate`）。
   - **无 CEFR 标签**：CEFR 于 2001 年发布，LLOCE 无任何 CEFR 分级。
   - **语法编码并非 PedLex v3（OALD 10）/ LDOCE 6 同源**：LLOCE 沿用 **1978 年 LDOCE 第 1 版**的字母数字代码（`[T1]`, `[F5]`, `[V3]`, `[Wa5]`）；而现代学习词典（LDOCE 6 / OALD 10）已彻底废弃该体系，实测 `pedlex.db` 中 `senses[].grammar` 为自然语言标签（`[transitive]`, `[only before noun]`），`syntax_codes` 当前均为 `[]`。
2. **唯一高价值用途：离线一次性注入 `ldoce.senses[i]["syntax_codes"]` 后即弃**：
   - 将 LLOCE 1981 的原子语法代码离线提纯、义项对齐后注入 `pedlex.db` 现成预留的 `ldoce.senses[i]["syntax_codes"]`，**精准补齐现有 OALD 10 / LDOCE 6 补充层的 4 处结构化盲区**：
     1. **`[Wa5]`**：1,000+ 条不可比形容词（强化 `get_gradability_rules`）；
     2. **`[F prep]` / `[F3]` / `[F4]` / `[F5]` / `[F6]`**：形容词表语介词及从句/非谓语补足语；
     3. **`[V3]` / `[T2]` / `[T4]` / `[T5]` / `[D1 for/to]` / `[L7]` / `[X7]`**：动词补足语型式矩阵；
     4. **`[GC]` / `[GU]`**：82+ 条集合名词主谓单复数规则（扩充 `get_collective_noun_ontology`）。
   - **注入必须遵守两条安全护栏**：
     - **OALD 10 主库绝对优先（只补盲、不覆盖）**：一旦 OALD 10 主库（及 LDOCE 6 补充层）已明确记录现代句法用法，绝不用 1981 年 LLOCE 限制覆盖；
     - **非对称聚合（防多义词误杀）**：正向句法能力（`V3`, `F5`, `D1_for`）可安全并入 `allowed_frames`；负向限制（`[A]`, `[F]`, `[Wa5]`, `[I∅]`）必须沿用 `get_word_gram_profile()` 的**全义项一致原则**——仅当该词性下所有义项均带该限制时才升格为词级禁令。

---

## 7. 双构念配价门禁与 LLOCE 离线代码映射参考（附录）

> **说明**：Section 7.1–7.4 为 **LLOCE（1981）离线解析映射参考表**，仅用于离线脚本将 1978 年代旧编码规范化写入 `pedlex.db` 的 `ldoce.senses[i]["syntax_codes"]`，供 [`distractor_guards_countability.py`](file:///home/byteuser/projects/lexis-wiki/librarian/linguistics_core/distractor_guards_countability.py) 中的 `get_word_gram_profile()` 读取。**OALD 10 / LDOCE 6 原生数据并不直接使用这些符号**。

### 7.1 形容词句法位置与管辖代码（LLOCE 离线映射参考）

| 代码标识 | 语法全称与位置定义 | 映射到 `get_word_gram_profile` 字段 | 典型词例与例句 |
| :--- | :--- | :--- | :--- |
| **`[A]`** | **Attributive only**（只作前置定语） | `only_before_noun`（全义项一致时） | `main` (`the main reason`), `utter` (`an utter fool`) |
| **`[F]`** | **Following the verb**（只作表语） | `not_before_noun`（全义项一致时） | `alive` (`He is alive.`), `awake` (`wide awake`) |
| **`[B]`** | **Both**（定语、表语皆可） | 无位置限制 | `loving`, `happy`, `clever` |
| **`[F prep]`** | **Following verb + Preposition** | `allowed_frames: F_<prep>` | `fond [F of]`, `keen [F on]`, `partial [F to]` |
| **`[F3]`** | **Following verb + `to do`** | `allowed_frames: F3_to_inf` | `afraid [F3]`, `certain [F3]`, `likely [F3]` |
| **`[F4]`** | **Following verb + `-ing`** | `allowed_frames: F4_ing` | `busy [F4]` (`busy writing`), `worth [F4]` |
| **`[F5]` / `[F5a]`** | **Following verb + `(that)`-clause** | `allowed_frames: F5_that` | `certain [F5]`, `aware [F5]`, `afraid [F5a]` |
| **`[F6]` / `[F6a]`** | **Following verb + `wh-` clause** | `allowed_frames: F6_wh` | `sure [F6a]` (`not sure whether...`) |
| **`[F7]` / `[F9]`** | **Following verb + Adj / Adv-Prep** | `allowed_frames: F7_adj` / `F9_adv` | `born [F7]` (`born blind`), `born [F9]` (`born in London`) |

### 7.2 动词型式代码矩阵（LLOCE 离线映射参考）

动词代码由**动词基本类型字母（Verb Type）** $\times$ **后接成分编号（∅, 1~9）**构成：
* **类型字母**：`I`（不及物）、`T`（单宾语及物）、`D`（双及物）、`V`（动词+宾语+非谓语/补语）、`L`（连系动词）、`X`（复合及物）。
* **补足语编号**：`∅`（无补足语）、`1`（NP）、`2`（`to do`）、`3`（`sb + to do`）、`4`（`-ing`）、`5`（`that` 从句）、`6`（`wh-` 从句）、`7`（形容词补语）、`8`（过去分词）、`9`（状语/介词短语）。
* **典型高价值映射**：`[V3]` $\rightarrow$ `V3_sb_to_inf`（`tempt sb. to do`）；`[D1 for]` vs `[D1 to]` $\rightarrow$ 双宾语介词切换；`[T4]` vs `[T2]` $\rightarrow$ `-ing` vs `to do` 排他；`[T5]` $\rightarrow$ `that` 从句。

### 7.3 名词数与可数性代码（LLOCE 离线映射参考）

| 朗文代码 | 语法定义 | 映射到 `pedlex` 约束 | 经典词例 |
| :--- | :--- | :--- | :--- |
| **`[C]` / `[U]`** | 可数 / 不可数名词 | `pure_countable` / `pure_uncountable` | `hospital [C]`, `advice [U]` |
| **`[S]` / `[P]`** | 只作单数 / 只作复数 | `singular_only` / `pure_plural` | `outset [S the]`, `scissors [P]` |
| **`[GC]` / `[GU]`** | 可数集合名词 / 不可数集合名词（强制复数谓语） | 扩充 `get_collective_noun_ontology` | `family [GC]`, `cattle [GU]`, `police [GU]` |
| **`[C9]` / `[U9]`** | 名词 + 特定介词短语/状语 | `allowed_frames: N_<prep>` | `proximity [U9 to]` |

### 7.4 词形屈折与不可比代码（LLOCE 离线映射参考）
* **形容词比较级**：`[Wa1]`（`-er/-est`）、`[Wa2]`（`-ier/-iest`）、`[Wa4]`（`more/most`）、**`[Wa5]`（绝对不可比形容词）** $\rightarrow$ 注入 `non_gradable: true`。
* **动词/名词屈折**：`[Wv4/Wv5/Wv6]`（动词规则/双写/不规则变化）、`[Wn1/Wn2/Wn3]`（名词复数变化）。

### 7.5 双构念物理排他算法（接入现有 `evaluate_syntactic_slot_clash`）

在 [`distractor_guards_valency.py`](file:///home/byteuser/projects/lexis-wiki/librarian/linguistics_core/distractor_guards_valency.py#L364) 现有的 `evaluate_syntactic_slot_clash()` 之上，按题目测试构念显式分流，杜绝“语义辨析题因语法漏洞送分”与“配价排他逻辑反转”：

```python
def evaluate_distractor_by_construct(
    target: str,
    candidate: str,
    slot_context: dict,
    construct_mode: str = "semantic_meaning",  # "semantic_meaning" | "valency_collocation"
) -> tuple[bool, str]:
    """
    双构念门禁：基于 OALD 10 (PedLex v3) + LDOCE 6 补充层 + 离线注入的 LLOCE syntax_codes，
    在现有 evaluate_syntactic_slot_clash() 之上按构念执行精确准入判定。
    """
    has_clash, clash_reason = LinguisticEngine.evaluate_syntactic_slot_clash(
        target=target,
        candidate=candidate,
        anchor=slot_context.get("anchor"),
        anchor_type=slot_context.get("anchor_type"),
        pos=slot_context.get("pos"),
        quote=slot_context.get("quote"),
    )

    if construct_mode == "semantic_meaning":
        # 构念 A（词义辨析题）：要求句法同构，禁止用低级语法错误充当干扰项（防应试送分）
        if has_clash:
            return False, f"Reject (Semantic Construct): syntactic giveaway clash -> {clash_reason}"
        return True, "Admitted: syntactically isomorphic semantic distractor."

    # 构念 B（配价/搭配辨析题）：
    # 1) 先拦截低级构词/数/定表位置送分项（如 a + [U]、[F] 置于名词前）
    if slot_context.get("is_giveaway_slot") and has_clash:
        return False, f"Reject (Low-level Giveaway): {clash_reason}"

    # 2) 高混淆配价冲突（介词管辖、to do vs -ing、predeterminer 语序、NPI 极性）：
    # 必须存在物理排他冲突才能准入近义词，否则视为双解风险拦截
    if has_clash:
        return True, f"Admitted (S-Tier Valency Distractor): {clash_reason}"
    return False, "Reject (Valency Construct): no syntactic clash -> double-key risk."
```

---

## 8. 朗文搭配框例句级词义消歧（Example WSD Alignment）与验证规范

### 8.1 搭配跨义项漂移（Sense Drift）的就地自愈根除

针对 LDOCE 6 中 2,225 个无显式义项锚点的通栏搭配框（`collobox`）以及外借/语料库搭配（`cross_collocations`），系统确立**“以搭配自带原比例句为上下文，两阶段 WSD 离线就地回写 `ldoce.data_json`”**的技术路径：

1. **单一真理源就地回写（In-Place Enrichment，不建平行分裂表）**：
   - 离线消歧结果直接回写进 `pedlex.db` 现有 `ldoce.data_json` 中每条 `collocations[bucket][i]` 与 `cross_collocations[i]` 的原生字段（`sense_idx`, `sense_indices`, `align_source`, `align_status`），不另建平行表 `pedlex_collocation_alignment`，保证全系统读取路径唯一。
2. **两阶段对齐与“宁缺毋滥”门槛**：
   - **Stage 1（符号句法与领域词门禁）**：依据介词管辖（`appeal for` vs `on appeal`）、补足语型式（`+ that` / `to do`）及强领域触发词锁定，标记 `align_source = "wsd_syntactic"`；
   - **Stage 2（1-Token 本地 LLM 仲裁）**：对句法同构的剩余搭配，构造闭环义项单选题由本地 LLM 输出单字母仲裁，标记 `align_source = "wsd_llm"`；
   - **安全隔离门禁**：置信度 Margin 低于校准阈值的模糊搭配强制标记 `align_status = "uncertain_ambiguous"`，物理隔离出题池，**绝不用于合成单选题**。

### 8.2 金集基准验证协议（Validation Protocol Before Locking）

在全量回写 `pedlex.db` 前，必须先执行严格的实验标定（严禁以理论估算替代实测指标）：
1. 从 2,225 个无锚点搭配框中分层抽样 **200 条人工标注金集**（覆盖高/中/低多义度名词、动词与形容词）；
2. 在金集上实测 Stage 1 召回率与精度、Stage 2 单阶段准确率，并据此校准 `uncertain_ambiguous` 的最佳 Margin 阈值（目标采纳精度 $\ge 99\%$）；
3. 评测报告与实测数据归档后再执行全库离线回写。

---

## 9. 释义核心属概念近义词拦截（Definitional Genus Gate）与介词宾语整块保留（Prepositional Object Retention）

### 9.1 释义核心词双解拦截门禁（Definitional Genus Gate）
- **SLA 理论依据**：在二语习得测评中，若干扰项属于目标词词典定义中的定义核心词（Defining Genus / Core Component），掌握目标词基础释义的学习者极易误判为同义双解或合法替换。
- **物理实现机制**（`distractor_guards_collision.py`）：
  - 通过 `_get_def_content_words` 抽取目标词与候选词定义中的过滤实词；
  - 若候选词 $d$ 出现在目标词 $t$ 的释义核心词中（例如 `freedom` 的定义 `"the right or ability to choose..."` 中包含 `ability`），或 $t$ 属于 $d$ 的释义核心词，全系统强制将 $d$ 判定为语义邻居（`near.add(d)`）；
  - 在介词槽位（`anchor_type == "prep"`）或开放槽位下，自动触发 `double_key_prep` 或 `double_key_slot` 物理拦截，100% 杜绝 `freedom` 与 `ability` 的同构双解。

### 9.2 介词后置搭配宾语完整保留（Prepositional Object Retention）
- **骨架切片病因根除**（`quiz_frames_slot_slicing.py`）：
  - 针对直接宾语动词搭配（4a）与前置修饰名词搭配（4b），原切片逻辑遗漏了对介词后置宾语的提取，导致 `freedom of choice` 退化为宽泛介词框架 `... have the more ____ of`，丢失了右侧强排他锚点 `choice`；
  - 统一在 4a 与 4b 切片出水口引入 `{_pobj_phrase(prep_after)}`，完整保留搭配后置语境（例如 `... have more ____ of choice`），天然激活固定搭配的单一解排他性（如 `*ability of choice` 在英语中绝对不合法）。

### 9.3 比较级修饰语冠词纯净化（Comparative Bare Determiner Invariant）
- **切片病句自愈**：
  - 当修饰语为 `more`, `less`, `much`, `enough`, `greater`, `further`, `little`, `fewer` 且真实例句无定冠词时，严禁向下层强制补充定冠词 `the`；
  - 消除不可数名词前拼接 `the more ____` 的语法瑕疵，输出自然真实的纯净题干。

### 9.4 处所名词本体互斥门禁（`facility_place` Ontology Guard）
- **负样本本体过滤**（`distractor_guards_valency.py`）：
  - 扩展 `is_noun_ontology_compatible`，当目标词为非处所名词时（如抽象属性 `freedom`），若候选词包含 `facility_place` 本体属性（如 `kingdom`，其在朗文和主要词义中属于国家/领域处所），立即物理拦截；
  - 彻底杜绝仅因词尾 `-dom` 同源而将 `kingdom` 等地缘/处所名词作为抽象状态名词干扰项的“送分假题”（Trivial Giveaway）瑕疵。

---

## 10. 三层跨界阻断机制（Three-Tier Cross-Domain Leakage Block）与义项主题门禁（Sense-Gated Oxford Topics）

### 10.1 义项主题锁定与字母序偏差根除（Sense-Gated Oxford Topics & Anti A-Z Bias）
- **病因分析**：
  - 原 `get_oxford_topic_peers` 纯以 Lemma 检索，导致多义词跨义项主题合并（如 `group` 合并 `business`、`music` 与 `people-in-society`；`plant` 合并 `business` 与 `plants-and-trees`；`bank` 合并 `geography` 与 `money`）。
  - SQL 原生 `ORDER BY t2.word` 带来致命的 A-Z 字母序偏差，使得任何涉及 `business` 主题的题目（即便真实语境是“一群学生”）始终首选 `ad`、`advert`、`advertisement` 等以 A 开头的干扰项。
- **物理自愈方案**（`pedlex_thesaurus.py`）：
  - **义项主题打分（Topic Sense-Gating）**：当目标词存在多个主题 slug 时，将上下文真实例句（`quote`）、锁定释义（`definition`）、WSD Synsets 及锚点词汇与各主题 slug 的词素重合度及主题内词汇覆盖率进行量化打分（排除目标词自身避免自投票），锁定真实语境的主题（例如将“a group of students”严格锁定至 `people-in-society`，杜绝 `business`）。
  - **难度逼近与确定性离散排序**：移除字母序 `ORDER BY t2.word`，改为三级元组排序 `(cefr_dist, def_rank, h)`：
    1. 候选词与目标词 CEFR 距离绝对值（`abs(cand_cefr - target_cefr)`），确保难度梯队紧密对齐；
    2. 朗文 1000/2000/3000 核心定义词优先标记（`is_defining`）；
    3. 基于 `target:cand` 的 CRC32 确定性哈希散列，实现全字母表的均匀离散，彻底消除 A-Z 头部聚焦。

### 10.2 动词本体超义项阻断门禁（`is_verb_ontology_compatible`）
- **理论依据**：WordNet 定义了 15 个动词顶级超义项（Supersenses / Lexicographer Files，如 `verb.communication`, `verb.change`, `verb.consumption`, `verb.weather` 等）。跨越极度不兼容语义原语（如将烹饪/物理变化类 `fry` 作为言语警告类 `warn` 的干扰项）会大幅削弱题目的 SLA 辨析效度，形成认知上不协调的“弱干扰项”。
- **物理门禁机制**（`distractor_guards_valency.py`）：
  - 提取目标词与候选动词的 WordNet Supersenses 及 Oxford Topics；
  - 对敏感动词域（`verb.communication`, `verb.consumption`, `verb.weather`, `verb.body`）实施强制超义项交集检查：交集为空时直接判定为不兼容（如 `warn` 属于 `verb.communication`，`fry` 属于 `verb.change`，交集为空拦截）；
  - 对 Oxford Topics 施加反向跨界规则（如建议/争论类主题严禁混入 `cooking-and-eating` 动词）。
  - 在全系统三大关口统一生效：
    1. `distractor_vocab_harvest.py`：Oxford Topics 候选抽取关口；
    2. `distractor_vocab_assembly.py`：通用组卷候选准入关口；
    3. `distractor_fallbacks.py`：动态语料库兜底第一通道与第二通道。

### 10.3 屈折对称性替换的三层渐进优选（Inflection Symmetry Concordance Priority）
- **机制重构**（`distractor_inflections.py`）：
  - 当目标动词为规则过去式/分词（`-ed` 结尾）时，为保证试卷四个选项在词尾形态上的完全对称，必须替换同形零标记动词（如 `let`, `cost`, `hit`, `set`）。
  - 摒弃以往直接调用通用字典兜底导致抓取 `fry` -> `fried` 的做法，重构为三层渐进优选流水线：
    - **Tier 1 (Oxford Topics 优先)**：优先从目标词锁定主题的候选池中抽取未使用动词（例如 `warn` 优先匹配 `suggestions-and-advice` 中的 `advise` -> `advised`, `suggest` -> `suggested`, `recommend` -> `recommended`）；
    - **Tier 2 (Corpus Fallback 兜底)**：若主题库无合适动词，调用语料库离散取样；
    - **Tier 3 (Supersense 硬门禁拦截)**：任何备选动词必须 100% 通过 `is_verb_ontology_compatible` 校验，并同步回写更新底层 `base_options` 与 `inflected`，确保题干蓝图与最终试卷一致。

---

## 11. 全等级 CEFR 地板门禁与精细化名词本体解耦（CEFR Floor Gate & Noun Ontology Isolation）

### 11.1 动态 CEFR 地板门禁（Dynamic CEFR Floor Gate）
- **核心痛点**：
  - 以往系统仅设立了 CEFR 天花板门禁（Ceiling Gate），防止低阶试卷出现超纲词，但在高阶（C1、C2）考核中，未设下限导致高阶词（如 C2 `proliferation`）被低阶小词（如 A2 `accident`、A1 `dog`、`car`）侵占，形成认知负荷塌陷（Cognitive Underload）。
- **物理地板公式**：
  $$\text{floor\_rank} = \max(1, \text{effective\_base\_rank} - 2)$$
  - **A1**（rank 1） $\rightarrow$ floor rank 1（A1，允许 A1–B1 基础词同行）；
  - **A2**（rank 2） $\rightarrow$ floor rank 1（A1，允许 A1–B1 基础词同行）；
  - **B1**（rank 3） $\rightarrow$ floor rank 1（A1，允许 A1–B2 词汇）；
  - **B2**（rank 4） $\rightarrow$ floor rank 2（A2，严禁 A1 极简词，允许 A2–C1）；
  - **C1**（rank 5） $\rightarrow$ floor rank 3（B1，严禁 A1、A2 词，允许 B1–C2）；
  - **C2**（rank 6） $\rightarrow$ floor rank 4（B2，严禁 A1、A2、B1 词，严格锁定 B2–C2 高阶梯队）。
- **权威词典 CEFR 优先锚定**：
  - 接入 `pedlex_oxford_topics` 中 13,901 条由牛津权威词典（OALD 10 / Oxford 3000 / 5000 / OPAL）标定的 CEFR 等级；
  - 多义词采用基底义项等级策略（`MIN(CEFR)`），确保 `school`、`car` 准确回锚为 A1，而单义高阶词 `proliferation` 稳定锁定为 C2。

### 11.2 名词精细化本体解耦（Macro-Process vs Discrete-Event vs Abstract-Attribute）
- **解耦依据**：
  - 原名词本体树将 `noun.process`、`noun.event`、`noun.act` 统一归入 `event_action`，导致宏观演变过程（`proliferation`，核扩散/扩散）与离散突发事件（`accident`，事故）在本体上被误判为同类互通；
  - 将 `abstract_attribute`（属性/状态）与 `event_action` 隔离，阻断如 `advantage`（优势/属性）被 `game`、`soccer` 等活动/事件充当干扰项。
- **重构映射体系**（`librarian/data/linguistic_rules.json` & `linguistic_rules_loader.py`）：
  - `noun.process` $\rightarrow$ `macro_process`（宏观连续过程，如 proliferation, growth, deterioration）；
  - `noun.event` $\rightarrow$ `discrete_event`（离散事件/事故，如 accident, meeting, disaster）；
  - `noun.act` $\rightarrow$ `event_action`（具体动作行为）；
  - `noun.attribute` / `noun.state` $\rightarrow$ `abstract_attribute`（抽象属性/特质，如 advantage, beauty, honesty）。
- **互斥矩阵约束（Forbidden Categories）**：
  - `macro_process` 严格互斥：`["discrete_event", "role_agent", "facility_place", "concrete_object"]`；
  - `abstract_attribute` 严格互斥：`["concrete_object", "role_agent", "event_action", "discrete_event"]`。
  - 从根本上确保 `proliferation` 绝不匹配 `accident`，`advantage` 绝不匹配 `soccer` 或 `accident`。

### 11.3 细分小众领域主题动态裁剪与不可数对比本体护栏
- **小众球类/棋牌主题动态裁剪（Niche Sports Topic Pruning）**：
  - 牛津词典将 `advantage` 的网球局末平分后占先（Advantage Server）划入 `sports-ball-and-racket-sports`。在非体育语境中，因上下文与 tennis/sports 零重合，原算法在零分平手时会保留该主题，导致候选池混入 `soccer`、`basketball`。
  - 新增动态裁剪：当候选主题包含小众球类/棋牌主题且同时存在非体育主题时，若题干与释义中均无体育关键词（`sport`, `game`, `match`, `tennis` 等），自动在打分前物理剔除小众球类主题，杜绝跨界污染。
- **不可数干扰项本体护栏（Uncountable Foil Guard）**：
  - 在 `distractor_vocab_assembly.py` 的可数/不可数对称性对比池（`countability_contrast_uncountable`）中，强行注入 `is_noun_ontology_compatible` 检查，彻底杜绝单复数对比机制跨界抓取不兼容名词（如将 `soccer` 作为 `advantage` 的不可数干扰项）。

### 11.4 介词后接动名词挖空切片自愈（Preposition Gerund Slicing）
- **切片规则**（`quiz_frames_slot_slicing.py`）：
  - 当题干为介词宾语结构（如 `He was recognized for saving lives`）时，解析引擎识别介词引导词（`pcomp`），强制将其还原为屈折动名词（`VBG`，`saving`）并保留后接直接宾语与修饰成分（`saving lives` / `saving many lives`）；
  - 彻底修复以往因底层词元过去分词还原导致的 `"... was ____ for saved"` 破损框架，产出纯正 SLA 原生框架：`"... was ____ for saving lives"`。

### 11.5 全等级主题同位词轨道解锁与元数据解耦（Universal Oxford Topics & Metadata Decoupling）
- **全等级门限废除（Abolishing `t_rank <= 3`）**：
  - 彻底移除以往在 Tier 3 中限制目标词必须为 A1–B1 的硬编码门禁（`if t_rank <= 3`）。
  - 将 Oxford Topics 全面放开给 B2、C1、C2 高级目标词（如 `treaty`），传入天花板等级 `target_ceiling = cefr_ceiling(t_cefr, "support")`，并结合已建立的 CEFR 地板门禁（`floor_rank = max(1, target_rank - 2)`）与本体护栏，安全汲取牛津 10 官方标定的同领域高级同位词（如 `negotiation`, `bribe`, `alliance`, `compromise`）。
- **干扰项机制元数据独立解耦**：
  - 摒弃将所有候选统一塞入 `tier0_ldoce_thesaurus` 的历史遗留逻辑，将主题同位词与拼写混淆词彻底解耦分流：
    - `tier0_ldoce_thesaurus` $\rightarrow$ `distractor_metadata: "ldoce_thesaurus"`（朗文原生同义词/概念群）
    - `tier0_oxford_topics` $\rightarrow$ `distractor_metadata: "oxford_topic"`（牛津主题同位词）
    - `tier0_orthographic_confusables` $\rightarrow$ `distractor_metadata: "orthographic_confusable"`（拼写形似混淆词）
  - 杜绝因元数据混淆导致的“朗文推荐托盘（tray）”误解。

### 11.6 名词通信/文本与资源本体闭环（Communication Text & Resource Ontologies）
- **本体补全**：
  - 针对 WordNet 26 个名词 Lexfile 中长期缺席映射的抽象/通信领域，新增专属本体原语：
    - `noun.communication` $\rightarrow$ `communication_text`（协议、条约、文件、报导、声明等文本/交流实义词）；
    - `noun.possession` $\rightarrow$ `possession_resource`（资产、资金、财产、债务等经济资源）；
    - `noun.time` $\rightarrow$ `temporal_unit`（年代、世纪、时期等时间维度）。
  - 在互斥矩阵（`forbidden_categories`）中，严密规定 `communication_text` 绝对互斥于 `concrete_object`（物理器具如 tray）、`event_action`（身体徒步如 trek）以及 `role_agent` / `facility_place`。
  - 彻底杜绝像 `treaty` 这样的话语/协议类名词被实体托盘（tray）或野外跋涉（trek）等无关语义原语渗透。

### 11.7 牛津主题语境语义相关度重排与多义词词形/领域对齐机制（Semantic Relevance & WSD Alignment）
- **牛津主题候选语境相关度重排（Oxford Topics Semantic Relevance Ranking）**：
  - 在牛津主题（Oxford Topics）同位词候选池中，以往仅依据 CEFR 等级距离与哈希排序（`cefr_dist, def_rank, h`），在等级相近时易导致表层特征无关词（如毛茸茸的 `furry`）凭借哈希碰撞挤掉物种濒危状态词（如 `endangered`）；
  - 在 `get_oxford_topic_peers` 中引入 `cand_rel_scores`：通过对候选词的朗文释义词元与当前题干、课标释义及语境锚点进行重合度打分（词元重合 + 4字符词干重合），并纳入多维排序元组 `(cefr_dist, -rel_score, def_rank, h)`；
  - 确保与物种存续语境密切匹配的词汇（如 `endangered`, `domesticated`）获得显著优先权，表层物理外观词（如 `furry`）自然落后。
- **多义词形态词干对齐与 WordNet 领域限定惩罚（Stem Alignment & Domain Mismatch Penalty）**：
  - 针对词根相同但词性屈折不同导致的语义重合失效（如课标释义包含动词 `exist`，而 WordNet 生物学义项 `extinct.a.01` 包含名词 `existence`），在 WSD 义项打分中引入 4 字符前缀词干对齐（`def_stems & s_stems`，剔除目标词自身词干），为匹配义项提供加分；
  - 识别 WordNet 释义首部的领域限定括号（如 `(of e.g. volcanoes)`），当上下文和课标释义中完全不包含该限定领域时，触发物理扣分（`penalty += 15`），彻底阻断地质火山义项（`extinct.s.02`）向生物物种题目的渗透，杜绝将 `active`（火山活跃）错误作为物种灭绝的反义词。
- **干扰项同词元屈折变体去重（Same-Lemma Foil Deduplication）**：
  - 在 `_assemble_vocab_distractors` 的 Slot 1 反义词装配与后续候选选择中，增加词元去重防护（`cls.lemma_of(ant) == cls.lemma_of(s)`）；
  - 杜绝同一题目的选项池中同时出现相同词根的屈折形态（如同时出现 `living` 和 `live`），保障 4 个选项各具独立、充分的辨析价值。

### 11.8 形容词前置搭配名词 CEFR 阶梯门禁（Adjective Collocation Head Noun CEFR Gate）
- **SLA 认知阶梯原则（Cognitive Scaffolding & Accessibility）**：
  - 当考核纯形容词（如 `compulsory`，B2 级）时，其核心考点为形容词本身的词义与反义辨析（`compulsory` vs `optional`），而非被修饰名词的专门行业语义；
  - 若搭配名词超出学习者所处的 CEFR 阶梯（如 `redundancy` C1 劳工法“强制裁员”），不仅学生认知负荷过载，LLM 亦极易因领域多义性将 `redundancy` 误解为“工程/安全冗余”而产生题干语义漂移。
- **符号层选例阶梯门禁**（`quiz_patterns.py`，`select_optimal_five_source_example`）：
  - 在前置定语修饰（Canonical pre-nominal `Adj + Noun`）的例句打分逻辑中，自动提取被修饰名词（Head Noun）并检测其 CEFR 等级；
  - **通识搭配梯次（$L_{noun} \le L_{target}$）**：当搭配名词为通用基础/中级词（如 `compulsory education`，`education` 为 A2），给予 **+35 分** 优先通识奖励，确保切出高辨识度框架（`... ____ education`）；
  - **超纲专有梯次（$L_{noun} > L_{target}$）**：当搭配名词为更高阶专业词（如 `compulsory redundancy`，`redundancy` 为 C1），施加 **-50 分** 认知超载惩罚，自动降权并避让特殊行业搭配；
- **全等级零蓝图膨胀自愈**：
  - 无需在 Prompt 蓝图中增加任何额外 `gloss`，纯靠符号层底层例句筛选自动完成最佳教学搭配锁定。全套金标与跨等级测试 100% 绿色通过。

### 11.9 PedLex v3（OALD 10 主干）运行时协同说明（2026-12-16）
- **OALD `synonym_groups` 同义词群双解防线与门禁顺序**：在 `distractor_guards_collision.py` 中，`are_oald_synonym_group_peers()`（`double_key_synonym_group`）置于 `evaluate_syntactic_slot_clash()` **之后**执行，确保存在硬句法/体貌冲突豁免（如 `quick glance` 排斥 `stare`）的候选不被误判为双解，同时无冲突的同群近义词（如 `duty` vs `obligation`）仍被严格拦截。
- **开放及物动词 2a/2b 实体宾语槽位精选**：依托 OALD 10 义项内嵌 `unbox="snippet"` 搭配与例句，优先选取非领属通用宾语（`poss=False > poss=True`）构建高可辨识度题干框架。
- **OPAL 学术/口语校准**：`OPAL W`（B1+）用于校准 `is_awl`，`OPAL S` 接入 `cefr_calibration.py` 的 `mode="spoken"` 口语豁免；Obsidian Wiki 卡片展示 `thesaurus_note` 与 `ipa`，不展示 `opal_badge`。
