# Language Activator 与真实高阶单选题库（2900 Tests）干扰项生成架构指南

> **定位**：基于真实经典单选高考试题库（`2900 English Multiple-Choice Tests`）逆向工程与分析，建立 Lexis Wiki 下一代**基于 Language Activator 与配价/语序物理排他（Valency & Word-Order Clash）的高辨析度干扰项生成机制**。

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
- **核心逻辑**：选项全部集中在同一心理/行为语用场，通过空格后紧跟的非谓语形式（`to do` vs `from doing`）或小品词物理排除其余选项。
- **典型范式**：
  - `... that ______ her to yield ...` $\rightarrow$ 只有 **`tempted sb. to do`** 合法；干扰项 `discouraged / dissuaded / deterred` 全部强制跟 `from doing`，在配价上被秒杀。
  - `... refrain ______ mentioning ...` $\rightarrow$ 只有 **`refrain from doing`** 合法；干扰项 `deny`（只能加 doing）、`constrain`（加 to do）物理排他。
  - `... point ______ that ...` $\rightarrow$ 只有 **`point out that`**；干扰项 `refer to / allude to / advert to` 必须跟 `to`，绝不跟 `out that`。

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

## 4. 下一代干扰项引擎升级实现路线（Engineering Roadmap）

### 4.1 激活 Language Activator 逆向概念簇（Concept-to-Exponents Harvesting）
- 检索到 Target Word 时，读取其在 `pedlex.db` 中对应 Sense 的 `language_activator` 概念列表（如 `deliberately`, `to persuade someone`）；
- 将同一 Concept 下的兄弟 Exponents（如 `deliberate`, `on purpose`, `entice`, `lure`）提取为黄金干扰项候选集，替换掉容易发散的 WordNet 上位词遍历。

### 4.2 配价排他型近义词准入机制（Valency-Guarded Synonym Admission）
- **核心算法**：
  1. 若候选词属于 `Language Activator` 近义词，暂不直接丢弃；
  2. 探测题干挖空左右边界是否存在强支配结构（如 `____ sb to do`, `the ____ noun`, `be ____ of`, `____ anything`）；
  3. 检验候选词在 `pedlex.db` 中的 `patterns` 或词性：
     - **若与题干语法产生绝对物理冲突**（如候选词强制 `from doing`，或候选词为 `predeterminer`），**立即准入并评定为 S 级高辨析度干扰项**；
     - **若语法完全兼容**（存在真正双解风险），坚决拦截剔除。

### 4.3 权威词典反义词的 CEFR 阶梯宽限（Thesaurus CEFR Exemption）
- 对于来自 Oxford Thesaurus 或 LDOCE 原生反义词字段的词汇（如 `deter`, `dissuade`）：
  - 只要题干语境（Passage Level）处于 B2/C1，豁免单次跨级惩罚，防止优质高阶辨析词被生硬截断后回退至垃圾词。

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

## 6. 二语习得（SLA）分级双轨制与朗文 LLOCE（多功能分类词典）引入架构

### 6.1 痛点诊断：为什么 WordNet 抽象本体分类（`noun.abstract`/`noun.act`）在真实测试中失效？

在早期架构中，系统高度依赖 WordNet 的概念本体树（Ontological Taxonomy，如 `noun.artifact`, `noun.cognition`, `noun.act`）与自建的小类规则来挑选干扰项。在工程实践中暴露出两大根本性缺陷：

1. **同类不同景（场景破碎性）**：
   - WordNet 是哲学概念分类体系，只回答“实体在物理世界属于什么”，完全不考虑人类生活情境（Situational Context）。
   - 在 WordNet 中，同一就医看病场景被割裂为不相通的抽象孤岛：
     - `doctor` 归入 `noun.person`
     - `hospital` 归入 `noun.artifact`
     - `operation` 归入 `noun.act`
     - `medicine` 归入 `noun.substance`
   - 当在 `hospital` 的空缺里寻找干扰项时，WordNet 的 `noun.artifact` 规则会给出 `bridge`、`computer`、`spoon`；即便收窄到 `medical_building`，抓出来的又往往是 19 世纪死词：`pesthouse`（隔离所）、`lazaretto`（传染病院）、`sanatorium`（疗养院）。
2. **规则补丁臃肿**：
   - 为过滤掉这些抽象层面的“合理荒谬项”，代码库不得不堆叠大量脆弱的硬编码规则（如针对 `abstract`、`cognition`、`feeling` 的 if-else 补丁），既增加维护负担，又极易在边缘 Case 产生误伤。

### 6.2 SLA 分级双轨制架构（Dual-Track SLA Distractor Architecture）

根据应用语言学与语言测试学（Language Testing）理论，二语考核具有显著的认知分水岭，系统必须实施严格的分级双轨制：

```mermaid
flowchart TD
    TargetWord["🎯 目标词 + 锁定义项 (Locked Sense)"] --> CEFRGate{"CEFR 等级判定"}
    
    CEFRGate -->|"A1, A2, B1 (基础认知层)"| TrackA["轨道 A: 场景语义场同位词 (Thematic Co-hyponym Track)"]
    CEFRGate -->|"B2, C1, C2 (高阶辨析层)"| TrackB["轨道 B: 近义词配价辨析 (Valency Exclusion Track)"]
    
    subgraph TrackA_Detail ["A1-B1 基础轨: 朗文 LLOCE + 牛津 Topics 场景同位项"]
        TrackA --> PickLLOCE["朗文 LLOCE 集合 (如 B179 医疗场所 / E100 烹调动词)"]
        PickLLOCE --> MatchPOS["强制严格词性隔离 (同 POS)"]
        MatchPOS --> FilterA1B1["CEFR A1~B1 阶梯约束"]
        FilterA1B1 --> OutA["输出: clinic, ward, surgery 等同场景同位词"]
        noteA["天然零双解争议、零生僻超载、全真题情境质感"]
    end
    
    subgraph TrackB_Detail ["B2-C2 高阶轨: Language Activator + Oxford Thesaurus 配价排他"]
        TrackB --> PickActivator["Language Activator 逆向概念簇 + Oxford core_synonyms"]
        PickActivator --> ValencyGate["LDOCE/OALD 物理排他门禁 (into vs of / to do vs doing)"]
        ValencyGate --> OutB["输出: 表面极像 + 局部语法绝对排他的高混淆干扰项"]
        noteB["考查微观语用、介词支配与非谓语型式"]
    end
```

### 6.3 朗文多功能分类词典（LLOCE）的技术特性与定位

* **辞书源流**：由英国当代著名应用语言学家 **Tom McArthur** 编纂的《朗文当代英语分类词典》（*Longman Lexicon of Contemporary English*, 简称 **LLOCE**）。
* **物理位置**：`D:\English\Dictionary\mdx\Longman\朗文多功能分类词典（英英‧英汉双解）`（4.4MB MDX，18,856 核心交际词条）。
* **知识组织结构**：
  - 全书划分为 **14 个生活情境大类（A 到 N）**（如 `A: Life and living things`, `B: The body & welfare`, `E: Food, drink & farming`, `F: Feelings & emotions` 等）；
  - 大类下拆解为细分编号集合（Set Code，如 `B179`, `E100`, `E123`, `F27`）。

#### LLOCE 对比传统词典的三大绝对优势

1. **严格的词性纯净度（POS Purity）**：
   - 与牛津 Topics（在同一个主题下混杂名词、动词、形容词）不同，LLOCE 的每个集合在标题中就锁死了词性：
     - `E100 verbs 动词: cooking 烹调` $\rightarrow$ 纯动词：`[cook, fry, boil, stew, braise, simmer, poach, scramble, steam, bake, roast, grill, baste, barbecue]`
     - `E123 nouns 名词: persons making and serving food 厨师与侍者` $\rightarrow$ 纯职业名词：`[cook, chef]`
     - `B179 nouns 名词: medical places, etc 医疗场所等` $\rightarrow$ 纯场所名词：`[hospital, clinic, ward, surgery, consulting room, waiting room, sickbay, ambulance, stretcher]`
   - 彻底消除了跨词性筛选的清洗成本与误匹配风险。
2. **句法语法编码（Grammar Codes）天然同源**：
   - LLOCE 采用与我们核心知识库 `LDOCE 6` 完全一致的经典语法编码体系（如 `[T1]` 及物单宾语、`[I∅]` 不及物、`[D1 for]` 双宾语、`[C/U]` 可数性）。
   - 提取出来的候选干扰项，直接附带原生配价标识，零转换成本融入系统的配价排他门禁。
3. **词条规模高度克制（18,856 核心交际词）**：
   - 剔除了未经验证的生僻死词与专业冷僻术语，所有词条均落在 ESL/EFL 中高频认知阶梯内，天然免疫认知超载。

### 6.4 数据库表结构设计与运行时接口规范

为保障毫秒级调用，系统规划将 LLOCE MDX 离线预编译为 `pedlex.db` 中的静态只读表：

```sql
-- 1. LLOCE 集合元数据表
CREATE TABLE pedlex_lloce_sets (
    set_code TEXT PRIMARY KEY,        -- 如 'B179', 'E100'
    major_cat TEXT NOT NULL,          -- 如 'B', 'E'
    cat_title_en TEXT NOT NULL,       -- 如 'Diseases and ailments'
    set_title_en TEXT NOT NULL,       -- 如 'medical places, etc'
    pos TEXT NOT NULL,                -- 规范化词性: 'noun', 'verb', 'adj', 'adv'
    headwords_json TEXT NOT NULL      -- 词条数组 JSON: ["hospital", "clinic", "ward", "surgery", ...]
);

-- 2. 单词到集合的双向映射索引表
CREATE TABLE pedlex_lloce_index (
    word TEXT NOT NULL,
    pos TEXT NOT NULL,
    set_code TEXT NOT NULL,
    sense_title TEXT,
    PRIMARY KEY (word, pos, set_code)
);
CREATE INDEX idx_lloce_lookup ON pedlex_lloce_index (word, pos);
```

#### 运行时获取同位干扰项的标准流程（Python 接口）：

```python
def get_thematic_co_hyponyms(word: str, pos: str, locked_sense_def: str = "", limit: int = 3) -> list[str]:
    """
    针对 A1-B1 词汇，从 LLOCE 获取同场景、同词性同位干扰项（Co-hyponyms）。
    1. 查询 pedlex_lloce_index 获取该 word#pos 所属的 set_code 列表；
    2. 若存在多集合（多义项分流），根据 locked_sense_def 计算词义重合度确定最佳 set_code；
    3. 从 pedlex_lloce_sets 提取该集合的候选词，剔除自身；
    4. 结合 cefrpy 校验候选词 CEFR 等级 <= 题干目标等级，返回最佳 3 个干扰项。
    """
    ...
```

### 6.5 四大词汇资源协同分工总谱

通过整合 LLOCE，Lexis Wiki 形成了覆盖全 CEFR 梯度的完整词汇生成与防御矩阵：

1. **A1 ~ B1 基础层场景干扰项**：以 **朗文 LLOCE** 为主力（同场景、同词性、高频生活交际词），辅以 **牛津 Topics**（带严格 `_level=a1/a2/b1` 标签）与 **剑桥 SMART Pills**（微观功能意图）作语义场补充；
2. **B2 ~ C2 高阶层微观辨析项**：以 **朗文 Language Activator**（逆向概念近义词簇）为核心源，配合 **配价与语序绝对物理排他门禁（Valency Exclusion Gate）**，实现表面极像但语法绝对唯一的专家级命题；
3. **二元对抗极性干扰项（Antonyms）**：以 **Oxford Thesaurus**（牛津学习者同义词词典，义项级经典反义对）为最高权威，直接锁定鲜明对立的经典反向选项。


