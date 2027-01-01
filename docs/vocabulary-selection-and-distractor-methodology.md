# Pedagogical Vocabulary Selection, Collocation & Distractor Methodology

> **Purpose**: Single authoritative technical specification of the multi-tiered linguistic algorithms in Lexis Wiki — covering candidate extraction, contextual POS resolution, definition-locked WSD, optimal authentic example pre-selection across parts of speech, cloze slot frame slicing, valency cascading, and psychometric distractor generation.

---

## 📋 Table of Contents
1. [Candidate Selection & Three-Gate Pipeline ("宁缺勿滥")](#1-candidate-selection--three-gate-pipeline-宁缺勿滥)
2. [Contextual Grounding & Syntactic POS Resolution Hierarchy](#2-contextual-grounding--syntactic-pos-resolution-hierarchy)
3. [Two-Stage Neuro-Symbolic WSD & Domain Register Penalty](#3-two-stage-neuro-symbolic-wsd--domain-register-penalty)
4. [Pure OALD 10 Example Pre-Selection & 4-Tier Minimal Pair Architecture](#4-pure-oald-10-example-pre-selection--4-tier-minimal-pair-architecture)
5. [Linguistic Principles of Optimal Example Selection across Parts of Speech](#5-linguistic-principles-of-optimal-example-selection-across-parts-of-speech)
   - [5.1 Nouns (名词精选例句的语言学原理)](#51-nouns-名词精选例句的语言学原理)
   - [5.2 Verbs (动词精选例句的语言学原理)](#52-verbs-动词精选例句的语言学原理)
   - [5.3 Adjectives (形容词精选例句的语言学原理)](#53-adjectives-形容词精选例句的语言学原理)
   - [5.4 Adverbs (副词精选例句的语言学原理)](#54-adverbs-副词精选例句的语言学原理)
   - [5.5 Multi-Word Expressions & Idioms (多词短语与习语精选例句的语言学原理)](#55-multi-word-expressions--idioms-多词短语与习语精选例句的语言学原理)
   - [5.6 Prepositions & Function Words (介词与功能词)](#56-prepositions--function-words-介词与功能词)
6. [Valency Cascades & Single-Fit Collocational Anchors](#6-valency-cascades--single-fit-collocational-anchors)
7. [Distractor Generation Architecture & Universal Double-Key Guard](#7-distractor-generation-architecture--universal-double-key-guard)
8. [Eight Lexico-Syntactic Construction Families](#8-eight-lexico-syntactic-construction-families)
9. [Nine Multi-Word Unit (MWU) Slicing Families](#9-nine-multi-word-unit-mwu-slicing-families)
10. [Per-POS Distractor Refactoring & Guardrails](#10-per-pos-distractor-refactoring--guardrails)

---

## 1. Candidate Selection & Three-Gate Pipeline ("宁缺勿滥")

Candidate words and multi-word expressions extracted from authentic lesson passages (and syllabus wordlists) must pass a strict **Three-Gate Quality-Over-Quantity Pipeline** before entering the final vocabulary pool or assessment blueprint. **Hardcoded Python dictionaries (`curated_examples`, `priority_sense_examples`, `supplemental_vocab_senses`) are permanently prohibited** so dictionary gaps and retrieval bugs are never silently masked.

```
[ Candidate Pool (Syllabus + Passage Mining) ]
                      │
                      ▼
┌───────────────────────────────────────────────────────────┐
│ Gate 1: Sense Locking (Top-K Symbolic + 1-Token LLM WSD)  │
│ - Locks exact contextual Sense in pedlex.db (or WordNet) │
│ - Enforces POS hard gate, syntactic subcat, & domain cues │
└───────────────────────────────────────────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────────────────────┐
│ Gate 2: Sense-Isolated Authentic Example Gate             │
│ - Polysemous: MUST draw examples from locked Sense itself │
│ - Monosemous: Locked sense examples + inflection search   │
│ - Missing example? ──► 🗑️ DROP & REPLACE                  │
└───────────────────────────────────────────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────────────────────┐
│ Gate 3: Collocational Anchor & Zero Double-Key Screening  │
│ - Verifies single-fit anchor & 0 synonym collision        │
│ - No anchor / synset clash (e.g. crossbreed/hybridize)?   │
│   ──► 🗑️ DROP & REPLACE                                   │
└───────────────────────────────────────────────────────────┘
```

### 1.1 The Five Categories of Excluded / Re-Routed Items
1. **Example-Less Domain Verbs & Run-On Derivatives (🗑️ Drop & Replace)**:
   - Words with a definition in `pedlex.db` or WordNet but **0 authentic dictionary or corpus examples** (e.g., `hybridize`, `crossbreed`, `domesticate`, `adulation`, or unattested run-on derivatives like `carpooling`, `seamlessly`, `comradely`, `weightlessness`).
   - Genuinely example-less items are deterministically dropped (`[DROP_INCOMPLETE_LEXICON]`) and replaced by fully attested candidates from the passage, preventing anchor-less quiz questions and ambiguous synonym collisions.
2. **Transparent Free Word Combinations (🗑️ Drop & Replace)**:
   - Compositional phrases lacking a lexicalized multi-word entry in `pedlex.db` (e.g., `passenger plane`, `new generation`, `family member`, `put into the atmosphere`) are rejected at the expression gate.
3. **Inflected Multi-Word & Collocation-Box Idioms (✅ Recovered via Algorithmic Retrieval)**:
   - Authentic idioms and phrasal verbs whose examples appear in inflected surface forms (`passed away`, `stood for`, `showed up`) or across other entries are retrieved automatically via inflection-aware `search_corpus_examples` and WordNet multi-word lookup.
   - Idioms stored inside `COLLOCATIONS` boxes with inline `gloss` definitions (e.g., `peace of mind` under `peace`) or cross-entry pointers (`pros and cons` under `pro_1` $\rightarrow$ `con_3`) resolve directly to authentic sense definitions without string guessing.
4. **Polysemous Sense-Example Desynchronization (✅ Prevented via Sense Isolation)**:
   - If a polysemous word's contextual sense lacks an example in `pedlex.db` (e.g., `compromise` in the transitive *"harm/weaken"* sense), cross-sense example stealing is strictly forbidden (*"compromise with the bosses"*). The item is dropped rather than paired with a conflicting example.
5. **Textual & CEFR Gates**:
   - The headword must occur in the lesson sentence pool, and difficulty is calibrated deterministically via pure-`pedlex.db` 4-layer CEFR (`pedlex_oald_pos_cefr` ∪ `pedlex_oxford_topics` + Longman `S1–S3`/`W1–W3` + OPAL) + Zipf frequency ceilings.

---

## 2. Contextual Grounding & Syntactic POS Resolution Hierarchy

In educational assessment, word meaning, syntactic function, and pedagogical distractors must originate strictly from the **authentic passage sentence (Quoted Sentence)** and its surrounding discourse context.

### 2.1 The Golden Invariant: POS is Syntactically Bound
1. **The Sentence Dictates the Part of Speech**: A word does not possess an inherent POS in isolation; its POS is deterministically fixed by its syntactic dependency tree in the source sentence.
2. **Strict POS-First Gating**: A dictionary lookup or sense-locking pass must NEVER search across conflicting POS blocks. If a word is used as a noun in the passage (*Chinese Seal*), all verb senses in the dictionary are physically invisible to the disambiguation engine.
3. **Zero Heuristic Patching**: No superficial typographical cues (punctuation adjacency, sentence length) may override dependency parsing.

### 2.2 Syntactic POS Resolution Hierarchy (`resolve_item_pos`)
```
                  [ Authentic Quoted Sentence & Target Token ]
                                      │
                                      ▼
           ┌──────────────────────────────────────────────────────┐
           │ 1. Dependency Tree Role (spaCy POS & Dep)           │
           │    - Subject/Object/Compound Head/Prepositional Obj  │ ──► NOUN / PROPN
           │    - Main Predicate / Clausal Complement (ROOT/advcl)│ ──► VERB
           │    - Nominal Modifier / Predicate Adjective (amod)   │ ──► ADJECTIVE
           │    - Adverbial Modifier (advmod)                     │ ──► ADVERB
           └──────────────────────────────────────────────────────┘
                                      │
                                      ▼
           ┌──────────────────────────────────────────────────────┐
           │ 2. Voice, Coordinate & Predicate Verb Normalization  │
           │    - Passive Voice (auxpass, nsubjpass, VBN + acl)   │ ──► Strictly VERB
           │    - Pure Copular Complement ('be' + VBN as state)   │ ──► Attested ADJ
           │    - Coordinate Predicate Symmetry (V1, V2, and V3)  │ ──► Strictly VERB
           │    - Plural-Subject Base-Verb Rescue (NNS + base V)  │ ──► Strictly VERB
           └──────────────────────────────────────────────────────┘
                                      │
                                      ▼
           ┌──────────────────────────────────────────────────────┐
           │ 3. Morphological & Cross-POS Candidate Recall Gate   │
           │    - Base or inflected form agrees with spaCy POS?   │
           │      YES (+ locked NP head) ──► Rank target POS block │
           │      Base / pre-nominal modifier / -ed,-ing,-s clash │
           │      ──► Retain compatible cross-POS senses for LLM  │
           └──────────────────────────────────────────────────────┘
```

---

## 3. Two-Stage Neuro-Symbolic WSD & Ranking Signals

### 3.1 Two-Stage Sense Disambiguation Architecture
- **Stage 1 — Symbolic Top-$K$ Ranking, Structural Hard Pruning & Lemmatization Hygiene (0ms / 0 tokens)**:
  - Ranks `pedlex.db` and WordNet (`oewn:2025+`) senses via Stage-1 scoring (`wsd_scoring_gates.py`), ordering the best candidate first for both Top-$K$ display and offline (`enable_llm_disambiguation=False`) fallback.
  - **Strict Structural Hard Pruning Only (Zero Soft-Heuristic Deletions)**: Soft `<gram>`, `[spoken]`, `[disapproving]`, and domain-register penalties (`sc <= -40`) NO LONGER hard-prune candidates out of the pool. Only 3 100%-deterministic structural invariants eliminate candidates upstream:
    1. Missing mandatory phrasal verb particle (e.g. `pipe down` / `take off` when the particle does not appear in the sentence);
    2. Verbal idiom units attached to single-word noun headwords (`"to ..."`, `"if ..."`, `"used ..."`);
    3. Morphological cross-reference stubs (`"= ..."`, `"past participle of ..."`).
  - **Delexical / Light-Verb Stopword Filtering (`_DELEXICAL_META_STOPWORDS`)**: All light verbs (`give/gave/given`, `get/got/gotten`, `take/took/taken`, `make/made`, `go/went/gone`, `come/came`, `say/said`, `see/saw/seen`) are excluded from `meta_stopwords` so high-frequency light verbs never inflate PedLex definition, example, or cue overlap scores.
  - **Morphological Round-Trip Lemmatization Guard**: Verifies spaCy `-ing`/`-ed` verb lemmas against `inflected_forms(lemma)` and auto-repairs CVC-doubling vs. silent-`e` mis-lemmatizations (`hoping → hope`, `taping → tape`, `staring → stare`).
  - Only truly monosemous / post-structural-pruning single-sense entries (`len(cand_pool) == 1` with `allow_none=False`) resolve at 0 token cost.
- **Stage 2 — `WsdArbiter` 1-Token Local LLM Arbitration (`len(cand_pool) > 1` or `allow_none=True`)**:
  - Delegated to the standalone, dependency-injected **`WsdArbiter`** service (`librarian/linguistics_core/wsd_arbiter.py`): every polysemous vocabulary pool ($K \le 12$, up to 8 base POS + cross-POS candidates) and multi-word expression pool ($K \le 6$) routes through Stage 2 without letting Stage-1 score margins bypass arbitration.
  - Uses a streamlined **Direct-over-Instruct** prompt (`v10`, 1–2 instruction lines, no contradictory `"Prefer core general senses"` prior bias): surfaces `[SIGNPOST]`, `<gram>`, `[Pattern: ...]`, and example cues alongside `>>...<<` context; emits a concise grammatical role check ONLY when candidates span $\ge 2$ genuine grammatical POS tags (ignoring meta-tags like `collocation` / `literal`); and resolves in a single capital letter (`A–T`, ~0.25–0.35s/item) with zero free-generation authority.
  - **Unified Neutral `allow_none`**: All `phrasal verb`, `set phrase`, and `idiom` expressions enable `allow_none=True` with neutral phrasing so literal compositional phrasing or domain-mismatched terms are rejected cleanly rather than forced into idiomatic definitions.

### 3.2 Domain Register & Pragmatic Ranking Signals (Non-Pruned)
Unless the passage contains verified domain anchor tokens (e.g., *doctor, patient, hospital, disease* for medical), narrow specialized or marked senses receive Stage-1 **ranking penalties** (-35 to -60 points) so general senses rank first in offline mode, while **remaining inside the Top-$K$ pool for `WsdArbiter`** when `enable_llm_disambiguation=True`:
- `[medical]` / `[medicine]` (e.g., *present* = show symptoms)
- `[politics]` / `[parliament]` (e.g., *stand for* = run for parliament)
- `[law]` / `[legal]`
- `[nautical]` / `[military]`
- `[railroad]` / `[transport]` (e.g., *online* = on a regular train route)
- Secondary `[technical]` senses (`s_idx > 0`), `[spoken]`, and `[disapproving]` senses (allowing authentic technical passages like `"concentration of 50-70 per cent"` or `"longitudinal vibrations"` to reach `WsdArbiter` cleanly).

---

## 4. Pure OALD 10 Example Pre-Selection & 4-Tier Minimal Pair Architecture

### 4.1 Current Architecture (OALD 10 Primary + Retired Heuristic Slicing)
> **Updated (PedLex v3 / Pure OALD 10)**: Heuristic dependency-tree slicing of long dictionary sentences was permanently retired. Single-word slots now project directly from **OALD 10** (`oaldpex.mdx`, physical table name `ldoce` in `pedlex.db`), with **LDOCE 6** retained only as a supplemental layer (`freq_tags`/`S1–S3`/`W1–W3`, `grammar_boxes` strictly for Wiki `Grammar & Usage` cards & translation Error Traps — **not** quiz example selection, and `is_awl`).

**Pure OALD 10 Single-Track Example Pre-Selection**: `Sense.pattern_bundles` → `Sense.examples` → monosemous cross-entry `search_corpus_examples`. The legacy Five-Source pipeline (`grammar_boxes` Source 1, `thesaurus`/`language_activator`, `oxford_thesaurus_fallback`, and `wordnet_fallback`) is retired.

**Stage-1 vs. Stage-2 Passage-Quote Boundary**: Passage `quote` is consumed strictly for Stage-1 POS/WSD sense locking; Stage-2 example selection, distractor generation, and `double_key_collision` operate strictly on `cloze_slot_frame` and OALD 10 examples (zero passage-quote fallback).

```
┌─────────────────────────────────────────────────────────────────────────┐
│          Pure OALD 4-Tier Minimal Pair Pipeline (PedLex v3)             │
├─────────────────────────────────────────────────────────────────────────┤
│ Tier 1: OALD `patterns`            (Explicit syntactic valency frames)  │
│ Tier 2A: OALD `example_fragments`  (Sense-locked minimal collocations)  │
│ Tier 2B: IDF-sorted `collocations` (Open-class, non-generic cues)       │
│ Tier 3: Free LLM + `Sense Guard`   (No minimal pair -> slot_frame=None) │
│ *Note: `collocations.phrases` (set phrases/idioms) excluded from 1-word │
└─────────────────────────────────────────────────────────────────────────┘
```
*(Oxford Thesaurus and unedited BNC corpus dumps are permanently excluded for hygiene).*

### 4.2 Scoring Rubric for Winning Example
1. **Finite Clause Completeness**: Full sentences containing finite verbs strongly outrank fragments (`"We took out a loan to buy a new car."` $\gg$ `"a loan of £60,000"`).
2. **Syntactic Slot Alignment**:
   - Attributive adjectives paired against `[not before noun]` distractors receive an attributive pre-noun example (`det/poss + ____ + noun`).
   - Countable singular nouns paired against `[uncountable]` distractors receive an explicit singular indefinite article example (`verb + a/an + noun`).
3. **Pattern Hierarchy**: `gramexa` core valency $\gg$ general collocations $\gg$ narrow coordinate idioms (`colloinexa`).
4. **Length & Universal Hygiene (`_is_dirty_example`)**: Sentences of 6–22 everyday words outrank technical extracts. Across all tiers (including native sense examples and `pick_atomic_pattern_bundle`), `_is_dirty_example` blocks glued proper-noun artifacts (`DornanSanchez`), BNC spoken-transcript headers, over-long run-ons (`> 45` words), and classroom-unsafe phrases (`making bombs`, `sexual harassment`, `burned alive`).

---

## 5. Linguistic Principles of Optimal Example Selection across Parts of Speech

To ensure assessment items achieve maximum psychometric validity, cognitive focus, and SLA naturalness, candidate examples are screened against rigorous linguistic principles tailored to each word class.

### 5.1 Nouns (名词精选例句的语言学原理)
1. **Stabilized 5-Layer Anchor & Example Precedence**:
   - **P0 Shell Noun Complements** (*reluctance to do*, *possibility of doing*, *evidence that*): Quote-attested shell complements lock first.
   - **P1 Quote-Attested Collocations**: `N + bound prep` (*insight into*, *hunt for*), fixed `prep + N` (*in surprise*, *in possession of*), `V + N` (*repay a loan*, *lodge a complaint*), and `Adj + N` (*worthy cause*) — preserved against unattested external `sense_verb_colloc` overrides (`from_quote_verb=False`).
   - **P2 Dictionary Fallback (Bare Passage Nouns)**: Tier 1/2 `sense_native_prep` (`gramexa` / OALD `pattern_bundles`, e.g. `expert on`) strictly outranks Tier 5 `verb_before` (`talk to / consult`) when the passage quote itself has no collocation.
2. **Sense-Isolation & Concrete-Noun Metaphor Guard**:
   - **Sense-Isolated `prep`**: Entry-level `n_entry["prep"]` fallbacks must be attested inside `locked_sense`, and partitive `of` (`piece of equipment`) is barred from leaking onto non-partitive senses (`equipment`).
   - **1st-Order Concrete Entities** (*torch*, *vicar*): Concrete `noun.artifact`/`noun.person` entries reject metaphorical `target_word + of + <abstract noun>` collocations (`carry the torch of freedom`) whenever `locked_sense.examples` provides a literal finite sentence (`We shone our torches around the cavern.`).
3. **Countability Licensing, Clitic Expansion & Concise `pobj_phrase` Tails**:
   - Countable singulars paired against `[uncountable]` distractors use `a(n) ____`; bare-determiner frames recover bound prepositions (`hunt` $\rightarrow$ `... a(n) ____ for`).
   - Leading contracted clitics (`... 's a(n) ____`) normalize to `... is a(n) ____`; `pobj_phrase()` caps modifiers to at most 2 tokens (`... is a(n) ____ on marine mammals`) so domain context stays intact without Copy-Bias, and maps pronominal `one` to `[something]`.

### 5.2 Verbs (动词精选例句的语言学原理)
1. **Four-Tier Valency Cascades & Strict Intransitive Gate**:
   - **Class I–IV**: Monotransitive (`V + NP`), Ditransitive/Trivalent (`prevent [sth] from`, `accuse [sb] of`), Intransitive + Bound Prep (`depend on`, `complain of`), and Pure Intransitive (`accumulate around`, `collapse`).
   - **Strict `[intransitive]` Gate**: Senses tagged `\bintransitive\b` without `\btransitive\b` never receive a `patient_ontology_slot` (`accumulate` $\rightarrow$ `... ____ around`, never `... ____ [funds/resources]`).
2. **Inflection–Auxiliary Agreement Invariant (`VB / VBN / VBD / VBZ / VBG`)**:
   - **Base Form (`VB`)**: Never placed inside passive `was/were ____` (`accuse` $\rightarrow$ `... to ____ [person/group] of`), never preceded by an unmodalized singular subject (`*smoking ____ your health`), and recovers modals across intervening adverbs (`can seriously damage` $\rightarrow$ `... can ____ your health`).
   - **Past Participle (`VBN`)**: Recovers auxiliaries across negation/adverbs (`hadn't recognized` $\rightarrow$ `... had ____ the symptoms`), bars person `PROPN` subjects (`Lee ____`), and suppresses conflicting `has/have/had` hints when the frame already contains a linking verb (`... feel ____ to [verb]`).
   - **Gerund / Participle (`VBG`)**: Preserves immediate governing verbs (`kept insisting` $\rightarrow$ `... kept ____ on her innocence`).
3. **First-Principles Verb Patient Ontology**:
   - Transitive verbs map direct objects/passive subjects to 8 cognitive subdomains (`situation/crisis`, `problem/issue`, `process/activity`, `feeling/state`, `funds/resources`, `opinion/concern`, `person/recipient`, `concrete_physical_object`).
   - Interrogative/relative fronting examples (*"Who should we invite?"*) are rejected in favor of canonical post-verbal objects.

### 5.3 Adjectives (形容词精选例句的语言学原理)
1. **Three Syntactic Distribution Classes & Right-Complement Preservation**:
   - **Attributive-Only (`[only before noun]`)**: Framed as `det/poss + ____ + noun` (`... its ____ size`); strips dangling quantifier `of` (`a lot of ____ advice` $\rightarrow$ `... ____ advice`).
   - **Predicative-Only (`[not before noun]`)**: Framed with linking verbs and required complements (`aware of`, `convinced of`, `It is ____ to do [sth]`); transitive/preposition-like predicatives (`worth`) preserve mandatory right-hand complements (`... the film is ____ seeing`, never bare `... is ____`).
   - **Pronominal `one` Guard**: Excludes pronominal `one` (`similar to one given by...`) from `[number/amount]` abstraction, projecting `similar to [something]`.
2. **For-To Infinitival & Cross-POS Homograph Guards**:
   - Forbids extracting `for` from `It is <adj> for [sb] to do` as a lexical preposition, and intercepts active-verb past participles (`He exhausted his energy`).

### 5.4 Adverbs (副词精选例句的语言学原理)
1. **Functional-Class Framing Matrix (`adverb_functional_classes` + `[sentence adverb]`)**:
   - **Discourse & Evaluative Stance** (`however`, `therefore`, `fortunately`): Always framed as `____, ...` (never `... ____ something` or trailing `modifies_verb`).
   - **Epistemic / Sentence Adverbs** (`certainly`, `apparently`, `probably`): Locked to `sentence_adv` mid-position (`... will ____ [verb phrase]`) and protected across both anchor resolution and `find_ldoce_zero_collision_anchor` fallbacks so they never attach as post-verbal `... give ____` / `... delay ____`.
   - **Frequency & Fronted Negative Inversion**: `frequency` adverbs default to mid-position (`... ____ [verb phrase]`), while inverted quotes (`Seldom had...`) lock to `fronted_inv` (`____ + Aux + Subj + V`).
   - **Degree & Manner (`modifies_adj` / `modifies_verb`)**: Degree/focusing adverbs modify scalar adjectives (`... ____ lucky`); manner adverbs modifying strictly transitive verbs include `[sth]` in fallback (`... repair [sth] ____`) instead of leaving a dangling transitive verb.

### 5.5 Multi-Word Expressions & Idioms (多词短语与习语精选例句的语言学原理)
1. **Co-variant Example Guard**: Prevents matching unrelated particle/pronoun fragments (`talk ... out of` when querying `talk of`).
2. **Whole-Idiom Preservation & Tense Synchronization**: Idioms with internal possessives (*come to one's aid*) stay intact inside `____`, with possessives (`her/his/their`) and leading verb tense synchronized across all 4 options (`came to her aid`).

### 5.6 Prepositions & Function Words (介词与功能词)
1. **Unconditional `function_word` Mapping**: Every item tagged `preposition` or `conjunction` maps unconditionally to `canonical_pos = "function_word"` (never degrading to `noun` with noun-paronym distractors).
2. **Complement-Typed Frame Matrix**:
   - **Conjunctive Adverbs** (`however`, `therefore`): `____, ...`
   - **Clausal Subordinators** (`whereas`, `although`, `unless`): `... ____ [clause]`
   - **Concession / Topic / Contrast Prepositions** (`despite`, `unlike`, `regarding`, `concerning`, `amid`, `against`, `about`): `... ____ [noun phrase]` (avoiding rare reflexive idioms like `despite oneself`)
   - **Temporal / Spatial Prepositions**: `... ____ [time period]` (`within`, `during`) / `... ____ [place]` (`beyond`, `beneath`, `via`).
3. **Exact-Synonym Mutual Exclusion**: Blocks interchangeable function-word pairs in the same MCQ (`regarding` $\leftrightarrow$ `concerning` $\leftrightarrow$ `about`, `despite` $\leftrightarrow$ `in spite of`, `beneath` $\leftrightarrow$ `below`/`under`, `although` $\leftrightarrow$ `though`).

---

## 6. Valency Cascades & Single-Fit Collocational Anchors

Every cloze question derives its discriminative power from an immutable **Context Anchor** embedded in `cloze_slot_frame`:

| Word Class | Primary Valency Anchor | Secondary Anchor | Discriminative Mechanism |
| :--- | :--- | :--- | :--- |
| **Transitive Verb** | Direct Object Patient (`object`) | Bound Preposition (`prep`) | Semantic selectional restriction / collocations |
| **Intransitive Verb** | Bound Preposition (`prep`) | Manner Adverb (`adv_mod`) | Prepositional subcategorization |
| **Prepositional Adj** | Bound Preposition (`prep`) | Head Copula (`cop`) | Lexical preposition selection |
| **Attributive Adj** | Modified Head Noun (`modified_noun`) | Degree Modifier (`adv_mod`) | Collocational semantic fit |
| **Noun Adjunct / Classifier** | Modified Head Noun (`head_noun`) | Preceding Determiner / Bound Prep | Compound noun attributive slot & collocational slicing |
| **Subject Noun (Lexical Verb)** | Authentic Predicate & Aux Chain (`aux_chain` + `verb`) | Direct Object Patient (`dobj`) | Authentic clausal context (zero tense stripping) |
| **Eventive Noun** | Support / Light Verb (`verb`) | Prepositional Complement (`prep`)| Light-verb collocation frame |
| **Shell Noun** | Clausal Complement (`to_inf` / `that`) | Post-nominal prep (`of`) | Subcategorization complement clash |
| **Function Word** | Clausal vs. Prepositional NP | Discourse polarity | Structural complement contrast |

### 6.3 Proper Noun Casing & Multi-Word Entity Preservation Invariant
Authentic dictionary examples and collocation anchors frequently contain institutional names, cultural events, geographic titles, and multi-word named entities (e.g., `the British Film Institute`, `Thanksgiving Day`, `Oxford University`). Note that heuristic long-sentence slicing has been permanently retired in favor of Pure OALD 4-Tier minimal pairs gated by `validate_cloze_slot_frame_roundtrip` and proper-noun guards.

1. **PROPN Surface Fidelity Gate (`_tok_surface`)**:
   - Nominal tokens with `t.pos_ == "PROPN"` or title casing (`t.i > 0 and t.text[0].isupper()`) retain their verbatim orthographic casing. Common tokens are lowercased.
   - Prevents downstream degradation where blind `.text.lower()` stripping corrupts proper names (e.g. `British Film Institute` $\rightarrow$ `british institute`) and causes LLM hallucination of physical entrance desks or geographical misinterpretations.
2. **Multi-Word Entity Modifier Preservation**:
   - Prepositional objects (`_pobj_phrase`) and direct objects harvest all intervening `amod` and `compound` modifiers sorted by token index, expanding the maximum word window up to 5 tokens to guarantee multi-word named entities are never truncated (e.g. preserving `Film` in `the British Film Institute`).
3. **Noun + Bound Preposition Governing Predicate Backtracking**:
   - Bare prepositional noun frames (e.g. `... on the ____ of ...`) carry semantic ambiguity between physical location and personnel membership.
   - The slicing engine backtracks to capture the governing verb/copula within 3 tokens (`were on the ____ of ...`, `served on the ____ of ...`), anchoring the SLA micro-task unambiguously to organizational membership.

---

## 7. Distractor Generation Architecture & Universal Double-Key Guard

### 7.1 Four-Layer Lexicographic Division & Five-Tier Distractor Generation
Semantic precision and thematic diversity are strictly separated so distractors neither drift across senses nor collapse into 3-antonym odd-one-out giveaways:
- **Axis-Locked Synonyms & Antonyms (`shortcut`/`signpost` + OLECT `group_headword` + OTE)**:
  - `oxford_thesaurus` is sourced strictly from canonical main entries in official HK OUP **`Oxford-Learner-s-Thesaurus-English-Chinese-edition.mdx`** (`synonyms_linker.py`; the corrupted `Oxford Synonyms Learner's Dictionary 2nd.mdx` repack is retired), storing `opposites`, `group_opposites`, and `opp_groups` with **99.80%** POS agreement against `ldoce`. Example: `warm[0]` (temperature) yields `cold`/`cool` (no `pale`), while `warm[3]` (colours) yields `cool`/`pale` (no `cold`).
  - `pedlex_ote_thesaurus` (**`Oxford-Thesaurus-of-English.mdx`**, `ote_parser.py`) adds **`14,660`** sense-level antonym blocks across `8,269` headwords, guarded by: (a) a closed-class function-word gate blocking prepositions with secondary attributive-adjective tags (e.g. `above`), (b) multi-sense precision rules, and (c) `ox2_locked_sibs` sibling alignment so OTE never bleeds unrelated senses into a sense-locked OALD+OLECT group. Together with `opp_groups` expansion, A1–C1 symbolic antonym coverage reaches **`3,868 / 11,223` (34.5%) `>= 1`** and **`1,871` (16.7%) `>= 3`**.
  - **Unified Branch B 3-Source Symbolic Pre-Screen + Hybrid Lock (`_collect_symbolic_branch_b_seeds`, `LexicalDistractorProposer`)**: Before calling the LLM Proposer on pure-semantic open-class slots (`adj`, `noun`, `verb`, `adv`, no `syntax_mode`, non-hyphenated), up to 3 mutually non-synonymous seeds are jointly screened through `_filter_candidates()` (preventing convergent-distractor elimination):
    1. **Source 1 — Platinum Synform (`symbolic_synform`, cap 1)**: same-POS non-inflected OALD `homophones` + real OALD IPA `d0/d1` (`sk >= 3`, substring prefix-drop filtered; excludes raw spelling `Ortho_60+` and unfiltered `which_word`).
    2. **Source 2 — Active Direct-Object `vt` → `vi`-only Valency Traps (`symbolic_vi_trap`, cap 2)**: active, non-passive bare-object transitive verb slots (`... ____ [noun]`) paired with pure intransitive verb synonyms (e.g. `advanced → proceeded / progressed`), exempt from `not can_t`, `target_syns`, and `double_key_collision` because missing prepositions render them ungrammatical.
    3. **Source 3 — Symbolic Antonyms (`symbolic_antonym`)**: OALD + OLECT + OTE + `opp_groups` antonyms.
    - **`>= 3`** joint survivors trigger the 0-token `symbolic_fastpath` / `symbolic_antonym_fastpath` (skipping the LLM call); **`1–2`** survivors lock at the front while the LLM fills the remaining slot(s); Branch A hard-syntax/valency slots (`prep`, `gerund`, `to_inf`) stay untouched.
- **Same-Domain, Different-Dimension Diversity (`signpost`-Gated `topics`)**:
  - `get_oxford_topic_peers()` accepts the locked sense's `signpost` to gate `pedlex_oxford_topics` slugs, and `distractor_vocab_harvest.py` explicitly excludes `global_synonyms ∪ sense_antonyms` (`topics − (synonyms ∪ antonyms)`), supplying same-scene peers from other semantic dimensions rather than extra synonyms/antonyms.
- **LLM Explicit `role` Quota, 1-Hop Overlap Gate & Unified Assembly (`LexicalDistractorProposer`)**:
  - **Pure semantic slots**: LLM proposes `4 opposite + 4 orthogonal`; code recalibrates `opposite` against `get_antonyms() | ped_ox_ants`, enforces `WordNet ∪ OALD/Oxford 2nd` sibling-cluster deduplication and a **1-hop synonym overlap gate** (`syns(target) ∩ syns(cand)` blocking 2nd-degree near-synonyms like `perspective ↔ opinion` via `view`), and assembles **`2 opposite + 1 orthogonal`** (balancing zero double-key safety against 3-antonym giveaways).
  - **Hard syntax/valency slots (`prep / gerund / to_inf`)**: LLM proposes `2 opposite + 4 valency_trap + 2 orthogonal`; code verifies `_word_takes_prep` / `cxn_trap_set`, allows verified near-synonym `valency_trap`s past `target_syns` (while still enforcing `double_key_collision`), preserves `symbolic_valency_traps` when LLM yields zero traps, and assembles **`1 opposite + 2 valency_trap`**.
  - **Noun slot gates & negated slots**: `noun` `____ to [verb]` frames screen `double_key_collision` with `anchor_type="to_inf"` (and `_apply_survivors()` blocks rejected double-keys such as `refusal` for `failure` from backfilling via `old_dists`). Appositive `<noun> of ____` noun slots (`crime of ____`) enter `LexicalDistractorProposer` while true partitive headwords (`a ____ of cake`) stay protected. Negated slots (`cannot / could not / not ____`) append an explicit polarity-inversion warning to `syntax_note`.
- **OALD 10 Pattern Grounding (`sensetop` & Syntactic `variants[type="alt"]`)**:
  - `scripts/pedlex_v3/oald_parser.py` extracts both `sensetop > span.cf` and structurally filtered syntactic `div.variants[type="alt"] > span.v` patterns (e.g., `cannot/could not abide somebody/something`, `be composed of something`), normalized via negative-modal slash collapse (`cannot/could not` → `cannot`) and headword-sharing clause splitting (`not brook something/not brook somebody doing something/brook no…`).

Five-tier zero-token harvesting pipeline:
1. **PedLex Topic & Activator Lexicon**: Concept cluster harvesting with cluster throttling and `signpost`-gated `pedlex_oxford_topics` (`topics − (synonyms ∪ antonyms)`).
2. **Oxford Synonyms 2nd & PedLex Thesaurus**: Sense-locked `group_headword` siblings and `OPP` opposites filtered against synonym collision.
3. **WordNet Coordinate Sisters**: Strict POS and semantic field alignment.
4. **Orthographic / Paronym Tier (`get_orthographic_distractors`)**:
   - High-discrimination look-alikes (`adapt`/`adopt`/`adept`, `complement`/`compliment`, `specimen`/`spectrum`/`spectacle`), guarded by WordNet synset disjointness to ban root-sharing double keys (`historic`/`historical`).
5. **CEFR & Dynamic Corpus Fallback Pool (`_ensure_corpus_fallback_index`)**:
   - Dynamically loads 8,102 core headwords from `pedlex.db` partitioned by CEFR (Tier 1: A1-B1, Tier 2: B2-C1), sampling via CRC32 + golden ratio stride (`0.618`). Zero hardcoded fallback lists.

### 7.2 Universal Post-Assembly Double-Key Guard
Once the final options are assembled and inflected, `double_key_collision` checks all distractors against the target in the context of the **final context anchor, anchor type, sentence quote, and sliced frame**:
- **Bound Preposition & LDOCE Thesaurus Sharing**: Detects shared bound prepositions (`transform` vs. `work` under `into`) and LDOCE Thesaurus synonyms sharing a preposition (`convinced` vs. `positive` under `of`, unmasked by `unattested_prepositional_government_clash`).
- **Post-Frame Governing-Verb Re-Screen**: Re-screens noun distractors against any governing verb newly introduced by the sliced `cloze_slot_frame` (`consult` + `doctor` for `expert` in `... consult a(n) ____`).
- **Adverb `modifies_adj` & `-ly` Base-Adjective Synonym Backstop**: Flags intensifier/evaluative collisions (`extraordinarily` vs. `surprisingly` modifying `lucky`) while preserving downtoners (`reasonably`, `slightly`), and resolves paired `-ly` adverbs via `_ly_adv_to_base_adj()` (`distractor_guards_collision.py`) so sparse-graph adverb synonyms (e.g., `fiercely`/`violently` via `fierce`/`violent`) are caught while exempting antonyms (`gently`/`mildly`).
- **Light-Verb & Phrase Collisions**: Detects light-verb collocation sharing (`take [sth] into practice`) and `ldoce_phrase_index` collisions (`be through with`), auto-refilling colliding distractors from the dynamic pool.

### 7.3 Dual-Track CEFR Ceiling & SLA Lexical Accessibility Matrix (`is_cefr_compliant_distractor`)

Legacy statistical frequency algorithms (such as the now-retired `cefrpy` package) possessed heuristic blind spots that inadvertently assigned low CEFR scores (e.g. A2/B1) to obscure, formal, or archaic C1/C2 terms (e.g., `clamorous`, `subjugation`, `pretext`, `commiserate`, `impasse`, `salvation`). Furthermore, when an A1 passage contains an isolated B1 target word, naive target-based ceilings can pull in inappropriate B2 distractors, causing severe learner cognitive overload.

To guarantee pedagogically valid distractors, `is_cefr_compliant_distractor` implements a **Dual-Track Ceiling and SLA Accessibility Matrix** grounded in PedLex LDOCE 1000/2000/3000 and Coxhead's Academic Word List (AWL):

#### 1. Dual-Track Ceiling Formula
The effective CEFR ceiling for any distractor candidate is constrained by both the micro target word CEFR and the macro passage CEFR:
$$\text{effective\_ceiling} = \min\left(\text{Ceiling}(\text{Target\_CEFR}),\ \text{Global\_Ceiling}(\text{Passage\_CEFR})\right)$$

| Passage / Target CEFR | Ceiling Rank | Effective Maximum Distractor Level Allowed |
| :---: | :---: | :--- |
| **A1** | 2 | **A2** (strictly elementary, max B1 only if target is B1) |
| **A2** | 3 | **B1** (lower intermediate threshold) |
| **B1** | 4 | **B2** (upper intermediate ceiling) |
| **B2** | 5 | **C1** (advanced academic/general) |
| **C1 / C2** | 6 | **C2** (full unconstrained mastery) |

#### 2. Tiered SLA Lexical Accessibility Rules
Distractor candidates are filtered against their `pedlex.db` metadata (`core_level`, `freq_tags`, `is_awl`):
- **A1 Contexts (Absolute Foundation)**:
  - Candidates must belong to the LDOCE 1000/2000/3000 core defining vocabulary (`core_level >= 1`) or possess verified spoken/written frequency tags (`freq_tags: S1..S3, W1..W3`).
  - Academic Word List (AWL) items are **strictly banned** (`c_awl -> False`).
  - Candidates rated B1 or above without everyday frequency tags are rejected (preventing intruders like `expertise` or `clamorous`).
- **A2 Contexts (Elementary)**:
  - Candidates must belong to the defining vocabulary (`core_level >= 1`) or possess frequency tags (`c_freq`).
  - AWL candidates require high everyday frequency (`c_awl and c_freq`).
  - **+1 Band Frequency Lock**: Any candidate exceeding A2 (`c_rank > 2`, i.e., B1 ceiling) MUST carry verified everyday spoken/written frequency tags (`S1..S3`, `W1..W3`), blocking low-frequency cultural/domain words (e.g., `choir`, `orchestra`) while permitting high-frequency peers (e.g., `army` with `S1/W1`).
- **B1 Contexts (Threshold)**:
  - **Elementary Imposter Filter**: Any candidate claiming to be A1 or A2 (`c_rank <= 2`) that lacks LDOCE defining core vocabulary (`core_level >= 1`), everyday spoken/written frequency tags (`c_freq`), or AWL (`c_awl`) is treated as an ungrounded low-level stem/frequency artifact and barred from B1 assessments.
  - Distractors at B1 (`c_rank == 3`, e.g. collective nouns like `swarm`, `dull`, `noisy`) are accepted as natural peer options.
  - **+1 Band Frequency Lock**: Distractors exceeding B1 (`c_rank > 3`, i.e. B2 ceiling words) must be grounded in everyday frequency (`c_freq`), recognized AWL (`c_awl`), or LDOCE 1000/2000 core vocabulary (`core_level >= 2`), systematically eliminating obscure non-core intruders.
- **B2 / C1 Contexts (Upper-Intermediate & Advanced)**:
  - When the passage is B2, the macro ceiling caps distractors at B2, preventing C2 academic words from overloading the test.
  - When the passage reaches C1, high-order academic vocabulary (`allocate`), stylistic nuances, and literary items (`clamorous`, `meticulous`) are unlocked.

#### 3. Familiarity-First Candidate Ranking (`distractor_familiarity_key`)
Distractor candidates harvested from semantic clusters (e.g., `collective_noun_ontology`), thesaurus pools, and WordNet coordinates are never selected by arbitrary tuple order. Eligible candidates are sorted by **SLA Familiarity Priority** before selection:
1. **CEFR Proximity**: Candidates at or below the base CEFR level (`c_rank <= effective_base_rank`) strictly outrank `+1` ceiling candidates.
2. **Everyday Frequency Band (`freq_tags`)**: `S1/W1` $>$ `S2/W2` $>$ `S3/W3` $>$ untagged.
3. **LDOCE Defining Tier (`core_level`)**: `3` (1000) $>$ `2` (2000) $>$ `1` (3000) $>$ `0`.
For example, from `("choir", "chorus", "orchestra", "band")`, `band` (`A1`, `core=3`, `S2/W2`) naturally outranks `choir` (`B1`, `core=2`, `[]`).

#### 4. Morphological Inflection Lemma Inheritance
In learner dictionaries, inflected surface forms (such as plurals like `children`, `boxes`, or third-person singular verbs like `attaches`) exist as cross-reference entity entries with `core_level: 0`. When verifying candidate accessibility, the engine automatically resolves `_headword_candidates` and `_surface_lemma` (`children` $\rightarrow$ `child`, `boxes` $\rightarrow$ `box`), allowing inflected surface forms to inherit their base lemma's `core_level`, `freq_tags`, and `is_awl` ratings.

#### 5. Unified Pipeline Compliance
Closes all potential bypasses: construction family contrasts (`cxn_cands`), primary sense antonyms (`sense_antonyms[0]`), and paronym harvesting must all pass `is_cefr_compliant_distractor`. Zero exceptions.

### 7.4 Collocation Part-of-Speech & Slot Agreement Gate
In multi-word expression slicing (`collocation_half_slice`), Rule 1 (Copular / Passive + Participle/Adjective + Preposition, e.g. `be filled with`, `be proud of`) matches adjacent copular verbs (`is/was/are/were/be/been/being`).
- Base verbs (e.g. `worry about`, `care about`) appearing near copular structures (e.g. `there is worry about...`) are strictly prevented from being tagged as adjectives.
- Sliced tokens must be verified as legitimate adjectives or participles via LDOCE `all_poses`, WordNet (`a`/`s`), or explicit participle lists (`_PARTICIPLE_DISTRACTORS`), completely preventing adjective-verb slot clashes (e.g. `worry` receiving `[advanced, popular, embarrassed]`). Non-adjectives cleanly cascade to phrasal verb particle slicing (`about` $\rightarrow$ `['down', 'up', 'off']`) or whole-chunk testing.

---

## 8. Eight Lexico-Syntactic Construction Families

Lexical items projecting structural catenae are classified into **Eight Construction Families** with specialized single-blank strategies:

| Family | Canonical Frame | Blank `____` Strategy | Distractor Contrast Mechanism |
| :--- | :--- | :--- | :--- |
| **Family 1A: Preparatory-Object** | `<V> it <adj> ... to do / that` | 3-word chunk (`make it possible`) | Same-verb prefix, non-infinitival complement (`make it clear`) |
| **Family 1B: Preparatory-Subject** | `It is <adj> (for sb) to do` | Adjective (`hard`, `necessary`) | Animate-subject control adjectives (`reluctant`, `eager`) |
| **Family 2: Correlatives** | `Arm 1 ... Arm 2` | Opening trigger (`not only`, `neither`) | Cross-correlative pairing mismatch (`either`, `rather than`) |
| **Family 3: Discontinuous `V+NP+Prep`**| `<V> [sb] <Prep>` | Governing verb (`remind`, `prevent`) | Prepositional valency clash (`explain to`, `forbid to`) |
| **Family 4: Non-Finite Verb Complements**| `<V> + [doing / to do]` | Matrix verb (`look forward to`) | Non-finite subcategorization inversion (`manage` vs. `avoid`) |
| **Family 5: Shell Nouns** | `the <Noun> + [to do / that]`| Shell noun (`ability`, `fact`) | Complement clash (`habit of`, `possibility of`) |
| **Family 6: Light-Verb Triads** | `<V> + <N> + <Prep>` | Triad (`take advantage of`) | Synonymous triad exclusion (`make use of`) |
| **Family 7: NPIs & Inversion Triggers** | `Fronted Chunk + Aux + S + V` | Trigger chunk (`under no circumstances`)| Non-inverting prepositional phrases (`in addition`) |
| **Family 8: Mandative Subjunctives** | `<Trigger> + that S (should) V`| Matrix trigger (`suggest`, `vital`) | Subordinate bare infinitive / minimal-pair grammar traps |
| **Family 9: Internal Possessive Idioms**| `<V> + <Prep> + one's + <N>` | Whole idiom (`came to her aid`) | Symmetric `one's` idioms + possessive & tense sync |

### 8.1 Physical Sense Gating, Sense-Evidence Gate & Declarative Whitelist (`pedlex_cxn_sense_whitelist.json`)

To prevent **Cross-Sense Construction Hijacking** (where polysemous words indiscriminately project syntax from irrelevant senses) and eliminate database-level sense broadcast pollution (`831 / 2,818` unattested `sense_idx >= 0` rows in `pedlex_cxn_index`):
1. **The Cross-Sense Hijacking Risk**:
   - `suggest`: Sense 0 ("propose/advise") triggers mandative subjunctive (`that sb (should) do sth`) and gerund (`suggest doing sth`), whereas Sense 1 (epistemic "evidence suggests that...") strictly forbids mandative subjunctives.
   - `insist`: Sense 0 ("say firmly that something is true", e.g. *insisted that he had not entered*) takes standard indicative tenses, whereas Sense 1 ("demand that something happen") triggers mandative subjunctive.
   - `resist`: Sense 0 ("withstand urge/temptation") triggers `cannot resist doing sth`, Sense 1 ("oppose change") triggers `resist changing`, whereas Sense 2 ("use force against", e.g. *resist arrest*) forbids gerund complementation.
   - `hard`: Sense 0 ("solid/firm", e.g. *hard floor*) is an attributive physical property, whereas Sense 1 ("difficult") triggers tough-movement (`it is hard to do`).
   - `device`: Sense 0 ("machine or tool") is a concrete noun modified by purpose infinitives (*device to measure pressure*), whereas only Sense 2 ("plan or trick") licenses shell-noun `N_SHELL_TO_DO` (`a device to confuse...`).
2. **Declarative External Whitelist (`librarian/data/pedlex_cxn_sense_whitelist.json`, aligned to OALD v3)**:
   - Externalizes exact allowed sense indices (`sense_idx`) for **42 core polysemous headwords** where identical `patterns` span distinct syntactic regimes (e.g., `suggest`/`insist`/`advise` mandative vs. epistemic `that`) or specific OALD v3 index calibrations (`device` `N_SHELL_TO_DO: [4]`, `demand` `V_INF_ONLY: [3]`, `agree` `V_INF_ONLY: [2, 3]`, `admit` `V_OBJ_PREP_TO`/`INTO: [2, 3]`, `mind` `V_GERUND_ONLY: [5, 6]`).
   - Guarded by automated CI verification (`test_whitelist_entries_valid_against_pedlex`) ensuring every `(word, subcat, sense_idx)` stays in range and matches the `subcat` POS prefix (`V_` $\rightarrow$ `verb`, `N_` $\rightarrow$ `noun`, `ADJ_` $\rightarrow$ `adj`).
3. **Two-Layer Runtime Gate (`Sense-Evidence` + `Quote-Evidence`)**:
   - **Layer 1 — Sense-Evidence Gate (`check_sense_subcat_evidence` & `is_cxn_subcat_allowed_for_sense` in `pedlex_cxn_traps.py`)**: Unwhitelisted words no longer blindly fall through to `return True`. When `get_word_cxn_specs()` or `is_cxn_subcat_allowed_for_sense()` inspects a `sense_idx >= 0` row, it auto-resolves `locked_sense` and requires: (a) strict POS prefix consistency, and (b) explicit `patterns`/`grammar`/`definition` evidence for the construction (rejecting loose `examples` regex matches and excluding `something`/`anything` from `-ing` checks).
   - **Layer 2 — Quote-Evidence Gate (`quiz_skeleton_anchors.py`)**: Even if a sense licenses a construction, it only activates when the target quote itself instantiates that syntax (removed the `V_INF_ONLY` `sense_is_inf_only` bypass, as well as the legacy hardcoded concrete-noun exclusion list in `distractor_fallbacks.py`).
4. **Frame-to-Anchor Reconciliation Invariant (`_reconcile_adj_anchor_with_frame` in `quiz_skeleton_frames.py`)**:
   - Before skeleton finalization, any regular adjective item reconciles its `anchor_type` and `context_anchor` directly against the finalized `cloze_slot_frame` (`... ____ to [verb]` $\rightarrow$ `to_inf`, `... ____ <prep>` $\rightarrow$ `prep`, post-blank clause/end-of-frame $\rightarrow$ `verb_copula`, post-blank content noun $\rightarrow$ `modified_noun`), preventing cross-phase `modified_noun` vs. predicative drift.

### 8.2 Native `SlotFrame` Placeholders & SLA Invariant

Arbitrary example-scraping replacements (e.g., pulling `to make`/`to work` out of examples or guessing animacy from a single sentence) introduce unnecessary drift. Current `SlotFrame.to_llm_surface()` preserves clean lexicographic placeholders natively:
- `to do [sth]` / `to [verb]` $\rightarrow$ `to [verb]`;
- `somebody/something` / `sb/sth` $\rightarrow$ `[someone/something]`;
- `[doing sth]` / `[doing something]` $\rightarrow$ concrete example gerund or `[action in -ing form]`.

1. **Single-Truth Proposer Alignment**:
   - `LexicalDistractorProposer._build_slot_sentence` passes the resolved non-bare `Required Stem Frame` verbatim to distractor nomination, falling back to masked `quote` only for empty/bare Free-LLM slots.
2. **Pedagogical Fallback Safety**:
   - When no authentic token is available, the engine uses strictly SLA-compliant structural anchors (`"that the committee review"`, `"to"`, `"that"`) matching standard lexicographic canonical citations.
3. **Pipeline Invariant Preservation**:
   - The final surface text sent to prompt assembly strictly adheres to single-blank constraints (`re.findall(r'_{2,}', frame) == 1`) with zero target/lemma leakage.

### 8.3 Degree Adverb ↔ Gradability Collocational Mutual Exclusion Matrix

In SLA psychometrics, degree adverbs modifying adjectives present acute L1 negative transfer risks and high-frequency double-key collision pitfalls. Standard grammar models (Quirk et al. *CGEL*, Biber et al. *LGSWE*) bifurcate degree modification across **Gradability Categories**:

| Modifier Category | Canonical Adverbs | Compatible Adjective Class | Incompatible (Ungrammatical) Combinations |
| :--- | :--- | :--- | :--- |
| **Scalar Intensifiers** | `very`, `extremely`, `highly`, `fairly`, `rather`, `terribly` | **Gradable (Scalar)**: `difficult`, `important`, `hot`, `tired` | ❌ `*very impossible`, `*extremely essential`, `*highly dead` |
| **Totality / Limit Modifiers** | `virtually`, `practically`, `almost`, `absolutely`, `completely`, `utterly` | **Non-gradable (Extreme / Limit / Absolute)**: `impossible`, `essential`, `dead`, `perfect` | ❌ `*completely difficult`, `*utterly warm`, `*practically big` |

1. **Declarative Static Extension via `linguistic_rules.json`**:
   - Rather than hardcoding ad-hoc Python branches in distractor engines, the system manages `scalar_degree_adverbs`, `totality_limit_adverbs`, `non_gradable_extreme_adjs`, and `gradable_base_adjs` declaratively in `librarian/data/linguistic_rules.json` (cached via `linguistic_rules_loader.py`).
2. **High-Discrimination Distractor Generation Arena**:
   - When the target is a limit adverb modifying an extreme adjective (e.g. `virtually impossible`), the generator prioritizes scalar degree adverb distractors (`very`, `extremely`, `fairly`). Chinese L1 learners strongly equate *"virtually impossible"* with *"很不可能"*, triggering strong cognitive attraction to `very`, while standard English grammar rules guarantee a **0% double-key collision rate**.
3. **Bidirectional Level-1 Syntactic Slot Clash Gate**:
   - `distractor_guards_valency.py:evaluate_syntactic_slot_clash` screens all candidate options against the adjective head. If the adjective is ungradable/extreme, any scalar intensifier is instantly rejected as a syntactic slot clash (<0.01ms, 0 tokens), guaranteeing strict psychometric validity.

### 8.4 Noun Distractor Presetting & Triple Guardrail Architecture

In computational assessment, nouns are psychometrically the most vulnerable word class: while verbs and adjectives possess rigid syntactic valency frames (subcategorization, bound prepositions, transitivity) that automatically filter distractors, nouns frequently appear in structurally open argument positions where naive thesaurus near-synonyms trigger catastrophic **multi-key collisions** (e.g. `policy` vs `strategy` vs `plan` vs `measure`), while distant fallbacks collapse into **trivial giveaways** (`apple`, `bicycle`). To break this razor-edge dilemma, noun distractor generation is governed by a **Triple Guardrail Architecture** combining dynamic SQL suffix inversion with declarative semantic presets:

```
┌────────────────────────────────────────────────────────────────────────┐
│                   Noun Triple Guardrail Architecture                   │
├────────────────────────────────────────────────────────────────────────┤
│ Pillar 1: Dynamic SQLite Suffix Inversion (0ms / 0 Token / 免建静态表) │
│   - Suffix rhyming nouns (-tion, -sion, -ance, -ence, -ment, -ity):    │
│     Directly queried from pedlex.db via reverse SQL LIKE:              │
│     SELECT word FROM ldoce WHERE word LIKE '%tion' AND pos = 'n'...    │
│   → Suffix rhyming peers dynamically mined without static table bloat  │
├────────────────────────────────────────────────────────────────────────┤
│ Pillar 2: Encyclopedic Taxonomy Category Exclusion Matrix              │
│   - Household Machine: appliance ↮ Handheld Tool: utensil / tool       │
│   - Bio Specimen: specimen ↮ Taxonomic Group: species / population     │
│   - Travel Memento: souvenir ↮ Award/Cert: trophy / certificate        │
│   - Latin Non-Suffix Roots: spec- → specimen, species, spectacle...    │
│   → Preserves contextual topic plausibility while blocking co-hyponyms │
├────────────────────────────────────────────────────────────────────────┤
│ Pillar 3: Shell Noun & Prepositional Governance Mandate                │
│   (insight INTO ↮ overview OF ↮ reflection ON)                         │
│   (reluctance TO DO ↮ aversion TO DOING ↮ objection TO DOING)          │
│   → Rigid syntactic clausal and prepositional gating                   │
└────────────────────────────────────────────────────────────────────────┘
```

1. **Clean Separation: Dynamic SQL vs. Declarative JSON**:
   - **No Static Tables for Morphological Suffixes**: `-tion/-sion`, `-ance/-ence`, `-ment` suffix peers are dynamically harvested on the fly from `pedlex.db` with CEFR/frequency filtering, preventing static JSON database redundancy.
   - **Declarative Presets for Deep Semantics Only**: Pure world-knowledge category exclusion maps (`noun_taxonomy_exclusions`), non-suffix root families (`noun_latin_root_clusters`), and prepositional complement constraints (`shell_noun_prep_governance`) are declaratively registered in `librarian/data/linguistic_rules.json`.
2. **Contextual Anchor Requirement**:
   - For 2nd-order (eventive) and 3rd-order (shell/relational) nouns, item stem generation must preserve authentic governing verbs (e.g. `reach a compromise`, `run a risk`) or post-nominal prepositions (`insight into`) to guarantee a deterministic single-key resolution.

---

## 9. Nine Multi-Word Unit (MWU) Slicing Families

For comprehensive technical specifications on cloze slot extraction, inflection synchronization, PedLex SQL mapping, and Oxford Thesaurus zero-collision distractor harvesting across multi-word units, refer to the authoritative architecture guide:
- 📖 [docs/multi-word-units-slicing-and-distractor-architecture.md](multi-word-units-slicing-and-distractor-architecture.md)

### Summary Taxonomy Matrix
1. **Phrasal Verbs (`shut down`, `get ahead`)**: Preserved as complete units. Distractors draw strictly from symmetric particle/verb contrast families (`get ahead` $\rightarrow$ `get along, get by, get away`).
2. **Compound Nouns (`passenger plane`)**: Evaluated via Attributive Classifier slot (`____ planes` $\rightarrow$ `passenger, cargo, fighter, charter`) or category contrast (`passenger plane, freight train, cargo ship, public bus`).
3. **Nominal Genitive Idioms (`peace of mind`)**: Tested via Head Noun slot (`____ of mind` $\rightarrow$ `peace, ease, calm, rest`). Distractors harvested from Oxford Thesaurus and verified against `ldoce_phrase_index` to guarantee zero collocational validity with `of mind`.
4. **Irreversible Binomials (`pros and cons`)**: Evaluated via Slot 1 (`the ____ and cons` $\rightarrow$ `pros, merits, gains, perks`) or symmetric binomial contrast (`ins and outs, ups and downs, dos and don'ts`).
5. **Exclamatory Formulas (`hats off to`)**: Tested via Metaphor Noun slot (`take my ____ off to` $\rightarrow$ `hats, caps, coats, gloves`) or conversational pragmatic peers.
6. **Composite Verbal-Prepositional Frames (`keep in touch with`)**: Tested via Medial Prepositional Noun (`stay in ____ with` $\rightarrow$ `touch, line, step, tune`) or aspectual light verb (`____ in touch with` $\rightarrow$ `keep, hold, take, catch`).
7. **Complex Prepositions (`in terms of`, `on behalf of`)**: Sliced at Medial Noun (`in ____ of` $\rightarrow$ `terms, light, view, spite`; `on ____ of` $\rightarrow$ `behalf, account, basis, charge`).
8. **Preposition-Stranding Bare Verbal Idioms (`give rise to`, `shed light on`)**: Sliced at Bare Nominal collocator (`give ____ to` $\rightarrow$ `rise, birth, way, place`) or governing verb (`shed, cast, throw, beam`).
9. **Prepositional Zero-Article Adverbials (`by accident`, `at stake`)**: Sliced at Adverbial Noun (`by ____` $\rightarrow$ `accident, incident, event, happening`). Zero collocation filter blocks pseudo-synonyms that form double keys (`by mistake`).

---

## 10. Per-POS Distractor Refactoring & Guardrails

1. **Declarative Rules Consolidation (`librarian/data/linguistic_rules.json`)**:
   - `noun_taxonomy_exclusion`, `gradability_rules`, and `adverb_functional_classes` are centralized in `linguistic_rules.json` and loaded via `linguistic_rules_loader.py` (mtime-cached).
2. **Adjectives**:
   - Enforces `predicative_only_adjs` (including `worth`), WordNet `a`/`s` top-3 satellite rank gating, `adj + prep` priority, hyphenated compound near-synonym guards, and `is_morphological_negation_pair` (banning trivial prefix-negation giveaways such as `unfamiliar`/`unaware`/`impolite`/`unstable`/`carelessly`).
3. **Adverbs**:
   - Routes distractors by functional class (`epistemic_stance`, `evaluative_stance`, `focusing`, `frequency`, `degree`, `time_aspect`), supports `-ly` base-adjective semantic transfer, demotes `orthographic_confusable` look-alikes, and enforces the bidirectional degree-gradability arena (`classify_adj_gradability`).
4. **Nouns & Verbs**:
   - **Nouns**: `is_noun_ontology_compatible()` applies a 7-category negative filter with top-2 `concrete_object`/`facility_place` and top-3 sense alignment; `orthographic_confusable` demotion + soft `"2+1"` paronym Slot-3 swap; `S1`/`W1` frequency sorting in phrase/collocation harvesting.
   - **Verbs**: `morph_rejected` padding tier ensures `inflect_verb_like_target()` preserves inflectional symmetry, and `_CAUSATIVE_PSYCH_DEF_RE` guards causative psychological verbs (e.g. `please`).
5. **MWUs, Function Words & CEFR**:
   - Uses attested `phrase_slot_peer` templates, invariant-verb tense sync, archaic/C1/tail-dedup guards, saturated idiom fallbacks, expanded preposition/conjunction paradigms (`provided`, `regarding`, spatial/contrast preps) with exact-synonym mutual exclusion (`regarding` $\leftrightarrow$ `concerning` $\leftrightarrow$ `about`, `despite` $\leftrightarrow$ `in spite of`), and a $\ge 2$-band niche-topic CEFR override in `cefr_calibration.py`.
6. **Single-Construct `SEMANTIC_ANTONYM` Batched LLM Distractor Rerank (`quiz_distractor_rerank.py`)**:
   - Controlled by `enable_llm_distractor_rerank` (`config.py`, skipped during `PYTEST_CURRENT_TEST` unless explicitly enabled). Applies strictly to pure semantic/antonym items while skipping protected `GRAMMAR_FIXED` mechanisms (`countability_contrast`, `phrase_slot_peer`, `cxn_contrast`, `gradability`, `quantifier_collocation_contrast`, `preposition_valency`, `orthographic_paronym`, `llm_{noun,adj,adv,verb}_taxonomy`) and `CXN_ANCHOR_TYPES` / `partitive` / `discourse` / `correlative` / `quantifier` frames.
   - Executes 1 batched JSON-mode LLM call per quiz to pick 3 distractors from a pure-semantic symbolic Top-10 pool (no orthographic look-alikes), guarded by three hard locks: strict subset-of-3 validation, cross-item anti-recycling cap (max 2 uses), and automatic `a(n)` + `distractor_mechanisms` + `micro_task` synchronization with zero-loss symbolic fallback.
7. **Batched Open-Slot LLM Lexical Distractor Proposer (`lexical_distractor_proposer.py`)**:
   - **Empirical Symbolic Boundary**: Purely symbolic taxonomies (LDOCE topics/thesaurus + WordNet coordinates) cannot exhaustively classify fine-grained open-class semantic siblings across authentic contexts without cross-domain drift (`ink` for `beverage`, `floor` for `sculpture`, `trucked` for `smashed`, `serialize` for `sterilize`, `dressed` for `administered`, `guidance` for uncountable concrete nouns). Furthermore, WordNet `lexfile` classifiers misclassify concrete vs. abstract nouns (`receipt` -> `noun.act`, `manuscript` -> `noun.communication`, with >30–40% mixed-sense overlap).
   - **Neuro-Symbolic Division (`enable_llm_lexical_distractors`, `LexicalDistractorProposer`)**: Instead of brittle static tables, offline caches, or concrete/abstract pre-classifiers, dispatches **1 stateless, uncached batched JSON call** before quiz generation covering all eligible open-slot **nouns, adjectives, adverbs, and pure-semantic verbs**, supplying each item's locked `sense_gloss`, `cefr` + `allowed_distractor_cefr` band, POS-specific constraint (`countability` for nouns, `position` `attributive`/`predicative` for adjectives, `transitivity` `transitive`/`intransitive` for verbs), and the blanked context `slot_sentence` (`____`).
   - **Four-Gate Deterministic Symbolic Funnel**: Every LLM candidate is strictly filtered and inflected in Python before entering `prescribed_options`:
     1. *LDOCE POS & Stem Verification*: `pos`/`pos_all`/`senses` POS attestation, `-ed`/`-ing` participial verb-stem recovery for adjectives (`purified`/`filtered`/`boiled`), `-ly` adjective-stem recovery for adverbs (`mildly`/`gently`), and US $\rightarrow$ UK spelling normalization (`jewelry -> jewellery`, `-ize -> -ise`).
     2. *Syntactic & Semantic Symmetry*: Countability alignment + `can_pluralize_noun_distractor` / `pluralize_noun` for nouns; `predicative_only_adjs` exclusion in attributive slots for adjectives; `extreme_limit_adjectives` vs. `scalar_degree_adverbs` clash guard for adverbs; `vt`/`vi` transitivity symmetry + `_inflect_verb()` inflection synchronization for verbs.
     3. *Dual-Track CEFR Calibration*: `is_cefr_compliant_distractor()` enforcing both curriculum ceiling and anti-giveaway floor.
     4. *Zero-Collision Double-Key & Sync*: Bidirectional synonym exclusion + `double_key_collision()` (including `_ly_adv_to_base_adj` backstop) + cross-item anti-recycling (`max 2`) + top-up from symbolic fallback when `< 3` survive, plus `a(n) ____` and `micro_task` option synchronization.
   - **Hybrid `prep` / `gerund` / Active `to_inf` Neuro-Symbolic Referee & Protected Construction Boundaries**:
     - Purely closed-set syntactic families remain strictly symbolic: `partitive`, `quantifier`, `discourse`, `correlative`, `v_obj_pp`, `v_obj_to_inf`, `[someone] to [verb]`, passive `be ____ to [verb]`, `adj ____ to [verb]`, `gradability`, `negative_inversion` inversion frames, `phrase_slot_peer`, and `CXN_ANCHOR_TYPES` outside `{"gerund", "to_inf"}`.
     - **Hybrid Routing for `prep`, `gerund`, and active `to_inf` (`_HYBRID_ELIGIBLE_ANCHOR_TYPES`)**: Rather than dropping to out-of-context symbolic fillers on polysemous verbs/adjectives governing prepositions or verbal complements, `LexicalDistractorProposer` attaches a targeted `syntax_note` and delegates contextual candidate nomination to the LLM while retaining deterministic symbolic referee control in `_filter_candidates()`:
       1. Blends **`1` same-domain semantic opposite that takes the construction/preposition + up to `2` valency/construction traps** (checked symbolically via `_word_takes_prep()` against BBI + LDOCE patterns and `pedlex_cxn_index`, with relaxed direct-object transitivity on `prep` verbs so transitive valency traps like `distrust` vs. `rely on` survive).
       2. Frame-first adjective position inference (`_infer_adj_position()` distinguishing post-blank prepositions/comparatives/clauses in `_NON_NOUN_AFTER_ADJ` from modified nouns) and `slot_sentence` alignment ensure the LLM never sees a predicative quote paired with `position: "attributive"`.
     - LLM-proposed items are tagged `llm_{noun,adj,adv,verb}_taxonomy` and preserved by `quiz_distractor_rerank.py`.
   - **10-Model Production-Prompt Benchmark Calibration**:
     - Evaluated across 10 local Ollama models on a 9-item mixed production-prompt suite (covering pure-semantic nouns/verbs, `shell_to_do`, `gerund`, `to_inf`, `prep` verbs, and `prep` adjectives):
       - **Recommended Production / Fast Tiers**: `gemma4:31b-it-qat` (`9/9`), `gemma4:12b` (`9/9`, `14.5s`), `mistral-small3.2:24b` (`8/9`, `43.5s`), `qwen4:35b-a3b` (`7/9`, `23.0s`).
       - **Unsuitable for Open-Slot Distractor Proposal**: `nemotron-3.5-lightning:30b` (`3/9`), `gpt-oss:20b` (`1/9`), `nemotron3:33b` (`0/9`), `muse-glimmer:30b` (JSON parse error / prompt regurgitation with `<|eot|>`). `qwen3.8:27b` and `granite4.2:30b` were also benchmarked in the 10-model matrix; `qwen3.8:27b` remains dedicated to L2 expert auditing (`judge_model`).
     - Deployments on weaker checkpoints can disable `enable_llm_lexical_distractors` cleanly without touching symbolic fallbacks.
   - **Prepositions, Conjunctions & Gate 3 Deferral**:
     - Expanded recall covers CEFR-tiered prepositions, participial/adjectival prepositions (`following`, `pending`, `barring`, `opposite`, `given`, `alongside`), and `SCONJ` conjunctions (`albeit`, `lest`, conditional/purpose/manner paradigms) with pairwise distractor synonym deduplication and definition-aware multi-family routing. Gate 3 (`DROP_FALLBACK_HEAVY_ITEM`) now runs in `QuizSkeletonBuilderMixin` *after* `LexicalDistractorProposer` so open-class/unindexed items rescued by neuro nomination survive while unrescued fallback items still drop cleanly.
8. **PedLex v3 (OALD 10 Backbone) Runtime Integration (`2026-12-16`)**:
   - **2a/2b Concrete Verb-Object Slot Selection**: Open transitive verbs select non-possessive generic concrete objects (`poss=False > poss=True`) from sense-locked OALD `unbox="snippet"` collocations and `examples`.
   - **`double_key_synonym_group` Guard Ordering (`distractor_guards_collision.py`)**: `are_oald_synonym_group_peers()` enforces OALD `synonym_groups` mutual exclusion **after** `evaluate_syntactic_slot_clash()`, ensuring syntactic/aspectual slot-clash exemptions (e.g., `quick glance` vs. `stare`) are never bypassed.
   - **OPAL & Wiki Card Enrichment**: `OPAL W` (B1+) calibrates `is_awl`, `OPAL S` calibrates `mode="spoken"` exemptions in `cefr_calibration.py`, and `vocab_card_enrichment.py` surfaces `thesaurus_note` (`Synonyms (...)`) + `ipa` on Obsidian Wiki cards (`opal_badge` intentionally omitted from card headers).
9. **Branch A/B Symbolic Pre-Screen, Symmetric OTE Gate, BBI MDX & `noun + of` Deprioritization (`2026-12-24`)**:
   - **BBI 3rd Ed. MDX Migration (`fea5eac`, `96ca020`, `4f017e8`)**: Replaced legacy PDF scraping with DOM parsing (`scripts/pedlex_v3/bbi_mdx_parser.py` → `12,708` clean rows, `0` defects), adding `sense_blocks` (`1,911` multi/named rows aligned by `double_key_collision(..., definition=...)`) and `usage_note` (`329` entries surfaced on Wiki vocab cards via `vocab_card_enrichment.py` when no LDOCE Grammar Box alert is present).
   - **Symmetric OTE 1-Hop Synonym Gate (`96ca020`)**: Candidate `sib_syns` in `LexicalDistractorProposer._filter_candidates()` now mirrors target-side OTE primary-sense synonyms (`core_synonyms` + `synonyms[:8]`), blocking cross-thesaurus near-synonyms (e.g., `benchmark ↔ indicator` via shared bridges `measure`/`gauge`).
   - **Branch A Symbolic `prep_trap` Pre-Screen & Inter-Distractor Root Guard (`58823e4`)**: Added `_collect_symbolic_branch_a_seeds()` for `syntax_mode == "prep"` (`noun`/`adj`/`verb`), aligning `_word_takes_prep()` with `ValencyProfile.post_head_preps("recall")`, allowing multiple verified `symbolic_prep_trap` near-synonyms (with OTE `senses[0]` supplement when `< 2`), taking 0-token `symbolic_fastpath` at `>= 3` survivors, and adding inter-distractor `are_same_word_family()` / `shares_derivational_root()` checks (`humanity ↔ inhumanity`).
   - **Generic `noun + of` Deprioritization (`f2988a5`)**: `pick_atomic_pattern_bundle()` deprioritizes bare post-nominal `noun + of` (`-25`) below stronger noun constructions (`that…`, `to [verb]`, non-`of` preps) unless `quote` or `preferred_anchor` explicitly attests `of`.
10. **Branch A Closure Hardening, POS-Aware CEFR & `+ adv./prep.` Intransitive Verb Guards (`2026-12-24`)**:
   - **POS-Aware CEFR & Singular-Slot Guard (`b70194a`, `6e1b4b9`)**: `is_cefr_compliant_distractor()` uses POS-aware target CEFR (`cefr_calibration.py`), singular noun slots block plural nouns, and `scorer_pedagogy_quiz.py` restricts mixed verb inflection L1 checks to verb POS tags.
   - **Branch A `valency_trap` Positive Closure (`2519399`, `86311cc`)**: Branch A `valency_trap` candidates must still pass `target_syns` mutual exclusion (`facility` vs. `feature`), hold positive competing valency rather than bare absence of the target preposition, and respect `noun.artifact + for` guards.
   - **`+ adv./prep.` Bare Intransitive Verb Hardening (`466305f`–`7597b3d`)**: `_verb_has_adv_prep()` matches bare intransitive `(+ adv./prep.)` frames without `sb.`/`sth.` (`plunge`, not `ask`/`allow`/`back`). For these targets, Branch A requires `vt`-only `valency_trap`s, deprioritizes prep-taking `ortho`s, blocks all `+ adv./prep.` candidates (including antonym-tagged `leap`) across both `role` selection and `_apply_survivors()` backfill, and prefers multiple `opposite`s.
   - **L2 Auditor Validation**: Switching `judge_model` in `wiki_config.json` to dense `Qwen3.8-27B` verified **`10/10 PASS` (`92.0%`)** on `Book_3_Unit_1_Section_A` with zero JSON truncation or false-positive double-key hallucinations.
11. **Two-Bucket 4-Channel Extraction, Dictionary-Richness Quiz Selection & Dual-Collocation Double-Key Gate (`2026-12-25`)**:
   - **Two-Bucket 4-Channel Extraction & Legacy Expressions Consolidation (`extraction_vocab_extractor.py`, `extraction_runner.py`, `syllabus_and_markdown.py`, `extraction_vocab_candidates.py`)**:
     - `vocab_selection_rerank` splits output into `core_testable` (`word` / `word_pattern` / `idiom` / `phrasal_verb` / `free_collocation` mapped directly to OALD `idioms`, `phrasal_verbs`, and `patterns` with `_canonicalize_oald_phrase` slash and trailing bare placeholder normalization) and `domain_glossary` (rendered in Wiki under a dedicated `# Domain & Background Glossary` section and deprioritized in `quiz_skeleton_builder.py` unless `core_testable` is short).
     - In syllabus-free mode, `extraction_runner.py` runs 4-channel vocabulary extraction first and invokes legacy `extract_deterministic_expressions` only as a backfill when `< 3` `core_testable` multi-word expressions were extracted, with normalized placeholder-stripped deduplication across merged lists.
     - `extraction_vocab_candidates.py` inspects sense-level `register` tags to filter majority/primary `offensive`/`slang`/`taboo` entries (e.g., plural `balls`) and incorporates Longman written frequency (`W1`/`W2`/`W3`) plus example richness into Stage 1 candidate scoring; `log_auditor.py` accepts both `core_testable` and legacy `selected`.
   - **Dictionary-Richness & 3-POS Balanced Quiz Selection (`quiz_vocab_cloze.py`, `quiz_skeleton_builder.py`, `quiz_prompt_context.py`)**:
     - `_single_item_pedagogical_priority()` returns `(tier, -richness)` combining LDOCE `ex_count`/`pat_count`/`col_count`, `is_awl`, `opal`, Longman `W1–W3`, and an asymmetric CEFR target-level gradient (`gap ∈ {0, -1}` rewarded, `gap == 1` unpenalized backup, `gap >= 2` non-academic penalized).
     - Sparse entries (`ex < 5` and `col == 0`) are demoted out of Tier 0/1 so thin prepositional entries (e.g., `superimpose`) cannot outrank core academic entries. `pos_cap = max(3, min(4, (quota_single + 1) // 2))` operates on IPA-stripped POS buckets, and `quiz_prompt_context.py` restores `multi_word_ratio=0.2` (`8` single words + `2` phrases interleaved).
   - **Dual-Collocation Slot Co-occurrence & L1 Homograph Fixes (`distractor_guards_collision.py`, `lexical_distractor_proposer.py`, `scorer_pedagogy_quiz.py`)**:
     - `double_key_collision()` triggers `partitive_of_families` on both blanked (`____ of`) and filled (`{target} of`) slots even when `anchor` is non-`of` (catching `burst` vs. `surge` under `a sudden ____ of activity`).
     - Added the **LDOCE Dual-Collocation Slot Co-occurrence Gate** (`content modifier + prep`): flags non-antonym distractors whose own LDOCE collocations independently attest both the slot's exact content modifier and `<w> <prep>` (catching `flurry`/`outburst` while preserving `lull`/`streak` and functional prefixes like `in ____ of`).
     - Generalized the `"orthogonal"` rule in `LexicalDistractorProposer` against same-slot collocation substitutes, and updated `scorer_pedagogy_quiz.py` to include `LinguisticEngine.lemma_of(o_head)` when validating inflected verb distractors (preventing false positives on irregular homograph `VBD` forms such as `found`).
12. **Unidirectional `(pos, sense_idx)` Passthrough, Over-Budget Syllabus Unification & Proposer/Gate Refinements (`2026-12-26`, `92e4914`–`4b38af5`)**:
   - **Unidirectional `(pos, sense_idx)` Passthrough (`schemas.py`, `extraction_vocab_extractor.py`, `extraction_runner.py`, `vocab_card_enrichment.py`, `syllabus_and_markdown.py`)**: `VocabularyItem`/`ExpressionItem` persist `sense_idx` (excluded from JSON schema and hidden from Markdown bullets, retained in `*_data.json`). When both canonical `part_of_speech` and integer `sense_idx` are locked upstream, `syllabus_and_markdown.py` skips re-calling `resolve_item_pos()` and `get_vocab_card_enrichment()` skips `_lock_sense()`.
   - **Definition-Confirmed POS Guard & Concise Error Traps (`contextual_pos.py`, `vocab_card_enrichment.py`)**: When `resolve_item_pos()` must run as a fallback, a PedLex-supported `manual_pos` confirmed by `definition` (e.g. infinitive `"to ..."` for `associate`) prevents spaCy participial overrides; `vocab_card_enrichment.py` filters out generic encyclopedia `pedlex_error_traps` essays (`"Choosing the right word:"`, `"GENERAL WORDS and EXACT WORDS"`), prefers `sense_idx`-matched notes, and caps length at `320` chars.
   - **Over-Budget Syllabus Unification (`extraction_vocab_extractor.py`, `extraction_runner.py`)**: Units with `len(syllabus_vocab) > target_count` now route through `_rerank_vocab_candidates_via_llm(..., syllabus_priority=True, syllabus_expressions=...)` (annotating `[SYLLABUS]` and appending `SYLLABUS EXPRESSIONS`), putting textbook units on the same 2-bucket + 4-channel pipeline as syllabus-free units while preserving `len <= target_count` fast skip. Merging backfilled expressions deduplicates by both normalized phrase key and normalized definition (`existing_norm_defs`).
   - **Proposer Routing & L1 Echo Gate (`lexical_distractor_proposer.py`, `quiz_integrity_gates.py`)**: Routed `half_slice_compound_noun_modifier` (`dividing line` → `... ____ line`, raising L2 from `REPAIR (65)` to `PASS (92)`) and `noun_taxonomy_sibling` (`concrete_sibling_clusters`) into `LexicalDistractorProposer`, while retaining `noun_latin_root` protection for non-colliding classical paronym sets (`statue/stature/statute/status`). Restricted L1 distractor stem-echo gate to exact verbatim surface matches so distinct irregular cognates (`sunken` vs `sunk`) pass L1 without forced `MUST CURE`.
13. **Dual-Section `[S-#]`/`pos` Rerank, Trap/CEFR Hardening & Scheme A Unit Log Grouping (`2026-12-26`, `6750ccd`–`2f73e54` + Rule 9 / `_entry_has_pos`)**:
   - **Dual-Section `vocab_selection_rerank` (`extraction_vocab_extractor.py`, `extraction_runner.py`)**: Numbers passage sentences as `[S-1] ... [S-N]` (`sid` normalized across `S-1`/`S1`/`1` and verified against sentence content before overriding `_locate_quote_for_term`), supplies both `WORD CANDIDATES` and `PHRASE & PATTERN CANDIDATES` (capped at 18 with ≤12-word PedLex glosses so the LLM vetoes literal mismatches like `lie at the bottom of` and filler phrases like `of the day`), applies PedLex-validated soft `pos` correction (correcting spaCy `rumble`/`port`/`starboard` mistags without hard-pruning before `WsdArbiter`), preserves `free_collocation` items backed by `headword` + `dict_pattern` as `hint_pattern`, and tightens legacy `_run_expressions_pass` backfill to run only when `syllabus_expressions` is under-covered or `v_items_list` is empty.
   - **Hygiene & Gate Fixes**: Strips OALD ellipsis (`…`/`...`) from phrase headwords (`extraction_vocab_extractor.py`, `quiz_vocab_cloze.py`); deduplicates `ctx.unit_headwords` to one tested target per blueprint item (`quiz_prompt_context.py`); checks all same-POS `patterns` before emitting `SYNTAX_COMP_TRAP` exclusivity warnings (`cease` dual `to do` / `doing` fix, `pedlex_cxn_traps.py`) and uses `an` for vowel-initial `GRAM_ATTRIBUTIVE_ONLY` defaults (`imperial`); fixes `get_ldoce_entry(..., pos=...)` `TypeError` in `contextual_pos.py` & `quiz_frames_clause_isolation.py`, passes `definition` from `quiz_skeleton_prep.py` (locking `demand` as `noun`), strips `See note at ...`/`⇨` cross-refs in `vocab_card_enrichment.py`; floors constituent-fallback `get_phrase_cefr` at `B1` (`cefr_calibration.py`, `syllabus_and_markdown.py`); fixes `_entry_has_pos` token-level matching (`lexical_distractor_proposer.py`, eliminating `"verb" in "adverb"` → `plained`).
   - **Scheme A Per-Unit Log Grouping (`logger.py`, `extraction_runner.py`, `quiz_generator.py`, `quiz_expert_audit.py`, `log_auditor.py`, `routes_system.py`)**: Binds `unit_log_context(unit_slug)` via `contextvars.ContextVar` (propagated into `ThreadPoolExecutor` via `copy_context().run`), writing compact `logs/<unit_slug>/<MMdd_HHmmss>_<task>.log` files with redundant `<unit_slug>_` filename prefixes stripped while keeping `rglob` backward compatibility for legacy flat logs.
14. **Proposer CoT Batching, Capped Hybrid Seeds, Passage-Anchored CEFR & Tier 0/1 Soft CEFR Ranking (`2026-12-26`, `f9cbd43`–current)**:
   - **Front-CoT Batching & Consolidated Logging (`lexical_distractor_proposer.py`)**: Caps proposer batches at `MAX_BATCH_SIZE = 10` with a single consolidated `lexical_distractor_propose.log` per run, requests `6 to 8` candidates with an explicit `countability-clash` prohibition for nouns, orders the output schema as front-CoT (`distinction → role → word`, validated by 3-arm ablation: `58.6%` survival vs. `37.5%` back / `45.0%` none), and vetoes self-confessed near-key distractors via `_DISTINCTION_SELF_CONFESS_RE`.
   - **Branch A Hardening (`gerund`/`to_inf` + `prep`)**: Extends `_collect_symbolic_branch_a_seeds()` and targeted `syntax_note` prompts to `gerund` / `to_inf` verbs (`symbolic_cxn_trap` + `symbolic_antonym`), exempts non-synonymous `opposite`/`orthogonal` peers from pure `double_key_pattern` collisions in `gerund`/`to_inf` slots (`refuse` ↔ `agree`/`promise`), expands `_HYBRID_PREPS` / `_POST_BLANK_PREP_ONLY_RE` with `about`/`by`/`as` (`anxious about`), and gates `symbolic_prep_trap` on `core_level` or `freq_tags` (blocking non-core archaisms like `carp`).
   - **Capped Symbolic Seeds & No 0-Token Fastpath**: Removes the 0-token `symbolic_fastpath` / `symbolic_antonym_fastpath` bypass and unaligned Branch A OTE `senses[0]` blind expansion; caps symbolic seeds at `≤ 2` (`≤ 1` per mechanism type) so every eligible item executes full Hybrid nomination with LLM contextual review.
   - **Passage-Anchored CEFR Ceiling & Tier 0/1 Soft CEFR Ranked Backfill (`cefr_calibration.py`, `lexical_distractor_proposer.py`)**: When `passage_level` is provided, `is_cefr_compliant_distractor()` anchors `ceiling_rank` and `effective_base_rank` directly on `passage_level` (matching the proposer batch band) while keeping `floor_rank` on `min(target, passage)` so low-CEFR core peers/antonyms (`refuse` ↔ `agree`) are not falsely floored. In `_filter_candidates(..., allow_soft_cefr=True)`, strict CEFR candidates form Tier 0 (always preferred); candidates passing all grammar, valency, 1-hop synonym, and double-key gates that fail only strict CEFR may enter Tier 1 via `_soft_cefr_tier1_distance()` (preserving hard physical/register/stopword red lines and banning C1/C2 in A1/A2 passages) to backfill strictly when Tier 0 yields `< 3` (`allow_soft_cefr=False` for static symbolic seeds). Verified on the 17-word adversarial benchmark (`B2`): `llm_full` rose from `9/17` (`52.9%`) → `16/17` (`94.1%`), `fallback` dropped from `2` → `0`.





15. **Stem-First + Abstract Distractor-Plan v2 Pipeline (`2026-12-28`, `vocab_stem_first_pipeline.py`)**:
    - **Why Naive Stem-First Failed (Controlled A/B across B1/B2/C1, 30 items/arm)**:
      - Passing a finalized blanked sentence directly to a 31B local LLM (`gemma-4-31B-it-qat`) triggers **Blank-Completion Synonym Hijacking**: the model defaults to Cloze mode and proposes near-synonyms that also fit the slot (`of the order of` → `in the region of`, `predicts` → `forecasts`, `multiplied` → `expanded`).
      - Results: Naive Stem-First scored `26/30 (86.7%, L2 80.7)` vs. production Distractor-First `29/30 (96.7%, L2 90.0)`. However, showing 1 locked-sense OALD `reference_example` produced **`0/30` 4-gram copies** and cut stem latency nearly in half (`17.7s → 9.5s`).
    - **Breakthrough — Abstract `distractor_plan` + `avoid_synonyms` (v1 & v2 Ablations)**:
      - Adding Round 1 explicit exclusion angles (`distractor_plan`) + `avoid_synonyms` cured synonym hijacking across both full-stem (`B1`) and blind-stem (`B2`) arms on real B1/B2/C1 units: **`B1: 30/30 (L2 90.6, 39.6s)`** and **`B2: 30/30 (L2 90.8, 40.0s)`** (`-39%` latency vs. Distractor-First `65.7s`), with `B1` producing tighter contextual/inflectional alignment (`worthless` → `profitable` vs. `precious`, `multiplied` → `shrank` vs. `shrunk`).
      - On the 20-item adversarial 5-class stress bench (`valency_verb`, `grammar_noun`, `position_adj`, `adverb`, `polysemy_func`), v1 scored `18/20 (L2 84.3, 44.4s)`. Auditing the raw Round 1/2 logs revealed 4 structural bugs:
        1. **Concrete Example Anchoring inside `distractor_plan`**: Round 1 snuck `(e.g., 'informed')` / `(e.g., 'diaphanous')` into `angle`, directly causing Round 2 to echo them (echoing Invariant #7 Anti-Anchoring Law).
        2. **Linear `picked[:3]` Truncation**: Dropped Plan 3 (`opposite`) in nearly every item.
        3. **Self-Invented `grammatical` Role on Nouns**: Induced countability/number clashes (`equipment` → `tool`, `criterion` → `requirements`).
        4. **Hard Space Rejection on Prepositions**: Rejected valid complex prepositions (`because of`, `due to`, `owing to`).
      - Fixing all 4 invariants in **v2** raised the same 20-item adversarial benchmark to **`20/20 PASS (100%)`, `20/20` blind-solve, `L2 91.8 (+7.5)`, `0` 4-gram copies, `40.3s/10 items (-4.1s)`**:
        - `valency_verb`: `4/4 (92.2)` | `grammar_noun`: `4/4 (88.8)` | `position_adj`: `4/4 (91.2, +18.7)` | `adverb`: `4/4 (93.0)` | `polysemy_func`: `4/4 (93.8, +21.3)`.
    - **Production Integration (`enable_stem_first_vocab_quiz: true`)**:
      - **Single-word targets** run Round 1 (`vocab_stem_and_plan`) → Round 2 (`vocab_plan_distractors`) + symbolic gates (word family, leakage, `avoid_synonyms`, 1-hop synonym collision, CEFR ceiling/floor, 1–2 word preposition allowance, round-robin 1-per-angle selection, upstream fallback backfill) → Round 3 (`vocab_explanations`).
      - **MWU Stem-First v2 Extension (`2026-12-28`, 16-item B1/B2/C1 benchmark)**:
        - **Arm A (`pedlex` symbolic baseline)**: `12/16 PASS`, `1 REPAIR`, `3 REWRITE`, `2` true double-keys (`of the order of ↔ to the tune of`, `get rid of ↔ get shot of`), `1` corrupted phrase (`make faces face`), `1` sense drift (`on end`), `Mean L2 78.9`.
        - **Arm B v1 (MWU Stem-First + strict template forcing)**: `13/16 PASS`, `2 REPAIR`, `1 REWRITE` (Judge false alarm), `Mean L2 86.8`, `PedLex attested 33/48 (69%)` — exposed template-forcing (`in the safe of`) and headless-fragment `valency_trap` (`the time of`).
        - **Arm B v2 (positive complete-phrase plan + grammatical-role matching + target-substring containment gate + soft PedLex prioritization)**: `12/16 PASS`, `4 REPAIR` (minor distractor polish only), **`0 REWRITE`, `0 double-keys`, `16/16 Blind OK`, `Mean L2 87.1 (+8.2)`, `PedLex attested 39/48 (81%)`**.
        - Multi-word phrases now execute the same 3-round `phrase_plan` pipeline with hard gates (`2–5` words, `avoid_synonyms`, target-substring containment blocking e.g. `days on end`, `_FRAME_PREP_SYNONYM_GROUPS`, leakage, inappropriateness), soft PedLex prioritization inside each angle bucket, and round-robin 1-per-angle selection with guarded upstream fallback backfill.
      - Any failure or invalid blank count degrades cleanly back to legacy `vocabulary_quiz.md`.

16. **Bidirectional MWU Overlap Fix & `pedlex_error_traps` `usage_note` A/B Experiment (`2026-12-29`, Deferred from Production)**:
    - **Bidirectional Target-Overlap Hard Gate (`vocab_stem_first_pipeline.py`, `tests/test_vocab_stem_first.py`)**:
      - Real-world blind evaluation (`Q39` in `Book_4_Unit_2_Section_A`) exposed an asymmetry in `assemble_phrase_round_robin_distractors`: when Round 2 nominated only single-word verbs (`loathe`, `abhor`, `authorize`, `sanction`, `evaluate`, `scrutinize`) for `approve of`, all 6 were rejected by `len(toks) < 2`, triggering Pass 3 `fallback_options` (`["refuse", "reject", "approve"]`) where `approve` slipped through because Pass 3 lacked bidirectional substring and headword-family checks.
      - Added `_violates_target_overlap()` (used in both `_check_cand` and Pass 3 `fallback_options`, alongside `leak_rejected` in Pass 3) to block bidirectional word-boundary substring containment (`approve` ↔ `approve of`) and single-word headword-family overlap (`approved` ↔ `approve of`) while preserving multi-word particle contrasts (`give in` for `give up`). Verified by `tests/test_vocab_stem_first.py` (`16 passed`).
    - **Controlled `gemma4` A/B Experiment — `pedlex_error_traps` `usage_note` in Round 1 (5 high-trap items: `approve of`, `result of`, `discuss`, `marry`, `explain`)**:
      - **Observed Gains (Control without `usage_note` vs. Treatment with `pedlex_error_traps.rule_note`)**:
        - `marry`: Control produced intransitive `"decided to ____ in a small ceremony"` (inviting `get married`); Treatment anchored transitive `"decided to ____ her childhood sweetheart"` (`marry sb (WITHOUT with/to)`).
        - `explain`: Control produced generic `"____ the installation process step by step"`; Treatment anchored valency-locked `"____ the new software update to the rest of the team"` (`explain sth to sb`), enabling Round 2 to nominate `tell` / `inform` as genuine double-object traps.
        - `approve of`: Treatment kept personal-decision register (`parents ... my decision`) and Round 1 explicitly planned `formal_confusion` (`targeting the 'approve sth' sense`), yielding Round 2 distractors `['condemn', 'speak out against', 'sign off on', 'grant permission for', 'be fond of', 'take a liking to']` (`speak out against` / `sign off on` / `be fond of` — zero cognate collision).
        - `result of` & `discuss`: Both arms remained clean (`the ____ the new housing development`, `____ the proposed budget`); Treatment Round 2 nominated `['impact on', 'influence over', 'coincidence with', 'occurrence during', 'intention behind', 'motivation for']` and `['talk', 'chat', 'clash over', 'quarrel', 'gab', 'shoot the breeze']`.
      - **Why Held Out of Production for Now (3 Open Engineering Risks)**:
        1. **Prompt Length / Token Bloat**: Raw `pedlex_error_traps.rule_note` entries (especially `COMMON_ERROR_CORPUS`) often exceed 300 chars with multiple inline quotes, inflating Round 1 batch context.
        2. **Over-Rigid Grammar Prescriptions**: Verbose prescriptive notes risk over-constraining Round 1 stem naturalness on ordinary items.
        3. **Downstream L1 Gate Stripping (Critical Mismatch)**: `usage_note`-guided Round 2 deliberately nominates cross-category/multi-word learner traps (`marry with`, `get married to`, `married`, `wedded` for `marry`; `clash over` for `discuss`; `condemn` for `approve of`), which current single-word POS, shape, and word-family L1 gates immediately reject. Production integration therefore requires a concise, distilled `usage_note` format plus an explicit policy on which error-trap distractors L1 gates should allow.
    - **Cross-Check with `confusable_derivational_clusters` (`linguistic_rules.json` ↔ `pedlex_error_traps`) & Unified Roadmap**:
      - Auditing all `58` words in `linguistic_rules.json`'s `confusable_derivational_clusters` (e.g., `economic/economical`, `historic/historical`, `industrial/industrious`, `sensible/sensitive`, `continual/continuous`) shows that legacy `distractor_vocab_harvest.py` still tags them via `derivational_confusable`, whereas Stem-First v2 (`vocab_stem_first_pipeline.py`) ignores `confusable_derivational_clusters` and blocks both `economic/economical` and `historic/historical` via `LE.are_same_word_family() == True`.
      - Querying `pedlex.db` reveals **`23/58` words** in `confusable_derivational_clusters` already have explicit `COMMON_ERROR_CORPUS` / `GRAMBOX_RULE_TRAP` contrast entries (`economic/economical`, `historic/historical`, `continual/continuous`, `imaginary/imaginative`, `industrial/industrious`, `respectable/respectful`, `sensible/sensitive`, `social/sociable`, `personality/personnel`, plus single-item traps like `exhaustive`, `comprehensive`, `confident`, `dependent`, `preference`).
      - **Unified Future Design ("Error-Trap-Gated Contrastive Channel")**: Both syntactic/collocational traps (`approve` vs `approve of`, `marry` vs `get married to`, `discuss` vs `discuss about`) and derivational minimal pairs (`economic` vs `economical`, `industrial` vs `industrious`) share the exact same prerequisite — **never blindly relax L1 gates** (which causes double-keys like `approve of + budget` or borderline `historic/historical`), and instead: (a) pass a **1-line distilled `usage_note`** into Round 1 so the stem anchors away from the competing sense/frame, and (b) grant a **scoped L1 exemption (max 1 trap slot)** strictly when backed by a verified `pedlex_error_traps` / `confusable_derivational_clusters` entry and audited by L2.

17. **Single-Pattern `spaCy` Valency Alignment & Deferred Stem-CEFR / 3-Class Selection Findings (`2026-12-30`)**:
    - **One-Pattern `grammar_tag` + `spaCy` Alignment (`vocab_stem_first_pipeline.py`, `tests/test_vocab_stem_first.py`, `17 passed`)**:
      - A 3-arm `gemma4` experiment (`cease`, `regret`, `remember`, `prefer`) confirmed that multi-pattern `grammar_tag` (`limit=3`) suffers from pretraining frequency bias (e.g. `cease` → `cease all operations`, `remember` skipping `doing` for `to lock`), whereas `one pattern` + aligned `reference_example` achieved `100%` controlled frame switching on `regret`, `remember`, and `prefer` (with only `cease to do` still pulled toward `cease firing`).
      - Tightened `single_word_plan` and `phrase_plan` in `vocab_stem_first_pipeline.py` to `limit=1` via `_lookup_entry_with_headword_fallback()` (recovering noisy extractions like `prefer to sth`) and `_extract_spacy_valency_signals()` (handling `ccomp+nsubj+TO` for `allow`, `prep->pcomp VBG` for `prevent`, passive `agent` `by`, `wh-` clauses, `\bto do\b` vs `to doing`, and hyphenated-noun guards for `make up`), verified across `12/12` `prefer` cases and `17/17` unit tests.
    - **Deferred Exploration #1 — Stem CEFR Overshoot Audit (30 `Plan_Guided_v2` stems)**:
      - Scanning all 30 `Plan_Guided_v2` stems against `Passage_CEFR` showed that naive `> Passage_CEFR` token rejection misfires on contractions (`don't` → `don`/`t`), lemma collapses (`wedding` → `wed`), and normal $i+1$ context words (`economics` in B1, `clients` in A2), whereas `+2` tier overshoots (`template` C1 in B1, `convoy`/`overhaul` C2 in B2, `credentials` C2 in C1) represent genuine lexical difficulty outliers.
    - **Deferred Exploration #2 — 3-Class Vocabulary Selection (`pedagogical` / `testable` / `domain`, `1` & `2` overlap vs. `1/2/3` all-overlap) — Shipped (see Section 19)**:
      - Tested `gemma4` across 4 real CEFR-graded units:
        - `Book_1_Unit_5_Passage_A` (`A2`, `474` words): `9/25` `testable` (`reduce, recycle, resource, cause, crisis, turn off, shut down, care about, make a difference`), separating concrete `computer/electricity/metal` (`pedagogical`) and `carpooling/landfill/shareholder` (`domain`). Allowing `1/2/3` full overlap on full text still yielded `9/25` (rightly keeping A2-overshoot `corporate/classification/shareholder` out of A2 MCQ).
        - `Book_2_Unit_1_Section_A` (`B1`, `979` words): `13/26` `testable`, separating `look` / `be full of` and linguistic terms `parts of speech` / `subjunctive mood` (`domain`).
        - `NCE_Book_3_Lesson_10` (`B2`, `296` words): `8/23` `testable` (`colossal, regard as, set out, spot, immense, faint, collision, abandon`) under `1&2` overlap; allowing **`1/2/3` all-overlap** lifted it to **`10/23`** (`collision` and `watertight` tagged `['pedagogical', 'testable', 'domain']`, plus `loss of`), while still filtering `iceberg/lifeboat/watertight compartments/liner` (`domain`-only) and easy `beside/float/avoid`.
        - `Book_4_Unit_2_Section_A` (`C1`, `1038` words): `14/26` `testable`, separating `psychotherapist/redwood/dietary fads/protein supplements` (`domain`) and transparent `addict/transformation/approve of`.
      - **Open Design Question (Not Wired into Code)**: Short A2/B2 passages (`296–474` words) naturally yield `9–10` pure `testable` items; how to reconcile quiz item count with CEFR-appropriate testability—without deterministic code guessing semantic CEFR—remains to be designed cleanly.

18. **Object/Perspective Contrast Experiment & `pedlex_error_traps` Taxonomy/Distillation Blueprint (`2026-12-30`)**:
    - **Controlled `gemma4` A/B Experiment (5 Classic Object/Perspective Pairs: `assure/ensure`, `rob/steal`, `borrow/lend`, `approve of/approve`, `explain/tell`)**:
      - Even without hints, `gemma4` inherently understands object/perspective constraints in isolated prompts (`5/5` exclusive stems), **but** missed explicit syntactic-frame explanations on `explain vs tell` (falling back to vague semantics instead of `*tell sth to sb`) and didn't anchor `borrow ... from you`.
      - Supplying a **1-line distilled `usage_contrast` (~15 words)** immediately sharpened both stem anchoring (`borrow ... one from you`) and diagnostic explanations (`'Tell' cannot be used with 'tell [something] to [someone]'`), without the 300+ char prompt bloat of raw `COMMON_ERROR_CORPUS` essays.
    - **Full Audit & Slimming Classification of `pedlex_error_traps` (`10,708` rows across 6 `trap_type`s in `pedlex.db`)**:
      1. **4 Structural Grammar Tag Types (`5,896` rows — already concise & covered by `grammar_tag`)**: `GRAM_UNCOUNTABLE` (`3,020`), `GRAM_INTRANSITIVE` (`1,846`), `GRAM_ONLY_BEFORE_NOUN` (`803`), `GRAM_NOT_BEFORE_NOUN` (`227`). No further slimming needed.
      2. **`GRAMBOX_RULE_TRAP` (`661` rows, `374` words)**: Uniform `"<1-sentence rule>. You say: ... ✗Don't say: ..."` format → **0-token deterministic truncation** before `You say:` / `✗Don't say:` cleanly shrinks to `60–80` chars.
      3. **`COMMON_ERROR_CORPUS` (`4,151` rows, `1,549` words; `2,023` rows / `925` words contain `sb/sth/Compare` object/perspective cues)**: Splits cleanly into 3 actionable sub-buckets:
         - **Cross-ref Stubs (`176` rows, `See note at ...`)**: Pure pointer noise → **drop**.
         - **Formulaic / Quote-Wrapped Rules (`3,523` rows with `'...'` examples; `1,061` already `<=120` chars)**: Deterministic stripping of quoted `'...'` examples shrinks most to `80–120` chars.
         - **Multi-Word Contrast Essays (`300–525` chars, e.g., `abandon vs abolish`, `able vs capable`, `assure vs ensure`)**: Best handled by **one-time offline LLM distillation** into a compact 1-line `usage_contrast` column stored back in `pedlex.db` (`0` runtime distillation tokens).

19. **Production Shipments: Distilled Usage Contrasts, R1 Schema Ordering & 3-Class Overlapping Vocabulary Curation (`2026-12-31`)**:
    - **Distilled `pedlex_usage_contrasts`, Bidirectional MWU Overlap & Single-Pattern Alignment (`5784f0a`)**:
      - Populated `pedlex_usage_contrasts` (`2,860` rows across `near_synonym`, `register_grammar`, `valency_prep`, `object_perspective`) in `pedlex.db`; wired `valency_prep` and `object_perspective` via `_extract_usage_contrast()` in `vocab_stem_first_pipeline.py` (with `approve` corrected to dictionary-faithful contrast).
      - Hardened bidirectional target-overlap gating (`_violates_target_overlap()`) and single-pattern `grammar_tag` + `spaCy` valency alignment (`_lookup_entry_with_headword_fallback()`, `_extract_spacy_valency_signals()`).
    - **MWU Leading Modal/Negator Guard & Same-Form `avoid_synonyms` (`c67e681`)**:
      - Added `_LEADING_MODAL_NEG` guard in `assemble_phrase_round_robin_distractors` to block malformed MWU fragments (e.g. `can handle`, `not mind` for `care about`) and tightened `avoid_synonyms` to stay same-form (phrase-for-phrase).
    - **R1 JSON Field-Order Fix (`f800e70`)**:
      - Swapped `"question"` before `"surface_form"` in `vocab_stem_first_pipeline.py` `user_r1` schema to eliminate autoregressive tense lock-in primed by `reference_example` (e.g., `"They've turned off..."` locking `"turned off"` and forcing awkward stem phrasing); verified `10/10 PASS` (`L2 92`, `blind_solve_accuracy = 1.0`) on `Book_1_Unit_5_Passage_A`.
    - **3-Class Overlapping Vocabulary Curation (`f1bc456` + backfill tune)**:
      - Updated `_rerank_vocab_candidates_via_llm` (`extraction_vocab_extractor.py`) to classify verbatim items with overlapping `roles` from `["pedagogical", "testable", "domain"]` anchored to `Passage_CEFR`, returning `{"items": [{"item", "sid", "roles", "gloss"}]}` (backward-compatible with legacy `core_testable` / `domain_glossary` / `selected`).
      - **7-subset role routing**: `"testable"` in roles (incl. all-3 overlap) → `core_testable`; `"domain"` without `"testable"` (`["domain"]` or `["pedagogical", "domain"]`) → `domain_glossary`; `["pedagogical"]`-only → `pedagogical_only`.
      - **Extreme-CEFR demotion guardrail**: post-WSD single words tagged `core_testable` that overshoot the passage ceiling (`A1/A2` demoting `C1/C2`, `B1` demoting `C2`, e.g., `swell` C1 and `classification` C1 in `Book_1_Unit_5_Passage_A`) are demoted to `pedagogical_only` — preserved in the main Wiki section while excluded from default MCQ selection.
      - **`domain`-first lock & capped non-domain backfill**: `domain_glossary` entries are locked into `picked_lows` before any tail backfill (preventing unpicked filler from stealing `liner` / `lifeboat`), and under 3-class mode tail backfill triggers solely when non-domain count `< min(target_count, 10)` (capped at `min(target_count, 10) + 2 - len(reordered)`).
      - **Markdown round-trip, 3-tier quiz selection & L1 log audit**: `syllabus_and_markdown.py` keeps `core_testable` and `pedagogical_only` in the main Wiki section (persisting `pedagogical_only` and `domain_glossary`); `quiz_skeleton_builder.py` selects `core_testable` exclusively when sufficient and backfills `pedagogical_only → domain_glossary` only on short-passage deficits; `log_auditor.py` accepts `items` for `vocab_selection_rerank` (`L1_STRUCTURAL_SCORE: 100.0%`).
      - **5-Unit A2–C1 Empirical Before/After (`gemma-4-31B-it-qat`, bare text without syllabus)**:
        - `Book_1_Unit_2_Passage_A` (`A2`, 420w): Old `24 core / 0 domain` → New `8 testable / 5 ped_only / 3 domain` (removed `post, online, staff, team, print, teen, program`).
        - `Book_2_Unit_1_Section_A` (`B1`, 945w): Old `21 core / 5 domain` → New `19 testable / 1 ped_only / 6 domain` (all 6 grammar metalanguage terms routed to `domain`).
        - `Book_3_Unit_1_Section_A` (`B2`, 968w): Old `25 core / 0 domain` → New `17 testable / 3 ped_only / 1 domain` (removed `campus, device, suite, tablet, tribe`).
        - `Book_4_Unit_2_Section_A` (`C1`, 1001w): Old `21 core / 5 domain` → New `20 testable / 0 ped_only / 3 domain` (all 20 C1-grade targets; `all the rage` cleaned of leading `be`).
        - `NCE_Book_4_Lesson_14` (`C1`, 263w): Old `20 core / 6 domain` → New `5 testable / 7 ped_only / 6 domain` (safety buffer restored after non-domain backfill tune, zero `domain` stolen).

20. **Parametric Learner-Dictionary Usage / Common-Error Memory Activation & Syntactic Exclusion Boundary (`2027-01-01`)**:
    - **Core Discovery — Latent Parametric Lexicographic Memory**:
      - Local open-weight models (`gemma-4-31B-it-qat`, `Qwen3.8-27B`, `nemochonk`) already encode standard learner-dictionary (Oxford / Longman / Cambridge) Usage notes and attested L2 common errors in their parameters, but generic MCQ prompts fail to activate this register.
      - Adding a lightweight register anchor (e.g., `grounded in learner-dictionary usage boundaries and attested L2 learner errors` or `standard learner-dictionary usage`) shifts generation away from noisy synonym-substitution drills toward prototypical collocations and discrete **lexico-grammatical / valency exclusion** traps.
    - **Standalone A/B/C Common-Error Memory Experiment (decoupled from production overlap gates)**:
      - Setup: `10` real `COMMON_ERROR_CORPUS` items from `pedlex_usage_contrasts` spanning A2–C1 (`approve`, `contact`, `obey`, `discourage`, `cook`, `destination`, `print`, `worthwhile`, `severe`, `shoot`); generator `gemma-4-31B-it-qat`; independent judge `Qwen3.8-27B`.
      - **Arm A (`A_control` — `word + pos + definition` only, no cue)**: `0/10` (`0.0%`) exact `pedlex` contrast hit, `0/10` (`0.0%`) any real common error, `6/10` (`60.0%`) single-key valid, `2/10` (`20.0%`) disputed/fake rule, mean score **`24.0`**.
      - **Arm C (`C_dict_memory_cue` — same input as A, NO contrast fed, only dictionary Usage/Common Errors activation cue)**: **`4/10` (`40.0%`)** exact `pedlex` blind recall (`contact` vs `*contact with`, `discourage sb from doing` vs `*to`, `cook` vs `cooker`, `worthwhile to attend` vs `*worth/worthy to attend`), **`10/10` (`100.0%`)** any real documented L2 common error, `7/10` (`70.0%`) single-key valid, **`0/10` (`0.0%`)** disputed/fake rule, mean score **`68.0` (`+44.0` over A)**.
      - **Arm B (`B_oracle_contrast` — explicit 1-line `pedlex_usage_contrasts` grounding)**: **`8/10` (`80.0%`)** exact `pedlex` contrast hit, `9/10` (`90.0%`) any real common error, **`9/10` (`90.0%`)** single-key valid, `1/10` (`10.0%`) disputed/fake rule (`shoot`), mean score **`81.5` (`+57.5` over A)**.
    - **Linguistic Mechanism — Why Grammatical/Valency Exclusion Is the Safest Distractor Class**:
      - Nearly every `95`-score airtight item across Arms B and C relied on **discrete lexico-grammatical / valency exclusion** (`*worth to attend`, `*contact with sb.`, `*obey to rules`, `*discourage sb. to do`, `*agree/consent it`), where ungrammaticality is binary (`0/1`) and immune to loose contextual re-interpretation.
      - Items that wobbled or caused double-keys were predominantly **continuous semantic/register nuance** traps (`severe look` vs `serious look`, `approve` vs `accept`, `shoot someone dead` vs `shoot someone to death`).
      - Completes the dual-track design principle: use **lexico-grammatical / valency exclusion** whenever a word carries a hard syntactic boundary (via `pedlex_usage_contrasts` + dictionary-memory cue), and fall back to **abstract semantic exclusion** (`opposite` + `orthogonal` + `avoid_synonyms`) for plain content words without distinctive valency traps.
    - **Two Empirical Guardrail Boundaries**:
      - **Symbolic lexical existence & single-key gating remain mandatory**: Arm C hallucinated non-words (`chefry`, `valuablely`) and slipped on `3/10` single-key checks (`obey/follow`, `severe/serious`, `shoot/fire`), confirming that parametric dictionary activation complements—never replaces—`pedlex.db` attestation gates and independent blind judging.
      - **Prescriptivist / frequency-preference filter on Common Errors**: Even authentic corpus-derived `COMMON_ERROR_CORPUS` notes (`shoot someone dead` vs `shoot someone to death`) can reflect frequency preferences rather than hard ungrammaticality; independent judge screening is required to keep disputed/prescriptivist traps out of single-key MCQs.
    - **Production Pipeline Mini-A/B & Paper Follow-Up Note**:
      - Zero-mutation Round 1 A/B check inside `vocab_stem_first_pipeline.py` (`gemma-4-31B-it-qat` + `Qwen3.8-27B`) showed neutral-to-positive, zero-regression behavior (`Book_1_Unit_2_Passage_A` A2: `ped_avg 89.90` vs `89.70`, `10/10 PASS`; `Book_4_Unit_2_Section_A` C1: `10/10 PASS`, `ped_avg 92.20`, including `approve of`, vs baseline fallback).
      - **TODO (Paper Follow-Up)**: Incorporate this A/B/C parametric dictionary-memory activation finding and the discrete syntactic-exclusion vs. continuous semantic-nuance distinction into the manuscript after the current TEFLE revision cycle settles.
