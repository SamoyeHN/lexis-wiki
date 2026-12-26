# Project Evaluation & Engineering Improvement Roadmap

> **Snapshot Date**: 2026-11-19 (baseline commit `531b105`)  
> **Scope**: Architecture, maintainability, engineering guardrails, frontend/template structure, documentation alignment, and end-to-end quality evaluation of `lexis-wiki`.

---

## 1. Executive Summary

- **Core Strengths**: Strong neuro-symbolic architecture (`spaCy + PedLex + WordNet`), 0-token deterministic quality gates, SLA/psychometric rigor, and 30-unit corpus regression auditing (`tests/audit_blueprints.py`, `tests/audit_cloze.py`).
- **Primary Risks**: Structural maintainability debt (multi-thousand-line functions and flat Mixin God Classes), missing engineering guardrails (no lint/typecheck/CI, 333 broad `except Exception` catches, uneven test coverage), frontend/template duplication, weak internal dict contracts, and documentation drift.

---

## 2. Diagnosed Weaknesses (Evidence-Based)

### P0 — Monolithic Functions & Flat Mixin Inheritance ("Pseudo-Modularity")
- Codebase totals **100,228** Python lines across `librarian/`, `tests/`, and `scripts/`, with **85 functions $\ge 150$ lines** in `librarian/`.
- Largest single functions:
  - `build_precomputed_target_skeletons()` (`librarian/linguistics_core/quiz_vocab.py:1089`): **3,473 lines**
  - `generate_vocab_distractors()` (`librarian/linguistics_core/distractor_engine.py:230`): **3,129 lines**
  - `_lock_sense()` (`librarian/linguistics_core/wsd_engine.py:488`): **2,510 lines**
  - `generate_quiz()` (`librarian/processor_core/quiz_generator.py:1390`): **1,299 lines**
  - `determine_contextual_pos()` (`librarian/linguistics_core/cefr_and_morphology.py:2286`): **1,279 lines**
  - `generate_phrase_distractors()` (`librarian/linguistics_core/distractor_engine.py:6022`): **1,217 lines**
  - `_score_pedagogy()` (`librarian/evaluator.py:948`): **1,209 lines**
  - `chat()` (`librarian/llm.py:427`): **1,018 lines**
  - `main()` (`librarian/cli.py:10`): **849 lines**
  - `handle_api_post()` (`librarian/dashboard.py:1063`): **710 lines**
- `LinguisticEngine` (`librarian/linguistics.py`) composes **7 Mixins** (with nested sub-mixins under `QuizSkeletonsMixin`) and `WikiProcessor` (`librarian/processor.py`) composes **4 Mixins**. Implicit `self` sharing makes local refactoring and static analysis difficult and encourages patch-on-patch branching.

### P1 — Missing Engineering Guardrails & Uneven Test Coverage
- **Zero Static Analysis / CI**: No `.github`, `ruff`/`flake8`, `mypy`, or `pre-commit` configuration in the repository or `pyproject.toml`.
- **Silent Exception Swallowing**: **333** broad `except Exception` blocks across `librarian/`, risking silent fallbacks that hide schema/SQL/edge-case bugs.
- **Skewed Test Coverage**:
  - Linguistic core is heavily tested, but `tests/test_linguistics.py` alone has grown to **5,635 lines**.
  - Engineering/delivery modules have near-zero coverage: `exporter.py` (1,337 lines) and `tts_engine` have **0** references in `tests/`; `dashboard.py` (1,830 lines) is referenced in only **2** test files (`test_dashboard_api.py` is ~1KB).

### P1 — Frontend & Template Duplication
- `librarian/static/js/dashboard.js` is a **4,951-line** single-file vanilla JS monolith with no module boundaries or type checking.
- `librarian/dashboard.py` hand-rolls HTTP routing over `http.server` / `socketserver` (`handle_api_post` = 710 lines) with in-memory `DashboardState.jobs`.
- Seven interactive HTML templates (`video.html` 1,475 lines, `cloze.html` 1,249, `vocabulary.html` 1,153, `reading.html` 1,039, `mindmap.html` 979, `listening.html` 864, `translation.html` 856) inline large amounts of duplicated CSS/JS boilerplate (scoring, hints, theming, progress UI).

### P2 — Untyped Internal Contracts, Doc Drift & Repo Hygiene
- Core pipelines pass deeply nested untyped `dict`s across `quiz_patterns` $\rightarrow$ `quiz_frames` $\rightarrow$ `quiz_vocab` $\rightarrow$ `quiz_generator` $\rightarrow$ `quiz_integrity_gates`.
- **Documentation Drift**: `docs/cloze-discourse-architecture.md` and `GEMINI.md` still describe Cloze as Mode B (4-option fallback), whereas commit `531b105` transitioned Cloze to **Pure Open Cloze** (`options: []`, `accepted_answers`).
- **Stray File**: Repo root contains a 0-byte `./pedlex.db` while the real 389MB database lives at `./librarian/data/pedlex.db`.

### P2 — Missing End-to-End LLM Golden Benchmark
- Zero-token symbolic layers and L1 code gates are well audited, but LLM-generated quiz stems/distractors and `extractions/` artifacts lack a fixed Golden Set benchmark tracking L1/L2 score regressions across prompt/model changes (`re-audit --target extraction` remains unimplemented).

---

## 3. Phased Improvement Plan

### Phase 1: Short-Term (1–2 Weeks, High ROI, Zero Breaking Changes)
- [x] **Add Minimal Engineering Guardrails**: Configure `ruff` (lint + format) in `pyproject.toml` (enforced incrementally on modified files) and add a lightweight CI/pre-commit check.
- [x] **Sync Doc Drift (Cloze & PedLex)**: Updated `docs/cloze-discourse-architecture.md`, `GEMINI.md`, `README.md`, `README.zh-CN.md`, `docs/pedlex-database-architecture.md`, and `docs/vocabulary-selection-and-distractor-methodology.md` to reflect Pure Open Cloze (`accepted_answers`) and actual `pedlex.db` table names/counts (`ldoce_phrase_index`: 189,410 rows).
- [x] **Remove Stray Root File**: Remove root 0-byte `./pedlex.db` (real 389MB database lives at `./librarian/data/pedlex.db`).
- [x] **Close Outer-Layer Test Blind Spots**: Add smoke/contract tests for `exporter.py`, `dashboard.py` core endpoints, and `cli.py`.
- [x] **Triage Broad Exceptions**: Audit outer delivery modules (`exporter.py` and `dashboard.py`)—narrow expected external/fallback exceptions with structured warnings, and let internal logic bugs fail fast.

### Phase 2: Mid-Term (1–2 Months, Structural Debt Reduction)
- [x] **Typed Contracts First, Then Decompose Top-4 Monoliths**:
  - `[x]` Introduce lightweight `@dataclass` contracts (`SlotFrame`).
  - `[x]` Decompose `generate_quiz` (shrunk from 1,349 lines to 291 lines) into modular services (`quiz_prompt_context.py`, `quiz_audio.py`, `quiz_expert_audit.py`).
  - `[x]` Decompose `distractor_engine.py` (shrunk from 8,825 lines) into 6 focused domain mixins (`distractor_guards`, `distractor_paronyms`, `distractor_phrases`, `distractor_inflections`, `distractor_fallbacks`, `distractor_vocab`).
  - `[x]` Decompose `wsd_engine.py` (shrunk from 5,041 lines to 47 lines) into 7 focused domain mixins (`wsd_gates`, `wsd_wordnet`, `wsd_scoring`, `wsd_lock`, `wsd_definitions`, `wsd_expressions`, `wsd_arbitration`) and `WsdContext` contract.
  - `[x]` Decompose `build_precomputed_target_skeletons()` in `quiz_vocab.py` (shrunk from 4,567 lines to 23 lines) into 6 composable domain mixins (`quiz_vocab_cloze`, `quiz_skeleton_prep`, `quiz_skeleton_anchors`, `quiz_skeleton_distractors`, `quiz_skeleton_frames`, `quiz_skeleton_builder`) and `SkeletonContext` contract, keeping `QuizVocabMixin` as a thin backward-compatible facade.
- [x] **Decouple Dashboard & Shared Quiz Assets**:
  - `[x]` Split `dashboard.py`'s `handle_api_post` into resource-based route handlers (`librarian/dashboard_routes.py`).
  - `[x]` Split `dashboard.js` (4,951 lines) into native browser ES Modules (`state.js`, `api.js`, `views/*.js`) without heavy build tooling.
  - `[x]` Extract shared `quiz-base.css` and `quiz-core.js` across HTML quiz templates, and auto-inline at render/export time to preserve standalone offline HTML handouts (`tests/test_template_assets.py`).

### Phase 3: Long-Term (Scalability & Quality Loop)
- [x] **Data-Driven Linguistic Rules & Grammar Extensions**:
  - **Static Linguistic Rule Externalization**: Externalize remaining static lexical tables and syntactic constraint maps from `distractor_engine.py`, `wsd_engine.py`, and `cefr_and_morphology.py` into declarative JSON/YAML (`librarian/data/linguistic_rules.json`) or `pedlex.db` tables to curb code bloat and avoid hardcoded Python branching.
  - **Degree Adverb ↔ Gradability Mutual Exclusion Grammar Rules (程度副词与形容词级差性互斥规则表)**:
    - *Theoretical Grounding*: Quirk et al. (*CGEL*) and Biber et al. (*LGSWE*) Adverbial-Adjective Gradability Theory (Gradable / Scalar vs. Non-gradable / Extreme / Limit / Absolute).
    - *Declarative Static Extension*: Extend `linguistic_rules.json` (loaded via `linguistic_rules_loader.py`) with:
      - `scalar_degree_adverbs` (`very`, `extremely`, `highly`, `fairly`, `rather`, `terribly`, `exceptionally`...)
      - `totality_limit_adverbs` (`virtually`, `practically`, `almost`, `absolutely`, `utterly`, `completely`, `entirely`, `totally`...)
      - `non_gradable_extreme_adjs` (`impossible`, `essential`, `vital`, `superb`, `terrible`, `infinite`, `flawless`, `unique`, `absolute`, `dead`, `empty`, `perfect`, `boiling`, `freezing`, `exhausted`...)
      - `gradable_base_adjs` (`difficult`, `important`, `good`, `bad`, `hot`, `cold`, `tired`, `large`, `small`...)
    - *Bidirectional Psychometric Engine*:
      - **Distractor Synthesis Arena**: When the target is a totality/limit adverb modifying an extreme/limit adjective (e.g. `virtually impossible`), synthesize high-discrimination scalar adverb distractors (`very`, `extremely`, `highly`). This directly exploits L1 negative transfer (Chinese speakers naturally say *"很不可能"*, making `very` an irresistible distractor) while maintaining a strict 0% semantic double-key collision rate in authentic English.
      - **Level-1 Code Gate Validation**: In `distractor_guards_valency.py:evaluate_syntactic_slot_clash`, enforce bidirectional slot clash checking (rejecting `*very impossible` or `*completely difficult`), preventing ungrammatical candidate leakage at 0 token cost.
  - **Preset Noun Distractor Rule Engine & Taxonomy Category Exclusion (名词预设规则体系与实体范畴互斥矩阵)**:
    - *Theoretical Grounding*: Solve the psychometric "Razor-Edge Dilemma" in noun assessment (near-synonyms lead to multi-key collisions; distant co-hyponyms lead to trivial giveaways). Nouns lack rigid verb/adjective syntactic slots and require deterministic declarative rules.
    - *Dual-Track Architecture (SQL Dynamic Suffix Inversion + Declarative Semantics)*:
      - **Dynamic SQLite Suffix Inversion (0ms, 0 Token Cost, 免建静态表)**: 对于 `-tion/-sion`, `-ance/-ence`, `-ment`, `-ity` 等规则名词后缀，直接利用 `pedlex.db` 执行 SQL 后缀倒查（`SELECT word FROM ldoce WHERE word LIKE '%tion' AND pos = 'n' AND core_level >= 1`），结合音步与 CEFR 阶梯动态生成押韵混淆项，无需人工建静态后缀表，坚决杜绝死数据膨胀。
      - **Declarative Static Presets in `linguistic_rules.json` (专注纯语义百科与词根)**:
        - `noun_taxonomy_exclusions`: 具体名词实体百科范畴互斥矩阵（如家用电器 `appliances` ↮ 手持器皿 `utensils` ↮ 手工工具 `tools`；生物样本 `specimen` ↮ 分类群 `species`；纪念品 `souvenir` ↮ 奖杯/证书 `trophy / certificate`）。
        - `noun_latin_root_clusters`: 非单纯后缀的拉丁/希腊同根词族（如 `spec-` 词根族：`specimen, species, spectacle, spectator`）。
        - `shell_noun_prep_governance`: 壳名词与介词强支配约束（`insight into`, `access to`, `alternative to`, `reluctance to do`）。
    - *Bidirectional Psychometric Engine*:
      - **Paronym-First & Category Arena**: When synthesizing noun distractors, prioritize Latin morphological peers and sibling taxonomic categories to exploit orthographic/cognitive confusion while strictly guaranteeing semantic incompatibility in the stem context.
      - **Level-1 Code Gate Guard**: Enforce countability symmetry (`distractor_guards_countability.py`) and post-nominal prepositional clash validation before quiz delivery.
- [x] **PedLex v3 Production Migration & Golden-Set v3 Benchmark (2026-12-16)**:
  - Promoted PedLex v3 (`schema_version=3`, `224.9 MB`, `oaldpex.mdx` OALD 10 primary backbone + LDOCE 6 supplemental `freq_tags`/`grammar_boxes`/`S1–S3`/`is_awl`) to `librarian/data/pedlex.db`, wired `double_key_synonym_group` (ordered after `evaluate_syntactic_slot_clash`), `OPAL W` B1+ `is_awl`, `OPAL S` in `mode="spoken"`, and Wiki `thesaurus_note` + `ipa` enrichment (without `opal_badge`).
  - Validated across all 5 `GOLDEN_SET_REGISTRY` units (A1–C1: 100% 10/10 vocab blueprints, 10/10 3-distractor fill, 5/5 translation traps, 0 cloze L1 defects), E2E LLM generation on A2/B1/C1 (73/73 items, 0 L1 defects), and `lexis golden-set` (5/5 units, 25 handouts, 0 defects). See [pedlex-database-architecture.md](pedlex-database-architecture.md#10-pedlex-v3-production-architecture-build-pipeline--golden-set-benchmark).
- [ ] **Opportunistic Maintenance for Quiz Frame Slicing (`按需微调、不盲目大拆`)**:
  - **Scope**: `librarian/linguistics_core/quiz_frames_slot_slicing.py` and `librarian/linguistics_core/quiz_skeleton_frames.py`.
  - **Policy**: Both modules are currently stable with real-text end-to-end quiz scores at **91–93%**. Do **not** perform speculative large-scale rewrites or aggressive refactoring.
  - **Trigger**: Fix residual heuristic edge cases opportunistically only when a real textbook/exam unit exposes a concrete bug, following `Benchmark -> Error Analysis -> Structural Invariant -> Regression Gate`.
- [x] **Grammar Pattern & Profile ID Canonicalization (`grammar_patterns.py` ↔ `grammar_profiles.json`)**: Implemented deterministic `pattern_id -> profile_id` routing in `extraction_grammar.py`, embedded declarative `translation_trap` definitions directly into all 37 profiles in `grammar_profiles.json`, and propagated `Profile ID` unidirectionally into `grammar.md` and `quiz_translation.py` for O(1) lookup without string/regex cross-talk.
- [x] **Reading Discourse Neuro-Symbolic Division (CET-6 High-Order Logic Benchmark)**:
  - **Symbolic Layer (High-Precision Explicit Anchor Recall only)**: Implemented 3 high-certainty explicit discourse signals in `quiz_reading_models.py`, `quiz_reading_graph.py`, and `quiz_reading_blueprints.py`: (1) `conventional_wisdom_spans` (`conventional wisdom`, `widely believed`, `traditionally`, `it is often assumed`), (2) final-paragraph `recommendation_spans` (`should`, `ought to`, `suggest that`, `recommend`, `instead of ...ing`), and (3) `empirical_finding_spans` (`study`/`research`/`findings` + `found`/`revealed`/`concluded`).
  - **Neural Layer (Implicit Paradox & Underlying Logic Synthesis)**: Do NOT write brittle regex rules to guess implicit cross-sentence paradoxes or unstated logical premises (enthymemes). Instead, lock dense argumentative paragraphs symbolically and delegate implicit contrast / underlying-logic item synthesis (with concrete entity-anchored stems and ~8–10 word parallel options) to the LLM, gated by L2 blind-solve validation.
- [x] **Golden Set End-to-End Regression Suite**: Curated 5 canonical units spanning CEFR levels (A1-C1) and diverse genres, integrated `re-audit --target extraction`, added `lexis golden-set` E2E benchmark command and parameterized test suite (`tests/test_golden_set_e2e.py`, `tests/test_audit_extraction.py`) verifying 25 handouts and all extractions with zero defects.
- [x] **Architectural Foundation SSOT & Concurrency Upgrades (2026-12-12, `1853dce`, `1c73c9d`)**:
  - **Markdown Prompt SSOT**: Deleted hardcoded fallback `templates` dict in `librarian/prompts.py`; `librarian/prompts/*.md` is now the sole prompt source of truth (`sync_factory_from_code()` only syncs `.json` schemas).
  - **Structured `QADefect` Retry Tickets**: Added `QADefect` dataclass and `build_qa_tickets_from_defects()` in `librarian/qa_ticket.py`, emitted structured `audit["defects"]` with 0-based `item_index` and `field` from `librarian/evaluator_core/{scorer_pedagogy_quiz,scorer_pedagogy,log_auditor}.py`, and prioritized them in `librarian/llm_core/chat_executor.py`.
  - **Thread-Local Read-Only SQLite Connections**: Added `_LinguisticEngineMeta` with `threading.local()` + `_conn_epoch` per-thread `?mode=ro` SQLite connections and `_close_all_ldoce_conns()` across `librarian/linguistics.py` and `librarian/linguistics_core/{pedlex_core,pedlex_dist}.py`.
  - **Lossless Unit JSON SSOT**: Added atomic `_update_unit_json()` writing `extractions/<Unit>_data.json` alongside `.md` exports in `librarian/processor_core/syllabus_and_markdown.py`, and updated `_load_wiki_data()` to prefer `<Unit>_data.json` with legacy `.md` fallback.
- [x] **Unified Valency Truth Source (`ValencyProfile` / `ValencyResolver`, 2026-12-12, `7e8d7a9`)**:
  - Consolidated `get_ldoce_preps()`, `get_governed_prepositions()`, `anchor_evidence.py`, and `distractor_guards_collision.py` behind a single dependency-injected `ValencyResolver` (`librarian/linguistics_core/valency_profile.py`) with `ldoce` / `strict` / `recall` projection modes and hermetic unit tests (`tests/test_valency_profile.py`).
- [x] **Standalone `WsdArbiter` Service & Soft-Gate Demotion (2026-12-13, `a386687`, `d6206c7`, `e51c728`)**:
  - Extracted Stage-2 1-token LLM WSD arbitration into dependency-injected `WsdArbiter` (`librarian/linguistics_core/wsd_arbiter.py`) with hermetic unit tests (`tests/test_wsd_arbiter.py`), streamlined Direct-over-Instruct prompt (`v10`, neutral `allow_none` across `phrasal verb` / `set phrase` / `idiom`), demoted soft domain/register/grammatical heuristics (`sc <= -40`) from hard pruning to Stage-1 ranking only, and enabled morphology-compatible Cross-POS recall (`-ed`/`-ing`/`-s` and non-head pre-nominal modifiers).
- [x] **Paired Listening–Speaking Workbench — Act II Local Muted-Turn Role-Play (2026-12-13, `72aac4c`, `f5e738e`)**:
  - Implemented zero-dependency local English Muted-Turn Role-Play directly inside `librarian/templates/listening.html`, powered by pure-Python MP3 frame timing estimation (`librarian/tts.py`), per-turn `turn_timings` (`quiz_audio.py`), and `turn_cues` (`move`, `cue`, `patterns` from `functional_dialogue_archetypes.json` via `quiz_generator.py`).
  - Supports role swapping (`Play as Aria/Ryan`), 3-level fading scaffolding (`1 · Full Script` / `2 · Key Cues` / `3 · Cue Only`), muted learner pace bar, `Replay Partner` / `Hear Model` / `Reveal Line`, and **pragmatic pattern-targeted blanking** in Level 2 (targeting the turn's functional spoken chunk rather than random content words, with short-turn protection and a 2-blank content-word fallback). Further interactive/voice refinements deferred for future iteration.
- [x] **Unified Open-Slot Lexical Distractor Proposer (`LexicalDistractorProposer`, 2026-12-14, `ffd4556`..`df373fc`)**:
  - Formalized the Neuro-Symbolic distractor boundary: symbolic taxonomies cannot exhaustively separate fine-grained open-class semantic siblings without cross-domain drift (`ink`, `floor`, `trucked`, `serialize`, `dressed`). Added stateless, uncached single-batch `LexicalDistractorProposer` (`librarian/linguistics_core/lexical_distractor_proposer.py`, `enable_llm_lexical_distractors` in `config.py`) covering open-slot `noun`, `adj`, `adv`, and pure-semantic `verb` items with zero concrete/abstract pre-classification.
  - Enforces a 4-gate deterministic symbolic funnel (LDOCE POS/participial/`-ly` stem verification + UK spelling norm, POS syntactic symmetry [`countability`/`predicative_only_adjs`/`extreme_limit_adjectives`/`vt`-`vi` transitivity + `_inflect_verb()`], dual-track CEFR gate, and bidirectional synonym + `double_key_collision` including `_ly_adv_to_base_adj()` backstop in `distractor_guards_collision.py`). Preserves all valency/prep/infinitive/gradability/inversion constructions; validated end-to-end on `NCE_Book_4_Lesson_36` and `Lesson_38` (`92.0%` L2 score, `20/20 Passed`, 0 repairs/rewrites).
- [ ] **Function-Word Context-Aware Distractor Exploration (Prepositions & Conjunctions / 介词与连词)**:
  - Future experiment extending slot-aware Neuro nomination paired with closed-class paradigm constraints and strict exact-synonym/register exclusion (`despite` $\leftrightarrow$ `in spite of`, `regarding` $\leftrightarrow$ `concerning`).
- [x] **OALD 10 Metadata Enrichment & Wiring (2026-12-22, `ad133f0`, `e6ce8a3`, `86bbb21`, `dbf3459`)**:
  - Extracted and audited 9 OALD 10 fields from `oaldpex.mdx` into `librarian/data/pedlex.db` (updating **28,004** `ldoce` articles + 2 new tables, synced in `scripts/pedlex_v3/oald_parser.py`):
    - `pedlex_spelling_variants`: **1,856** bidirectional US↔UK pairs (`1,161 spelling` / `695 lexical`), wired into `get_uk_spelling()` and `LexicalDistractorProposer._normalize_uk_spelling()`.
    - `pedlex_verb_forms`: **6,136** verbs (**288** irregulars, cleaned 19 stative `-ing` misplacements), wired into `get_pedlex_verb_forms()`, `_inflect_verb()`, and `inflected_forms()`.
    - Sense-level `topics` (**26,607** senses / 77 slugs), `synonym` (**4,763**), `opposite` (**1,894**), `see_also` (**5,205**), `compare` (**3,393**), `wordfinder` (**1,566**), plus entry-level `which_word` (**210**) and `homophones` (**210**).
  - Wired sense-level `topics` into `get_oxford_topic_peers()` (eliminating cross-sense bleed on `bank`/`charge`/`break`), rendered `Which Word?` / `Homophones` / sense-isolated `Wordfinder` on Wiki vocab cards, added 1-hop bidirectional `oxford_thesaurus` sibling-group antonym rescue (`enormous→small/tiny`, `pedestrian→creative/imaginative`), stripped POS/number/`sb`/`sth` antonym noise, and added `-ly` adverb→adjective 0-token antonym bridging (`rapidly→slowly`, `permanently→temporarily`).
- [ ] **1-Token `logprobs` Probabilistic Confidence & Bimodal Detection (Evaluated & Declined for Production Gating, 2026-12-23)**:
  - **Empirical Findings (`gemma-4-31B-it-qat`, `enable_thinking: false`, `max_tokens: 1`, `grammar: A|B|C|D`)**: **0.98–1.85s / 10–20 items**. Caught weak/collocation-competing cases (`Hacked_off #10 potentially vs effectively`, `A_smart_move #4 lead vs beat`), but strong collocations/idioms (`the bane of ... existence` vs `burden`, `reduce ... by 30%` vs `lower`) saturated softmax at `1.000`.
  - **Decision**: **Do NOT integrate** into the production audit pipeline. Collocation-frequency inertia masks true near-synonym double-keys, outputs reflect surface LLM hesitation (and A/B/C/D order bias) rather than pedagogical validity, and our actual double-key rate is already low after OLECT + OTE + symbolic-antonym fast-path. Keep the clean L0 → L1 → L2 stack.
- [x] **Platinum Same-POS Homophone & `IPA_d0/d1` Synform Layer (Shipped, 2026-12-24, `e19d792` — A1–C1 Coverage: `907 / 11,223 = 8.08%`)**:
  - **Measured Coverage (`pedlex.db`, 11,223 A1–C1 `(word, pos)` pairs)**: `OALD homophones` (same-POS, non-inflection) hits **`69`**; real OALD IPA consonant-skeleton (`len >= 3`, IPA edit distance `<= 1`, excluding word-family) hits **`852`** raw (**`907` combined = `8.08%`**, ~`700–800` / ~`7%` after filtering trivial substring prefix-drops like `address/dress`, `account/count`). Validated SLA pairs: `accept/except`, `adapt/adopt`, `addition/edition`, `addict/edict`, `discreet/discrete`, `principal/principle`, `desert/dessert`.
  - **A/B Negative Boundary (24-word benchmark)**: **Do NOT** wire raw spelling `Ortho_60+` (`boon→goon/noon`, `outrageous→courageous`, `rigid→frigid`) or unfiltered `which_word` (`wide/broad`, `above/over`) into `LexicalDistractorProposer`. Cross-POS pairs (`elicit/illicit`, `stationary/stationery`, `affect/effect`) belong on Wiki cards and Translation Error Traps, not single-blank MCQ.
  - **Implementation**: Lazy in-memory `_ensure_ipa_synform_index()` / `get_platinum_synform_candidates()` in `distractor_paronyms.py` (cache cleared in `pedlex_core.py`), wired as Source 1 (`symbolic_synform`, cap 1) in `LexicalDistractorProposer._collect_symbolic_branch_b_seeds()`.
- [x] **Transitive-Verb Bare-Object `"Intransitive+Prep"` Valency Traps (Shipped, 2026-12-24, `e19d792` — A1–C1 Coverage: `299 / 1,387 = 21.6%` `>=1`, `131 = 9.4%` `>=2`)**:
  - **Benchmark Inspiration (`gpt-5.5` / `claude-sonnet-5-5` 100% PASS)**: `address [the problem]` → `cope / deal / respond / attend / reply` (near-synonymous in meaning, ungrammatical without a governed preposition on bare direct-object frames `... ____ [noun]`).
  - **Measured Coverage (`pedlex.db`)**: Intersecting **`823`** pure intransitive (`vi`-only) verbs with OALD/OLECT/OTE verb synonyms yields **`299 / 1,387` (21.6%)** A1–C1 transitive verbs with `>= 1` trap and **`131` (9.4%)** with `>= 2` (e.g. `advance → proceed/progress`, `approve → consent`, `attempt → strive/struggle`, `battle → compete/struggle`, `aid → cooperate`, `attend → listen`, `accelerate → surge`, `alter → fluctuate`).
  - **Implementation**: Wired as Source 2 (`symbolic_vi_trap`, cap 2, active non-passive direct-object `vt` frames only) in `LexicalDistractorProposer._collect_symbolic_branch_b_seeds()` with exact `_symbolic_vi_trap` exemptions for `not can_t`, `target_syns`, and `double_key_collision`.
  - **Frontier-Model Orthographic Note**: Same-prefix/suffix academic orthogonal peers (`conducted → convened/conferred/contracted`, `integrity → solidarity/prosperity/curiosity`, `specimen → species/spectacle/spectator`) succeed ONLY when same-register and semantically orthogonal.
- [x] **Residual Valency Bypasses Cleanup (Shipped, 2026-12-24, `8ca4218` — 3 处配价旁路收口到 `ValencyProfile` + 22 词硬编码表清零 + BBI 回归测试)**:
  1. `_has_post_head_governed_prep()` (`librarian/linguistics_core/distractor_guards_valency.py`) — verb/adjective BBI check routed through `vp.bbi_post_preps` (keeping strict LDOCE `F_{p}`/`post_re` guard for nouns so pre-nominal preps are not misclassified).
  2. `quiz_skeleton_anchors.py` (`attested_adj_preps`) — inline `adj_entry["prep"]` regex and 22-word hardcoded `to`-adjective set replaced by `ValencyProfile.post_head_preps(mode="recall")` (`"invisible"` added to declarative `adj_prep_valency_map["to"]` in `librarian/data/linguistic_rules.json`).
  3. `evaluate_syntactic_slot_clash()` & transitive-prep check (`distractor_guards_valency.py`) — `cannot_stand_alone`, `gerund`/`to_inf` `verb_codes`, and `tr_prep_patterns` now read through `ValencyProfile`; `tests/test_bbi_valency.py` verifies `pedlex_bbi_valency` row health (`>10,000`), all 22 former hardcoded `to`-adjectives, and `adj_cannot_stand_alone_in_bare_predicative_slot`. (`grammar_patterns.py` direct `get_bbi_valency()` queries left unchanged as out-of-scope for distractors.)
- [x] **BBI 3rd Ed. MDX Migration, Symmetric OTE Gate, Branch A Symbolic `prep_trap` & `noun + of` Deprioritization (Shipped, 2026-12-24, `fea5eac`, `96ca020`, `4f017e8`, `58823e4`, `f2988a5`)**:
  - **BBI 3rd Ed. MDX**: `scripts/pedlex_v3/bbi_mdx_parser.py` (`12,708` clean rows, `0` defects, legacy PDF retired), adding `sense_blocks` (`1,911` multi/named rows aligned via `double_key_collision(..., definition=...)`) and `usage_note` (`329` rows surfaced in `vocab_card_enrichment.py`).
  - **Symmetric OTE 1-Hop Gate**: Candidate `sib_syns` includes OTE `core_synonyms` + `synonyms[:8]`, blocking cross-thesaurus near-synonyms (`benchmark ↔ indicator`).
  - **Branch A Symbolic Pre-Screen**: `_collect_symbolic_branch_a_seeds()` yields `symbolic_prep_trap` + `symbolic_antonym` (with `ValencyProfile`-aligned `_word_takes_prep()`, OTE `senses[0]` supplement, 0-token `symbolic_fastpath` at `>= 3`, and inter-distractor `are_same_word_family()`/`shares_derivational_root()` guard blocking `humanity ↔ inhumanity`).
  - **Generic `noun + of` Deprioritization**: `pick_atomic_pattern_bundle()` deprioritizes bare post-nominal `noun + of` (`-25`) below stronger noun constructions (`that…`, `to [verb]`, non-`of` preps) when `quote` does not attest `of`.
  - **Re-Test (`Book_1_Unit_1_Section_A`, CEFR B1)**: `0` proposer fallbacks, **`8/10 PASS` (86–94)**, Post-Cure **`91.0%`** (`passion` upgraded from `REWRITE (45)` → **`PASS (93)`** with `dislike/knowledge/doubt`).
- [x] **Branch A Closure Hardening, POS-Aware CEFR & `+ adv./prep.` Intransitive Verb Guards (Shipped, 2026-12-24, `b70194a`–`7597b3d`)**:
  - **POS-Aware CEFR & Plural Noun Guard (`b70194a`)**: `is_cefr_compliant_distractor()` calibrates against POS-specific target CEFR (`ignorant`), and singular noun slots block pluralized nouns.
  - **L1 Inflection Gate POS Fix (`6e1b4b9`)**: `scorer_pedagogy_quiz.py` skips the mixed verb inflection check for short non-verb POS tags (`adj`, `adv`, `n`, `prep`, `conj`), preventing false positives like `finished` (`adj`).
  - **Branch A `valency_trap` Closure (`2519399`, `86311cc`)**: `noun+for` valency traps enforce `target_syns` exclusion (`facility` vs. `feature`), require positive competing valency for `valency_trap` candidates, and block `noun.artifact + for` leaks.
  - **`+ adv./prep.` Bare Intransitive Verb Hardening (`466305f`, `61fd694`, `545b315`, `0a9542b`, `7597b3d`)**: For bare intransitive `+ adv./prep.` verbs (`plunge`, excluding `sb.`/`sth.` patterns like `ask sb.`/`allow sb./sth.`), Branch A requires `vt`-only `valency_trap`s, deprioritizes prep-taking `ortho`s, blocks all `+ adv./prep.` verbs (even antonym-tagged `leap`) across proposal and `_apply_survivors` backfill, and prefers multiple `opposite`s.
  - **L2 Auditor Re-Test (`Book_3_Unit_1_Section_A`, `Qwen3.8-27B`)**: **`10/10 PASS`**, **`COMPOSITE_SCORE: 92.0%`** (`Repaired=0, Rewritten=0, Flawed=0` in `36.8s`; `#4 plunge` `PASS (90)`, `#6 substitute` `PASS (90)`).
- [x] **Grammar Extraction Approach `[C]` — Symbolic Recall + 1-Call LLM Veto, Dedupe & Top-K Rerank (Shipped, 2026-12-26, `457e4f7`, `ec76437`)**:
  - **Empirical 6-Model Benchmark (`NCE_Book_4_Lesson_30`, `Book_2_Unit_1_Section_A`)**: Direct LLM scouting (`[B]`) mislabeled strict syntactic boundaries on 24B–31B models (`Mistral-Small-3.2-24B`: `2/10`, `gemma-4-31B-it-qat`: `~6–7/10`, `Qwen3.8-27B`: `8/10`); only slow/heavy models (`NemoChonk-Nano-95B-A7B`, `Muse-Glimmer-1.5-30B`) reached `10/10`. In contrast, Approach `[C]` (Symbolic Recall `max(target_count * 3, 15)` → 1-call LLM veto/dedupe/top-K rerank) reached **`10/10`** across every tested model (`Qwen3.8-27B` in **`~2–4s`** per unit).
  - **Implementation**: Added `enable_llm_grammar_review` (`config.py`, auto-skipped under `PYTEST_CURRENT_TEST`), `_veto_and_rerank_grammar_via_llm()` (with duplicate keep-one instruction and clean symbolic fallback), and shared `_imitation_instantiates_formula()` anchor canonicalization/filtering in `grammar_extractor.py`. Verified **6/6 pass** across `Book_1_U1` (`100`), `Book_2_U1` (`90`), `Book_3_U6` (`100`), `Book_4_U3` (`100`), `NCE_4_L29` (`90`), `NCE_4_L30` (`95`).
  - **No Online L2 Needed**: With COBUILD profile hydration guaranteeing zero-hallucination formulas/examples/mistakes and Approach `[C]` filtering false positives inline, offline `audit_extraction.py` remains sufficient for batch audits.
  - **Diagnostic Feedback Loop (`"vetoed"` Logs)**: The `"vetoed"` array in `logs/*grammar_veto_rerank.log` doubles as a free symbolic-bug radar, surfacing previously undetected detector false positives (e.g., referential `"It's a word that..."` mislabeled as `cleft_focus`, explicit `by`-agent passives mislabeled as `passive_voice_agentless`). Periodically mine these logs to harden `grammar_extractor.py`.
  - **Known On-Demand Improvements**: (a) expand the 37 profiles / symbolic detectors for missed high-value structures (e.g., locative inversion, fronted adjective phrases); (b) add a cross-unit grammar deduplication ledger (parallel to `glossary_ledger.py`) so high-frequency profiles like `Restrictive Relative Clauses` do not repeat across every textbook unit; (c) route over-budget `syllabus_grammar` through Approach `[C]`.
- [ ] **Architectural Principle — Task-Specific Model Routing (Retire Model-Agnostic Illusion)**:
  - **Empirical Lesson**: Designing every pipeline stage for generic compatibility across arbitrary local models degrades quality to the lowest common denominator. Our 10-model distractor-proposer benchmark and 6-model grammar benchmark both proved sharp specialization across checkpoints:
    - **Generation / Vocab / SLA Stems / Dialogues**: `gemma-4-31B-it-qat` (strong SLA naturalness, fast MTP decoding, `9/9` proposer).
    - **L2 Auditing / Syntactic Veto & Rerank**: `Qwen3.8-27B` (strictest syntactic boundary accuracy and best pedagogical selection taste in ~2–4s/unit).
    - **Direct Zero-Rule Syntax Scouting (Offline Only)**: `NemoChonk-Nano-95B-A7B-Preview` / `Muse-Glimmer-1.5-30B` (both `10/10` direct, but heavier/slower without thinking-budget caps).
    - **TTS Audio**: Local CPU `ptts` (Phonon 31M, `0` VRAM, ~5.2x realtime, 165 catalog voices).
  - **Planned Direction**: Support optional per-task/per-modality model overrides in `wiki_config.json` (e.g., `grammar_review_model`, `proposer_model`, keeping single-GPU default fallback to active model to avoid unnecessary VRAM swaps).
- [ ] **Incremental Composition Refactoring of `LinguisticEngine` (按需渐进抽离 Mixin 为组合服务，绝不一口气大重写)**:
  - **触发原则（Trigger-Driven）**：1–2 行的局部修复直接修补并补充回归测试，不触发抽离；满足以下任一信号时顺手抽离对应服务：
    1. **结构性改动**：同一 Bug 或新需求需修改该域 $\ge 2$ 个方法，或需新增策略/阶段；
    2. **测试阻力大**：编写单测时被迫加载完整 `LinguisticEngine`、清理全局类缓存或挂载 ~225MB 真实 `pedlex.db`；
    3. **跨 Mixin 状态串台**：`self._xxx` 跨多个 Mixin 文件隐式共享，难以追踪定义与副作用。
  - **各服务的抽离时机与方法**:

    | 目标服务 | 触发时机 | 抽离方法与边界 |
    | :--- | :--- | :--- |
    | `✅ GrammarExtractor(nlp, profiles)` *(首个样板，2026-12-13 已抽离)* | 下次遇到语法提取结构性 Bug 或新增语法能力 | 已收拢为独立服务 [grammar_extractor.py](file:///home/byteuser/projects/lexis-wiki/librarian/linguistics_core/grammar_extractor.py)（显式注入 `nlp` 与 `profiles`，收窄 5 处 `except Exception`）；`ExtractionGrammarMixin` 保留薄转发壳；附独立 Hermetic 单测 [test_grammar_extractor.py](file:///home/byteuser/projects/lexis-wiki/tests/test_grammar_extractor.py) |
    | `LexiconStore(db_path)` | 重启 ESP 赛道（需并存 `pedlex.db` + `pedlex_esp.db`）或遇到词库缓存/连接隔离问题 | 将 `pedlex_core.py` 线程局部只读连接与查询缓存收拢为实例状态，支持多库实例并存及微缩 SQLite 注入；`LinguisticEngine` 通过默认单例委托兼容 |
    | `DistractorEngine(lexicon_store, rules)` | 下次对词汇/短语干扰项策略做结构性大改 | 组合 `distractor_*` Mixin，显式依赖 `LexiconStore` + `linguistic_rules`，剥离隐式 `cls._xxx` 访问 |
    | `WsdEngine(lexicon_store, nlp, wsd_arbiter)` | 下次升级 Stage-1 WSD 打分管线或需独立评测 Stage-1 模块 | Stage-2 仲裁已独立抽离为 `WsdArbiter`；按需再收拢 `wsd_scoring_*` Mixin 为无类状态服务；`wsd_scoring_dependencies.py`（WordNet supersense 启发式）与 `contextual_pos.py`（野生课文 POS 补丁）现已冻结扩张，语义消歧统一交由 `WsdArbiter` 裁决 |
    | 稳定模块（如 `quiz_frames_slot_slicing.py`） | **无真实痛点不动** | 沿用 `按需微调、不盲目大拆` 策略 |

  - **零破坏落地纪律**：每次 PR 只抽 1 个服务；`LinguisticEngine` 保留原 `classmethod` 转发壳以保证外部调用零改动；新服务在 `__init__` 显式注入依赖、禁止读写类级全局属性；随 PR 同步补全独立轻量单测。
- [ ] **Pipeline Boundary Strong Typing & Silent Exception Cleanup (边界强类型化 & 清理静默吞异常)**:
  - **现状**：管线跨模块仍传递大量非类型化 `dict`，且 `librarian/` 中仍存在约 171 处静默 `except Exception: pass/return`。
  - **时机与方法（Boy Scout 渐进治理）**：每次修改管线边界或抽离组合服务时顺手执行：(1) 为该边界补全 `TypedDict` / `@dataclass` 契约（如 `UnitExtractionData`、`GrammarItem`、`VocabBlueprint`）；(2) 清理触及文件内的宽泛 `except Exception`——预期外部/降级异常收窄为具体异常类型并记录结构化 `logger.warning`，内部逻辑错误直接 fail-fast。
- [ ] **Hermetic Unit Tests vs. Live-PedLex Benchmark Stratification (单测与真实词库基准分层)**:
  - **现状**：部分单元测试仍强耦合本地 ~225MB `librarian/data/pedlex.db` 与 `~/nltk_data`，词库迭代易导致误报且阻碍轻量 CI 运行。
  - **时机与方法**：(1) 在 `pyproject.toml` 注册 pytest markers（如 `live_pedlex`、`benchmark`），拆分纯逻辑单测与真实词库基准测试；(2) 后续每次抽离新服务（如 `GrammarExtractor`、`LexiconStore`）或修复核心 Bug 时，优先基于微缩内存/fixture SQLite 或 stub 编写 Hermetic 单测，真实 `pedlex.db` 仅用于 `live_pedlex` 基准验证层。
- [ ] **Agent Skill & MCP Cloud Service Packaging (Pending / Cost Feasibility)**:
  - **Context**: Inbound interest (e.g., Agensi.io marketplace, Claude Code, Cursor/Windsurf tool calling) to package `lexis-wiki`'s neuro-symbolic quiz/wiki generator and psychometric gates as callable remote skills.
  - **Bottleneck & Cost Constraint**: Hosting cloud-accessible endpoints requires dedicated VPS/container servers with Python runtime, `spaCy` transformer models, and ~225MB `pedlex.db` SQLite memory mapping, entailing non-trivial ongoing server rental/maintenance expenses.
  - **Resolution**: Kept as a **Pending Exploration Track**. Prioritize local CLI, Docker self-hosting, and zero-cost local desktop execution first. Cloud marketplace deployment deferred until commercial viability, sponsorship, or subsidized server infrastructure is established.
- [ ] **Exam Reading Reverse Deconstruction Skill & Big-Tech Model Interface (Pending / Market Validation)**:
  - **Market Demand**: High willingness-to-pay among domestic K-12 parents and test-takers for high-stakes exam reading explanations (Cambridge MSE KET/PET/FCE and IELTS). Off-the-shelf LLM explanations hallucinate or offer generic restatements ("answer is C because line 4"), failing to explain distractors.
  - **Asymmetric Feasibility**: Forward question generation is an unconstrained search problem with strict zero-collision invariants; reverse-engineering is an inverse problem where text, stem, key, and options are given facts, making symbolic alignment and trap classification vastly more deterministic and lightweight.
  - **Architecture ("Intel Inside" Division of Labor)**:
    - **Symbolic Core (Lexis Wiki)**: Runs on lightweight CPU (2-core 2GB RAM, ~20–30 RMB/month or WeChat Cloud Base Serverless) with `pedlex.db` (~225MB) + `spaCy`. Outputs deterministic paraphrase alignment, distractor fallacy labels (`causal_reversal`, `modality_overgeneralization`, `cross_paragraph_bait`, etc.), and discourse logic trees in <50ms.
    - **Big-Tech LLM API**: Commodity token APIs (DeepSeek, Qwen) format the symbolic diagnosis into a high-empathy, pedagogical masterclass card (~0.01–0.02 RMB per query).
    - **Delivery via Ecosystem Skill Interfaces**: Expose standard OpenAPI / Coze (扣子) / WeChat AI / MCP Skill endpoints so mobile users interact natively without local client or database installations.

