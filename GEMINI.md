# Lexis Wiki Project Instructions

> **Purpose**: Single source of truth for Lexis Wiki — a neuro-symbolic educational knowledge base and interactive assessment generator transforming primary texts, audio, and video into Obsidian-style wiki nodes and psychometrically audited HTML quizzes.

---

## 1. Neuro-Symbolic Core Architecture (Quad-Tier Separation)

1. **Symbolic Grounding (`LinguisticEngine` + `pedlex.db` + WordNet `oewn:2025+`)**: 100% authoritative semantic truth and constraint engine. Runs deterministic extraction, two-stage WSD (symbolic Top-$K$ ranking + standalone `WsdArbiter` 1-token local LLM arbitration with neutral `allow_none`), valency/construction gating, and zero-collision distractor generation.
2. **Level-1 Code Gate (`processor.py`, `evaluator.py`)**: Enforces physical invariants at 0 tokens (<5ms) — single-blank constraints, 4-option parity, 3-gram verbatim anti-copy checks, passage-anchored CEFR lexical ceilings (`Passage_CEFR` ceiling + `min(Target_CEFR, Passage_CEFR)` floor + Tier 0/1 soft CEFR ranked backfill in `LexicalDistractorProposer`), and instant programmatic self-healing.
3. **Pedagogical Prompting (`librarian/prompts/*.md`)**: Executes pre-computed `🎯 Micro-Task for LLM` blueprints (or discourse synthesis), focusing strictly on SLA naturalness without inventing distractors.
4. **Schema Enforcement (`schemas.py`)**: Strict `snake_case` JSON via Prompt-Guided JSON Mode (`format: "json"`).

### Neuro vs. Symbolic Limits & Division of Labor (Empirical Lessons)

- **Wild Passages vs. Canonical Dictionary Examples**: On authentic passages (metaphor, ellipsis, free collocations like `good sport`), `spaCy` is error-prone for semantics — restrict it to candidate recall and hard syntactic frame vetoes, delegating final sense/idiom resolution to dictionary sense pools + 1-token LLM arbitration. On canonical dictionary examples (short, single-core syntax), `spaCy` dependency trees are reliable for valency, auxiliary chains, and contiguous span projection.
- **Symbolic Limitation — No Heuristic Sentence Slicing**: Never slice minimal templates out of full dictionary sentences via dependency-tree heuristics or determiner/head/tail rewriting. Single-word slots use the Pure OALD Minimal Pair pipeline (`patterns` → `example_fragments` → IDF-sorted informative `collocations` → Free LLM + `Sense Guard`), excluding `collocations.phrases` (fixed idioms/set phrases/binomials) and gated by `validate_cloze_slot_frame_roundtrip`.
- **Neuro Limitation — No Ungrounded Lexicographic Truth**: LLMs excel at 1-token pragmatic arbitration and natural SLA sentence generation, but drift on sense boundaries, CEFR ceilings, and double-key distractors. Keep lexical truth, valency, distractors, and physical invariants strictly symbolic.
- **WSD Division — Do Not Hard-Prune Soft Heuristics or Inject Biased Priors**: Never hard-prune polysemous senses via soft domain/register/grammar penalties (`sc <= -40`) or lock mistagged inflections (`-ed`/`-ing`/`-s`) to a single POS block before `WsdArbiter`, and keep `WsdArbiter` instructions minimal and contradiction-free (no `"Prefer core general senses"` bias). Reserve hard pruning strictly for 100% deterministic structural invariants (missing phrasal verb particle, verbal-idiom noun unit, morphological cross-reference stubs) and let `WsdArbiter` resolve semantic/contextual ambiguity at ~0.3s/item.
- **Distractor Division — Neuro Proposes Open-Class Mutual Exclusions, Symbolic Owns Valency & Gates**: Purely symbolic taxonomies cannot exhaustively classify fine-grained open-class semantic siblings in context (`noun`/`adj`/`adv`/pure-semantic `verb`) without domain drift or paronym padding. Delegate stateless, uncached open-slot distractor nomination to batched `LexicalDistractorProposer` (`enable_llm_lexical_distractors`, `MAX_BATCH_SIZE = 10`, front-CoT `distinction → role → word`, no concrete/abstract pre-classifier), with capped `≤ 2` symbolic seeds (always Hybrid, no 0-token fastpath; `core_level`/`freq_tags`-gated Branch A `prep`/`gerund`/`to_inf` traps), assembled by `role` (`2 opposite + 1 orthogonal` + 1-hop synonym overlap gate for pure semantic slots; `1 opposite + 2 valency_trap` with near-synonym pass-through for `prep`/`gerund`/`to_inf` slots), while keeping valency/construction protection (`prep`, `to_inf`, `partitive`, `gradability`, `negative_inversion`), countability/transitivity/position symmetry, inflection, Tier 0 (strict CEFR) + Tier 1 (soft CEFR ranked backfill), and zero-collision double-key gates strictly symbolic.
- **Judge Isolation**: Level 2 audit requires an independent, reachable `judge_model` (never fall back to the active generation model; auto-skip L2 when unavailable or identical).

---

## 2. Core Engineering & Linguistic Principles (7 Non-Negotiable Invariants)

1. **Zero Band-Aid Bloat & First-Principles Escalation**: Never accumulate brittle word-specific regex hacks, hardcoded example/sense dicts, or ad-hoc `if-else` patches. Escalate linguistic edge cases to clean neuro-symbolic mechanisms (declarative JSON/SQLite rules + Top-$K$ symbolic filtering + 1-token arbitration).
2. **Direct-over-Instruct Principle (`代码保真 + 极简 Direct + 门禁拦真双解`)**:
   - Deterministic code must NEVER try to enumerate infinite natural-language combinations or overwrite authentic syntax with heuristic patches (e.g., never rewrite `a`/`an` to `the`/`each`/`every`, never inject synthetic `the`/`several` into bare noun slots, and never mechanically splice truncated `noun_chunk`s into mandatory reading stems).
   - Code owns: (a) preserving authentic syntax verbatim in `Required Stem Frame` (standardizing mixed initials to `a(n) ____`), (b) declaring tested constraints & generating aligned distractors, (c) emitting minimal `Direct` notes for genuine grammatical edge cases (leaving natural phrasing to the LLM), and (d) enforcing zero-collision double-key guards.
3. **Unidirectional Pipeline, Exit Invariant Gate & Extraction Auto-Sync**:
   - **Zero Downstream Heuristic Guessing**: Rendering layers (`SlotFrame`, hydrators) perform deterministic projection only; `quiz_prompt_context.py` enforces zero target/lemma leakage outside `____`, strictly 1 blank, and 1:1 option alignment before dispatch. Passage `quote` ends after Stage-1 POS/WSD locking; Stage-2 example selection, distractor generation, and `double_key_collision` operate strictly on `cloze_slot_frame` and OALD 10 examples.
   - **Single Truth (`extractions/` Auto-Sync)**: Quiz blueprints must never blindly treat stale `extractions/<Unit>_{vocabulary,grammar}.md` as immutable. Refresh/extract missing or drifted WSD/collocation data upstream and write back to `extractions/*.md` so Obsidian Wiki and Handouts share one truth (zero split-brain).
4. **Sense-First Evidence-Completeness ("宁缺勿滥") & Zero Double-Key Gates**:
   - **Three-Gate Extraction**: (1) Sense locking (`pedlex.db` / WordNet), (2) sense-isolated authentic examples (`ensure_distinct_example`; drop `[DROP_INCOMPLETE_LEXICON]` if 0 authentic examples), (3) collocational anchor & zero double-key gate.
   - **Dual-Track CEFR & Psychometric Screening**: Distractors are gated by `is_cefr_compliant_distractor` (`core_level`, `freq_tags`, `is_awl`) and screened post-assembly via `double_key_collision` + `evaluate_syntactic_slot_clash`.
5. **Theory-First Mandatory Correction (`违背常识与既有学科理论的方法必须主动纠偏`)**: Never blindly execute requests violating SLA, Conversation Analysis (Three-Part Turn Micro-Structure, Light/Heavy Alternation, `Bait -> Real Key`), cognitive load, or psychometric validity.
6. **Benchmark → Error Analysis → Structural Invariant → Regression Gate**: Validate pipelines on real textbook/exam benchmarks (`Exam2900`, `NCE 3–4`, `Book 1–4` A1–C1), perform differential error analysis, abstract fixes into general invariants, and lock them in `tests/`.
7. **Single-Task Local LLM Calls & Discovery/Classification Decoupling (`单次调用只让小参数本地模型干一件纯粹的事`)**:
   - Never ask a single local LLM call (e.g., 27B–31B) to optimize competing objectives simultaneously (such as open discovery + closed-set taxonomy matching, or semantic nomination + CEFR/double-key enforcement).
   - **Anti-Anchoring Law**: During open discovery (e.g., `grammar_open_discovery`), keep prompts **abstract, catalog-free, and example-free** — injecting a large closed taxonomy or concrete examples upfront induces **Taxonomy Anchoring Bias**, where easy literal matches hijack high-value long-tail constructions. Decouple into Stage-1 abstract discovery → deterministic verbatim grounding gate → Stage-2 span-only classification (`grammar_span_classify`, masking surrounding clauses) with `custom_syntax` fallback.

---

## 3. QA Audit, Storage & Runtime Conventions

- **Two-Level QA Audit**: Level 1 deterministic code gate (<5ms) + optional Level 2 LLM-as-a-Judge (`expert_auditor.py`, `enable_expert_audit` in `wiki_config.json`) with 3-tier triage: `PASS` (80–100), `REPAIR` (60–79), `REWRITE` (20–59). Delivery frontmatter: `qa_status: "passed" | "review_needed" | "failed"`.
- **Self-Contained Unit Layout**: `wiki/<UnitName>/{sources,extractions,handouts}/` where `<UnitName>` (`normalize_name()`) is the immutable physical key and display titles live in YAML frontmatter.
- **Runtime & Git Hygiene**: `config.py` hot-reloads `wiki_config.json` via `st_mtime`. VRAM concurrency: `<=12GB` uses `max_parallel: 1`; `>=24GB` uses `2`. `pedlex.db` is required for `compile`/`quiz` (CLI fails fast when absent or `DISABLE_PEDLEX=1`; offline WordNet extraction fallbacks are retired). Never commit `wiki/`, `logs/`, `scratch/`, unwhitelisted `scripts/` artifacts, or `librarian/data/pedlex.db`.

---

## 4. Active Documentation Index (`docs/`)

- **Lexicon & Vocabulary Engine**: [vocabulary-selection-and-distractor-methodology.md](docs/vocabulary-selection-and-distractor-methodology.md) | [language-activator-and-valency-distractor-methodology.md](docs/language-activator-and-valency-distractor-methodology.md) | [multi-word-units-slicing-and-distractor-architecture.md](docs/multi-word-units-slicing-and-distractor-architecture.md) | [pedlex-database-architecture.md](docs/pedlex-database-architecture.md) | [cumulative-lexical-ledger-and-cross-book-ancestry.md](docs/cumulative-lexical-ledger-and-cross-book-ancestry.md) | [cloze-slot-slicing-and-anti-copy-lessons.md](docs/cloze-slot-slicing-and-anti-copy-lessons.md)
- **Assessment Modalities**: [reading-discourse-architecture.md](docs/reading-discourse-architecture.md) | [cloze-discourse-architecture.md](docs/cloze-discourse-architecture.md) | [translation-minimal-pair-and-error-trap-architecture.md](docs/translation-minimal-pair-and-error-trap-architecture.md) | [listening-functional-dialogue-architecture.md](docs/listening-functional-dialogue-architecture.md)
- **CLI, QA & Active Roadmap**: [cli.md](docs/cli.md) | [audit-scores-guide.md](docs/audit-scores-guide.md) | [project-evaluation-and-improvement-roadmap.md](docs/project-evaluation-and-improvement-roadmap.md) | [grammar-discovery-taxonomy-anchoring-and-decoupled-architecture.md](docs/grammar-discovery-taxonomy-anchoring-and-decoupled-architecture.md) | [single-task-decoupling-and-prompt-boundary-study.md](docs/single-task-decoupling-and-prompt-boundary-study.md) | [exam2900-benchmark-and-generation-comparison.md](docs/exam2900-benchmark-and-generation-comparison.md)

---

## 5. Active Backlog (Open Tracks Only)

- [x] **Slim 2-Stage Listening & Interactive Transcript Workbench (Shipped)**: Stage 1 everyday scenario planner + Stage 2 Light/Heavy turn dialogue with `mode="spoken"` Longman `S1–S3` calibration, grounded `key_expressions`, and Video-Quiz-style transcript/expression study workbench in `listening.html` ([docs/listening-functional-dialogue-architecture.md](docs/listening-functional-dialogue-architecture.md)).
- [ ] **ESP Specialized Domain Extension (Paused)**: Trade/logistics corpus, Incoterms/UCP600 consistency gates, `pedlex_esp.db` ([docs/esp-trade-logistics-roadmap-and-validation.md](docs/esp-trade-logistics-roadmap-and-validation.md)).
- [ ] **External Skill / Exam Reading Deconstruction (Pending)**: Packaging symbolic core + big-tech LLM APIs as MCP / Agent Skills ([docs/project-evaluation-and-improvement-roadmap.md](docs/project-evaluation-and-improvement-roadmap.md)).
