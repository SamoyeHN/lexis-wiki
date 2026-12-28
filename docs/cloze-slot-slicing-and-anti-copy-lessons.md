# Cloze Slot Slicing & Anti-Copy Architecture: Lessons Learned

> [!NOTE]
> **Historical Record (Legacy Fallback Path)**: This document records the evolution of `Required Stem Frame` / Distractor-First slot slicing. Default vocabulary quiz generation (`enable_stem_first_vocab_quiz: true`) now runs on **Unified Stem-First + Abstract `distractor_plan` v2** (`grammar_tag` + `definition` + sense-locked `reference_example`, no `Required Stem Frame`); see [vocabulary-selection-and-distractor-methodology.md](vocabulary-selection-and-distractor-methodology.md) (§15) and [single-task-decoupling-and-prompt-boundary-study.md](single-task-decoupling-and-prompt-boundary-study.md).

> **Core Thesis**: Only **minimal syntactic slot frames** unlock genuine A1–C2 sentence authoring across both small local models (e.g. `qwen3.5:9b`) and commercial APIs. Supplying complete dictionary sentences in `Required Stem Frame` triggers pretraining memorization gravity (**Copy-Bias**), locking advanced C1 assessments into A1/A2 scenarios, archaic/sensitive proper nouns, or mechanical definition tack-ons.

---

## 1. Chronological Record of Failed Attempts (Do Not Repeat)

### Attempt 1 (`859c4df`) — Full-Sentence Authentic Direct Cloze + Verbatim Copy
- **Hypothesis**: Dictionary examples (`pedlex.db`) are 100% grammatical; letting the LLM copy complete authentic sentences verbatim would eliminate slot-slicing bugs.
- **Observed Failure**:
  - Completely disabled CEFR calibration (`compulsory education was introduced in 1870`, `constellation of Taurus`, `The potato is an extremely ____ vegetable` inside B2/C1 exams).
  - Disabled `Polarity Lock` (antonym foils lacked causal/contrastive disambiguation clauses).
  - Localized/archaic/sensitive proper nouns (`Siam`, `Communist Party`) leaked directly into handouts.

### Attempt 2 (`c57e7a5`) — Full-Sentence Frame + Soft Permission to Adapt
- **Hypothesis**: Remove `"Do NOT alter"` from `vocabulary_quiz.md` and tell the LLM it *may* use the frame directly OR adapt it for CEFR `{cefr_level}`.
- **Observed Failure (`Book_4_Unit_6_Section_A`, `logs/20261201_023057_Book_4_Unit_6_Section_A_quiz_vocabulary.log`)**:
  - **7/7** items without an explicit `Polarity Lock` were copied **character-for-character** (`We expect to ____ our profits next year.`, `negotiate a(n) ____ with Siam.`, `Communist Party's ____ of power`, `Anyway, we're here for the ____ future...`, `Melt a ____ of butter in your frying-pan.`).
  - Only **3/3** items with an explicit `Polarity Lock` (`versatile`, `controversial`, `extinct`) adapted the sentence by appending a causal clause.
  - **Root Cause**: LDOCE classic examples sit directly inside LLM pretraining corpora. Autoregressive models take the lowest-perplexity sequence-completion path; generic `"adapt to CEFR C1"` instructions cannot out-compete verbatim memorization gravity.

### Attempt 3 (`578c5a5`) — Full-Sentence + Entity De-Anchoring + `CEFR Context Expansion` Trigger
- **Hypothesis**: Keep complete sentences, down-rank proper nouns/spoken openers upstream, mask `GPE`/`ORG`/`NORP` and historical years, and emit a `CEFR {level} Context Expansion` trigger for short stems (`<= 9` words).
- **Observed Failures**:
  1. **Bracket Leakage (`logs/20261201_083541`)**: Masking `Communist Party` as `[the organization]` caused `qwen3.5:9b` to copy `[the organization]` verbatim into the final `question` stem.
  2. **Memorization Gravity Persisted (`logs/20261201_083943`)**: Even after replacing brackets with neutral phrases:
     - `triple` ignored the `CEFR C1 Context Expansion` trigger completely and copied `We expect to ____ our profits next year.` verbatim;
     - `treaty` kept `with Siam` (mis-tagged by `spaCy` `en_core_web_sm` as `PERSON` rather than `GPE`);
     - `versatile` and `lump` remained trapped in A1/A2 scenes (`potato`, `butter` in `frying-pan`);
     - `renewable` and `indefinite` merely tacked definition paraphrases onto the end of the original dictionary sentence.

### Attempt 4 (Historical Ad-Hoc Determiner Hacks)
- **Observed Failures**:
  - Replacing `a/an ____` with `the ____` in `chat_executor.py` turned `Alan found the constant noise of the traffic a(n) ____.` into ungrammatical `"traffic the ____"`.
  - Replacing `a/an ____` with `a very ____` in `quiz_frames_slot_slicing.py` / `quiz_skeleton_frames.py` broke non-gradable adjectives (`... begin a very ____ strike` for `indefinite`, `... a very ____ subject` for `controversial`).
  - Replacing `a/an ____` with `another ____` produced broken fragments like `... traffic another ____`.

---

## 2. Validated Baseline (`af8c4af`): Minimal Syntactic Slot Frames

Restoring the `3af92bb` compact frame baseline + `NO COPYING INPUT EXAMPLES OR MODEL SENTENCES` and fixing the 4 dependency-slicing root causes in `quiz_frames_slot_slicing.py` & `quiz_skeleton_frames.py` resolved both sides simultaneously:

1. **Neutral `a(n) ____` Determiner Standard**:
   - Unified `quiz_frames_slot_slicing.py`, `quiz_skeleton_frames.py`, `chat_executor.py`, and `scorer_pedagogy_quiz.py` to accept `a(n) ____` when `prescribed_options` mix vowel and consonant initials — eliminating `the ____`, `a very ____`, and `another ____` corruptions.
2. **Object-Complement Noun Projection (`oprd` / `appos`)**:
   - Detects `found [something] an annoyance` and extracts `... found [something] a(n) ____` instead of falling back to an orphan `... the ____`.
3. **Base-Form Verb `left_aux` Preservation**:
   - Preserves leading infinitive `to` and modals (`will`, `would`, `could`, `can`, `might`, `may`, `should`, `must`) for `VB`/base-form targets (`... to ____ our profits`).
4. **Predicate Adjective Finite Auxiliary Preservation**:
   - Collects preceding `aux`/`auxpass` children of `gov_v` (`... species are becoming ____` instead of `... species becoming ____`).

**Verified Result (`Book_4_Unit_6_Section_A`, `logs/20261201_090339` & `logs/20261201_090446`)**:
- **130/130** regression tests passing (including `tests/test_slot_slicing_integrity.py`).
- **0** Pre-Audit Level 1 Code Gate flags.
- **10/10 PASS (scores 90–96)** in Level 2 Expert Audit, with 100% original C1 stems (e.g., tech-giant digital advertising monopoly for `monopoly`, labor union negotiations for `indefinite`, culinary versatility for `versatile`, diplomatic negotiations for `treaty`).

---

## 3. Stabilized Minimal-Projection Architecture

To prevent syntactic slicing regressions cleanly without ad-hoc `if/elif` patches, the production slicer follows four structural principles:

### Principle 1 — POS-Routed `gramexa` Valency + Five-Source Example Projection (Data-Validated)

An empirical audit across all **37 extraction units (713 unique headwords)** in Books 1–4 disproved the assumption that `gramexa` should universally take priority over five-source examples across every POS:

| POS | Unique Headwords | `gramexa` / `patterns` | Curated `collocations` | `sense.examples` | `thesaurus` | `language_activator` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **verb** | 183 | **77.6%** (142) | 48.1% (88) | **98.4%** (180) | 45.9% (84) | 82.0% (150) |
| **noun** | 317 | **76.0%** (241) | 63.7% (202) | **91.2%** (289) | 35.6% (113) | 68.8% (218) |
| **adj** | 196 | **59.7%** (117) | 53.1% (104) | **98.0%** (192) | 38.3% (75) | 69.4% (136) |
| **adv** | 17 | **41.2%** (7) | 41.2% (7) | **100.0%** (17) | 11.8% (2) | 76.5% (13) |

**Observed `gramexa` Quality Traps (Why One-Size-Fits-All Fails)**:
1. **High Missing Rate for Adj/Adv**: 40.3% of adjectives and 58.8% of adverbs lack `gramexa` entries entirely (and coverage drops further when restricted to a single `locked_sense`).
2. **Metasyntax & Fragment Noise**: Entries contain bare fragments (`'doing'` for `conduct`), slash enumerations (`'comprehensive review/study/survey/account etc'`), or ellipsis templates (`'keep ... simple'`).
3. **Syntactic Role Shift**: Nouns such as `consumer` and `retail` list attributive modifier patterns (`Consumer demand`, `retail price`) rather than head-noun slots, while example-derived slices like `... a(n) ____ question` (`simple`) are far cleaner than `gramexa`'s `perfectly simple`.

**Revised POS-Routed Rule**:
- **Verbs & Constructional Valency Families**: Use `gramexa` as the **valency constraint & primary anchor** (locking `to do` vs. `-ing` vs. bound prepositions such as `struggle with`, `resist doing`, `protest against`), aligned with the winning five-source example's X-bar projection.
- **Nouns, Adjectives & Adverbs**: Keep **five-source authentic examples** (`sense.examples` 91%–100% coverage + curated `collocations`, `language_activator`, `thesaurus`) as the **primary source** for X-bar minimal projection (Principle 2), using `gramexa` strictly as a secondary collocation-voting/validation signal.

### Principle 2 — Declarative X-bar Minimal Projection per POS
Instead of mixing dependency traversal with raw token-window slicing (`doc[i-2 : i+2]`), each POS maps deterministically to its minimal syntactic projection:
- **Verb (`VP_min`)**: `[left_aux/to (crossed adv/neg)] + ____ + [required_particle/prep/patient_slot]`
  - Strict `[intransitive]` senses never inject `patient_ontology_slot`; base `VB` never enters passive `was/were ____` or bare singular-subject slots.
- **Adjective (`AP_min`)**:
  - Attributive: `[det] + ____ + [head_noun (+ trailing_prep)]` (strips quantifier trailing `of`, e.g. `a lot of ____ advice` $\rightarrow$ `... ____ advice`).
  - Predicative: `[subj_slot] + [copula/linking_verb] + ____ + [prep_complement | mandatory right complement]` (preserves `worth seeing`; pronominal `one` $\rightarrow$ `[something]`).
- **Noun (`NP_min`)**: `[governing_verb] + [det/poss] + ____ + [post_prep (+ <=2-mod pobj_phrase)]` (expands leading `'s` $\rightarrow$ `is`, recovers bound prep on bare determiners like `hunt` $\rightarrow$ `... a(n) ____ for`).
- **Adverb (`AdvP_min`)**:
  - `discourse` / `evaluative_stance` / conjunctive: `____, ...`
  - `sentence_adv` / `frequency_adv`: `... will ____ [verb phrase]` / `... ____ [verb phrase]`
  - `fronted_inv`: `____ + Aux + Subj + V`
  - `modifies_adj` / `modifies_verb`: `... ____ [adj]` or `... [intrans_v] ____` / `... [trans_v] [sth] ____`.
- **Preposition & Function Word (`PP/Conj_min`)**: `____, ...` (conjunctive adv), `... ____ [clause]` (subordinator), `... ____ [noun phrase]` (topic/concession/contrast prep), `... ____ [time period]` / `... ____ [place]`.
- **Invariant**: Never inject synthetic modifiers (`very`, `another`) during slicing; only normalize determiner agreement (`a`/`an` $\rightarrow$ `a(n)`).

### Principle 3 — Round-Trip Plug-Back Self-Check Gate
Before emitting any `cloze_slot_frame` to the LLM prompt (`<1ms`, `0` tokens):
1. Substitute `final_target` back into `____` and verify via `spaCy` that `final_target` holds its intended POS without orphan trailing prepositions/determiners or auxiliary-less participles.
2. On failure, fall back cleanly to the POS's minimal X-bar pattern skeleton.

### Principle 4 — Prompt Left/Right Lock & L1 Dangling-Preposition Gate
- `librarian/prompts/vocabulary_quiz.md` explicitly enforces preserving `Required Stem Frame` tokens on the **exact same side of `____`** (left-side vs. right-side frames).
- `librarian/evaluator_core/scorer_pedagogy_quiz.py` runs an L1 zero-token check rejecting dangling inverted prepositions immediately before punctuation/end (`filled with ____ in.` against `... in ____`) while passing complete post-blank prepositional phrases (`a look of ____ in her eyes.`).

---

## 4. Finalized Three-Principle Architecture (2026-12-04 Spec)

> **Governance Note**: This specification is the finalized architectural baseline. First-principles exceptions or superior mechanisms may update this spec after explicit alignment with the user.

### 4.1 Principle 1 — Post-WSD One-Way Isolation Wall
- Once WSD locks `(headword, pos, locked_sense)`, downstream definition, frame projection, fallback examples, and distractors **never read the passage `quote` again**.
- Even if upstream WSD occasionally drifted to a secondary sense, the downstream item remains 100% internally coherent (`locked_sense` $\leftrightarrow$ `Required Stem Frame` $\leftrightarrow$ distractors); WSD drift is fixed upstream, never patched downstream.

### 4.2 Principle 2 — Full-POS Dictionary Pattern-First Projection & Lossless Normalization
Prefer direct deterministic projection from `locked_sense` native `pattern_bundles` (`gramexa` / `colloinexa` / `collo` / `phrvb_hw`) before falling back to example slicing:

1. **POS Routing Across All Categories**:
   - **Verbs & Predicative Adjectives**: `gramexa` outranks `colloinexa` / `collo` (respecting LDOCE corpus frequency ordering, e.g., `urge somebody to do something` over rare `urge something on/upon somebody`).
   - **Nouns & Attributive Adjectives**: `gramexa` / `colloinexa` / `collo` are first-class patterns.
   - **Adverbs (4-Way Functional Routing)**:
     1. Clean pattern (`... ____ involved`, `... ____ aware of`, `... start ____`);
     2. Discourse / parenthetical / evaluative stance (`____, ...` or `... will ____ [verb phrase]`);
     3. Fronted negative inversion (`____ had ...` / `____ does ...`);
     4. Manner / degree without pattern $\rightarrow$ Principle 3A complete head projection.
   - **Multi-Word Units**: `phrasal verb` (continuous single-blank slot), `collocation` (preserve core + outer argument slot), `set phrase` / `idiom` (discourse `____, ...`, complex prep `... ____ [something]`, or predicative `... is/are ____ [something]`; normalize `one's`/`somebody's` $\rightarrow$ `[someone's]`, preserve concrete `your`/`their` for prompt-level subject agreement).
   - **Function Words**: `preposition` $\rightarrow$ `... ____ [something]`, `conjunction` $\rightarrow$ `... ____ [clause]`, `determiner`/`pronoun` $\rightarrow$ number/countability slot.
2. **Pre-Projection Lossless Normalization vs. Skip Rules**:
   - **Lossless Normalization**: Strip `(=...)` glosses; finite-ize leading `be ` $\rightarrow$ `is/are ` (subject agreement handled by prompt); unify metasyntax placeholders (`[something]`, `[someone]`, `[someone's]`, `[something/someone]`); strip `etc` and select first slash option.
   - **Skip Untouched (Never Blind-Delete)**: Skip `<2`-word fragments, target-missing entries, sentence-glued noise, internal `...` ellipses, and duplicate-target patterns.

### 4.3 Principle 3 — Fallback Complete Slicing (3A) & Read-Only Assertion Gate (3B)
- **Principle 3A (Fallback Five-Source Complete Slicing)**: Retained for the ~22%–59% of senses lacking `pattern_bundles`. Draws strictly from `locked_sense` five-source dictionary examples (preferring active SVO without Heavy NP Shift or adjacent `PROPN`), enforcing 4 completeness invariants:
  1. Verb transitivity / object preservation (never emit `V_trans + bare prep`);
  2. Copula preservation (`is/are/was/were`) for predicative `ADJ + prep`;
  3. Valid anchor preservation for nouns and attributive adjectives;
  4. Parenthetical / discourse slot preservation (`____, ...` / `In all ____, ...`).
- **Principle 3B (Read-Only Pure Assertion Gate, 0 String Mutation)**:
  - Never runs blind `re.sub` repairs. Enforces: single-blank invariant, **slice-level** target/cognate zero-leakage (checked on the sliced frame rather than the full source sentence so clean slices from longer examples are not discarded), absence of unnormalized artifacts, and `<1ms` Plug-Back `spaCy` POS/inflection/argument closure check.
  - On `Reject`, advances the candidate generator cleanly: next Pattern $\rightarrow$ next 3A example $\rightarrow$ safe minimal open skeleton or skip target ("宁缺勿滥").

### 4.4 Recorded Pending Fixes (Tracked Backlog, Not Yet Applied)
1. **`[Fixed]` [expert_auditor.py](file:///home/byteuser/projects/lexis-wiki/librarian/expert_auditor.py#L65)**: Optional-bracket/colon regex (`[\(\[\{]?(?:correct\s*)?(?:answer|key|target)[\:\s\-]+...`) truncated normal stems containing `target ` / `key ` / `answer ` (root cause of `Book_4_Unit_1_Section_A` `demographic` `"to better."` truncation) — fixed to match only bracketed annotations or explicit colon-delimited option tags.
2. **`[Fixed]` `urged` (`Book_2_Unit_5_Section_A` #4)**: Heavy NP Shift (`I have urged upon him the need for extreme secrecy.`) sliced to broken `... have ____ upon [someone]` — cured structurally by Principle 2 Pattern-First (`... ____ [something] upon [someone]`).
3. **`[Fixed]` `availability` (`... subject to ____`) & `likelihood` (`... in all ____`)**: Missing `be`/predicate on predicative `ADJ + prep` and lost parenthetical slot on `in all likelihood` — cured structurally by Principle 3A completeness invariants (`... are offered subject to ____`, `... are subject to ____`, `In all ____, ...`).

### 4.5 Empirical `spaCy` Limits & Main-Entry vs. LLA Priority (2026-12-04)
- **Empirical `spaCy` (`en_core_web_sm 3.8.0`) Benchmarks**: `tag_acc=97.3%`, `dep_uas=91.8%`, `dep_las=89.9%`, `ents_f=84.3%`. Because labeled dependency accuracy is ~89.9% (~1 in 10 tokens misparsed on hyphenated compounds, Heavy NP Shift, and proper nouns), `spaCy` is reliable for local POS/number/agreement validation, **not** as the primary frame author when native dictionary patterns exist.
- **Three-Tier Source Priority**:
  1. **Tier 1**: `locked_sense` native Pattern (`gramexa` / `colloinexa` / `collo`) — zero `spaCy` parse error.
  2. **Tier 2**: `locked_sense` complete finite main-entry sentence (`sense.examples`) — strictly outranks `language_activator` (`impatient` selects `"We are growing impatient with the lack of results."` over LLA's longer queue sentence).
  3. **Tier 3**: `language_activator` / `thesaurus` strictly as gap-fillers when the main entry has no complete sentence (`intersection`, `innovation` `sense 0`), guarded by 3A (`PROPN` exclusion in `pobj_phrase`, truncated compound-subject exclusion in 4a2, vague pronominal `one`/`thing` exclusion in 4d) and 3B (`NNS + is/was` number-clash rejection).

---

### 4.6 Frame Fidelity + Minimal Direct Noun Notes (2026-12-07 Spec)

> **Guiding Principle**: **Frame 彻底保真 + Note 极简 Direct + Guard 拦真双解** — Deterministic code must not attempt to enumerate infinite natural-language combinations or patch bare slots with synthetic determiners.

- **Root Cause (`NCE_Book_3_Lesson_09` `beings`)**:
  - Source example `"Are there intelligent beings on other planets?"` entered `4a2` (`quiz_frames_slot_slicing.py`), where `default_noun_det` injected a fallback `"the"` for bare plural nouns and `4a2` dropped `amod_txt` (`intelligent`), emitting the ungrammatical existential frame `"... there are the ____ on other planets"` (violating the Definiteness Restriction).
- **Structural Fixes**:
  1. **Zero Synthetic Determiner Injection**: Removed synthetic `"the"` and `"several"` fallbacks/rewrites across `quiz_frames_slot_slicing.py` (`normalize_det`, `default_noun_det`, `det_for_amod`, `d_shell`, `4d` subject & fallback branches) and `quiz_skeleton_frames.py` (removed legacy `is_fixed_singular_idiom` `a/an/each -> the` rewrite). Bare plurals and pure uncountables preserve zero-article syntax verbatim; `4a2` preserves `amod_txt` alongside `det_for_amod` (yielding `"... there are intelligent ____ on other planets"` with zero `there be` special-casing).
  2. **Minimal Direct 3+1 Noun `Slot / Grammar Note` Contract**:
     - **Ordinary singular countable**: silent (0 words).
     - **Plural** (covers both regular plurals and inherent plurals like `surroundings`/`scissors`): `Plural noun slot ('{target}'): keep natural plural grammar.`
     - **Pure uncountable**: `Uncountable noun slot ('{target}'): keep natural uncountable/singular grammar.`
     - **Non-individual collective**: `Collective noun slot ('{target}'): treat as a group, not a single countable individual.`
     - **Countability contrast (`has_uncountable_contrast_foil`)**: single goal-directed cue (`Countability contrast: include an explicit plural cue — plural verb or plural determiner — so the uncountable option is grammatically excluded.` for plurals; `Countability contrast: use a singular countable cue such as 'a(n) ____' so the uncountable option is grammatically excluded.` for singulars when the frame does not already lock `the ____`).
  3. **Verb Synonym-Field Overlap Double-Key Guard**: Added a general non-antonym verb semantic-field overlap check ($\ge 3$ shared non-generic verbs in `semantic_fields` + shared WordNet emotion/cognition/perception/communication/social/change lexfile) in `distractor_guards_collision.py`, blocking pairs like `fascinate` vs `impress`.

---

### 4.7 Lexicographic Pattern Priority, `[(doing) something]`, Batch-Target Leakage Gate & Note Deduplication (2026-12-10)

1. **Same-Sense Lexicographic Pattern Priority & Non-Quote `object` Anchor De-escalation (`quiz_patterns.py`)**:
   - While keeping `quote=None if locked_sense else it.get("quote")` in `quiz_skeleton_prep.py` (so noisy passage prepositions never hijack classic dictionary patterns), both `pick_atomic_pattern_bundle` and `select_optimal_five_source_example` now award a descending lexicographic-order bonus (`max(0, 18 - idx * 6)`) to `gramexa` / `sense_unit` patterns and `+30` when a candidate example attests the locked primary complement pattern (`to do something` / `doing something` / `that`).
   - When a verb already locks a canonical complement pattern and an `anchor_type == "object"` noun is NOT attested in the passage quote (e.g. `need` extracted from `"I have urged upon him the need for extreme secrecy."`), its `select_optimal_five_source_example` boost drops from `+60` to `+10` so secondary frames (`urge something upon somebody`) can no longer override `urge somebody to do something` or `advise somebody to do something`.
2. **Preserving Optional Gerund Notation `[(doing) something]` (`quiz_skeleton_frames.py`, `vocabulary_quiz.md`)**:
   - `_project_dictionary_pattern_to_frame` and the paired-slot projector now preserve LDOCE `(doing) something` as `[(doing) something]` instead of stripping `(doing)` in parenthesis cleanup, keeping frames such as `... ____ [someone] into [(doing) something]` and `... is ____ to [(doing) something]` faithful to both NP and `-ing` complements.
3. **Batch-Target Leakage Gate & Same-Sense `units` Slash Fallback (`quiz_skeleton_frames.py`, `quiz_frames_slot_slicing.py`)**:
   - Verb 3c returns `None` when a lexical `dobj` belongs to `forbidden_words` (preventing synthetic-patient grafting onto mismatched subjects such as `the baby ____ the ban`).
   - A frame-level batch-target leakage gate clears `cloze_slot_frame` (except `half_slice_frame`) whenever it contains another batch target word (`_other_batch_targets`, excluding target self-forms and `_COMMON_GRAMMAR_WORDS`), allowing the same-sense `units`/`patterns` slash-alternative fallback (`defy logic/the odds etc` $\rightarrow$ `... ____ logic` when `odds` is in the same quiz) to activate cleanly.
4. **Per-Item `Slot / Grammar Note` Deduplication (`slot_frame.py`, `quiz_skeleton_frames.py`, `quiz_prompt_context.py`, `quiz_distractor_rerank.py`)**:
   - Removed boilerplate `Replace '[someone]'...` notes, pre-rerank `Polarity Guard` / `Semantic Exclusion Guard` notes, and duplicate `Polarity Lock` notes that duplicated global rules or left ghost distractor names after LLM rerank; `quiz_distractor_rerank.py` now also syncs `distractor_mechanisms` 1:1 with the final `prescribed_options`.

---

## 5. General Slot / Minimal-Projection Methodology & Linguistic Foundations (2026-12-17)

### 5.1 Minimal-Projection Architecture & Three Non-Negotiable Invariants

Under the **Direct-over-Instruct** boundary, the symbolic layer owns **syntactic shells and self-contained collocation anchors**, while the LLM owns **complete, CEFR-calibrated situational authoring**. Over-constraining `Required Stem Frame` with partial fragments from long, ironic, or negated dictionary sentences forces the LLM into unnatural contexts and triggers L2 failures.

Empirical audits on PedLex v3 (`pay`, `bear`, `afford`, `approve`, `reap`, `affiliated`, `sheer`, `asleep`, `belongings`) formalized three non-negotiable invariants:

1. **Invariant 1 — Complements Preserve Grammatical Shells Only**: Never hard-lock example-specific complement verbs (`____ [someone] to sit`); generalize infinitive and gerund complements to `to [verb]` / `[doing sth]` (e.g., `... ____ [someone] to [verb]`, `... ____ [doing sth]`).
2. **Invariant 2 — Concrete Words Only for Self-Contained 2-Word Collocations**: Keep concrete nouns/objects only when self-contained outside their source sentence (`pay the bill`, `trap energy`, `compulsory education`, `attitude towards`). Never slice partial fragments from negated/ironic long sentences (e.g., *I don't pay you to sit around...* $\rightarrow$ `to sit`, or *I can't bear the thought of...* $\rightarrow$ `... ____ thought`).
3. **Invariant 3 — Respect Dictionary/Syllabus Order & Preserve Polarity**: `pick_atomic_pattern_bundle` prioritizes curriculum `Pattern` (`+25`) and canonical dictionary indices (`0`/`1`), damping late-listed `b_idx >= 5` infinitive entries; polarity-bound verbs must never have `not`/`can't` stripped into a bare positive noun frame.

**Slot Projection Decision Matrix**:

| Target Category | Required Stem Frame Projection | Rationale |
| :--- | :--- | :--- |
| **Valency / Complement Verbs** (`manage`, `avoid`, `approve`) | `... ____ to [verb]`, `... ____ [doing sth]`, `... ____ of [someone] [doing sth]` | Locks exact grammatical valency while keeping situational action open to LLM. |
| **Open Transitive Verbs (Tier 2a/2b)** (`pay`, `trap`, `reap`) | Self-contained 2-word `V + Obj` (`... ____ the bill`) or `... ____ [something]` | Non-possessive generic objects (`poss=False > poss=True`); avoids brittle long-clause slices. |
| **NPI / Polarity-Bound Verbs** (`bear[0]`, `afford[1]`) | Abstract complement shell (`... ____ [doing sth]`, `... ____ to [verb]`) + `Direct` polarity note | Blocks Tier 2 bare-noun locking; preserves negative/modal colligation. |
| **Nouns** | Determiner-aligned slot (`... a(n) ____`, `... packed her ____`, `... ____ towards`) | Enforces `[countable]`/`[uncountable]`/`[plural]` and post-head prepositions. |
| **Adjectives** | Positional frame (`... the ____ size`, `... were ____`, `... ____ about`) | Enforces `[only before noun]` vs. `[not before noun]` and governed prepositions. |

---

### 5.2 Linguistic Foundations (Why Naive Slicing Breaks Special Contexts)

Modern learner dictionaries (OALD 10, LDOCE 6) encode five well-established linguistic categories. Naive sentence slicing fails whenever it severs a word from its structural or pragmatic environment:

1. **Polarity-Sensitive Items (NPI / PPI — Formal Semantics & Pragmatics; Ladusaw, Giannakidou)**:
   - *Negative Polarity Items (NPIs)* such as `can't bear`, `can't afford`, `can't stand`, `budge`, `bother` require negative, interrogative, or modal licensing. Because dictionary `pattern` tags omit `not`, stripping `can't` leaves an unlicensed positive fragment (`*... bear thought`).
2. **Extended Unit of Meaning & Colligation (Corpus Linguistics; Firth, Sinclair, Hoey *Lexical Priming*)**:
   - Words co-occur across four nested layers: **Collocation** (`reap rewards`), **Colligation** (grammatical position/voice/polarity preference, e.g., `affiliated` $\rightarrow$ `be ~ with`, `bear[0]` $\rightarrow$ `can't + ~`), **Semantic Preference** (semantic domain of arguments), and **Semantic Prosody** (evaluative polarity: `cause`/`commit`/`prone to` negative vs. `reap`/`boast` positive).
3. **Valency & Diathesis / Voice Constraints (Tesnière; Hunston & Francis *Pattern Grammar*)**:
   - Lexemes govern complementation (`V + to do` vs. `V + doing` vs. `V + prep`) and voice restrictions (`[usually passive]` vs. `[no passive]`).
4. **Lexical Aspect / Aktionsart (Vendler 1957)**:
   - Stative verbs (`resemble`, `belong`, `consist`, `contain`, `own`) lack dynamic progression and bar progressive `-ing` frames (`*is resembling`).
5. **Distributional & Number Constraints (Quirk et al. *CGEL*)**:
   - Position-locked adjectives (attributive-only `sheer`/`utter` vs. predicative-only `asleep`/`alive`) and number-locked nouns (*singulare tantum* vs. *plurale tantum* `belongings`/`surroundings`).

---

### 5.3 Six Context-Restricted Categories & Zero-Hardcoding Production Handling

| Category | Representative Lexemes | PedLex v3 Signal (`oaldpex.mdx`) | Production Handling (`0` Hardcoded Word Lists) |
| :--- | :--- | :--- | :--- |
| **1. NPI / Modal-Bound** | `can't bear`, `can't afford`, `can't stand` | `is_npi_polarity_sense()`: `"in negative sentences"` / `"can't "` in definition OR $\ge 75\%$ negative/question examples | Skips Tier 2 bare-noun locking (`_is_npi_sense`); emits `Direct` note: `Negative/modal polarity usage: usually used with 'can't / couldn't / don't' or in questions.` |
| **2. Voice-Locked** | `be affiliated with`, `be scheduled for`; `resemble`, `lack` | Native `grammar` tags: `[usually/often passive]` (**446+** senses), `[no passive]` (**75+** senses) | Preserves passive skeleton for passive-locked items; blocks passive slots for `[no passive]` verbs. |
| **3. Stative / Non-Progressive** | `resemble`, `belong to`, `consist of` | Dictionary usage tags / non-progressive inflection locking | Locks active non-progressive inflections (`to ____` / base/past); forbids `is/was ____ing`. |
| **4. Position-Locked Adjectives** | `sheer`, `utter` (`[only before noun]`); `asleep`, `worth` (`[not before noun]`) | Native `grammar` tags: `[only before noun]` (**806** senses), `[not before noun]` (**228** senses) | Positional slot (`the ____ <noun>` vs. `were ____`) + `evaluate_syntactic_slot_clash` symmetry. |
| **5. Number / Determiner-Locked Nouns** | `advance`, `lack` (`[singular]`); `belongings`, `surroundings` (`[plural]`) | Native `grammar` tags: `[singular]`/`[usually singular]` (**1,600+**), `[plural]`/`[usually plural]` (**714+**) | Determiner/plural slot alignment + `distractor_guards_countability` symmetry. |
| **6. Semantic Prosody** | `cause`/`commit` (neg.) vs. `reap`/`boast` (pos.) | No static word list needed | Minimal grammatical shell (`... are ____ [something]`) lets the LLM supply natural prosody (`reaping the rewards`). |

*Empirical Verification (`gemma4:31b-it-qat`, 8-item mixed benchmark across all 6 categories)*: **8 / 8** items achieved **0 L1 defects**, with natural NPI framing (`simply could not ____ losing`, `cannot ____ to lose`), voice/stative fidelity (`all ____ members`, `seem to ____ a church`), positional/plural fidelity (`overwhelmed by the ____ size`, `children were ____`, `packed her ____`), and prosody (`____ the rewards of their efforts`).

---

### 5.4 OALD 10 Dictionary Structural Edge Cases (`pedlex_core.py`)

Auditing all **286,226** rows in production PedLex v3 (`pedlex.db`) surfaced two OALD 10 structural patterns handled deterministically at lookup time without mutating the database:

1. **Three-Channel Multi-Word Storage (`senses` + `phrasal_verbs` + `idioms`)**: OALD 10 isolates idioms (`have to do with`, `in advance`, `at hand`) into `entry["idioms"][].senses` while leaving `entry["senses"] == []` — including **195** single/hyphenated "cranberry" entries (`accordance`, `amends`, `aback`, `door-to-door`). `_normalize_v3_entry_compat()` projects `idioms[].senses` onto `senses` for idiom-only entries, and `extraction_expressions_candidates.py` queries both multi-word `alias` redirects and `tier == "idiom"` records.
2. **118 Hyphenated Phrasal-Verb vs. Solid Noun/Adjective Collisions**: OALD MDX keys phrasal verbs with hyphens (`stand-by`, `burn-out`, `break-down`), colliding with solid compound nouns/adjectives (`standby`, `burnout`, `breakdown`). `_resolve_ldoce_kind()` merges solid-headword `senses`/`idioms`/`pos_all` onto hyphenated PV-only lookups while keeping spaced queries (`stand by`) strictly as phrasal verbs.


---

## 6. Retirement of Heuristic Slicing & Pure OALD 4-Tier Minimal Pair Architecture (2026-12-18, `b62e73f`)

### 6.1 Why Heuristic Long-Sentence Slicing Was Permanently Retired

Production corpus audits across `Book 1–4` and `NCE 3–4` demonstrated that slicing minimal pairs from full dictionary sentences via `spaCy` dependency trees (`derive_cloze_slot_frame_from_example` / `select_verb_2a_2b_concrete_frame`) is inherently brittle and accumulates endless edge-case patches:
- **Proper-noun leakage**: `He rode a Harley Davidson.` $\rightarrow$ `... ____ harley davidson`; `members of the Tembu tribe` $\rightarrow$ `... members of the Tembu ____`.
- **Hyphenated fraction truncation**: `a two-thirds majority` $\rightarrow$ `... ____ thirds majority`.
- **Malformed clause compression**: `her version of what had happened` $\rightarrow$ `... gave her ____ of happening`.
- **Narrow/sensitive topic lock-in & dangling modals**: `a firm believer in socialism` (`firm`), `could keep ____` (`silent`), `... make a(n) ____ to be` (`effort`).

Controlled A/B experiments on `Gemma-4-31B-qat` (`print` S5 and Tier 1/2/3 adjectives) confirmed that over-constraining with heuristic slices degrades naturalness (forcing the LLM to pad artificial exclusivity clauses), whereas **OALD-native minimal pairs + Free LLM (`Sense Guard`)** for concrete/unindexed words produce cleaner, more idiomatic stems.

In commit `b62e73f` (**-5,451 lines net**), `derive_cloze_slot_frame_from_example`, `_SlotSlicingContext`, `select_verb_2a_2b_concrete_frame`, and legacy synthetic POS fallbacks were physically removed. `quiz_frames_slot_slicing.py` was slimmed to `229` lines retaining only `validate_cloze_slot_frame_roundtrip` as the 0-token safety gate.

---

### 6.2 Pure OALD 4-Tier Minimal Pair / Slot Hierarchy

Single-word slots (`noun`, `verb`, `adj`, `adv`) are projected strictly from OALD 10's native lexicalized structures in `QuizSkeletonFramesMixin._project_sense_minimal_slot`:

| Tier | Source (`pedlex.db` / OALD 10) | Scope & Selection Rule | Representative Output |
| :--- | :--- | :--- | :--- |
| **Tier 1** | **Explicit Syntactic Valency (`patterns`)** | `normalize_oald_pattern` + `_project_dictionary_pattern_to_frame` (`prep`, `to [verb]`, `[someone] to [verb]`, `[doing something]`, `It is ____ that ...`, passive `be <VBN> <prep>` VBN alignment, `discourse`, `partitive`, `countability_contrast`). Never overwritten by Tier 2. | `... ____ [someone] to [verb]` (`warn`), `... is ____ with [something]` (`saturated`), `It is ____ that ...` (`likely`) |
| **Tier 2A** | **Sense-Locked `example_fragments`** | **7,492** fragments across **5,915** senses (`3,193` noun, `1,923` adj, `588` verb, `174` adv). 100% sense-isolated paradigmatic `/` collocations expanded and ranked by zero double-key collision against distractors. | `... to fulfil a ____` (`promise`), `... a(n) ____ agreement` (`firm`), `... to remain ____` (`silent`) |
| **Tier 2B (Retired)** | ~~OALD `collocations.phrases`~~ | **Retired (2026-12-21)**: OALD `collocations.phrases` stores fixed idioms, binomials, and set phrases (`pen and ink`, `absent without leave`, `to the best of your ability`, `for free`) across all 4 POS. Retired from single-word minimal slot projection so ordinary words are not forced into idiom frames. `N to do something` left-boundary completion (`... under no ____ to [verb]`) is preserved. | *(Excluded for single-word targets)* |
| **Tier 2C** | **Informative `collocations` Synthesis** | Unshared senses only, CEFR $\le$ B2: bound `preposition`, noun `verb_obj` (excluding generic light verbs `be`/`have`/`get`/`do`/`make`/`take`/`give`), and noun `adjective` (countability-aligned). Explicitly bars trivial adjective frames (`very ____`, `be ____`). | `... belong to a(n) ____`, `... an ancient ____` (`myth`), `... is ____ to [something]` (`unique`) |
| **Tier 3** | **Free LLM + `Sense Guard` (`None`)** | Concrete or self-contained words with no explicit OALD minimal pair (`cloze_slot_frame = None`, `anchor_downgrade = "sense_recognition"`). | `selfie`, `scooter`, `potluck`, `print`, `tedious`, `exceed` |

---

### 6.3 POS-Specific Quality Gates (`_project_sense_minimal_slot`)

1. **Proper-Noun Guard**: Rejects any candidate containing capitalized words (except sentence-initial function words `A`/`An`/`The`/`To`/`In`/`On`/`At`), blocking `Monty Python`, `Dada`, and `Aadhaar`.
2. **Adjective Guards**: Rejects pure degree-adverb fragments (`to be a little/a bit/quite surprised`) while preserving linking verbs (`remain`/`stay`/`keep silent`); `[only before noun]` adjectives require an alphabetic head noun after `____`.
3. **Noun Countability Guard**: Pure uncountable nouns reject `a/an ____`; countability-contrast items skip Tier 2 to preserve plural/uncountable foil disambiguation.
4. **Placeholder Normalization**: Uniformly normalizes `[sb]` $\rightarrow$ `[someone]`, `[sth]` $\rightarrow$ `[something]`, `[doing sth]` $\rightarrow$ `[doing something]`, `to do [sth]` / trailing `to be` $\rightarrow$ `to [verb]`.

---

### 6.4 Empirical Coverage & Verification

- **12-Unit Coverage Audit (`Book 1–3`, `239` single-word items)**: **79.5%** OALD-grounded (`38.5%` T1, `18.0%` T2A, `5.4%` T2B, `17.6%` T2C) + **20.5%** Free LLM + `Sense Guard`.
- **Live 10-Item Benchmark (`Book_2_Unit_1_Section_A`, `Gemma-4-31B-qat` + `Qwen4-35B-A3B`)**: Total **`3m22s`**, L1 **`97.5%`**, L2 **`91.0%`** (`Passed=9, Repaired=1, Rewritten=0, Flawed=0`).
- **2026-12-19 Slot & Proposer Refinements (`b1c97c3`, `6efcdc1`, `727008b`)**:
  - Preserved native dictionary `[someone/something]` and `to [verb]` placeholders (removed legacy animacy guessing and infinitive verb scraping from examples); fixed double-bracket `[[action in -ing form]]` and `[[someone/something]]` regex bugs.
  - Aligned `LexicalDistractorProposer._build_slot_sentence` to prefer non-bare `Required Stem Frame` verbatim (single truth between distractor nomination and quiz generation), boosting `Book_1_Unit_1_Passage_A` to **`90.0%` (`10/10 PASS`)** in `2m52s`.
  - Added 22-word multi-POS 0-token golden regression gate (`tests/test_oald_frame_slot_golden.py`).

---

### 6.5 Empirical Four-POS Collocation Anti-Double-Key Rankings & IDF Priority (2026-12-21, `d1bbe4d` / `8bed130` / `2df55fc`)

**Metric — Global Cue Fan-Out (Inverse Specificity / IDF)**: Measured across all single-word entries in `pedlex.db` (`ldoce`), *fan-out* is the number of distinct headwords sharing a `(bucket, cue)` pair. Lower fan-out = higher selectional exclusivity = lower double-key risk.

#### Noun Collocation Anti-Double-Key Ranking

| Rank | Collocation Type | Headword Coverage | Mean Fan-Out | Unique (`≤3` Nouns) | Empirical Notes & Examples |
| :---: | :--- | ---: | ---: | ---: | :--- |
| **1** | **Right-valency `patterns`** (`N + prep / to [verb]`) | — | — | **Highest** | Hard dictionary valency (`control over [sth]`, `freedom to [verb]`, `burden on [sb]`); enables verified `valency_trap` distractors. |
| **2** | **`example_fragments`** *(~~`phrases`~~ retired 2026-12-21)* | — | — | **`100.0%`** | `medical/legal jargon`. `collocations.phrases` (e.g. `pen and ink`, `a babble of voices`) retired from single-word slots because OALD stores fixed set phrases/idioms there. |
| **3** | **`noun_after`** (`N2 + target`) | `435` | **`1.43`** | **`94.0%`** | `distribution infrastructure`, `performance benchmark`. |
| **4** | **`subj_verb`** (`target + verb`) | `1,886` | **`2.86`** | **`82.9%`** | Strong selectional constraint (`the telephone rang`, `voice died away`, `burden fell on`). Cast in narrative past tense (`VBD`). |
| **5** | **`noun_mod`** (`target + N2`) | `3,224` | **`3.09`** | **`76.0%`** | **Barred from Tier 2C head-noun slots**: places target noun in pre-nominal `dep_ == "compound"` position where adjectives collide (`a ____ conversation` → `private`/`short`). |
| **6** | **Specific `verb_obj`** (`verb + target`) | `4,505` | **`5.53`** | **`75.6%`** | Bimodal: high-IDF verbs excel (`stick a stamp` `1`, `ease a burden` `2`, `speak jargon` `5`), while generic verbs invite double-keys (`use` `149`, `bear` `43`, `put` `29`). |
| **7** | **`adjective + target`** | `4,908` | **`4.38`** | **`78.9%`** | Bimodal: classifying modifiers excel (`postage stamp` `1`, `impenetrable jargon` `5`), while evaluative modifiers collide (`heavy` `111`, `bad` `57`, `public` `49`). |
| **8** | **Left-preposition** (`prep + (the) target`) | `3,505` | Unbounded | **Lowest** | Open-world adverbial adjunct (`over the telephone` collides with `internet`/`radio`). Demoted strictly to fallback. |

#### Adjective Collocation Anti-Double-Key Ranking

| Rank | Collocation Type | Headword / Pattern Coverage | Mean Fan-Out | Unique (`≤3` Adjs) | Empirical Notes & Examples |
| :---: | :--- | ---: | ---: | ---: | :--- |
| **1** | **Right-valency `patterns`** (`adj + prep` / `to [verb]` / `that`) | `928` / `307` / `122` | — | **Highest** | `detrimental to`, `aware of`, `fond of`, `keen on`, `reluctant to [verb]`. |
| **2** | **`example_fragments`** *(~~`phrases`~~ retired 2026-12-21)* | `frags` | — | **`100.0%`** | `abject poverty`, `an abrupt change`, `absolute confidence`. `collocations.phrases` (e.g. `absent without leave`, `full and accurate`) retired from single-word slots. |
| **3** | **IDF-sorted `with_nouns`** (`target + N`) | `2,310` | **`2.25`** | **`83.5%`** | Primary open-class pool (`unparalleled opportunity`, `outdated equipment`); excludes `[not before noun]` adjectives. |
| **4** | **Specific linking `verbs` & ultra-specific `adverb`** | `1,412` / `1,400` | `33.33` / `14.29` | `71.7%` / `69.7%` | Strict filtering required: whitelist linking verbs (`remain`/`stay`/`fall`/`grow`/`prove`/`turn`/`keep`) and cap adverbs at `fan-out <= 5` (auto-drops `very`/`extremely`/`fairly`/`quite`/`be`/`seem`). |
| **5** | **Free LLM + `Sense Guard`** (`None`) | Remainder | — | — | Used when no specific OALD minimal pair exists (`unsustainable`, `smart`, `excess`). |

#### Verb Collocation Anti-Double-Key Ranking

| Rank | Collocation Type | Headword / Pattern Coverage | Mean Fan-Out | Unique (`≤3` Verbs) | Empirical Notes & Examples |
| :---: | :--- | ---: | ---: | ---: | :--- |
| **1** | **Hard valency `patterns`** (`V + (sth) + prep` / `to [verb]` / `that` / `doing`) | `2,533` / `584` / `500` / `414` | — | **Highest** | `communicate with [sb]`, `avoid [doing sth]`, `warn [sb] against [sth]`, `be interlinked with`; enables verified `valency_trap` distractors. |
| **2** | **`example_fragments`** *(~~`phrases`~~ retired 2026-12-21)* | `frags` | — | **`100.0%`** | `to abort a pregnancy`, `to access a file/database`. `collocations.phrases` (e.g. `stand accused of`, `ache all over`) retired from single-word slots. |
| **3** | **OALD `obj_nouns` & `subj_nouns`** | `446` / `131` | **`1.38` / `1.20`** | **`95.6%` / `99.5%`** | Curated Layout B selectional arguments: `reshape politics`, `activate the alarm`, `amputate the limb`, `amend the bill`, `fear abates`. Uncountable → zero article; countable singular → `the`. |
| **4** | **Ultra-specific `adverb`** (`fan-out <= 3`) | `1,422` | `6.44` | `63.4%` | Strictly capped at `fan-out <= 3` to auto-drop generic adverbs (`clearly`/`effectively`/`completely`/`really`). |
| **5** | **Barred `verb_obj`** | `742` | `6.22` | `73.6%` | **Excluded from Tier 2C**: OALD verb `verb_obj` stores modals/catenatives (`can`/`must`/`want to`/`be likely to`), carrying zero semantic exclusivity. |
| **6** | **Bare transitive/intransitive shell** (`None` / `[something]`) | `10,513` | — | — | `modernize`, `abrogate`, `reap` → handed to Free LLM + `Sense Guard`. |

#### Adverb Collocation Anti-Double-Key Ranking

| Rank | Collocation Type | Headword Coverage | Empirical Notes & Examples |
| :---: | :--- | ---: | :--- |
| **1** | **Merged IDF-sorted `verbs` (`VBD`) & `adjective`** | `214` / `162` | Verbs cast in narrative past `VBD` (excluding light verbs `be`/`have`/`get`/`say`/`make`, etc.) and adjectives merged and sorted by ascending fan-out: `assisted ably`, `gazed absently`, `agonizingly slow`, `admittedly imperfect`, `predominantly conservative`. |
| **2** | **Free LLM + `Sense Guard`** (`None`) | Remainder | `closely` and unindexed adverbs. |

#### Four Shipped Production Invariants

1. **Left-Preposition Demotion (`quiz_skeleton_assembly.py`)**: Pure left-side `prep + (the) ____` noun frames (`... over the ____`) are demoted below Tier 2 and kept only when Tier 2 yields no stronger slot; right-valency frames (`control over`, `freedom to [verb]`) stay locked in Tier 1.
2. **Head-Noun Slot Invariant (`dep_ == "compound"` guard)**: Nouns must occupy head-noun positions, rejecting pre-nominal compound modifier frames (`a(n) ____ conversation` where adjectives collide) while exempting verbs attested in the sense's own `subj_verb` collocations.
3. **Narrative Past Tense (`VBD`) for `subj_verb` + Lemma-Aware Evidence Gate**: `subj_verb` inflects to past tense (`... the ____ rang`) for stronger situational context, number-neutrality, and zero `NNS` mis-tagging; `allow_shared_col` matches evidence via `lemma_of` (`rang` ↔ `ring`).
4. **Single-Scan Global IDF Cache (`_ensure_colloc_fanout_caches`)**: Lazily scans `ldoce` once to cache fan-out counts across all four open-class POS (`noun`, `adj`, `verb`, `adv`), sorting `noun_after`, `subj_verb`, `verb_obj`, `adjective`, `with_nouns`, `obj_nouns`, `subj_nouns`, `verbs`, and `adverb` by inverse specificity with zero hardcoded word lists.
