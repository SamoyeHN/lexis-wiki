# Cloze Slot Slicing & Anti-Copy Architecture: Lessons Learned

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

## 3. Better Architecture for "Minimal Yet Unbreakable" Slicing (Future Roadmap)

To prevent new syntactic slicing regressions as more edge cases appear, future refactors should follow three structural principles instead of adding ad-hoc `if/elif` patches:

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
Instead of mixing dependency traversal with raw token-window slicing (`doc[i-2 : i+2]`), each POS should map deterministically to one minimal syntactic projection:
- **Verb (`VP_min`)**: `[left_aux/to] + ____ + [required_particle/prep/patient_slot]`
- **Adjective (`AP_min`)**:
  - Attributive: `[det] + ____ + [head_noun (+ trailing_prep)]`
  - Predicative: `[subj_slot] + [finite_aux + copula/linking_verb] + ____ + [prep_complement]`
- **Noun (`NP_min`)**: `[governing_verb (+ obj_slot)] + [det/poss] + ____ + [post_prep]`
- **Adverb (`AdvP_min`)**: `[____ + modified_adj/verb]` or `[finite_verb + ____]`
- **Invariant**: Never inject synthetic modifiers (`very`, `another`) during slicing; only normalize determiner agreement (`a`/`an` $\rightarrow$ `a(n)`).

### Principle 3 — Round-Trip Plug-Back Self-Check Gate
Before emitting any `cloze_slot_frame` to the LLM prompt (`<1ms`, `0` tokens):
1. Substitute `final_target` back into `____` (e.g., `... found [something] an annoyance`).
2. Verify via `spaCy` POS/dependency check on the substituted fragment that:
   - `final_target` still holds its intended POS (`NOUN`/`VERB`/`ADJ`/`ADV`);
   - There are no orphan trailing prepositions/determiners (`NOUN + DET + ____` like `traffic a(n) ____`) or auxiliary-less participles (`becoming ____` without finite aux when finite clause is required).
3. If the round-trip self-check fails, fall back cleanly to the POS's minimal X-bar pattern skeleton (`... [verb] a(n) ____`, `... be ____`) rather than shipping a broken fragment.
