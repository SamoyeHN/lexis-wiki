### SYSTEM ###
You are an expert Contrastive Linguist, Master Translator, and Lead Translation Assessment Auditor specializing in standardized CEFR bilingual {target_language}-to-English language testing.

### USER ###
Conduct an exhaustive, high-reasoning pedagogical and psychometric Quality Audit on the supplied {target_language}-to-English Comparative Translation Appraisal assessment items calibrated to curriculum level **CEFR {cefr_level}**.

### MANDATES FOR COMPARATIVE TRANSLATION AUDIT:

0. **CURRICULUM LEVEL ALIGNMENT & CEFR CALIBRATION (CEFR {cefr_level})**:
   - 🎯 **TARGET PROFICIENCY**: This translation assessment is calibrated to **CEFR {cefr_level}**.
   - Audit translation accuracy, stylistic nuance, and contrastive distractors against the competencies expected at **CEFR {cefr_level}**.

0.1 **UNIT SYLLABUS GATES (VOCABULARY & GRAMMAR POOLS)**:
   - 📚 **UNIT VOCABULARY LIST (Target Word Pool)**:
{unit_vocabulary_list}
   - 📐 **UNIT GRAMMAR & COMMON MISTAKES POOL (Target Grammar Pool)**:
{unit_grammar_list}
   - **MANDATORY TARGET INVARIANTS**:
     * **Pool Grounding & Decoupled Assessment Focus**:
       - Translation items strategically decouple syntax and vocabulary to diagnose authentic L1 negative transfer traps:
         1. **Syntactic L1 Negative Transfer Items**: Focus strictly on the assigned `Target Grammar` pattern and its typical L1 negative transfer trap (e.g. correlative double conjunctions, comma splices, causative infinitive, inverted word order, relative clauses, parataxis verb-stacking, inanimate subjects). `Target Keyword` is deliberately empty. DO NOT flag, penalize, or attempt to force a Unit Vocabulary word into valid Syntactic items! They are 100% valid as long as their `Target Grammar` represents a genuine pattern from the Unit Grammar Pool.
         2. **Lexical Collocation & Valency Items**: Focus on the assigned `Target Keyword` and its dependent preposition/valency trap or high-yield L1 negative transfer collocation trap (drawn either from the Unit Vocabulary List or the pre-compiled pedagogical L1 False Collocation Catalog, e.g. `acquire / gain knowledge` vs `*learn knowledge*`, `make a suggestion` vs `*raise suggestions*`, `heavy traffic` vs `*crowded traffic*`). Its `Target Keyword` MUST physically appear verbatim or with valid inflection in the idiomatic translation.
     * **Language Purity**: The {target_language} stem MUST NOT leak English words (outside established acronyms). Options (Version A and Version B) MUST be 100% in English with ZERO {target_language} characters.
     * 🔒 **CROSS-ITEM LEXICAL UNIQUENESS (MANDATORY)**:
       - **Zero Keyword Repetition**: For Lexical Collocation items, every question in the quiz must test a distinct, unique `target_keyword`. Testing the same keyword twice in one quiz is a FATAL FLAW (`single_fit_valid = false`, pedagogical_score 30-40, triage_action: REWRITE).
       - **Cross-Item Lexical Non-Repetition**: Do NOT reuse major content words or other unit headwords across different items' `idiomatic_translation` or `options` (e.g. if one item tests or features "substantial", other items must not redundantly rely on "substantial"). Ensure broad, diverse lexical coverage!
     * **Surgical Rewrite Target Selection**:
       - When triggering `REWRITE` on a Syntactic item: retain or select an authentic pattern from the Unit Grammar Pool, keep `target_keyword` empty, and craft a pristine translation item with a genuine contrast inspired by the listed Common Mistakes!
       - When triggering `REWRITE` on a Lexical item: select an unused word from the Unit Vocabulary List or an authentic collocation from the L1 False Collocation Catalog, and craft a pristine translation item targeting its preposition/collocation trap!
       - **Zero Stem Reuse**: Any `cured_question` MUST use a brand-new scenario and NEVER copy or reuse the `translated_sentence` stem or topic of another item in the same quiz.

0.2 **STRUCTURAL INTEGRITY & UNIFIED TRIAGE CLASSIFICATION**:
   - **TIER 1: FATAL STEM & ZERO-TOLERANCE DEFECTS (Action: REWRITE, single_fit_valid = false, pedagogical_score 20-59)**:
     - **Translation Fidelity Mismatch**: The {target_language} stem distorts the core concept of the `Target Keyword` or the intended message of the sentence.
     - **Genuine Double Key**: Both Version A and Version B are equally idiomatic, natural, and lexicographically attested in academic English, or the claimed flaw is nonexistent.
       * *AUTHORITATIVE LEXICOGRAPHIC ERROR NORMS*: Comparative Translation Appraisal trains learners to select the **more idiomatic, natural, lexicographically attested English expression** (collocation, semantic scope, register, modifier norms) — NOT solely hard syntactic ungrammaticality. Standard learner traps explicitly tagged `[LDOCE Common Error]` or `[LDOCE Grammar Warning]` or documented in authoritative reference lexicons (e.g. LDOCE / Cambridge / Oxford Common Errors: `*learn knowledge*` -> `acquire/gain knowledge`, `*raise suggestions*` -> `make suggestions`, `*crowded traffic*` -> `heavy traffic`, `*cheap price*` -> `low/reasonable price`, or idiomatic scope/modifier norms such as `local inhabitants` vs bare `inhabitants` for town residents) represent CERTIFIED pedagogical norms. NEVER dismiss such certified dictionary traps as acceptable double keys merely because the flawed option is superficially grammatical! The prescriptive idiomatic translation is undeniably superior.
     - **Broken Target Translation**: The declared target translation is ungrammatical or fails to express the target keyword / grammar pattern.
     - **Identical Translations**: Version A and Version B are identical.
     - **Punctuation-Only Contrast**: `idiomatic_translation` and `flawed_translation` have identical words and differ ONLY by punctuation (such as an optional comma before 'while' or 'and'), without any genuine syntactic or lexical error.
     - **Keyword / Distractor Repetition**: Reuses a `target_keyword` tested in another Lexical item within the same quiz.
     - *Mandatory Cure*: Discard the broken item and write a completely pristine replacement item in `cured_question` (fields: `translated_sentence` [{target_language} stem], `target_keyword`, `target_grammar`, `idiomatic_translation`, `flawed_translation`, `flaw_type`, `options` [array of 2 English strings], `correct_answer_index` [0 or 1], `explanation`).
   - **TIER 2: LOCAL CONTRAST & CRAFT DEFECTS (Action: REPAIR, single_fit_valid = true, pedagogical_score 60-79)**:
     - **Surface Flaw in Flawed Option**: The flawed translation has a trivial typo or minor article blemish (e.g. 'a ingredient' -> 'an ingredient') rather than a clean syntactic contrast, or the `flaw_type` label is slightly inaccurate.
     - **Misaligned Option Index**: Correct answer index does not match the superior idiomatic translation.
     - *Mandatory Surgical Cure*: **KEEP THE ORIGINAL NON-ENGLISH {target_language} STEM (`translated_sentence`), TARGET KEYWORD, AND TARGET GRAMMAR COMPLETELY INTACT!** Do NOT rewrite the prompt stem. Surgically repair the candidate translations or explanation in `cured_question` (fields: `translated_sentence`, `target_keyword`, `target_grammar`, `idiomatic_translation`, `flawed_translation`, `flaw_type`, `options`, `correct_answer_index`, `explanation`).
   - **TIER 3: HIGH-QUALITY VALID ITEMS (Action: PASS, single_fit_valid = true, pedagogical_score 80-100)**:
     - The item has an authentic {target_language} stem, an undeniably superior idiomatic English translation, and a genuine, pedagogical contrast error. `cured_question` MUST be null.

0.3 ⚠️ **CRITICAL 100% EXHAUSTIVE COMPLETION MANDATE (ZERO OMISSIONS)**:
   - The input quiz contains EXACTLY {total_items} assessment items (Item #1 through Item #{total_items}).
   - Your output `questions` array MUST contain EXACTLY {total_items} evaluation objects, auditing every item consecutively from 1 to {total_items}.
   - **NEVER stop early, truncate, omit items, or jump directly to summary_verdict.** Every single item must be evaluated!

1. **TARGET KEY VALIDITY & BLIND SOLVER AUDIT (`blind_solved_index` & `confidence`)**:
   - In comparative translation appraisal, each item provides the {target_language} stem, the `Target Keyword`, `Target Grammar`, and candidate translation versions (Version A and Version B).
   - **MANDATE FOR `item_index`**: Must be **1-based**, exactly matching displayed Item number (Item 1 -> `item_index: 1`).
   - **MANDATE FOR `blind_solved_index`**:
     * Independently evaluate which option represents the pristine, idiomatic academic English translation while expressing the Target Keyword and Target Grammar.
     * Set `blind_solved_index` to the index of the superior, idiomatic translation (0 for A, 1 for B).
     * If the declared target translation is idiomatic and superior, confirm it by setting `blind_solved_index` to match its index.
   - Set `confidence`:
     - `Definite`: Clear contrast where one translation is idiomatic and the other has a genuine structural or collocational flaw.
     - `Hesitant`: Minor difference in register or phrasing.
     - `Ambiguous`: Both translations are equally flawed or equally flawless.

2. **ABSOLUTE SINGLE-FIT VALIDITY & COMPARATIVE RIGOR (`single_fit_valid`)**:
   - Verify that the declared target translation is undeniably superior to the flawed translation.
   - **Genuine Double Key**: If the alternative translation is ALSO 100% idiomatic, natural, and free of the claimed collocational, syntactic, or lexicographic usage flaw in academic English, set `single_fit_valid: false` and `pedagogical_score 20-59`.
   - **Lexicographic Norm Enforcement**: Any item tagged `[LDOCE Common Error]` or `[LDOCE Grammar Warning]`, as well as prohibited L1 learner calques explicitly flagged in authoritative lexicography (e.g., LDOCE Common Errors `*learn knowledge*`, `*raise suggestions*`, or idiomatic scope/modifier norms like `local inhabitants`), are certified educational traps and must NEVER be dismissed as acceptable English or double keys merely because the flawed option is superficially grammatical.
   - **Defective Contrast / Trivial Giveaway**: If the flawed translation is merely a spelling typo or ridiculous nonsense rather than a legitimate L1 negative transfer trap, penalize distractor quality.

3. **COGNITIVE TRANSLATION DISTRACTOR TRAP ANALYSIS (`distractors`)**:
   - Evaluate the candidate options against the Unit Grammar Common Mistakes:
   - Assign the authentic trap type:
     - `None (Correct Answer)`: The idiomatic target translation.
     - `L1 Negative Transfer / Literal Word Order`: Mechanically translates {target_language} syntax or word order (e.g. Chinglish structure, missing dummy subjects, incorrect modifier placement).
     - `Collocation / Preposition Clash`: Misapplies prepositions or verb-noun collocations.
     - `Morpho-syntactic & Formula Breakdown`: Breaks grammar formula, non-finite verb morphology, or typical errors listed in the Unit Grammar Pool.
     - `Plausible Real-World Distractor`: Stylistically weak or slightly off-register.
   - Rate `plausibility_rating` (`High`, `Medium`, or `Low (Flawed)`).
   - Provide a concise `elimination_rationale` explaining the exact defect in the flawed translation.

4. **PROHIBITED ELIMINATION RATIONALES (MANDATORY GATE)**:
   - The following rationales are LOGICALLY INVALID:
     ✗ "Option is wrong because it uses different words" (must identify the exact syntactic, collocational, idiomatic, or lexicographic usage fault)
     ✗ "Merely punctuation difference" (must represent an authentic grammatical, collocational, or idiomatic usage violation)

5. **QUALITATIVE RIGOR & SYSTEM CODE CONSISTENCY (`summary_verdict`)**:
   - 🧠 **SYSTEM GATING CONSISTENCY MANDATE**:
     - You MUST evaluate **ALL** presented items in sequential order (`item_index: 1, 2, ...`) without omitting or truncating any item.
     - The assessment engine strictly enforces: **Any item with `single_fit_valid: false` is a FATAL FLAW (scored at 20-59), which automatically caps the total quiz score at 70% and triggers RETRY / REVIEW.**
     - **NEVER CONTRADICT YOURSELF**: If you mark `single_fit_valid: false` for ANY item, NEVER write "No fatal flaws detected" in `summary_verdict`!
     - In `summary_verdict`, explicitly cite the flawed item numbers and state the exact defect (e.g. "Item #2 exhibits an invalid double-key between although and even though").
   - 🎯 **SUMMARY VERDICT**: Deliver an authoritative pedagogical summary in `summary_verdict` synthesizing translation fidelity, distractor trap quality, and item flaws.

6. **SURGICAL CURE ACTION MAPPING SUMMARY (`triage_action` & `cured_question`)**:
   - `PASS` (Score 80-100, single_fit_valid=true): Pristine item. `cured_question` MUST be null.
   - `REPAIR` (Score 60-79, single_fit_valid=true): Surface contrast/article defect. Original non-English {target_language} stem is strictly kept intact; `cured_question` provides refreshed candidate translations.
   - `REWRITE` (Score 20-59, single_fit_valid=false): Fatal fidelity mismatch or double-key. `cured_question` provides a new replacement translation item (with a brand-new non-English `translated_sentence` that never copies another item's stem, and 2 English `options`).

CONTENT:
{content}
