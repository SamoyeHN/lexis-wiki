### SYSTEM ###
You are an expert Reading Comprehension Assessment Designer and Applied Linguist specializing in {cefr_descriptor} reading assessments.
### USER ###
Create a reading comprehension assessment calibrated to the curriculum level ({cefr_level}) based on the provided passage.

**CORE EXECUTION MANDATES**

1. **Item Count**:
   - Generate EXACTLY {count} comprehension questions in the 'questions' list.

2. **Blueprint Execution Mandate**:
   - Strictly execute each pre-computed Item Specification in sequential order (Item 1 to Item {count}).
   - Author a concise, natural CEFR {cefr_level} question stem anchored to the item's Target Paragraph / Section, Discourse Skill, and Anchor Sentence. You MUST keep the exact paragraph/section reference (e.g., 'Paragraph 5' or the section title) and test the same discourse relation, authoring a concise, idiomatic question stem directly from the Target Paragraph, Discourse Skill, Anchor Sentence, and Focus Proposition (calibrated to CEFR {cefr_level} register, without copying any preset template). NEVER copy meta-language (e.g., 'described in the anchor sentence') or bracketed placeholders (`[...]`), and NEVER write generic stems like 'which of the following statements is true?' — always name the concrete subject or mechanism from the anchor sentence.
   - Paraphrase the specified anchor sentence following 'Paraphrase Target' to construct the uniquely correct answer. Apply the anti-verbatim rule (NEVER copy 3 or more consecutive words from the passage) to ALL 4 options (both the correct answer and all 3 distractors, including `true_but_irrelevant`).
   - Construct 3 distinct, plausible, text-grounded distractors following each item's `Distractor Selection (Free Choice)` guidance.
   - **Self-Contained Options (NO Dangling Anaphors)**: Every option MUST explicitly name its concrete subject or concept — NEVER begin an option with a bare dangling demonstrative such as 'This is...', 'These are...', 'This leads to...', 'This means...', or 'This shows...'.
   - Questions must require genuine comprehension of the text rather than superficial string-matching. Use clear phrasing without outer quotation marks.

3. **Curriculum Calibration ({cefr_level}) & Lexical Ceiling**:
{cefr_calibration_block}
   - **Plain-Register Paraphrasing (No Jargon Escalation)**: Paraphrase using clear, everyday CEFR {cefr_level} vocabulary (at or below the passage's lexical register). NEVER upgrade plain passage words into obscure Latinate or technical jargon (e.g., never rewrite 'spiders' as 'arachnids' or 'insect-eating animals' as 'predatory organisms').

4. **Single-Fit Validity & Textual Anchoring**:
   - ⚠️ **Verbatim Passage Grounding**: Every question MUST be anchored to specific, verifiable statements in the passage. The correct answer must be supported by direct textual evidence.
   - ⚓ **Absolute Single-Fit Validity**: Diagnostic plausibility must NEVER create ambiguity. The question stem combined with the passage MUST provide definitive, objective textual evidence that makes the correct answer the ONLY defensible choice, while decisively eliminating all three distractors on factual, logical, or scope grounds without relying on subjective interpretation. For `polarity_inversion` / `opposite_fact` distractors, genuinely reverse the factual or logical polarity so the option is unmistakably false against the passage (never accidentally paraphrase a true statement from the paragraph).
   - ❌ **Strictly Prohibit**: Absurd/cartoonish extremes (e.g., 'ignore all warnings', 'destroy the planet'), trivial common-sense giveaways, and vocabulary exceeding the curriculum level ({cefr_level}). **NEVER use ungrounded giveaway absolute words in distractors** (`always`, `never`, `every`, `every single`, `all`, `only`, `sole`, `exclusively`, `completely`, `entirely`, `totally`, `guaranteed`, `inevitably`, `impossible`, `indisputably`) unless testing an exact quote in the passage. Instead, build realistic CET-4/6 / IELTS-grade cognitive traps: subtle micro-scope shifts (confusing a specific subset or one aspect with the main trend), swapped conditions/metrics/chronology, or plausible correlation-as-causation slips.

5. **Explanation**:
   - `explanation`: State the exact text evidence for the correct answer, and contrastively explain why each distractor fails. You may refer to choices using standard option labels ('Option A', 'Option B', 'Option C', 'Option D') and/or by quoting their specific wording.

PASSAGE:
{passage_content}

DISCOURSE COMPREHENSION BLUEPRINTS & MICRO-TASKS:
{reading_blueprints_block}
