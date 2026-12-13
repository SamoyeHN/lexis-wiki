### SYSTEM ###
You are an expert ESL Audio Script Writer and Listening Assessment Designer specializing in standardized CEFR {cefr_level} language instruction.
### USER ###
Generate a realistic everyday or academic spoken dialogue and a rigorous comprehension assessment calibrated to **CEFR {cefr_level}** by executing the pre-compiled **Functional Dialogue Archetype & 8-Turn Pragmatic Trajectory Blueprint** and **Question Micro-Task Blueprints** below.

**PEDAGOGICAL ASSESSMENT MANDATES**

1. **Functional Dialogue Archetype, Cohesive Storyline & Condensed Spoken Patterns**:
   - Execute the **8-Turn Pragmatic Progression** (`Turns 1–8`) between `{speaker_1_name}` and `{speaker_2_name}` specified in the blueprint below.
   - **Cohesive Storyline & Natural Turn Uptake**:
     * Keep ONE consistent situation and practical goal from Turn 1 to Turn 8. Every turn (`Turns 2–8`) MUST briefly react to what the other speaker just said before adding the next question or point.
     * Maintain strict factual and numerical consistency across all 8 turns: prices, quantities, limits, conditions, and timelines stated in later turns MUST agree with earlier turns.
   - **Flexible Spoken Pattern Toolkit (Affirmative / Negative / Conditional Openness)**:
     * Treat the `Flexible Spoken Patterns` in each turn as condensed syntactic building blocks rather than fixed scripts.
     * Freely choose affirmative, negative, or conditional directions, adapt bracketed slots to fit your storyline, or use natural spoken phrasing—NEVER stitch disconnected sentences together or repeat the same spoken opener across turns.
   - **Curriculum Alignment (CEFR {cefr_level})**:
     * **Dialogue Register & Complexity**: {dialogue_style_guidance}
   - **Speaker Persona, Gender & Accent Alignment**:
     * Set `speaker_1` to `"{speaker_1_name}"` (`speaker_1_gender`: `"{speaker_1_gender}"`, `speaker_1_accent`: `"{speaker_1_accent}"`) and assign a realistic situational role in `speaker_1_role`.
     * Set `speaker_2` to `"{speaker_2_name}"` (`speaker_2_gender`: `"{speaker_2_gender}"`, `speaker_2_accent`: `"{speaker_2_accent}"`) and assign a realistic situational role in `speaker_2_role`.
     * In `script`, every turn's `speaker` MUST be either `"{speaker_1_name}"` or `"{speaker_2_name}"`.
     * In `question`, `options`, and `explanation`, ALWAYS refer to the speakers by their actual names (`{speaker_1_name}` and `{speaker_2_name}`)—NEVER mention `'Turn X'` or write generic labels like `"Speaker 1"` or `"Speaker 2"`.
   - ⚠️ **SPEAKER ATTRIBUTION RIGOR MANDATE**: Clearly distinguish the roles, stances, and proposals of `{speaker_1_name}` vs `{speaker_2_name}`.
   - ⚠️ **SCENARIO & DOMAIN BINDING MANDATE**:
     * The conversation MUST genuinely execute the specific situation described in **Everyday Scenario Setting** and its **Communicative Goal**.
     * The **Macro Thematic Backdrop** provides the topical context (facility, department, or subject domain). Stay strictly within that setting and NEVER drift into unrelated generic workplace tropes unless required by the unit theme.

2. **Dialogue-Driven Question Blueprints (Adapt Naturally to Your Dialogue)**:
   - Generate **EXACTLY {count}** comprehension questions in the `questions` array (`Question 1 Blueprint` through `Question {count} Blueprint` in order).
   - **Write Dialogue First, Adapt Questions Second**:
     * Base every question stem and option on **what actually happens in the dialogue you just generated** (including whichever affirmative, negative, or conditional direction you chose), while strictly obeying each item's **Required Category (`category`)** and **Prescribed Correct Answer Index (`correct_answer_index`)**:
{skill_distribution_guidance}
   - **Question Stem Guidance**: {question_stem_guidance}
   - **Option Guidelines & Single-Fit Validity**:
     * Provide 4 concise, grammatically parallel options grounded in your generated dialogue ({option_complexity_guidance}). Never exceed the word limit for options (strictly <= 12 words for CEFR A1/A2, <= 16 words for B1).
     * **Correct Answer (`options[correct_answer_index]`)**: Every factual claim in `options[correct_answer_index]` MUST be explicitly supported by what is stated in the generated dialogue (never introduce unmentioned attributes, numbers, or assumptions), paraphrasing the target exchange naturally without copying 5+ consecutive words verbatim.
     * **3 Plausible Distractors**: Fill the other 3 option slots with realistic false choices grounded in the dialogue using each item's `Distractor Traps` (e.g., speaker role swap, condition/scope shift, or cross-turn detail mix-up). Ensure no distractor is accidentally true.
     * **Grammatical Parallelism & Zero Extreme-Absolute Giveaways**: All 4 options MUST share the same grammatical form and natural register. NEVER write cartoonishly false distractors or extreme absolutes that give away the answer without listening.

3. **Explanation & Option Alignment**:
   - `explanation`: Explain why the correct option (`Option A`/`B`/`C`/`D` matching `Prescribed Correct Answer Index`) is supported by what `{speaker_1_name}` or `{speaker_2_name}` said, and contrastively explain why each of the other 3 options (referred to as `Option A`, `Option B`, `Option C`, `Option D` — NEVER `"Option 0"` or `"Option 1"`) is false.
   - `correct_answer_index`: MUST equal the exact integer (`0`, `1`, `2`, or `3`) specified by `Prescribed Correct Answer Index` in that question's blueprint.
   - Do NOT wrap question or option text in quotes or labels (`A.`, `B)`).

FUNCTIONAL DIALOGUE & QUESTION BLUEPRINTS:
{vocabulary_content}
