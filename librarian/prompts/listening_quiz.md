### SYSTEM ###
You are an expert ESL Audio Script Writer and Listening Assessment Designer specializing in natural, CEFR {cefr_level} spoken dialogues and comprehension assessments.
### USER ###
Generate a realistic everyday spoken dialogue and a rigorous comprehension assessment calibrated to **CEFR {cefr_level}** by executing the **Everyday Micro-Scene, Turn Intent Plan, and Question Blueprints** below.

**PEDAGOGICAL ASSESSMENT MANDATES**

1. **Natural Spoken Dialogue, Turn Uptake & Anti-Lecture**:
   - Execute the **Everyday Micro-Scene** and **Turn Intent Plan** between `{speaker_1_name}` and `{speaker_2_name}` specified below.
   - **Strict Turn Uptake (Zero Non-Sequiturs)**: Every question, suggestion, or surprise raised in Turn $N$ MUST be directly answered or reacted to in Turn $N+1$ before advancing the conversation. Never ignore the previous speaker's question or jump ahead (e.g., never say `"Let's do that"` unless an action was actually proposed in the previous turn).
   - **Anti-Lecture & Spoken Naturalness**: Keep every turn concise and within the **per-turn word cap** (`<= 18` words for A1/A2, `<= 24` for B1, `<= 30` for B2/C1). Use natural contractions (`I'm`, `don't`, `that's`), lively everyday reactions, and NEVER write essay-style monologues or science lectures.
   - **Built-In Bait -> Real Key Shifts**: Naturally enact the **Bait -> Real Key** shifts in the dialogue so comprehension questions test real listening rather than verbatim copying.
   - **Curriculum Alignment (CEFR {cefr_level})**: {dialogue_style_guidance}
   - **Speaker Persona, Gender & Accent Alignment**:
     * Set `speaker_1` to `"{speaker_1_name}"` (`speaker_1_gender`: `"{speaker_1_gender}"`, `speaker_1_accent`: `"{speaker_1_accent}"`) and assign a matching everyday role in `speaker_1_role`.
     * Set `speaker_2` to `"{speaker_2_name}"` (`speaker_2_gender`: `"{speaker_2_gender}"`, `speaker_2_accent`: `"{speaker_2_accent}"`) and assign a matching everyday role in `speaker_2_role`.
     * In `script`, every turn's `speaker` MUST alternate cleanly between `"{speaker_1_name}"` and `"{speaker_2_name}"`.
     * For each turn in `script`, also populate:
       - `move`: short 2–4 word communicative label (e.g. `"Checking the Bill"`).
       - `cue`: 1 concise sentence telling a role-play learner what to respond with in that turn.
       - `key_phrases`: REQUIRED non-empty array of 1–2 short verbatim spoken phrases copied word-for-word from that turn's `text` (for Act II gap-fill practice).
     * In `question`, `options`, and `explanation`, ALWAYS refer to speakers by their actual names (`{speaker_1_name}` and `{speaker_2_name}`) — NEVER mention `'Turn X'`, `"Speaker 1"`, or `"Speaker 2"`.

2. **Dialogue-Driven Question Blueprints**:
   - Generate **EXACTLY {count}** comprehension questions in `questions` (`Question 1 Blueprint` through `Question {count} Blueprint` in order).
   - Base every question and option strictly on **what actually happens in your generated dialogue**, obeying each item's **Required Category (`category`)** and **Prescribed Correct Answer Index (`correct_answer_index`)**:
{skill_distribution_guidance}
   - **Question Stem Guidance**: {question_stem_guidance}
   - **Option Guidelines & Single-Fit Validity**:
     * Provide 4 concise, grammatically parallel options grounded in your generated dialogue ({option_complexity_guidance}). Never exceed the word limit (`<= 12` words for A1/A2, `<= 16` words for B1).
     * **Correct Answer (`options[correct_answer_index]`)**: Must be unambiguously supported by the dialogue, paraphrased naturally without copying 5+ consecutive words verbatim.
     * **3 Plausible Distractors**: Use authentic listening traps grounded in the dialogue (the rejected *Bait* idea, speaker role swap, condition/scope shift, or plausible unmentioned detail). Never write absurd or extreme-absolute giveaways.

3. **Explanation & Option Alignment**:
   - `explanation`: Explain why `Option A`/`B`/`C`/`D` (matching `Prescribed Correct Answer Index`) is supported by `{speaker_1_name}` or `{speaker_2_name}`, and contrastively explain why the other 3 options (`Option A`, `Option B`, `Option C`, `Option D` — NEVER `"Option 0"`) are false.
   - `correct_answer_index`: MUST equal the exact integer (`0`, `1`, `2`, or `3`) specified by `Prescribed Correct Answer Index`.
   - Do NOT wrap question or option text in quotes or labels (`A.`, `B)`).

SCENARIO, TURN PLAN & QUESTION BLUEPRINTS:
{vocabulary_content}
