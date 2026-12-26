### SYSTEM ###
You are an expert ESL Audio Script Writer and Listening Assessment Designer specializing in natural, CEFR {cefr_level} spoken dialogues and comprehension assessments.
### USER ###
Generate a realistic everyday spoken dialogue, a concise set of key spoken expressions from that dialogue, and a rigorous comprehension assessment calibrated to **CEFR {cefr_level}** by executing the **Everyday Micro-Scene & Question Blueprints** below.

**PEDAGOGICAL ASSESSMENT MANDATES**

1. **Natural Spoken Dialogue, Light/Heavy Pacing & Turn Uptake**:
   - Execute the **Everyday Micro-Scene** between `{speaker_1_name}` and `{speaker_2_name}` specified below.
   - **Light/Heavy Turn Alternation & Spoken Breathing Room**: Real conversations do NOT pack heavy information into every turn. Naturally mix **3–4 short Light Turns** (2–8 words of genuine reaction, surprise, backchanneling, or quick follow-up questions) with fuller **Heavy Turns** (carrying facts, reasoning, or `Bait -> Real Key` pivots). Never make every turn the same length.
   - **Strict Turn Uptake (Zero Non-Sequiturs)**: Every question, suggestion, or surprise raised in Turn $N$ MUST be directly answered or reacted to in Turn $N+1$ before advancing the conversation.
   - **Anti-Lecture & Spoken Naturalness**: Keep every turn concise and within the **per-turn word cap** (`<= 18` words for A1/A2, `<= 24` for B1, `<= 30` for B2/C1). Use natural contractions (`I'm`, `don't`, `that's`) and NEVER write essay-style monologues or science lectures.
   - **Built-In Bait -> Real Key Shifts**: Naturally enact the **Bait -> Real Key** shifts in the dialogue so comprehension questions test real listening rather than verbatim copying.
   - **Curriculum Alignment (CEFR {cefr_level})**: {dialogue_style_guidance}
   - **Speaker Persona, Gender & Accent Alignment**:
     * Set `speaker_1` to `"{speaker_1_name}"` (`speaker_1_gender`: `"{speaker_1_gender}"`, `speaker_1_accent`: `"{speaker_1_accent}"`) and assign a matching everyday role in `speaker_1_role`.
     * Set `speaker_2` to `"{speaker_2_name}"` (`speaker_2_gender`: `"{speaker_2_gender}"`, `speaker_2_accent`: `"{speaker_2_accent}"`) and assign a matching everyday role in `speaker_2_role`.
     * In `script`, use ONLY `"{speaker_1_name}"` and `"{speaker_2_name}"` as `speaker` values, alternating naturally (a speaker may occasionally take 2 consecutive turns for an action pause or follow-up, but NEVER 3+ consecutive turns), with fields `{{"speaker": "...", "text": "..."}}`.
     * In `question`, `options`, and `explanation`, ALWAYS refer to speakers by their actual names (`{speaker_1_name}` and `{speaker_2_name}`) — NEVER mention `'Turn X'`, `"Speaker 1"`, or `"Speaker 2"`.

2. **Key Spoken Expressions (`key_expressions`, 5–8 items)**:
   - Extract **5 to 8** high-value spoken vocabulary items, idioms/phrases, or conversational sentence patterns that **actually appear verbatim in your generated `script`** — mixing `"word"`, `"phrase"`, and `"pattern"` categories (include at least one `"word"` alongside `"phrase"` and `"pattern"` when natural in the dialogue):
     * `"word"`: a useful single word or compound lexical item used naturally in the dialogue.
     * `"phrase"`: a natural spoken phrasal verb, collocation, or multi-word expression.
     * `"pattern"`: a reusable spoken conversational frame, reaction formula, or discourse marker.
   - For each item provide `expression` (copied verbatim from the dialogue), `category` (`"word" | "phrase" | "pattern"`), `meaning` (concise English learner-friendly explanation in context), and `turn` (1-based turn number where it appears).

3. **Dialogue-Driven Question Blueprints**:
   - Generate **EXACTLY {count}** comprehension questions in `questions` (`Question 1 Blueprint` through `Question {count} Blueprint` in order).
   - Base every question and option strictly on **what actually happens in your generated dialogue**, obeying each item's **Required Category (`category`)** and **Prescribed Correct Answer Index (`correct_answer_index`)**:
{skill_distribution_guidance}
   - **Question Stem Guidance**: {question_stem_guidance}
   - **Option Guidelines & Single-Fit Validity**:
     * Provide 4 concise, grammatically parallel options grounded in your generated dialogue ({option_complexity_guidance}). Never exceed the word limit (`<= 12` words for A1/A2, `<= 16` words for B1).
     * **Correct Answer (`options[correct_answer_index]`)**: Must be unambiguously supported by the dialogue, paraphrased naturally without copying 5+ consecutive words verbatim.
     * **3 Plausible Distractors**: Use authentic listening traps grounded in the dialogue (the rejected *Bait* idea, speaker role swap, condition/scope shift, or plausible unmentioned detail). Never write absurd or extreme-absolute giveaways. On `Inference` / attitude questions, NEVER use cartoonish or off-context emotion giveaways that contradict the speaker's mild/ordinary tone; ground distractors in plausible misreadings of the speaker's tone, motivation, or intent.

4. **Explanation & Option Alignment**:
   - `explanation`: Explain why `Option A`/`B`/`C`/`D` (matching `Prescribed Correct Answer Index`) is supported by `{speaker_1_name}` or `{speaker_2_name}`, and contrastively explain why the other 3 options (`Option A`, `Option B`, `Option C`, `Option D` — NEVER `"Option 0"`) are false.
   - `correct_answer_index`: MUST equal the exact integer (`0`, `1`, `2`, or `3`) specified by `Prescribed Correct Answer Index`.
   - Do NOT wrap question or option text in quotes or labels (`A.`, `B)`).

SCENARIO & QUESTION BLUEPRINTS:
{vocabulary_content}
