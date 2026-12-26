# Listening Functional Dialogue Architecture (Slim 2-Stage Neuro-Symbolic Pipeline)

> **Purpose**: This document defines the neuro-symbolic design methodology for `listening_quiz` dialogue generation, CEFR calibration, QA auditing, and interactive study UI. It records why rigid multi-turn template engines and textbook-chunk injection produce robotic "orator" dialogues, and establishes the **Slim 2-Stage Neuro-Symbolic Listening Architecture** (`listening_scenario_planner.py` + `listening_quiz.md`), **Light/Heavy Turn Alternation**, **`mode="spoken"` Longman `S1/S2/S3` Calibration**, and the **Video-Quiz-Style Interactive Transcript & Key Spoken Expressions Workbench**.

---

## 1. Empirical Lessons: Why Rigid Symbolic Templates Failed

1. **The "Orator Effect" (`演说家效应`)**:
   - Injecting fixed 8-turn functional archetypes (`arch_01`–`arch_14`), per-turn rhetorical moves, and forced unit target-word quotas turned two speakers into stiff lecturers reciting textbook formulas instead of having an everyday conversation.
   - **Fix**: Never force unit vocabulary words or per-turn rhetorical formulas into the script. Pass only the **Unit Theme** (and optional user **Scenario / Topic** override from the Dashboard) into Stage 1.
2. **Written CEFR vs. Spoken Frequency (`groceries` Lesson)**:
   - Standard textbook wordlists penalize everyday concrete spoken words (`groceries`, `trunk`, `plastic`) that are rare in academic prose yet ubiquitous in daily speech.
   - **Fix**: `quiz_integrity_gates.py` runs `cefr_calibration.py` with `mode="spoken"`, exempting words tagged in Longman spoken frequency bands `S1` / `S2` / `S3`.
3. **Edge TTS Male Voice Fallback Bug**:
   - When a requested male Edge voice (e.g., `en-GB-RyanNeural`) is absent from the live Edge catalog, naive fallback picked the first available English voice (`en-US-AriaNeural`, female), turning a mixed-gender dialogue into two female voices.
   - **Fix**: `tts.py` enforces gender-aware fallback (`expected_gender` + dynamic `default_male`).

---

## 2. Slim 2-Stage Neuro-Symbolic Pipeline

```mermaid
flowchart LR
    U["Unit Theme + Optional Dashboard Topic"] --> S1["Stage 1: listening_scenario_planner.py<br/>Everyday Micro-Scene + 1-2 Bait->Real Key Pivots"]
    S1 --> S2["Stage 2: listening_quiz.md (LLM)<br/>8-Turn Natural Dialogue + 5-8 key_expressions + Q1-Q5"]
    S2 --> L1["L1 Code Gate (log_auditor.py / quiz_integrity_gates.py)<br/>Turn length, spoken CEFR (S1-S3), verbatim key_expressions"]
    L1 --> L2["L2 Judge (expert_audit_listening.md / expert_auditor.py)<br/>Blind-solve, Turn Uptake, >=2 Trivial Giveaways -> REPAIR"]
    L2 --> TTS["Edge TTS (Gender-Locked Voices) + listening.html<br/>Quiz + Interactive Transcript & Key Spoken Expressions"]
```

### Stage 1: Scenario Planner (`librarian/linguistics_core/listening_scenario_planner.py`)
- Translates an abstract unit theme (or user-supplied `#listening-scenario-input`) into a concrete everyday micro-scene (`scenario_title`, `situation`, `speaker_1_role`, `speaker_2_role`, and 1–2 `bait_and_shifts` where an initial `bait` assumption is revised to a `real_key`).
- Does **not** dictate per-turn `turn_plan` formulas; leaves conversational pacing to Stage 2.
- Audited as a non-item planning task (`listening_scenario_plan`) in `eval_helpers.py` / `log_auditor.py`.

### Stage 2: Dialogue, `key_expressions`, and Questions (`librarian/prompts/listening_quiz.md`)
1. **Light/Heavy Turn Alternation & Spoken Breathing Room**:
   - Mixes **3–4 short Light Turns** (`2–8` words of reaction, surprise, backchanneling, or quick follow-up, e.g., `"Wait, really?"`) with fuller **Heavy Turns** carrying facts or `Bait -> Real Key` pivots.
   - Enforces **Turn Uptake** (Turn $N+1$ responds directly to Turn $N$) and CEFR per-turn word caps (`<= 18` for A1/A2, `<= 24` for B1, `<= 30` for B2/C1).
2. **Grounded Key Spoken Expressions (`key_expressions`, 5–8 items)**:
   - Extracted directly from the generated `script` (verified verbatim against `script` in `quiz_generator.py`), mixing `"word"`, `"phrase"`, and `"pattern"` categories with contextual English meanings and 1-based `turn` anchors.
3. **Dialogue-Driven Comprehension Questions (`Q1`–`Q5`)**:
   - Deterministic `correct_answer_index` (`0..3`) and balanced skill categories (`Detail`, `Main Idea`, `Inference`).
   - Distractors must come from authentic listening traps (`Bait` idea, speaker attribution swap, scope/condition shift); cartoonish or off-context emotion giveaways on `Inference` items are explicitly prohibited.

---

## 3. L1 & L2 Quality Gates

- **L1 (`eval_helpers.py`, `log_auditor.py`, `quiz_integrity_gates.py`)**:
  - `find_short_listening_script_turns(..., min_words=1)`: catches empty/punctuation-only turns while allowing natural 1–2 word Light Turns.
  - `find_overlong_listening_script_turns`: flags lecture-like monologues exceeding CEFR turn limits (`> 24` A1/A2, `> 32` B1, `> 40` B2+).
  - `qa_ticket.py`: routes script-level defects (`script[i].text`) directly to `script` in repair tickets instead of `questions`.
- **L2 (`expert_audit_listening.md`, `expert_auditor.py`)**:
  - Audits blind-solve accuracy, single-fit validity, turn uptake, and distractor plausibility.
  - **Trivial Giveaway Enforcement**: If an item has `>= 2` non-key distractors marked `Flawed / Trivial Giveaway` (`is_plausible: false` or `plausibility_rating: "Low (Flawed)"`), `reconcile_report_scores` caps `pedagogical_score <= 75` and elevates `triage_action` from `PASS` to `REPAIR` so weak distractors are surgically replaced.

---

## 4. Act II UI: Interactive Transcript & Key Spoken Expressions (`listening.html`)

- Replaced the earlier Muted-Turn Role-Play with a Video-Quiz-style **Interactive Transcript & Key Spoken Expressions** study workbench:
  - Synchronized per-turn audio playback (`Seek` / click-to-play turn) with speaker badges.
  - Inline highlighting and clickable cards for `key_expressions` (`word` / `phrase` / `pattern`), showing contextual meaning and jumping straight to the source turn.

---

## 5. Local CPU Multi-Voice TTS (`ptts` / Phonon 31M) & Future Role-Aware Casting

### Shipped (`2026-12-26`, `3e6a6b3`)
- **Local CPU `ptts` Engine (`librarian/tts.py`)**: Replaced remote `llama_cpp` Router TTS (which bundled only 1 default voice and triggered GPU LLM reloads) with in-process `ptts` (`gradium/phonon-31m-en`, `quant="q8_0"`, `rewrites="all"`, 0 VRAM, ~5.2x faster than realtime on CPU).
  - **16 Curated US/UK Voices**: Female default `Harper` (`Harper`, `Zoey`, `Juniper`, `Everly`, `Hadley`, `Maeve` [UK], `Freya` [UK], `Pippa` [UK]); Male default `Easton` (`Easton`, `Trevor`, `Russell`, `Preston`, `Miles`, `Sterling`, `Toby` [UK], `Reuben` [UK]).
  - **Medial-Zero Number Preprocessing (`_preprocess_ptts_text`)**: Expands `Room/Gate/Flight/Bus/Platform/Suite/Office/Lab/Building + [1-9]0[0-9]` (e.g., `Room 204` → `Room two oh four`) so Phonon does not swallow the medial zero (`*"Room twenty-four"`).
  - **Legacy Config Auto-Migration**: `_refresh()` automatically migrates legacy `tts_engine: "llama_cpp"` to `"ptts"`.
- **Collapsed Single-Speaker Guard (`librarian/processor_core/quiz_audio.py`)**: When an LLM labels every turn of a 2-speaker dialogue with the same name (e.g., all 8 turns `"Emma"`), deterministically alternates `speaker_1` / `speaker_2` and writes back to the script so audio and transcript stay synchronized.

### Future Backlog: Role-Aware Persona & Accent Voice Mapping
- **Goal**: Help learners immediately infer speaker identity, age/authority, and social register directly from voice cues (matching IELTS/TOEFL listening authenticity).
- **Planned Design**: Map Stage 1 `speaker_1_role` / `speaker_2_role` directly onto the 165-voice `gradium/phonon-voices` catalog (excluding novelty/fantasy voices such as `Fairy Godmother` or `Azgorath`):
  - **Authority / Academic / Workplace** (`professor`, `manager`, `doctor`, `interviewer`): calm lower-register voices (e.g., `Azucena`, `Delia`, `Hadley`, `Preston`, `Leonel`, `Lucien`).
  - **Student / Peer / Casual** (`student`, `friend`, `classmate`, `roommate`): bright youthful voices (e.g., `Harper`, `Zoey`, `Brooklyn`, `Easton`, `Micah`).
  - **Optional Cross-Accent Pairing**: Automatically mix US + UK voices (e.g., `Harper` [US] + `Toby` [UK] or `Maeve` [UK] + `Easton` [US]) for B1+ exposure to natural accent variation.

