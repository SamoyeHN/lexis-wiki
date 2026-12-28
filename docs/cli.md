# Command-Line Interface (CLI) Manual

`lexis` is the central command-line engine for managing curriculum units, extracting pedagogical concepts, synthesizing multimodal quizzes, and auditing assessment quality.

---

## 📋 Table of Contents

- [1. Initialization & Dashboard](#1-initialization--dashboard)
- [2. Compiling Source Material into Wiki Extractions](#2-compiling-source-material-into-wiki-extractions)
- [3. Generating Interactive Handouts & Quizzes](#3-generating-interactive-handouts--quizzes)
- [4. Importing Multimodal Media (Video & Audio)](#4-importing-multimodal-media-video--audio)
- [5. Quality Audits & Psychometric Inspection](#5-quality-audits--psychometric-inspection)
- [6. Maintenance, Refactoring & Linting](#6-maintenance-refactoring--linting)

---

## 1. Initialization & Dashboard

### Initialize Workspace
Sets up a standard Lexis Wiki structure (`wiki/`, `wiki_config.json`) in the specified directory:
```bash
# Initialize current directory as a Lexis Wiki workspace
lexis init .

# Initialize in a designated folder
lexis init /path/to/my-courseware
```

### Start Web Dashboard
Launches the zero-configuration graphical dashboard and opens your default browser:
```bash
lexis dashboard
```
> **Tip (Windows)**: You can also double-click `start_dashboard.vbs` in the project root to run the server quietly in the background without keeping a terminal open.

---

## 2. Compiling Source Material into Wiki Extractions

The compiler extracts core pedagogical targets—**Vocabulary, Grammar Patterns, Summaries, and Interactive Visual Mind Maps**—and structures them into the unit folder.

```bash
# Compile directly from an external markdown/text source file
# (Automatically creates the unit directory under wiki/ and organizes sources)
lexis compile "D:\Courseware\Book_4_Unit_1.md"

# Re-compile an existing unit already placed inside wiki/
lexis compile Book_4_Unit_1

# Targeted extraction: Compile all (default) or specific categories (vocabulary, grammar, summary, mindmap)
lexis compile Book_4_Unit_1 -t all
lexis compile Book_4_Unit_1 -t vocabulary,grammar
lexis compile Book_4_Unit_1 --categories vocabulary,grammar
```

---

## 3. Generating Interactive Handouts & Quizzes

Lexis supports 6 distinct assessment modalities, each outputting self-contained, offline-ready HTML handouts:

```bash
# 1. Pure Open Cloze Quiz (0-Token, Acceptable-Word Scoring)
lexis quiz Book_4_Unit_1 --template cloze

# 2. Reading Comprehension Quiz (5-6 discourse items)
# Discourse graph anchors (main idea, causal, contrast, modality/attribution, rhetorical purpose, inference)
lexis quiz Book_4_Unit_1 --template reading --count 5

# 2. In-Context Vocabulary Quiz (20 questions)
# Target-collocation blanking and part-of-speech trap options
lexis quiz Book_4_Unit_1 --template vocabulary --count 20

# 2b. Pure Grammar MCQ Quiz (5 questions)
# Minimal-pair 4-option syntax MCQs with suitability gate (filters punctuation/stylistic items)
lexis quiz Book_4_Unit_1 --template grammar --count 5

# 3. Comparative Translation Quiz (15 questions)
# Idiomatic translation appraisal & contrastive defect analysis
lexis quiz Book_4_Unit_1 --template translation --count 15

# 4. Listening Dialogue Quiz (5 questions)
# Multi-turn spoken scripts with pre-synthesized audio via Kokoro / Edge-TTS
lexis quiz Book_4_Unit_1 --template listening --count 5

# Force a specific functional dialogue archetype (by number 1-14 or keyword):
lexis quiz Book_1_Unit_1_Section_A -t listening -a advice       # Force Arch 04 (Advice/Problem Sharing)
lexis quiz Book_4_Unit_6_Section_A -t listening -a seminar      # Force Arch 09 (Academic Seminar)
lexis quiz Book_1_Unit_1_Section_A -t listening -a 2            # Force Arch 02 (Options & Decision)

# Force a specific everyday scenario ID or setting keyword:
lexis quiz Book_1_Unit_1_Section_A -t listening -s arch_01_a2_inf_sc01 # Force weekend outing planning scenario
lexis quiz Book_4_Unit_6_Section_A -t listening -a 1 -s consultation   # Force office review rescheduling

# 5. Timestamp-Anchored Video Quiz (5 questions)
# Grounded chronological comprehension with video transcript anchors
lexis quiz Book_4_Unit_1 --template video --count 5

# 6. Batch / Multi-Select Generation (shared with Dashboard "All Quizzes", default when -t is omitted)
# Auto-compiles missing extractions first and includes video if media is attached
lexis quiz Book_4_Unit_1
lexis quiz Book_4_Unit_1 -t all
lexis quiz Book_4_Unit_1 -t vocabulary,cloze,reading
```

---

## 4. Importing Multimodal Media (Video & Audio)

Ingest web video or local media directly into the unit's `sources/media/` folder with synchronized companion transcripts:

```bash
# Import from a YouTube URL (fetches transcript automatically)
lexis video-import "https://www.youtube.com/watch?v=N3EqEocLPJk"

# Import from a Bilibili video URL
lexis video-import "https://www.bilibili.com/video/BV1xx411c7mD"

# Import a local video/audio file (transcribes on-the-fly via faster-whisper)
lexis video-import "lecture.mp4"

# Import a video with an existing subtitle file (bypasses transcription)
lexis video-import "lecture.mp4" --subtitle "subtitles.srt"
```

---

## 5. Quality Audits & Psychometric Inspection

Lexis features an automated **Two-Level Quality Audit Framework** (Deterministic Code Gate + Expert Model Blind Solving):

```bash
# 1. View LLM Hero Board & Audit Statistics
# Analyzes all generation execution logs under logs/ and prints pedagogical benchmarks
lexis audit

# 2. Batch Re-Audit Handouts & Extractions (Unified Unit Paths: `UnitName` or `wiki/UnitName`)
# Note: `compile`, `quiz`, `re-audit`, and `golden-set` all accept either `UnitName` or `wiki/UnitName` interchangeably.
# Re-audit existing generated HTML quizzes (Level-2 Expert Judge, read-only):
lexis re-audit
lexis re-audit wiki/Book_1_Unit_1_Passage_A

# Re-audit extraction / compile artifacts (`vocabulary`, `grammar`, `summary`, `mindmap`):
lexis re-audit wiki/Book_1_Unit_1_Passage_A --target extraction            # 0-token L1 code gate (default)
lexis re-audit wiki/Book_1_Unit_1_Passage_A --target extraction --llm      # + Level-2 LLM WSD sense audit
lexis re-audit wiki/Book_1_Unit_1_Passage_A --target extraction --llm --fix # + auto-cure WSD sense defects

# Re-audit both extractions and quizzes for a unit:
lexis re-audit Book_4_Unit_1 --target all

# 3. Targeted Re-Audit (CLI supports --workers override; Dashboard defaults to max_parallel in wiki_config.json)
lexis re-audit Book_4_Unit_1 --template reading --workers 1
lexis re-audit wiki/Book_1_Unit_1_Passage_A --target extraction --json

# 4. Zero-Token Offline Blueprint & Double-Key Pre-Flight Audit
# Scans all wiki/ vocabulary blueprints for slot-frame and back-substitution double-key collisions
python3 tests/audit_blueprints.py --only-double-key
```

---

## 6. Maintenance, Refactoring & Linting

Keep the Obsidian-style knowledge base clean, consistent, and free of broken linkages:

```bash
# 1. Inspect Wiki Integrity
# Verifies bidirectional [[wikilinks]], YAML frontmatter, and orphan references
lexis lint

# 2. Fix & Normalize Tags
# Recursively cleans and formats tags into standard kebab-case
lexis lint --fix-tags

# 3. Prune Orphaned Artifacts
# Safely removes derived extractions/handouts whose source files no longer exist
lexis lint --prune

# 4. Safe Cascade Unit Renaming
# Renames a unit directory and automatically updates all internal filenames,
# frontmatter links, and media paths without breaking connections
lexis rename Book_4_Unit_1 Book_4_Unit_A

# 5. View / Update Runtime Configuration
lexis config --show
lexis config --set-type llama_cpp   # Modes: ollama | llama_cpp (local/reverse-proxied) | openai (cloud API)

# 6. Export Portable Quiz Bundle (HTML + companion media ZIP)
lexis export-bundle wiki/Unit_Video_1/handouts/Unit_Video_1_video_quiz.html

# 7. Run Golden Set E2E Regression & PedLex Sync
lexis golden-set
lexis pedlex --help
```
