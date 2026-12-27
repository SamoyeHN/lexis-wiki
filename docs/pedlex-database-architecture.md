# Pedagogical Lexicon (PedLex) Database & Linguistic Architecture

> **Purpose**: This document archives the database schema, storage layout, parsing mechanics, and query interfaces of the Pedagogical Lexicon (`pedlex.db`), which serves as the deterministic semantic truth foundation for Lexis Wiki.

---

## 1. Storage Overview

The primary offline dictionary database resides at `librarian/data/pedlex.db` (**PedLex v3**, `schema_version=3`, `224.9 MB`, built on `oaldpex.mdx` OALD 10 as the primary sense/collocation backbone with LDOCE 6 supplemental `freq_tags`/`S1–S3`/`grammar_boxes`/`is_awl` layers).
An accompanying full-text search index resides at `librarian/data/pedlex_fts.db`.

Both databases are purely local SQLite files queried synchronously by [`LinguisticEngine`](../librarian/linguistics.py) with zero external network requests and <1ms latency per lookup.

---

## 2. Table Schemas (`pedlex.db`)

### 2.1 Table: `ldoce` (Primary Pedagogical Lexicon Table)
Main lexical entries table (48,960 consolidated entries after homograph/variant folding). Contains primary headwords (`article`, 41,286 rows), derived run-ons (`derived`, 4,949 rows), alias redirects (`alias`, 1,932 rows), and encyclopedic/named entities (`entity`, 793 rows).

```sql
CREATE TABLE ldoce (
    word TEXT PRIMARY KEY,       -- Normalized lookup key (lowercase, stripped of punctuation)
    pos TEXT,                    -- Canonical primary part of speech ('noun', 'verb', 'adjective', etc.)
    pos_all TEXT,                -- Comma-separated list of all attested parts of speech across senses
    kind TEXT NOT NULL,          -- Entry category: 'article' | 'derived' | 'alias' | 'entity'
    base_word TEXT,              -- Parent lemma/headword for derived or alias rows (e.g. 'abandon' for 'abandonment')
    data_json TEXT               -- Complete JSON payload containing rich lexicographical structures
);
```

### 2.2 Table: `ldoce_phrase_index` (Active Pedagogical Phrase & Distractor Index)
Contains **41,516** authentic multi-word phrase patterns catalogued across PedLex v3 (OALD 10) entries across 3 structural tiers (`idiom`: 18,907; `pattern`: 15,248; `phrasal_verb`: 7,361, with direct 0-based `sense_idx` pointers where applicable). Note that `is_attested_phrase_slot()` filters strictly to genuine phrase tiers (`'idiom'`, `'phrasal_verb'`, plus legacy `'phrase_row'`/`'sense_unit'` for backward compatibility) so ordinary `tier = 'pattern'` collocations (e.g., `in ink`) are never misclassified as bound set-phrase slots.

```sql
CREATE TABLE ldoce_phrase_index (
    phrase_key TEXT NOT NULL,    -- Normalized phrase lookup key
    tier TEXT NOT NULL,          -- Index tier: 'idiom' | 'pattern' | 'phrasal_verb'
    host_word TEXT NOT NULL,     -- Host headword where this phrase is catalogued in PedLex
    sense_idx INTEGER,           -- Direct 0-based sense index under the host headword (nullable for idioms)
    raw_phrase TEXT NOT NULL,    -- Exact raw title / pattern as recorded in PedLex (with slots like 'sb/sth')
    PRIMARY KEY (phrase_key, tier, host_word, sense_idx, raw_phrase)
);
```

### 2.3 Table: `ldoce_sense_cue_index` (Sense-Collocation Reversing Lookup Index)
Contains 226,419 inverted cue-to-sense mappings across PedLex headwords (also aliased as `ldoce_sense_cue_index`). Formatted as an ultra-compact `WITHOUT ROWID` index to accelerate offline WSD:

```sql
CREATE TABLE ldoce_sense_cue_index (
    host_word TEXT NOT NULL,     -- Target headword owning the sense
    cue_word TEXT NOT NULL,      -- Contextual cue token (signpost, pattern, example token, def keyword)
    sense_idx INTEGER NOT NULL,  -- 0-indexed sense position under the host headword
    weight INTEGER NOT NULL,     -- Cue salience weight (Signpost=30, Pattern=25, Example Colloc=20, Def=15)
    PRIMARY KEY (cue_word, host_word, sense_idx)
) WITHOUT ROWID;
```

> [!TIP]
> **Active Role in Sub-Millisecond WSD & Reversing Lookup**:
> Allows instant retrieval of sense candidates matching contextual tokens from the passage. Queries `SELECT host_word, sense_idx, weight FROM ldoce_sense_cue_index WHERE cue_word = ? AND host_word = ?` in sub-millisecond offline lookup without parsing full entries.

### 2.4 Table: `oxford_thesaurus` (Official HK OUP OLECT Sense-Grouped Synonyms & Opposite Groups)
Stores canonical sense-grouped synonym clusters and `OPP` opposite links (`8,223` headwords / `12,680` records, **99.80% POS agreement** against `ldoce`) parsed strictly from main `<div class="t-entry" data-hkoup-script-source="sc">` blocks in the official HK OUP **`Oxford-Learner-s-Thesaurus-English-Chinese-edition.mdx`** (`scripts/pedlex_v3/synonyms_linker.py`).

> [!IMPORTANT]
> The community repack `Oxford Synonyms Learner's Dictionary 2nd.mdx` is **retired and deleted**: its `div.ref` lookup stubs copied derivative `<dr-g>` POS tags onto headwords (**4,671** corrupted POS tags, e.g. `arrogant → adverb`, `absurd → noun`). Always use the official HK OUP OLECT MDX for both rebuilding `oxford_thesaurus` and dictionary lookup.

```sql
CREATE TABLE oxford_thesaurus (
    word TEXT PRIMARY KEY,       -- Normalized headword key (zero non-ASCII / collocation junk keys)
    data_json TEXT               -- JSON list of per-group dicts: pos, group_headword, siblings,
                                 --   opposites, group_opposites, opp_groups, group_def, word_def,
                                 --   register, examples, shared_patterns
);
```

### 2.4b Table: `pedlex_ote_thesaurus` (Oxford Thesaurus of English Sense-Level Antonyms)
Stores sense-disambiguated synonyms and concise `antonyms` parsed from **`Oxford-Thesaurus-of-English.mdx`** (`scripts/pedlex_v3/ote_parser.py`): **`16,202`** headwords, **`19,341`** POS blocks, **`40,343`** senses (**`14,660`** antonym senses across **`8,269`** headwords). Only the first register-neutral `.synGroup` (up to 12 terms) is ingested to avoid informal/rare/literary drift.

```sql
CREATE TABLE pedlex_ote_thesaurus (
    word TEXT PRIMARY KEY,       -- Normalized headword key
    data_json TEXT               -- JSON list of {"pos": ..., "senses": [{sense_num, example,
                                 --   core_synonyms, synonyms, antonyms}]}
);
```

### 2.5 Table: `pedlex_cxn_index` (Two-Tier Construction Tagging & Reverse Subcategorization Index)
Contains 2,638 pre-compiled constructional frames and subcategorization equivalence rows across all **Eight Lexico-Syntactic Construction Families** (both entry-level `sense_idx = -1` and sense-specific `sense_idx >= 0`):

```sql
CREATE TABLE pedlex_cxn_index (
    subcat_group TEXT NOT NULL,      -- Syntactic equivalence class ('ADJ_IT_EXTRAPOS', 'V_GERUND_ONLY', 'N_SHELL_TO_DO', etc.)
    family_id TEXT NOT NULL,         -- Construction family ('FAM1A_IT_OBJ_EXTRAPOS', 'FAM3_VERB_NONFINITE_COMP', etc.)
    word TEXT NOT NULL,              -- Normalized headword or multi-word phrase key
    pos TEXT NOT NULL,               -- Canonical POS ('adjective', 'verb', 'noun', 'phrase', etc.)
    sense_idx INTEGER NOT NULL,      -- -1 for entry/phrase-level triggers; >= 0 for sense-specific triggers
    cefr_int INTEGER,                -- Pre-calibrated integer CEFR level (1=A1 .. 6=C2)
    zipf_score REAL,                 -- Word/phrase Zipf frequency score for frequency-ranked SQL retrieval
    canonical_pattern TEXT,          -- Normalized pedagogical pattern ('it is hard (for [sb]) to do [sth]')
    canonical_blank TEXT,            -- Prescribed option surface form ('make it possible', 'not only', 'hard')
    cloze_frame TEXT,                -- Mandatory stem frame ('It is ____ (for [sb]) to do [sth]')
    contrast_groups TEXT,            -- Comma-separated mutually exclusive subcat_groups for distractor lookup
    ban_groups TEXT,                 -- Comma-separated subcat_groups barred from co-occurring as distractors
    PRIMARY KEY (subcat_group, word, sense_idx, canonical_pattern)
);
CREATE INDEX idx_cxn_word ON pedlex_cxn_index(word, sense_idx);
CREATE INDEX idx_cxn_subcat ON pedlex_cxn_index(subcat_group, pos, cefr_int);
```

### 2.6 Table: `pedlex_error_traps` (Minimal-Pair Lexical & Syntactic Error-Injection Index)
Contains 16,759 pre-mined minimal-pair learner errors, valency violations, `<gram>` property traps, and `Grammar Box` `BADEXA` contrasts (`Don't say: ✗ ...`) for deterministic error injection in `translation_quiz` and `vocabulary_quiz`:

```sql
CREATE TABLE pedlex_error_traps (
    word TEXT NOT NULL,              -- Normalized headword or phrase
    pos TEXT NOT NULL,               -- Canonical part of speech
    sense_idx INTEGER DEFAULT -1,    -- Associated sense index (-1 if entry-wide)
    trap_type TEXT NOT NULL,         -- 'GRAMBOX_BADEXA' | 'LEXICAL_VALENCY_FRAME' | 'GRAM_UNCOUNTABLE' | 'GRAM_ATTRIBUTIVE_ONLY' | 'L1_CONJUNCTION_REDUNDANCY' | 'CLAUSE_PREP_CONFUSION'
    forbidden_frame TEXT,            -- Prescribed ungrammatical frame or error pattern ('*originate from/at*', '*Although ..., but ...*')
    bad_example TEXT,                -- Authentic negative example ('✗ They are able to avoid to pay taxes.')
    good_example TEXT,               -- Paired grammatical model sentence ('They are able to avoid paying taxes.')
    rule_note TEXT                   -- Pedagogical diagnostic explanation
);
CREATE INDEX idx_error_traps_word ON pedlex_error_traps(word, pos);
```

### 2.7 Table: `pedlex_collocation_peers` (Distributional Collocation Bipartite Graph Peers)
Contains **181,311** precomputed same-POS distributional semantic-field peers across `noun` (5,472 headwords), `verb` (1,853 headwords), and `adjective` (2,921 headwords), built by TF-IDF bipartite co-occurrence over `ldoce.collocations` (excluding `align_status == 'uncertain_ambiguous'` and requiring `shared_cues >= 2` to eliminate single-cue alphabetical tie noise) via `scripts/enrich_pedlex_collocation_peers.py` and queried at runtime via `PedlexThesaurusMixin.get_collocation_graph_peers()`:

```sql
CREATE TABLE pedlex_collocation_peers (
    word TEXT NOT NULL,              -- Normalized lowercase alphabetic headword
    pos TEXT NOT NULL,               -- 'noun' | 'verb' | 'adjective'
    peer TEXT NOT NULL,              -- Same-POS distributional semantic peer
    score REAL NOT NULL,             -- Sum of 1/sqrt(df) over shared typed collocate cues
    PRIMARY KEY (word, pos, peer)
);
CREATE INDEX idx_collocation_peers_word_pos_score
    ON pedlex_collocation_peers(word, pos, score DESC);
```

### 2.8 Table: `pedlex_spelling_variants` (Bidirectional OALD 10 US↔UK Variants)
Contains **1,856** bidirectional US↔UK pairs extracted from OALD 10 `div.top-container .v-g` (`British English` forward + `US English` reverse) via `scripts/pedlex_v3/oald_parser.py` and `scripts/enrich_pedlex_v3_metadata.py`, partitioned into **`1,161` `spelling`** pairs (e.g., `color→colour`, `center→centre`, `defense→defence`, `gray→grey`, `favor→favour`, `analyze→analyse`, `tire→tyre`, `airplane→aeroplane`, `jewelry→jewellery`) and **`695` `lexical`** pairs (e.g., `counter→worktop`, `custom→custom-made`, `bartender→barman`, `bellboy↔bellhop`):

```sql
CREATE TABLE pedlex_spelling_variants (
    us_word TEXT NOT NULL,
    uk_word TEXT NOT NULL,
    is_also INTEGER NOT NULL DEFAULT 0,
    variant_type TEXT NOT NULL DEFAULT 'spelling', -- 'spelling' | 'lexical'
    PRIMARY KEY (us_word, uk_word)
);
CREATE INDEX idx_spelling_uk ON pedlex_spelling_variants(uk_word);
```
Queried at runtime via `PedlexCoreMixin.get_uk_spelling()` and `LexicalDistractorProposer._normalize_uk_spelling()` (`variant_type = 'spelling'`, preferring `is_also = 0`).

### 2.9 Table: `pedlex_verb_forms` (OALD 10 5-Form Verb Conjugation Table)
Contains **6,136** verbs (including **288** irregular verbs) extracted from `[unbox="verbforms"] table.verb_forms_table`, preserving UK-first ordering plus US variants (`travelled`/`traveled`, `cancelled`/`canceled`, `burnt`/`burned`, `ringed`/`rang`/`rung`):

```sql
CREATE TABLE pedlex_verb_forms (
    word TEXT PRIMARY KEY,
    third_sg TEXT,
    past TEXT,
    past_participle TEXT,
    ing_form TEXT,
    forms_json TEXT NOT NULL
);
```
Queried at runtime via `PedlexCoreMixin.get_pedlex_verb_forms()`, wired into `MorphologyEngineMixin._inflect_verb()` (UK-first generation) and `inflected_forms()` (both UK and US form recognition).

---

## 3. Data JSON Payload Structure (`ldoce.data_json`)

Every record's `data_json` contains a structured dictionary with the following core fields:

| Field Name | Type | Description |
| :--- | :--- | :--- |
| `word` | `str` | Normalized headword. |
| `pos` | `str` | Canonical part of speech (`noun`, `verb`, `adjective`, `adverb`, etc.). |
| `kind` | `str` | `article` (independent entry), `derived` (run-on form), `alias` (cross-reference), `entity`. |
| `base_word` | `str` \| `null` | Base lemma when derived from another headword. |
| `payload_headword`| `str` | Exact headword text as rendered in PedLex source. |
| `all_poses` | `list[str]` | All attested parts of speech across all senses. |
| `entryhead_gram` | `str` \| `dict` | Entry-level grammatical constraint (`[only before noun]`, `[uncountable]`, etc.). |
| `runon_gram` | `str` | Run-on grammatical constraint for `kind='derived'` entries. |
| `derived_forms` | `list[dict]` | Explicit morphological run-on derivatives (`word`, `pos`, `grammar`, `examples`). |
| `verb_table` | `dict` | Inflectional paradigm (`past`, `past_participle`, `present_participle`, `third_person`). |
| `verb_forms` | `dict[str, list[str]]` | OALD 10 5-form conjugation lists (`root`, `thirdps`, `past`, `pastpart`, `prespart`, UK-first with US variants). |
| `which_word` | `list[dict]` | OALD 10 `Which Word?` usage-contrast boxes (210 entries, English-only `title` & `body`). |
| `homophones` | `list[str]` | OALD 10 homophone word lists (210 entries, e.g., `break→["brake"]`, `air→["heir"]`). |
| `pronunciations` | `dict` | BrE / AmE IPA transcriptions and audio reference metadata. |
| `cxn_specs` | `list[dict]` | Entry-level constructional frame specs (`family_id`, `subcat_group`, `cloze_frame`). |
| `homographs` | `list[dict]` | Information on distinct homograph numbers (e.g., *lead¹* vs *lead²*). |
| `senses` | `list[dict]` | Itemized sense definitions, frequency markers, `licensed_poses`, `grammar`, `register_tags`, `domain_tags`, `attitude_tags`, `syntax_codes`, `selectional_restrictions`, `synonym` (4,763 senses), `opposite` (1,894 senses), `topics` (26,607 senses / 77 slugs, 2,731 multi-topic), `see_also` (5,205 senses), `compare` (3,393 senses), `wordfinder` (1,566 senses), `patterns`, `pattern_bundles`, `collocations`, `cxn_specs`, `crossref_target`, `resolved_from`, and `examples`. |
| `crossrefs` | `list[dict]` | Entry-level and sense-level cross-reference pointers (`raw`, `phrase`, `target_word`, `target_homograph`, `target_sense_num`, `target_sense_idx`, `sense_idx`). |
| `grammar_boxes` | `list[dict]` | Pedagogical diagnostic alerts (`Don't say: ✗ ...`, `forbidden_frames`, `comparison_peers`, `sense_indices`, `homograph_num`, `pos`, `scope`). |
| `language_activator` | `list[dict]` | Semantic concept networks, fine-grained synonym distinctions, and cluster nodes. |
| `thesaurus` | `list[dict]` | Synonym and antonym discrimination notes with per-exponent `grammar`, `concept`, `pos`, `homograph_num`, and `sense_indices`. |
| `collocations` | `dict[str, list]` | Collocation boxes grouped by bucket (`nouns`, `verbs`, `adjectives`, `phrases`), with per-item `gloss`, `sense_idx`, `sense_indices`, `pos`, and `homograph_num`. |
| `cross_collocations` | `list[dict]` | Collocations cross-referenced from other entries (`collocation`, `example`, `gloss`, `sense_idx`, `target_word`, `target_sense_num`, `target_sense_idx`). |
| `word_family` | `dict[str, list]` | Morphological family groupings (`noun`, `verb`, `adjective`, `adverb`). |
| `core_level` | `int` \| `null` | Longman Communication 3000 tier (`3`: Top 1-1000 `●●●`, `2`: Top 1001-2000 `●●○`, `1`: Top 2001-3000 `●○○`, `0`/`null`: unstarred 3000+). |
| `freq_tags` | `list[str]` | Oral & written frequency bands from Longman Corpus Network (`S1`..`S3`, `W1`..`W3`). |
| `is_awl` | `bool` | Coxhead Academic Word List (AWL) membership flag. |
| `phrasal_verbs` | `list[dict]` | Phrasal verbs catalogued under this verb entry (with unpacked `1a)`/`1b)` subsenses and `[SIGNPOST]` tags). |
| `phrases` | `list[dict]` | Fixed idioms and phrase patterns catalogued under this entry (`phrase`, `node_word`, `sense_idx`, `definition`, `examples`). |
| `entry_status` | `str` | Provenance status (`active`, `derived`, `repaired`). |

### 3.1 Sense Object Format (with Subsense Unpacking, Multi-POS Licensing, Direct Collocations & Construction Specs)
```json
{
  "definition": "to leave someone, especially someone you are responsible for",
  "pos": "verb",
  "licensed_poses": ["verb"],
  "signpost": "LEAVE SOMEBODY",
  "grammar": "[transitive]",
  "sensenum": "1a)",
  "register": "formal",
  "register_tags": ["formal"],
  "domain_tags": [],
  "attitude_tags": [],
  "syntax_codes": ["[T]"],
  "selectional_restrictions": {},
  "variety": "British English",
  "synonyms": ["desert", "forsake"],
  "antonyms": [],
  "examples": [
    "How could she abandon her own child?"
  ],
  "patterns": [
    "abandon somebody to something"
  ],
  "pattern_bundles": [
    {
      "pattern": "abandon somebody to something",
      "examples": ["They abandoned him to his fate."],
      "gram": "",
      "gloss": ""
    }
  ],
  "collocations": [],
  "cxn_specs": []
}
```

### 3.2 Subsense Structural Governance, Variant Consolidation & Payload Deduplication
1. **Subsense Hierarchy Flattening & Parent Inheritance (`1a`/`1b` Unpacking)**: Sub-senses (`subsense`, `1a`, `1b`, including multi-sense verb entries like `compromise`, `go on`, and `set`) are unpacked into first-class citizens in `senses[]`, deterministically inheriting `signpost`, `grammar` traits, `patterns`, and `pattern_bundles` from their parent sense elements while preserving sense-specific `patterns` and `examples`.
2. **Unnumbered Single-Sense Collocation Attachment**: For unnumbered single-sense entries (`pride`, `remorse`), sense-embedded collocation blocks are accurately attached to `senses[0].patterns` and `senses[0].pattern_bundles` without loss.
3. **British / American Variant Consolidation**: Cross-referenced regional spelling variants (`favour`/`favor`, `honour`/`honor`, `programme`/`program`) consolidate all 16+ senses and idiomatic units seamlessly across both spelling keys.
4. **Structured Pragmatic & Syntactic Metadata**: Stylistic registers (`register_tags`: `["spoken"]`, `["formal"]`, `["literary"]`), domain labels (`domain_tags`: `["medical"]`, `["law"]`), speaker attitude markers (`attitude_tags`: `["disapproving"]`, `["humorous"]`), and conditional subject restrictions (`selectional_restrictions`, e.g., `if a machine/system/plan...`) are extracted into structured queryable fields.
5. **Language Activator Multi-POS Deduplication**: Employs a strict `seen_la_concepts` uniqueness gate across multi-POS popup entries (e.g. `control`), completely preventing duplicated concept blocks (shrinking redundant concept clusters from 31 down to 17 unique blocks).
6. **Collocations Inter-Tier Deduplication**: Evaluates `(collocation, example, pos)` tuples across both lexical entry boxes (`source: entry`) and sense-embedded examples (`source: sense`), permanently eliminating duplicate collocation rows.

### 3.3 PedLex v2 New Entry & Sense Attributes and Their Runtime Applications
Built and verified via [`scripts/build_ldoce_db.py`](../scripts/build_ldoce_db.py) and [`scripts/upgrade_pedlex_db.py`](../scripts/upgrade_pedlex_db.py), PedLex v2 introduces seven structural attribute families that eliminate runtime heuristic guessing:

1. **Direct 0-Based `sense_idx` Pointers (`collocations`, `cross_collocations`, `phrases`, `ldoce_phrase_index`)**:
   - **Attribute Schema**: Every item in `collocations[bucket]`, `cross_collocations`, `phrases`, and `ldoce_phrase_index` carries an integer `sense_idx` (and `sense_indices: list[int]` when a collocation box spans multiple meanings such as `"Meanings 1 & 2"`), dereferenced offline from raw dictionary sense numbers (`(sense 3)` $\rightarrow$ `sense_idx = 2`).
   - **Runtime Application**:
     - [`PedlexDbMixin.lookup_ldoce_phrase_candidates`](../librarian/linguistics_core/pedlex_db.py) and [`ldoce_phrase_hits`](../librarian/linguistics_core/pedlex_db.py) directly resolve `senses[sense_idx]` in $O(1)$ without scanning all senses or guessing via string overlap.
     - [`CollocationsAndCardsMixin.get_vocab_card_enrichment`](../librarian/linguistics_core/collocations_and_cards.py) filters collocations by matching `item.sense_idx == locked_sense_idx` (or `locked_sense_idx in item.sense_indices`), guaranteeing sense-isolated collocation display on vocabulary cards.

2. **Inline Collocation `gloss` & `colloc_phrase` Index Tier (`peace of mind`)**:
   - **Attribute Schema**: Parenthetical glosses inside collocation boxes (`<span class="collgloss">`, e.g., `peace of mind (=a feeling of calm and not being worried)`) are extracted into `item["gloss"]` on `collocations`, `cross_collocations`, and `senses[i].collocations`, and indexed in `ldoce_phrase_index` under `tier = 'colloc_phrase'` (adding 4,274 attested collocation phrases).
   - **Runtime Application**:
     - [`WsdEngineMixin.expression_definition_evidence`](../librarian/linguistics_core/wsd_engine.py) and [`ldoce_phrase_hits`](../librarian/linguistics_core/pedlex_db.py) promote `item["gloss"]` directly as the authoritative idiom definition when a multi-word expression (such as `peace of mind`) is catalogued inside a collocation box rather than a standalone headword entry, while pairing it with the collocation's own `example` (`"Having insurance gives you peace of mind."`).

3. **Structured Cross-Entry `crossrefs` (`pros and cons`, Stub Sense Dereferencing)**:
   - **Attribute Schema**: Entry-level, tail-level, and sense-level `<span class="crossref">` elements are parsed into `entry["crossrefs"]`:
     ```json
     {
       "raw": "the pros and cons at pro1(3)",
       "phrase": "the pros and cons",
       "target_word": "pro",
       "target_homograph": 1,
       "target_sense_num": "3",
       "target_sense_idx": 2,
       "sense_idx": null
     }
     ```
     Furthermore, stub senses that consist solely of a cross-reference pointer have their `definition` and `examples` automatically populated from `target_word.senses[target_sense_idx]` (`resolved_from`, `crossref_target`).
   - **Runtime Application**:
     - When `expression_definition_evidence` or `ldoce_phrase_hits` looks up `pros and cons` (whose token `cons` lemmatizes to `con`), it follows `con.crossrefs` directly to `pro` (`sense_idx = 2`: *"the advantages and disadvantages of something"*, example *"We weighed up the pros and cons."*), resolving cross-referenced idioms with 100% accuracy.

4. **Multi-POS Entryhead `licensed_poses` (`half-price`, `all-out`, `first-hand`)**:
   - **Attribute Schema**: When an entry header declares multiple parts of speech (`<span class="pos">adjective, adverb</span>`), `homographs[h].all_poses` and every sense's `licensed_poses` record all licensed POS tags (`["adjective", "adverb"]`).
   - **Runtime Application**:
     - [`CefrAndMorphologyMixin.determine_contextual_pos`](../librarian/linguistics_core/cefr_and_morphology.py) and [`WsdEngineMixin._lock_sense`](../librarian/linguistics_core/wsd_engine.py) check `sense.get("licensed_poses")` during POS hard gating so multi-POS entries are never falsely blocked when used in their secondary declared POS.

5. **DOM Child-Span Leak Isolation (`variety` & `register` Cleanup)**:
   - **Attribute Schema**: During HTML ingestion, sense-level `variety` (`<span class="geo">`) and `register` (`<span class="registerlab">`) are extracted strictly from direct sense-header children (`recursive=False`), excluding nested `variants`, `lexvar`, `exa`, `collo`, and `grambox` spans.
   - **Runtime Application**: Prevents variant-specific labels (such as `"British English"` on the variant *trick-or-treating* inside `trick or treat`) from leaking onto the entire sense.

6. **Offline Derived-Word Sense Bridging (`gloss_source = "base_sense_bridge"`)**:
   - **Attribute Schema**: During `upgrade_pedlex_db.py`, all 4,949 `kind='derived'` rows (`-ly`, `-ness`, `-ity`, `-ment`, `-ation`) are pre-bridged with morphological definitions and headword-attested examples harvested from their `base_word` entry (`derived_forms`, `language_activator`, `thesaurus`, `collocations`, and `senses`).
   - **Runtime Application**: Works in tandem with runtime `_resolve_ldoce_kind` (Section 6) so derived words carry immediate non-empty definitions and examples in SQL queries and card enrichment.

### 3.4 Longman Communication 3000, LDV Defining Vocabulary, and Frequency Tiers

In second language acquisition (SLA) and lexicography, LDOCE establishes two foundational pillars embedded in `pedlex.db`:

#### 1. Longman Communication 3000 (`core_level` & `freq_tags`)
Extracted from the 330-million-word Longman Corpus Network and British National Corpus (BNC), the 3,000 most frequent words in spoken and written English account for over 86% of all natural communications. In PedLex, these words are indexed across two complementary attributes:
- **`core_level` (Three Tiers of Frequency)**:
  - `core_level: 3` (`●●●`): **Top 1 – 1,000** most frequent words in English (fundamental everyday baseline: `time`, `water`, `silent`, `control`, `simple`).
  - `core_level: 2` (`●●○`): **Top 1,001 – 2,000** high-frequency words (broad communicative baseline: `abandon`, `advocate`, `expertise`, `patient`).
  - `core_level: 1` (`●○○`): **Top 2,001 – 3,000** medium-frequency core words (threshold vocabulary: `nuance`, `dignity`, `spontaneous`).
  - `core_level: 0` / `null`: **3,000+ unstarred words** (low-frequency literary, academic, technical, or specialized terms: `clamorous`, `equestrian`, `sesquipedalian`).
- **`freq_tags` (Oral vs. Written Frequency Bands)**:
  - `S1`, `S2`, `S3`: Top 1,000 / 2,000 / 3,000 words in **Spoken English**.
  - `W1`, `W2`, `W3`: Top 1,000 / 2,000 / 3,000 words in **Written English**.
  - For example, `think` has `['S1', 'W1']` (top 1,000 in both modes), while `silent` has `['W3']` (top 3,000 in writing).
- **`is_awl` (Academic Word List)**:
  - Boolean flag indicating whether the headword belongs to the 570 word families of Averil Coxhead's Academic Word List (AWL), essential for academic prose and higher-tier SLA assessment (e.g. `expertise`, `abandon`, `advocate`).

#### 2. Longman Defining Vocabulary (LDV, 朗文 2000 核心释义词表)
All 230,000+ definitions in LDOCE are authored strictly using a controlled vocabulary of ~2,000 core words. This eliminates circular or obscure definitions ("explaining unknown words with even more obscure words"). In `pedlex.db`, this defining vocabulary aligns with `core_level >= 2` and forms the grounding lexicon for candidate comprehension and SLA accessibility checks.

---

## 4. Definition-Locked Word Sense Disambiguation (WSD) Engine

### 4.1 Multi-Feature Weighted Gating & Scoring (`LinguisticEngine._lock_sense`)
When extracting vocabulary from source passages, `_lock_sense` grounds each headword to its authentic pedagogical sense at 0 token cost (<0.5ms) for ~71% monosemous/unambiguous cases, escalating to 1-token Local LLM arbitration (`disambiguate_via_llm`) for the remaining ~29% polysemous cases:

1. **POS & Homograph Hard Gate**: Filters candidate senses to match the target part of speech and resolves cross-homograph entries (`word_1`..`word_6`).
2. **Syntactic Slot & `<gram>` Alignment**: Checks positional adjective constraints (`[only before noun]` vs. `[not before noun]`), noun countability (`[uncountable]`/`[singular]`), and verb transitivity (`[intransitive]` vs. `[transitive]`) against the spaCy dependency parse of the quoted sentence.
3. **Formulaic Locution & Register Gating**: Detects and enforces conversational/spoken locution markers (`[spoken]`, `[greeting]`, etc.). If the target context is an isolated utterance or greeting (e.g., *"Hello, stranger!"*), formulaic senses take precedence; otherwise, formulaic senses are strictly excluded in expository/academic prose.
4. **Pattern & Syntactic Slot Intersection (+3.0 pts)**: Lemmatizes context sentences and checks for exact matches against PedLex `patterns` (e.g. `interest in`, `refrain from`, `abandon sb to sth`).
5. **Collocation Box Intersection (+2.5 pts)**: Searches `collocations` and `cross_collocations` for lexical overlap with passage context tokens.
6. **Contextual Lemmatized Overlap (+1.0 pt per content word)**: Compares open-class passage lemmas with definition content words and authentic example sentences, applying stopword and quoted dialogue filtering.
7. **Signpost & Frequency Hierarchy (+0.5 pt)**: Respects PedLex canonical sense ordering when context features are evenly matched.

### 4.2 Collocation Example WSD Alignment Architecture (搭配框例句级词义消歧对齐与置信度门禁)

在 LDOCE 6 编纂体系中，`collocations`（搭配框）作为词条级别的通栏大板块（Entry-level Box）设计，未对所有条目人工标定 `sense_idx`。这导致高频多义词（如 `conviction` 的“坚定信念” vs “法院定罪”；`appeal` 的“紧急呼吁” vs “上诉” vs “吸引力”；`interest` 的“好奇兴趣” vs “金融利息”）在直接提取搭配时面临严重的**跨义项污染（Sense Drift）**。

Lexis Wiki 建立了**基于搭配例句的词义消歧对齐体系（Collocation Example WSD Alignment）**，将每个搭配附带的原版例句转化为上下文，实现高精度的离线义项锁定。

#### 1. 为什么例句 WSD 准确率远超常规 NLP？
与网络脏数据或开放域 WSD（准确率通常仅 70%~80%）不同，朗文搭配例句具有三大决定性先验优势：
* **封闭单选候选池（Bounded Candidate Pool, $K \le 4$）**：消歧严格限制在宿主词条自身已有的少数几个义项之间，无外部发散；
* **强诊断性语境（Hyper-Diagnostic Context）**：朗文例句是由专业词典学家为凸显该特定搭配而专门甄选的经典语境（如 `criminal conviction` 必伴随 `theft/trial`；`deep conviction` 必伴随 `marriage/faith`）；
* **句法型式指纹级咬合（Syntactic Fingerprint Locking）**：义项自带的 `patterns`（如 `appeal for`, `appeal to sb to do`）与搭配例句中的局域介词和非谓语结构具备 100% 字节级一致性。

#### 2. 两阶段消歧流水线与金集验证协议

```mermaid
flowchart TD
    RawColloc["搭配条目 (Collocation Item)\n[collocation + authentic example]"] --> Stage1{"Stage 1: 符号句法与领域门禁\n(<0.1ms, 0 Token)"}
    
    Stage1 -->|"介词管辖/型式/强领域词锁定"| Lock1["✅ 确定性锁定 Sense\n(align_source = wsd_syntactic)"]
    Stage1 -->|"句法同构/边界相近"| Stage2["Stage 2: 1-Token 本地 LLM 仲裁\n(基于 Definition + Signpost 单选)"]
    
    Stage2 -->|"置信度 Margin ≥ 校准阈值"| Lock2["✅ 语义仲裁锁定 Sense\n(align_source = wsd_llm)"]
    Stage2 -->|"置信度 Margin < 校准阈值"| Drop["🚫 标记 uncertain_ambiguous\n(存疑舍弃，永不出题)"]
    
    Lock1 --> DB[("pedlex.db -> ldoce.data_json\n(就地回写 sense_idx / sense_indices)")]
    Lock2 --> DB
```

| 流水线阶段 | 判定依据与机制 | 验证协议与质量门禁目标 |
| :--- | :--- | :--- |
| **Stage 1: 符号句法与领域门禁** | 介词强管辖（`appeal for` vs `on appeal`）、补足语型式（`+ that`、`to do`）、强领域触发词 | 由 200 条分层抽样人工标注金集标定召回率与精确度 |
| **Stage 2: 1-Token 本地 LLM 仲裁** | 构造闭环单选题：输入例句与候选义项释义，LLM 输出单一选项字母（`A`/`B`/`C`） | 在 200 条金集上校准 Margin 阈值，目标采纳精准度 $\ge 99\%$ |

#### 3. “宁缺毋滥”出题门禁规范（High-Precision Gating Invariant）
出题引擎遵循 SLA 测评的最高精度铁律：
* 一个目标词往往拥有 15~30 个搭配，出题仅需 1~2 个最强搭配；
* 任何两阶段评估置信度 Margin 低于金集校准阈值的搭配，强制赋予 `align_status = "uncertain_ambiguous"`；
* 试卷与练习题干合成层（`quiz_vocab.py` / `quiz_skeleton_builder.py`）**物理隔离所有 `uncertain_ambiguous` 搭配**，只消费已通过验证的黄金搭配，彻底杜绝试卷上的义项漂移事故。

#### 4. 单一真理源就地回写规范 (`ldoce.data_json`)
为避免平行表导致的双写分裂（Split-Brain），预编译成果直接**就地回写**至 `ldoce.data_json` 中每条 `collocations[bucket][i]` 与 `cross_collocations[i]` 对象（不另建 `pedlex_collocation_alignment` 平行表），现有代码读取链路无需改造即可直接受益：
```json
{
  "collocation": "deep/strong conviction",
  "example": "The Dotens have a deep conviction that marriage is...",
  "sense_idx": 0,
  "sense_indices": [0],
  "align_source": "wsd_syntactic",
  "align_status": "verified",
  "syntax_role": "active_verb"
}
```
- **动词搭配句法角色标签 (`syntax_role`, 2026-12-07)**: 针对 LDOCE 语料库搭配（`source == "corpus"`）将 `-ed`/`-ing` 形容词混入动词词条的问题（如心理使役动词 `fascinate` 中混入 `becomes fascinated by`、`seemed fascinated with his children`），通过离线 `spaCy` 依存树分类脚本（`scripts/enrich_pedlex_colloc_syntax_role.py`）无损标注 `active_verb`（含主动完成时 `has fascinated him`）/ `passive_vbn` / `ed_adj` / `ing_adj` / `other_pos`。运行时 `collocation_extractor.py` 与 `quiz_patterns.py` 以 `0ms` 过滤 `ed_adj`/`ing_adj`/`other_pos`（及语料库 `passive_vbn` 搭配）。
- **独立 OALD 10 `-ed` 形容词补充表 (`pedlex_oald_ed_adj`, 2026-12-07)**: 通过 `scripts/enrich_pedlex_oald_ed_adj.py` 从 OALD 10 提取 **206** 个在 LDOCE 中缺失独立形容词词条的 `-ed` 形容词（如 `impressed`、`absorbed`、`associated`、`attached`、`bathed`），存入只读表 `pedlex_oald_ed_adj (word, definition, grammar, examples_json)`；绝不覆写 `ldoce` 原义项。运行时由 `quiz_patterns.get_oald_ed_adj_entry()` 与 `contextual_pos.resolve_item_pos()` 以 `0ms` 读取。
- **对比翻译错误陷阱离线清洗与反向索引 (`pedlex_error_traps`, 2026-12-07)**: 通过 `scripts/clean_pedlex_error_traps.py` 为 `pedlex_error_traps` 新增 `diff_pair`（词级最小对差异，如 `are fascinating -> fascinate`）与 `translation_ready`（0/1），过滤 `a↔an` 冠词琐碎错、`?` 疑问碎片与 `bad==good` 损坏项，并将 *Longman Dictionary of Common Errors* 中按错词建索引的条目（如 `abandon` 下的 `was abandoned -> was abolished`）反向索引至正确目标词头（`abolish`，`confused_with:abandon`），共产出 3,228 条 `translation_ready=1` 黄金陷阱。

---

## 5. Authentic Multi-Word Phrase Distractor Generation

[`LinguisticEngine.generate_phrase_distractors`](../librarian/linguistics.py) harnesses `ldoce_phrase_index` to synthesize strictly symmetric, authentic distractors across 4 structural families:

1. **Tail-Sharing Head Noun / Preposition Cluster**:
   - Matches candidate phrases sharing the same terminal preposition or head noun.
   - Example: `peace of mind` $\rightarrow$ `['cast of mind', 'frame of mind', 'state of mind']`
   - Example: `keep in touch with` $\rightarrow$ `['be in touch with', 'get in touch with', 'stay in touch with']`
2. **Light-Verb & Construct Prefix Match**:
   - Matches light-verb constructions with identical verb heads and grammatical frame.
   - Example: `have a try` $\rightarrow$ `['give a try', 'have a ball', 'have a bash']`
3. **Binomial Coordinate Match**:
   - Matches irreversible binomials and coordinated pairs (`A and B`).
   - Example: `pros and cons` $\rightarrow$ `['bits and pieces', 'back and forth', 'give and take']`
4. **2-Word Phrasal Verbs**:
   - Generates dual contrast pools: particle contrasts (e.g. `take off` vs `take in`, `take out`) and core verb contrasts (e.g. `take off` vs `set off`, `call off`). All candidates are strictly validated against `ldoce_phrase_index` existence.

---

## 6. Derived-Word Completion & Alias Resolution Architecture (`派生词补全架构`)

In raw learner dictionaries, **5,678 run-on derived words** (such as `-ly` adverbs, `-ness`/`-ity` state nouns, `-ization`/`-ation`/`-ment` process nominalizations, and `-ing` participial adjectives/nouns) are stored with `kind='derived'` and `base_word` pointing to their root lemma, without standalone definitions or sense hierarchies (or carrying only a circular `gloss_source='wordnet'` stub such as `"in an intensive manner"`, `"the condition of being urbanized"`, or `"the act of celebrating"`). Additionally, **2,846 rows** have `kind='alias'` (orthographic/regional variants or multi-hop redirects such as `strip mining` $\rightarrow$ `strip mine` $\rightarrow$ `strip-mine`).

[`PedlexDbMixin._resolve_ldoce_kind`](../librarian/linguistics_core/pedlex_db.py) and [`WsdEngineMixin.format_ldoce_definition`](../librarian/linguistics_core/wsd_engine.py) deterministically upgrade all `alias` and `derived` rows at runtime (<0.2ms, cached in `_ldoce_cache`) into first-class, multi-sense dictionary entries.

### 6.1 Recursive Alias Resolution (`kind == 'alias'`)
1. **Multi-Hop Cycle-Safe Traversal**:
   - Follows `base_word` pointers up to 5 hops (`seen_aliases` guard) until reaching the canonical `article` or `derived` row (or resolving via `get_ldoce_entry(current_base)` for hyphenated/spaced variants).
2. **Identity & Orthographic Preservation**:
   - Copies all lexicographical assets from the resolved target while preserving the alias's surface `word`, `alias_of`, and `entry_status = "active"`.

### 6.2 Six-Stage Derived-Word Completion Pipeline (`kind == 'derived'`)
When `get_ldoce_entry(word)` encounters `kind == 'derived'`, `_resolve_ldoce_kind` executes a 6-stage enrichment pipeline against `base_data`:

```text
[Raw 'derived' Row (word, pos, base_word, runon_gram)]
          │
          ▼
1. Base-Word Pattern Leak Stripping (剥离词根句式尾巴)
          │
          ▼
2. Language Activator & Thesaurus Exponent Harvesting (同义辨析精确义项收割)
          │
          ▼
3. Circular/Flat WordNet Gloss Upgrading (format_ldoce_definition 脱离循环释义)
          │
          ▼
4. Morphological Rule Synthesis (_synthesize_single_derived_def 构词法释义合成)
          │
          ▼
5. Polysemous Base Sense Projection & Participial-Adjective Base Guard (多义词根义项投影与过去分词基词隔离)
          │
          ▼
6. Cross-POS Asset Borrowing Guard & 5-Tier Authentic Example Harvesting (跨词性隔离与真实例句五层收割)
```

#### Stage 1: Base-Word Pattern Leak Stripping
- Raw dictionary run-ons occasionally leak a trailing syntactic pattern from the parent verb onto the derived adjective/noun definition (e.g., `agonizing` having trailing `"agonize over/about"` appended to its gloss).
- `_resolve_ldoce_kind` compares the tail of `senses[0].definition` against `base_data.senses[].patterns` and strips any leaked base-word pattern prefix/suffix cleanly.

#### Stage 2: Language Activator & Thesaurus Exponent Harvesting (`gloss_source = "ldoce_activator"`)
- Before falling back to rule-based synthesis, `_resolve_ldoce_kind` scans `base_data.language_activator` and `base_data.thesaurus` for an exponent whose headword matches `word`.
- If an exact exponent match is found with a pedagogical definition and examples, it is promoted directly to `senses[0]` with `gloss_source = "ldoce_activator"`.

#### Stage 3: Circular & Cross-POS Stub Upgrading (`format_ldoce_definition` $\rightarrow$ `gloss_source = "ldoce_upgraded"`)
- Detects circular/tautological stub definitions (`is_circular_or_flat`), including:
  - Manner adverb tautologies: `"in a [base] manner/way"` (`intensively` $\rightarrow$ `"in an intensive manner"`).
  - Nominalization tautologies: `"the act/process/state/condition/quality of being [base]"` (`urbanization` $\rightarrow$ `"the condition of being urbanized"`, `celebration` $\rightarrow$ `"the act of celebrating"`).
  - Cross-POS leaked definitions: adjective conditional definitions (`"if you are filled with..."`) leaked onto derived nouns (`wonderment`).
- [`format_ldoce_definition`](../librarian/linguistics_core/wsd_engine.py) upgrades known circular stubs via curated pedagogical definitions (`circular_upgrades`) or delegates to Stage 4 morphological synthesis.

#### Stage 4: Morphological Definition Synthesis (`_synthesize_single_derived_def`, `gloss_source = "derivational"`)
When a derived entry has no sense or its stub was cleared in Stage 3, `_synthesize_single_derived_def(base_def, base_pos)` synthesizes a natural, non-circular definition from the base sense:
- **Adverbs (`-ly`)**:
  - From verbs (`base_pos == 'verb'`): transforms `"to V ..."` into `"in a way that [verb+3sg] ..."` (e.g., `"in a way that shows or expresses..."`).
  - From adjectives: transforms into `"in a [adj] way; [base_def]"`.
- **State/Quality Nouns (`-ness`, `-ity`, `-cy`, `-ance`, `-ence`)**:
  - Transforms adjective base definitions into `"the quality or state of being [base_word]: [base_def]"`.
- **Process/Action Nominalizations (`-ization`, `-ation`, `-tion`, `-sion`, `-ment`)**:
  - Strips participial prefixes (`"made or caused to be ..."`) and converts `"to make/become X"` into `"the act or process of making/becoming X"`.
  - If the base definition starts with `"if you V something, ..."`, rewrites it into `"the act or process of [V-ing] ...; when someone or something..."`.
- **Verbal Nouns (`-ing`, `-ings`)**:
  - Synthesizes `"the act or practice of [V-ing] ..."` from the parent verb definition.

#### Stage 5: Polysemous Base Sense Projection (`_project_base_senses`) & Participial-Adjective Base Guard
- **Multi-Sense Projection for Polysemous Roots**:
  - Many derived words inherit polysemy from their root (e.g., `celebration` from `celebrate`; `intensively` from `intensive`; ` attachment` from `attach`).
  - `_project_base_senses` projects up to 4 distinct base senses into derived senses (carrying over `signpost` and base `examples` for WSD context scoring while keeping `pattern_bundles` empty unless attested for the derived form), enabling `_lock_sense` and Stage 2 LLM arbitration to disambiguate polysemous derived words accurately.
- **Participial-Adjective Base Guard (`is_participial_adj_base`)**:
  - Some process nouns (e.g., `urbanization`, `modernization`, `industrialization`) point to an `-ed`/`-ized` participial adjective (`urbanized`) as their `base_word` in raw LDOCE.
  - When `senses[0]` already holds an upgraded dynamic process definition (e.g., `urbanization` = *"the process by which towns and cities grow bigger and more and more people go to live in them"*), `is_participial_adj_base` **blocks** projecting secondary static state senses from `urbanized` (*"having a lot of houses, factories..."*), preventing static adjective senses from overwriting dynamic process nouns.

#### Stage 6: Cross-POS Asset Borrowing Guard (`same_pos_family` & `_attests_derived`) & 5-Tier Authentic Example Harvesting (`own_exs`)
1. **Cross-POS Asset Isolation across All 5,678 Derived Entries (`same_pos_family` & `_attests_derived`)**:
   - Derived words normally differ in POS from their root (`verb` $\rightarrow$ `noun`, `adjective` $\rightarrow$ `adverb`, `participial adjective` $\rightarrow$ `verb`).
   - `_resolve_ldoce_kind` enforces `same_pos_family = (d_pos == b_pos_top or d_pos[:3] == b_pos_top[:3])`: `thesaurus`, `collocations`, `cross_collocations`, `grammar_boxes`, and sense-level `patterns` / `syntactic_patterns` / `pattern_bundles` / `units` are NEVER blindly copied across different POS families.
   - A base asset is inherited only if it passes `_attests_derived(t_str)`, which masks out `base_word` before checking `text_contains_form(s, req_low)` (preventing verbs like `petrify` derived from `petrified` from inheriting participial-adjective patterns like `petrified of`). Verified with **0 cross-POS leaks across all 5,678 `derived` rows**.
   - `runon_gram` (e.g., `[uncountable]`, `[only before noun]`) is promoted to `entryhead_gram` on the derived entry and injected into `senses[0].grammar`.
2. **Multi-POS Homograph Isolation (`work`, `control`, `study`, `record`)**:
   - When an explicit `pos` is passed to `get_ldoce_preps`, `get_ldoce_grammar_alert`, `get_rich_collocations`, or `get_vocab_card_enrichment`, cross-POS collocations, `Grammar Boxes`, and `Thesaurus` peers are strictly filtered out (e.g., noun `work` never inherits verb grammar boxes *"He works in Manhattan"*, verb `control` never inherits noun collocations `control over`/`self-control`/`control group`, and noun `study` never inherits verb collocations `study law`/`study to be a doctor`).
3. **5-Tier Headword-Bearing Example Harvesting (`own_exs`)**:
   - A derived entry **never** uses a base-word example as its display example unless the sentence physically contains the inflected or base form of the derived headword (`_attests_derived`).
   - `_resolve_ldoce_kind` harvests `own_exs` across 5 tiers of `base_data`:
     1. `base_data.language_activator[].exponents`
     2. `base_data.thesaurus[].exponents`
     3. `base_data.collocations`
     4. `base_data.senses[].pattern_bundles` & `base_data.senses[].examples`
     5. `base_data.corpus_examples`
   - If the entry still lacks an example after harvesting, [`ensure_distinct_example`](../librarian/linguistics_core/wsd_engine.py) queries `search_corpus_examples(word)` across all entries and WordNet (`oewn:2025+`). If 0 authentic examples exist, the candidate is cleanly dropped at Gate 2 (`[DROP_INCOMPLETE_LEXICON]`).

---

## 7. Common Retrieval & Lookup Methods (`常用检索方法与接口速查`)

All dictionary and phrase retrieval methods live in [`PedlexDbMixin`](../librarian/linguistics_core/pedlex_db.py) and [`WsdEngineMixin`](../librarian/linguistics_core/wsd_engine.py), exposed as classmethods on [`LinguisticEngine`](../librarian/linguistics.py).

### 7.1 Primary Entry & Compound Lookup (`pedlex_db.py`)

| Method Signature | Return Type | Purpose & Mechanics |
| :--- | :--- | :--- |
| `get_pedlex_entry(word)` / `get_ldoce_entry(word)` | `dict` | **Primary entry resolver** (cached in `_ldoce_cache`). Normalizes `word`, merges numbered homographs (`word_1`..`word_6`) into unified `senses`/`phrasal_verbs`/`phrases`/`grammar_boxes`/`collocations`/`thesaurus`/`language_activator`, runs `_resolve_ldoce_kind` for `alias`/`derived` rows, resolves closed/open compounds via `_ldoce_compound_index` (`potluck` $\rightarrow$ `pot luck`), and synthesizes hyphenated compounds via `_resolve_hyphenated_compound_entry`. |
| `is_exact_pedlex_headword(word)` | `bool` | Returns `True` only if `word` (or its punctuation-normalized key) exists as an exact headword in `pedlex.db`, rather than matching via suffix-stripping fallback in `_headword_candidates`. |
| `_resolve_hyphenated_compound_entry(word)` | `dict` | Two-tier resolver for hyphenated compounds (`in-person`, `energy-saving`): **Tier 1** promotes attested open phrases (`in person`) under the right/left constituent; **Tier 2** matches productive right-hand combining forms (`-saving`, `-based`, `-free`, `-friendly`, `-oriented`, `-driven`). |
| `get_word_gram_profile(word, pos="", sense=None)` | `dict` | Aggregates entry-level (`entryhead_gram`, `runon_gram`), sense-level (`sense.grammar`), and `grammar_boxes` syntactic constraints into boolean flags (`only_before_noun`, `not_before_noun`, `uncountable`, `plural`, `singular`, `intransitive`, `transitive`, `forbidden_frames`). |
| `evaluate_syntactic_slot_clash(cand, target_gram_profile, ...)` | `Optional[str]` | Verifies whether a candidate distractor violates the grammatical slot of the target blank (`[only before noun]` in predicative slot, `[not before noun]` in attributive slot, `[uncountable]` after `a/an` or pluralized, etc.). |

### 7.2 Sense Locking, WSD & Definition/Example Retrieval (`wsd_engine.py` & `pedlex_db.py`)

| Method Signature | Return Type | Purpose & Mechanics |
| :--- | :--- | :--- |
| `_lock_sense(entry, definition="", quote="", target_pos="", return_confidence=False, return_scores=False, discourse_context="")` | `Optional[dict]` (or tuple) | **Stage 1 Symbolic Sense Scorer**. Applies POS hard gates (including coordinated subject recovery when ambiguous noun/verb tokens appear in `If NP and NP <verb>`), homograph resolution, `<gram>` slot constraints, spoken/technical/pejorative register gates, **Universal Conditional-Subject Ontology Gate** (parsing `if a <Subject-Class> <verb>s` metalanguage against passage subject WordNet supersenses), CQL typed slot pattern matching, 2nd-order collocate + `±1` sentence `discourse_context` domain scoring, and `ldoce_sense_cue_index` weights. |
| `build_top_k_vocab_candidates(word, pos, quote, discourse_context="", k=4)` | `list[dict]` | Builds the Top-$K$ ($K \le 4$) symbolic sense pool from `_lock_sense(..., return_scores=True)` with `sense_idx`, `pos`, `signpost`, `gram`, `definition`, `patterns`, `examples`, and `symbolic_score`. Includes **Cross-Lexicon Pool Fusion**: when a sole PedLex sense is pragmatically restricted (`[disapproving]`, `[spoken]`, `[informal]`, `[humorous]`, `[old-fashioned]`) or has a narrow physical condition (`if a piece of ...`), merges attested WordNet (`oewn:2025+`) synsets with examples into the pool so Stage 2 can arbitrate. |
| `disambiguate_via_llm(item_name, sentence, candidates, discourse_context="")` | `dict` | **Stage 2 1-Token Local LLM Arbitrator (Zero-Fallback Contract)**. Formats Top-$K$ candidates — explicitly surfacing `[SIGNPOST]` (e.g., `[FAIL]` vs. `[STRUCTURE]`), `<gram>` slot constraints, and attitude/register tags (`[disapproving]`, `[technical]`, `[spoken]`) — alongside `Target Sentence` and `Surrounding Context` into a multiple-choice prompt (`A`/`B`/`C`/`D`), resolved in 1 token (`temperature=0.0`, cached in `_wsd_llm_cache`, logged to `logs/<ts>_wsd_arbitration_<unit>.log`). Enforces a strict **Zero-Fallback Invariant**: if the local LLM service is unreachable or returns an unparseable token after retry, raises `WSDArbitrationError` instead of silently falling back to `candidates[0]`. |
| `get_ldoce_definition_and_example(word, target_pos="", context_sentence="", require_sense_confidence=False)` | `tuple[str, str]` | High-level helper that auto-binds `target_pos` via `determine_contextual_pos`, locks the sense via `_lock_sense`, resolves British/American cross-references (`program` $\rightarrow$ `programme`), upgrades circular derived definitions via `format_ldoce_definition`, and returns `(definition, example)`. |
| `expression_definition_evidence(phrase, expr_type="expression", context_sentence="", enable_llm_disambiguation=True)` | `dict` | **Multi-word expression WSD resolver**. Cascades across `ldoce_entry` $\rightarrow$ `phrasal_verb_block` $\rightarrow$ `sense_pattern` / `phrase_row` / `colloc_phrase` (using direct `sense_idx` pointers, collocation `gloss` definitions, `_unit_owning_sense`, & `_quote_overridden_unit_sense`) $\rightarrow$ `crossrefs` (cross-entry idiom pointers) $\rightarrow$ `wordnet`, returning `{definition, example, source, locked_sense}`. |
| `ensure_distinct_example(word, category, quote, current_example="", pos="", definition="", locked_sense=None)` | `str` | **Gate 2 Authentic Example Resolver**. Guarantees an authentic example distinct from `quote` and physically containing `word` (never stealing across senses for polysemous words). |
| `search_corpus_examples(query, category="word", limit=3)` | `list[str]` | Searches `pedlex.db` for authentic examples containing any morphological inflection of `query`: checks own entry first (`senses`, `corpus_examples`, `collocations`), then queries `ldoce_phrase_index` and `ldoce_sense_cue_index` to locate cross-entry examples in <2ms. |

### 7.3 Multi-Word Phrase Index & Typed Slot Pattern Matching (`pedlex_db.py`)

At startup (or first phrase query), `_ensure_in_memory_phrase_index()` loads all rows of `ldoce_phrase_index` into 4 in-memory O(1) lookup structures in ~170ms:
- `_phrase_by_key_cache`: `phrase_key -> list[(host_word, sense_idx, tier, raw_phrase)]`
- `_phrase_by_raw_cache`: `raw_phrase.lower() -> list[(host_word, sense_idx, tier, raw_phrase)]`
- `_PHRASE_INDEX_CACHE`: 26,538 normalized phrase records with pre-tokenized `words`, `first`, `last`, `n`, `tier`, and `pos` for fast structural distractor mining.
- `_PHRASE_SYNONYMS_CACHE`: `(host_word, sense_idx) -> set[norm_phrase]` for sense-sharing phrase synonym detection.

| Method Signature | Return Type | Purpose & Mechanics |
| :--- | :--- | :--- |
| `lookup_ldoce_phrase_candidates(phrase, headword="")` | `list[dict]` | **3-Track Multi-Candidate Phrase Lookup**: **Track 1** matches exact literal `phrase_key`/`raw_phrase` (including `colloc_phrase` rows and `get / feel / be` slash-alternation expansion); **Track 2** strips variable slots (`somebody`, `something`, `one's`) via `_unit_tokens` and checks token-subset containment; **Track 3** lemmatizes the leading verb (`took place` $\rightarrow$ `take place`) and re-queries Tracks 1–2. Returns all matching `{host_word, sense_idx, tier, raw_phrase}` rows without `LIMIT 1` truncation. |
| `lookup_ldoce_phrase(phrase, headword="")` | `Optional[dict]` | Convenience wrapper returning the top-ranked candidate from `lookup_ldoce_phrase_candidates`. |
| `ldoce_phrase_hits(phrase, headword="")` | `list[dict]` | Returns all attested dictionary sub-records (`phrasal_verb`, `phrase`, `sense_pattern`, `collocation` with `gloss` and `sense_idx`, and cross-entry `crossrefs`) matching `phrase` under `headword` or its phrase-index host entry. |
| `ldoce_phrase_evidence(phrase, headword="")` | `Optional[dict]` | Returns the highest-priority attested evidence record (`source`, `matched_unit`, `definition`, `examples`, `sense`) for `phrase`. |
| `is_attested_phrase(phrase, headword="")` | `bool` | Fast boolean check verifying whether a multi-word unit is attested in `pedlex.db`. |
| `ldoce_phrase_object_fit(phrase, obj, headword="")` | `int` | Scores (`0`, `1`, `2`) how well a direct/prepositional object `obj` fits the attested examples and collocations of `phrase`. |
| `compile_typed_slot_pattern(pattern, headword="")` | `list[tuple]` | Compiles raw dictionary patterns (`(doing) something`, `somebody to do something`, `in a ... way/fashion`) into a sequence of typed token matchers (`LIT`, `OPT_LIT`, `INF_TO`, `VBG`, `OPT_VBG`, `PRON_REFL`, `NP_SLOT`, `INFIX_MOD`, `CLAUSE_WH`). |
| `match_typed_slot_pattern(pattern, quote, doc=None, headword="")` | `int` | Matches a compiled pattern against a sentence (`doc`), enforcing clause/punctuation barriers (`_slot_Crosses_barrier`) and returning a syntactic specificity score (`45`–`95`, or `0` on mismatch). |

### 7.4 Valency, Sense Cue Index, Construction Index, Error Traps & Card Enrichment (`pedlex_db.py` & `collocations_and_cards.py`)

| Method Signature | Return Type | Purpose & Mechanics |
| :--- | :--- | :--- |
| `get_ldoce_preps(word, pos=None)` | `set[str]` | Extracts all bound prepositions attested in `patterns` and `collocations` for `word` (e.g., `{'in', 'to', 'with'}`), enforcing strict POS isolation on multi-POS homographs. |
| `get_ldoce_phrasal_verbs(word)` | `set[str]` | Returns all attested phrasal verbs (`verb + particle`) under `word`. |
| `get_sense_cue_scores(word, context_tokens)` | `dict[int, float]` | Queries `ldoce_sense_cue_index` for `context_tokens` (after filtering `_get_pedlex_stop_cues` super-degree nodes appearing in >500 entries) and returns `{sense_idx: cumulative_weight}`. |
| `get_ldoce_grammar_alert(word, quote="", sense_index=None, pos=None)` | `Optional[dict]` | Extracts sense- and POS-compatible `Grammar Boxes` (`Don't say: ✗ ...`, `comparison_peers`, `syntactic_constraints`, `sense_indices`) for vocabulary cards and translation quiz error injection. |
| `get_ldoce_thesaurus(word)` | `list[dict]` | Legacy LDOCE `thesaurus` / `language_activator` are retired (0 rows in PedLex v3); synonym discrimination is now served by OALD `synonym_groups`. |
| `get_oxford_thesaurus_entries(word)` | `list[dict]` | Queries `oxford_thesaurus` (Oxford Synonyms 2nd) in `pedlex.db` with sense-scoped lookup via `group_headword` (cached in `_oxford_thesaurus_cache` / `_oxford_thesaurus_rows_cache`), returning per-sense `definition`, `synonyms`, and `opposites`. |
| `get_pedlex_and_oxford_synonyms_antonyms(word, pos="", definition="", quote="")` | `tuple[list[str], list[str]]` | Combines sense-locked synonyms and antonyms from both `ldoce` and `oxford_thesaurus`, including 1-hop reciprocal antonym discovery (`synonym -> antonym`). |
| `get_word_cxn_specs(word, sense_idx=None)` | `list[dict]` | Queries `pedlex_cxn_index` (and entry/sense `cxn_specs`) for constructional specs (`family_id`, `subcat_group`, `canonical_pattern`, `canonical_blank`, `cloze_frame`, `contrast_groups`, `ban_groups`). |
| `query_cxn_contrast_distractors(contrast_groups, ban_groups=None, pos=None, exclude_words=None, limit=12)` | `list[str]` | Executes a <0.2ms set-difference SQL query (`contrast_groups \ ban_groups`) on `pedlex_cxn_index` ordered by `zipf_score DESC`. |
| `get_word_error_traps(word, pos=None)` | `list[dict]` | Retrieves pre-mined minimal-pair learner errors from `pedlex_error_traps` (supplemented by `<gram>`, valency, and L1 negative-transfer rules) for `translation_quiz` and `vocabulary_quiz`. |
| `get_vocab_card_enrichment(word, pos, definition, quote="")` | `dict` | Zero-token Markdown vocabulary card enrichment returning `{pattern_note, grammar_usage, grammar_tag, collocations, thesaurus_note}` with strict `sense_idx` / `pos` isolation (`collocations` filtered by `sense_idx`, `thesaurus` boxes filtered by `sense_indices` and `pos`, `grammar_boxes` filtered by `sense_indices` and `homograph_num`). |

### 7.5 Direct CLI & Python Inspection Recipes (`命令行快速检视方法`)

When debugging dictionary entries, derived words, construction specs, or error traps from the terminal, use `LinguisticEngine` directly via `python -c`:

```powershell
# 1. Inspect a kind-resolved entry (including 'derived' or 'alias' completion)
python -c "from librarian.linguistics import LinguisticEngine as LE; import json; e = LE.get_pedlex_entry('urbanization'); print(json.dumps({'kind': e.get('kind'), 'base_word': e.get('base_word'), 'senses': e.get('senses')[:2]}, indent=2, ensure_ascii=False))"

# 2. Test Two-Stage Neuro-Symbolic WSD (Stage 1 Symbolic + Stage 2 1-Token LLM)
python -c "from librarian.linguistics import LinguisticEngine as LE; cands = LE.build_top_k_vocab_candidates('commercialize', 'verb', 'These hubs help innovators design, produce, and commercialize new technologies.'); print([(c['sense_idx'], c['symbolic_score'], c['definition']) for c in cands])"

# 3. Query construction specs and reverse subcategorization distractors in pedlex_cxn_index
python -c "from librarian.linguistics import LinguisticEngine as LE; specs = LE.get_word_cxn_specs('avoid'); print(specs[0]); print(LE.query_cxn_contrast_distractors(specs[0]['contrast_groups'], specs[0]['ban_groups'], pos='verb'))"

# 4. Query minimal-pair learner error traps in pedlex_error_traps
python -c "from librarian.linguistics import LinguisticEngine as LE; print(LE.get_word_error_traps('avoid', pos='verb')[:2])"
```

---

## 8. Implemented Architecture: Two-Tier Construction Tagging (`pedlex_cxn_index`) & Minimal-Pair Error Traps (`pedlex_error_traps`)

To power the **Deterministic Assessment Machine** across all **Eight Lexico-Syntactic Construction Families** and **Minimal-Pair Translation Quizzes** without accumulating brittle regex or hardcoded word lists in Python, `pedlex.db` provides two pre-compiled relational indexes: `pedlex_cxn_index` (2,635 rows) and `pedlex_error_traps` (16,759 rows).

### 8.1 Two-Tier Construction Tagging Granularity (`Entry` vs. `Sense -> Pattern Bundle`)

Because English lexical items range from monosemous fixed idioms to highly polysemous single words, construction triggers are attached at two distinct granularities:

1. **Tier 1 — Multi-Word Phrases & Fixed Constructions (Entry / Phrase-Key Level Trigger, `sense_idx = -1`)**:
   - Targets: `make [sth] possible`, `find [sth] hard` (Family 1A); `not only ... but also`, `no sooner ... than` (Family 2); `look forward to`, `have difficulty (in)` (Family 4); `take advantage of`, `pay attention to` (Family 6); `under no circumstances`, `let alone` (Family 7); `would rather`, `may/might as well` (Family 8).
   - **Direct Lexical Activation**: Selecting the item immediately activates its pre-compiled `cxn_spec` (`canonical_blank`, `canonical_pattern`, `cloze_frame`, `contrast_groups`, and `ban_groups`).
2. **Tier 2 — Polysemous Single-Word Headwords (`Sense` Level Trigger, `sense_idx >= 0`)**:
   - Targets: Single-word adjectives (`hard`, `easy`, `necessary`, `possible` in Family 1B), verbs (`remind`, `prevent` in Family 4; `avoid`, `manage`, `decide` in Family 3; `insist`, `suggest` in Family 8), and shell nouns (`ability`, `possibility`, `fact`, `habit` in Family 5).
   - **Quote-Driven Sense Activation**: During quiz blueprint generation (`Step 0: _lock_sense` $\rightarrow$ `Step 1: pick_atomic_pattern_bundle`), locking the passage `Quoted Sentence` activates `get_word_cxn_specs(word, sense_idx)` only when the locked sense and pattern match that constructional family.

### 8.2 Reverse Subcategorization Set-Difference for Zero-Collision Distractors (`query_cxn_contrast_distractors`)

Because `pedlex.db` records all attested syntactic patterns for every headword, the offline compiler partitions the lexicon into **mutually exclusive syntactic subcategorization groups (`subcat_group`)** via set difference ($\text{Contrast} \setminus \text{Ban}$):

| `subcat_group` | `family_id` | Offline `pedlex.db` Extraction Rule (`senses[].patterns` & `grammar`) | Examples Indexed (`0` Manual Word Lists) | Contrasting Distractor Pool (`contrast_groups`) |
| :--- | :--- | :--- | :--- | :--- |
| `V_IT_ADJ_INF` | `FAM1A_IT_OBJ_EXTRAPOS` | Preparatory-object extraposition (`make/find/keep it <adj> to do`) | `make`, `find`, `keep`, `leave`, `consider` | `V_OBJ_INF_DIRECT` (`cause`, `require`, `persuade`) |
| `ADJ_IT_EXTRAPOS` / `ADJ_TOUGH_BOTH` | `FAM1B_ADJ_COMPLEMENTATION` | Has pattern `it is <adj> (for sb) to do sth` | `hard`, `easy`, `difficult`, `possible`, `necessary`, `essential`, `vital` | `ADJ_ANIMATE_CONTROL` (`eager`, `willing`, `able`, `happy`, `proud`) |
| `V_GERUND_ONLY` | `FAM3_VERB_NONFINITE_COMP` | Has `<V> doing sth` **AND NOT** `<V> to do sth` | `avoid`, `admit`, `deny`, `enjoy`, `mind`, `postpone`, `practice`, `risk`, `finish` | `V_INF_ONLY` (excludes dual `V_BOTH_INF_GERUND`) |
| `V_INF_ONLY` | `FAM3_VERB_NONFINITE_COMP` | Has `<V> to do sth` **AND NOT** `<V> doing sth` | `manage`, `afford`, `refuse`, `fail`, `hesitate`, `agree`, `decide`, `offer`, `promise` | `V_GERUND_ONLY` |
| `V_OBJ_PREP_OF` | `FAM4_TRIVALENT_V_OBJ_PREP` | Has `<V> sb of sth` | `remind`, `inform`, `convince`, `accuse`, `suspect`, `assure`, `rob`, `warn` | `V_OBJ_PREP_WITH` / `V_OBJ_PREP_FROM` / `V_DITRANS_NP_NP` |
| `V_OBJ_PREP_FROM` | `FAM4_TRIVALENT_V_OBJ_PREP` | Has `<V> sb/sth from (doing) sth` | `prevent`, `stop`, `keep`, `discourage`, `prohibit`, `ban`, `deter`, `restrain` | `V_OBJ_PREP_OF` / `V_OBJ_PREP_WITH` / `V_INF_ONLY` |
| `N_SHELL_TO_DO` | `FAM5_SHELL_NOUN_COMP` | Has `<N> to do sth` **AND NOT** `<N> of doing sth` | `ability`, `tendency`, `attempt`, `effort`, `willingness`, `reluctance`, `decision` | `N_SHELL_OF_DOING` + `N_SHELL_THAT_ONLY` |
| `N_SHELL_OF_DOING` | `FAM5_SHELL_NOUN_COMP` | Has `<N> of doing sth` **AND NOT** `<N> to do sth` | `habit`, `intention`, `risk`, `method`, `way`, `fear`, `possibility` | `N_SHELL_TO_DO` + `N_SHELL_THAT_ONLY` |
| `N_SHELL_THAT_ONLY` | `FAM5_SHELL_NOUN_COMP` | Has `the <N> that...` **AND NOT** `<N> to do / of doing` | `fact`, `belief`, `assumption`, `notion`, `rumor`, `evidence`, `doubt` | `N_SHELL_TO_DO` + `N_SHELL_OF_DOING` |
| `PHR_FRONTED_INV` | `FAM6_FRONTED_NEG_INVERSION` | Negative fronted adverbial triggering `Aux + S + V` | `not only`, `under no circumstances`, `by no means`, `on no account`, `no sooner` | `PHR_NON_INV_PP` (`regardless of`, `owing to`, `in terms of`) |
| `V_MANDATIVE_SUBJ` | `FAM8_MANDATIVE_AND_LV_TRIAD` | Mandative verb triggering `that S (should) V_base` | `insist`, `demand`, `suggest`, `recommend`, `propose`, `require` | `V_GERUND_ONLY` (`deny`, `admit`, `fancy`) |

At runtime (<0.2ms), `LinguisticEngine.query_cxn_contrast_distractors(contrast_groups, ban_groups, pos)` executes a parameterized SQL set-difference query ordered by `zipf_score DESC`, filtered by pure-`pedlex.db` 4-layer CEFR level and WordNet synset disjointness.

### 8.3 Physical Sense Gating, Sense-Evidence Gate & Declarative Whitelist (`pedlex_cxn_sense_whitelist.json`)

To prevent **Cross-Sense Construction Hijacking** (where polysemous words indiscriminately project syntax from irrelevant senses) and eliminate database-level sense broadcast pollution (an offline audit found `831 / 2,818` `sense_idx >= 0` rows in `pedlex_cxn_index` lacking matching sense patterns, heavily concentrated in `V_IT_ADJ_INF`, `ADJ_TOUGH_BOTH`, `V_INF_ONLY`, `V_GERUND_ONLY`, `N_SHELL_*`, and `V_MANDATIVE_SUBJ`):
1. **The Polysemy Dilemma**:
   - `suggest`: Sense 0 ("propose/advise") triggers mandative subjunctive (`that sb (should) do sth`) and gerund (`suggest doing sth`), whereas Sense 1 (epistemic "evidence suggests that...") strictly forbids mandative subjunctives.
   - `insist`: Sense 0 ("say firmly that something is true", e.g. *insisted that he had not entered*) takes standard indicative tenses, whereas Sense 1 ("demand that something happen") triggers mandative subjunctive.
   - `resist`: Sense 0 ("withstand urge/temptation") triggers `cannot resist doing sth`, Sense 1 ("oppose change") triggers `resist changing`, whereas Sense 2 ("use force against", e.g. *resist arrest*) forbids gerund complementation.
   - `hard`: Sense 0 ("solid/firm", e.g. *hard floor*) is an attributive physical property, whereas Sense 1 ("difficult") triggers tough-movement (`it is hard to do`).
   - `device`: Sense 0 ("machine or tool") can appear with purpose infinitives (*device to measure...*), whereas only Sense 2 ("plan or trick") belongs in `N_SHELL_TO_DO`.
2. **Declarative External Whitelist (`librarian/data/pedlex_cxn_sense_whitelist.json`)**:
   - Externalizes exact allowed sense indices (`sense_idx`) for **42 core polysemous headwords** where identical `patterns` cover distinct grammatical sub-regimes or require explicit index calibration (`device` `N_SHELL_TO_DO: [2]`, `demand` `V_INF_ONLY: [5]`, `agree` `V_INF_ONLY: [1, 2]`, `admit` `V_OBJ_PREP_TO`/`INTO: [2, 3]`).
   - Validated in CI by `test_whitelist_entries_valid_against_pedlex` (in-bounds `sense_idx` + POS prefix match against `pedlex.db`) to prevent future index drift.
3. **Shared Runtime & Build-Time Sense-Evidence Gate (`check_sense_subcat_evidence`)**:
   - Both `is_cxn_subcat_allowed_for_sense()` / `get_word_cxn_specs()` in `librarian/linguistics_core/pedlex_cxn_traps.py` (at runtime, auto-resolving `locked_sense` when `sense_idx >= 0`) and the offline index builder `scripts/upgrade_pedlex_db.py` (when populating `pedlex_cxn_index` and `s["cxn_specs"]` from `SEED_SUBCAT_WORDS`) enforce the same strict gate for unwhitelisted entries:
     - **POS Prefix Hard Check**: `V_*` $\rightarrow$ `verb`, `N_*` $\rightarrow$ `noun`, `ADJ_*` $\rightarrow$ `adj`, `ADV_*` $\rightarrow$ `adv`.
     - **Strict Pattern/Grammar Evidence**: Requires attested `patterns`/`grammar`/`definition` cues inside the locked sense (no permissive `examples` regexes, and excludes pronoun placeholders like `something`/`anything` from `-ing` gerund matching), blocking broadcast-polluted rows both immediately at runtime and cleanly on subsequent database rebuilds.

### 8.4 Pre-Mined Minimal-Pair Error Traps (`pedlex_error_traps` & `get_word_error_traps`)

To eliminate random unfocused errors in `translation_quiz` and provide authentic grammatical pitfalls for `vocabulary_quiz`, `pedlex_error_traps` indexes 16,759 structured error records across 5 categories:
1. **`GRAMBOX_BADEXA` (Authentic Dictionary Negative Examples)**:
   - Extracted directly from LDOCE `Grammar Boxes` (`✗ They are able to avoid to pay taxes` vs. `✓ They are able to avoid paying taxes`; `✗ He won despite he was injured` vs. `✓ He won despite being injured`).
2. **`LEXICAL_VALENCY_FRAME` (Bound Preposition & Complement Traps)**:
   - Targets obligatory prepositional/clausal complements (`originate in/from`, `decide to do`, `regulatory body/authority`).
3. **`GRAM_UNCOUNTABLE` & `GRAM_ATTRIBUTIVE_ONLY` (`<gram>` Property Traps)**:
   - Targets uncountable nouns (`*an news / *newss`, `*find a work`) and `[only before noun]` / `[not before noun]` positional adjectives.
4. **`L1_CONJUNCTION_REDUNDANCY` & `CLAUSE_PREP_CONFUSION` (Syntactic L1 Negative-Transfer Traps)**:
   - Targets paired conjunction redundancy (`*Although ..., but ...*`) and preposition-vs-conjunction complement confusion (`*despite + finite clause*`).

---

## 9. Authoritative Database Build & QA Scripts Inventory (`scripts/`)

All obsolete, one-off debugging and scratch scripts have been removed from `scripts/`. The directory retains **11 authoritative scripts** divided into the **5-Stage Offline Database Build Pipeline** and **6 Database QA & Corpus Audit Tools**:

### 9.1 Five-Stage Offline Database Build Pipeline
To rebuild `librarian/data/pedlex.db` from raw `.mdx` sources or apply incremental schema upgrades, execute the following scripts in order:

| Stage | Script | Purpose & Key Tables Populated |
| :--- | :--- | :--- |
| **Stage 1** | [`scripts/build_ldoce_db.py`](../scripts/build_ldoce_db.py) (with [`scripts/ldoce_runon_audit.py`](../scripts/ldoce_runon_audit.py)) | **Primary LDOCE6 MDX-to-SQLite Compiler**. Parses raw LDOCE6 HTML into the `ldoce` table (59,011 rows) with strict `<span class="phrvbentry">` isolation, `1a)`/`1b)` subsense unpacking, direct `sense_idx` pointers on `collocations`/`phrases`/`crossrefs`, collocation `gloss` extraction, `licensed_poses` multi-POS detection, `thesaurus` `sense_indices`/`topic` preservation, and `recursive=False` DOM label isolation. |
| **Stage 2** | [`scripts/build_oxford_thesaurus.py`](../scripts/build_oxford_thesaurus.py) | **Oxford Learner's Thesaurus Compiler**. Parses Oxford Thesaurus `.mdx` into the `oxford_thesaurus` table (31,599 rows) with sense-level synonym/antonym clusters and discriminator notes. |
| **Stage 3** | [`scripts/build_sense_cue_index.py`](../scripts/build_sense_cue_index.py) | **Contextual Sense Cue Inverted Index Builder**. Populates `ldoce_sense_cue_index` (306,166 weighted `(word, cue_token, sense_idx, weight, source)` rows) from signposts, collocations, patterns, definitions, and examples. |
| **Stage 4** | [`scripts/build_ldoce_fts.py`](../scripts/build_ldoce_fts.py) | **Multi-Word Phrase Inverted Index Builder**. Populates `ldoce_phrase_index` (189,410 rows across `entry_head`, `phrasal_verb`, `phrase_box`, `sense_pattern`, and `colloc_phrase` tiers). |
| **Stage 5** | [`scripts/upgrade_pedlex_db.py`](../scripts/upgrade_pedlex_db.py) | **PedLex v2 Schema & Relational Index Upgrader**. Consolidates numbered homographs, bridges definitions/examples onto all 4,949 `kind='derived'` entries (`base_sense_bridge`), and builds `pedlex_cxn_index` (2,635 rows across 8 construction families) and `pedlex_error_traps` (16,759 minimal-pair learner error rows). |

### 9.2 Database QA, Regression & Inspection Tools

| Script | Purpose |
| :--- | :--- |
| [`scripts/ldoce_qa.py`](../scripts/ldoce_qa.py) | **Automated PedLex Schema & Invariant QA Suite**. Verifies 0 HTML tag residue, 0 cross-homograph/phrasal-verb leaks, subsense unpacking completeness, and derived-word resolution coverage (also invoked by `tests/test_linguistics.py`). |
| [`scripts/shadow_engine_diff.py`](../scripts/shadow_engine_diff.py) | **Shadow Regression Harness**. Compares `LinguisticEngine` outputs across database versions to verify 0 regressions in POS, WSD sense locking, and collocation retrieval. |
| [`scripts/audit_sense_extraction.py`](../scripts/audit_sense_extraction.py) | **End-to-End Passage WSD & Extraction Auditor**. Audits vocabulary and multi-word expression sense locking across textbook units. |
| [`scripts/audit_corpus_offline.py`](../scripts/audit_corpus_offline.py) | **Offline Corpus Coverage & Gate 2 Example Auditor**. Verifies Gate 1–3 pass rates and authentic example coverage across all `wiki/` units. |
| [`scripts/query_ldoce.py`](../scripts/query_ldoce.py) | **CLI Entry Inspector**. Pretty-prints any headword's JSON payload (`senses`, `collocations`, `phrasal_verbs`, `phrases`, `thesaurus`, `grammar_boxes`) from `librarian/data/pedlex.db`. |
| [`scripts/pedlex_v3/bbi_mdx_parser.py`](../scripts/pedlex_v3/bbi_mdx_parser.py) | **BBI 3rd Edition MDX Valency & Collocations Parser (Canonical)**. DOM-parses `The BBI Combinatory Dictionary of English, 3rd Ed.mdx` into `pedlex_bbi_valency` (`12,708` `(word, pos)` rows, `0` cleanliness defects) with `sense_blocks` and `usage_note`; wired into `scripts/build_pedlex_v3.py`. Supersedes legacy PDF scraper [`scripts/enrich_pedlex_bbi_valency.py`](../scripts/enrich_pedlex_bbi_valency.py) (`The BBICombinatory Dictionary of English.pdf` retired and safe to delete). |

### 9.3 BBI Valency & Collocations Table (`pedlex_bbi_valency` & `ValencyProfile`)

Populated from *The BBI Combinatory Dictionary of English, 3rd Ed.* MDX (`The BBI Combinatory Dictionary of English, 3rd Ed.mdx`) via [`scripts/pedlex_v3/bbi_mdx_parser.py`](../scripts/pedlex_v3/bbi_mdx_parser.py) (replaces the retired 2010 PDF scraper `scripts/enrich_pedlex_bbi_valency.py`), `pedlex_bbi_valency` stores headword + POS-level grammatical valency, sense-partitioned collocations, and usage notes independently of `ldoce.data_json`:

| Column | Type | Description |
| :--- | :--- | :--- |
| `word` | `TEXT` | Lowercased normalized headword (primary key with `pos`). |
| `pos` | `TEXT` | Canonical POS (`verb`, `noun`, `adjective`, `adverb`). |
| `verb_codes` | `TEXT` | JSON list of BBI verb pattern codes (`A`–`S`, `d`, `L_subj`, including multi-code headers such as `M and N`). |
| `prep_patterns` | `TEXT` | JSON list of governed prepositions following `~` (intransitive `V + prep` for verbs, post-head prepositions for nouns/adjectives; balanced-paren stripping prevents example `~ to` leakage). |
| `tr_prep_patterns` | `TEXT` | JSON list of transitive `V + O + prep` governed prepositions for verbs (e.g. `["on", "to"]` for `accompany`). |
| `comp_patterns` | `TEXT` | JSON list of complementation/restriction tags (`to_inf`, `that_clause`, `that_subj`, `cannot_stand_alone` — matching both `cannot stand alone` and `does not stand alone`, `doing`, `intr`, `tr`, `refl`, `obj_req`). |
| `verb_collocs` | `TEXT` | JSON list of `V + N` verb collocates for noun entries (e.g. `["carry out", "conduct", "make"]` for `raid`) and `V + ADV` collocates for adverbs (e.g. `["go", "live", "study", "travel", "work"]` for `abroad`). |
| `adj_collocs` | `TEXT` | JSON list of `ADJ + N` modifier collocates for noun entries. |
| `raw_snippet` | `TEXT` | Normalized BBI entry prefix (up to 400 chars) for offline auditing. |
| `sense_blocks` | `TEXT` | JSON list of semantic sense blocks split on BBI `[“...”]` gloss headers (`gloss`, `is_misc`, per-sense valency/collocations; `1,911` rows with named/multi sense blocks). `is_misc=True` blocks are excluded from top-level aggregation when non-misc blocks exist. |
| `usage_note` | `TEXT` | Stripped `USAGE NOTE:` text (`329` high-frequency entries such as `able`, `afraid`, `agree`). |

- **Runtime Queries**:
  - [`DistractorGuardsValencyMixin.get_bbi_valency(word, pos)`](../librarian/linguistics_core/distractor_guards_valency.py) provides cached read-only lookup (returns `None` when `DISABLE_PEDLEX=1` or table absent). Hot-path distractor guards route through the unified `ValencyProfile` (`get_valency_profile(word, pos)`).
  - `get_bbi_sense_blocks(word, pos, definition=None)` aligns BBI `sense_blocks` by content-token/stem overlap against the locked sense `definition` (wired into `double_key_collision(..., definition=...)` from `LexicalDistractorProposer._filter_candidates()` so polysemous nouns like `account` distinguish `[bank]` vs. `[report]` collocations).
  - `get_bbi_usage_note(word, pos)` surfaces `usage_note` on Obsidian Wiki vocab cards via `vocab_card_enrichment.py` when no LDOCE Grammar Box alert is present.
- **Sense-Gating Boundary**: For entries with named/multi `sense_blocks`, `double_key_collision(..., definition=...)` restricts BBI collocation checks to the aligned sense block(s). For entries without named blocks (or when `definition` is omitted), `(word, pos)` acts as a non-misc union across senses.

### 9.4 Source Dictionary Errata Log

Manual corrections applied to `librarian/data/pedlex.db` when upstream LDOCE source entries contain unambiguous typographical/grammatical errata:

| Date | Headword & Sense | Original LDOCE Text | Fixed Text | Reason |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-11 | `myriad` (Sense 0, `adjective`: *very many*) | `We were plagued by a myriad tiny flies.` | `We were plagued by myriad tiny flies.` | LDOCE printed an extraneous indefinite article `a` before attributive adjective `myriad` + plural noun `tiny flies` (conflating noun `a myriad of` with adjective `myriad`), causing adjective cloze slots to project ungrammatical `... a ____ tiny flies`. |

### 9.5 Next-Rebuild Schema & Alignment Debt Memo

1. **Preserve Structural Hierarchy (`gramexa` vs. `colloinexa`)**:
   - **Root Architectural Debt (Symbolic Certainty $\rightarrow$ Statistical Scoring Regression)**:
     During MDX ingestion (`build_ldoce_db.py` / `upgrade_pedlex_db.py`), LDOCE6's top-level grammatical valency patterns (`<span class="gramexa">`, e.g. `obligation to`) and subordinate bolded example collocations (`<span class="colloinexa">`, e.g. `have an obligation`, `moral obligation`, `are under a ... obligation to`) were flattened into a single `sense["patterns"]` array (and mixed inside `pattern_bundles`). Stripping the dictionary's native structural hierarchy turned a 100% deterministic symbolic fact into flat competition, forcing downstream [`quiz_patterns.py`](../librarian/linguistics_core/quiz_patterns.py) to compensate with statistical/heuristic scoring patches (`tier_bonuses`, `colloinexa` penalties, and candidate deduplication order).
   - **Mandatory Fix for Next `pedlex.db` Rebuild**:
     1. Keep `sense["patterns"]` strictly for canonical grammatical valency patterns (`gramexa` + `units`) — never mix `colloinexa` into `sense["patterns"]`.
     2. Store example-level bolded collocations (`colloinexa`) in a separate `sense["colloc_in_examples"]` field (preserving their `(pattern, example)` pairs without polluting primary valency).
     3. Once `pedlex.db` is rebuilt with this separation, simplify downstream `quiz_patterns.py` scoring back to deterministic symbolic priority (`gramexa` > `sense_example` > `colloc_in_examples` > external `collocations_entry`).

2. **Corpus Collocation WSD Dependency, Raw POS Mislabels & `NONE` Rejection (`trap` / `charge` / `sharp` Audit)**:
   - **Root Bug**:
     1. Offline `collocations` (`source == "corpus"`) alignment (`wsd_syntactic`) matched keywords anywhere in the sentence/definition without verifying direct syntactic dependency or domain — e.g. `trap` + `water` in *"trap them [the animals] when the water is drained"* was mislabeled as `sense[15]` (*prevent gas/water from escaping*) instead of `sense[11]` (*catch an animal*); on `charge`, `wsd_syntactic` mislocked both `charge a commission of 15%` and `charged with 20 war crimes` to `sense[21]` (*order somebody*).
     2. Raw LDOCE corpus collocation tags also contain **POS mislabels** (e.g. `sharp`: *"costumes look sharp"* tagged `pos=adverb` and mislocked by `wsd_syntactic` to `sense[22]` *do sth quickly* instead of `adj sense[11]` *fashionable*; *"turn sharp right"* and *"nine o'clock sharp"* tagged `pos=adjective`).
     3. Meanwhile, `wsd_llm` lacked a `NONE` rejection exit and strict POS/syntax verification, forcing standalone compounds/terms (`trap doors`, `booby-trapped`, `electron trap`), cross-POS locks (`charged with 10 counts` locked to noun `sense[4]`), and BNC window-cooccurrence artifacts (`"the boost cover the charges would fire"` $\rightarrow$ `cover + charge`) into wrong senses.
     4. Downstream [`quiz_skeleton_frames.py`](../librarian/linguistics_core/quiz_skeleton_frames.py#L1664-L1665) then blindly synthesized `... ____ {anchor}` (`... ____ water`) even after `derive_cloze_slot_frame_from_example` failed to slice `water` as the object of `trap` (`None`), only appearing valid by sheer coincidence.
   - **Mandatory Fix for Next `pedlex.db` Rebuild & Runtime**:
     1. **Runtime Physical Isolation (Shipped)**: [`quiz_patterns.py`](../librarian/linguistics_core/quiz_patterns.py), [`zero_collision_anchors.py`](../librarian/linguistics_core/zero_collision_anchors.py), and [`quiz_skeleton_frames.py`](../librarian/linguistics_core/quiz_skeleton_frames.py) now physically ignore all `source == "corpus"` (`COLLOCATIONS FROM THE CORPUS`) entries across anchor selection, 5-source example selection, and slot-frame construction, consuming only curated dictionary assets (`sense.examples`, `gramexa`/`units`, `source == "entry"`, `grammar_boxes`, `thesaurus`, `language_activator`).
     2. **Offline Rebuild**: If `source == "corpus"` is ever re-enabled in the future, route it through offline local LLM arbitration (`allow_none=True`) with direct syntactic dependency checks and strict POS verification against the example sentence rather than raw corpus metadata.
     3. Never blindly synthesize `... ____ {anchor}` from an unattested `object` anchor when `derive_cloze_slot_frame_from_example` returns `None`; fall back to a verified `sense_example` or ontology slot (`[something]`).

3. **Curated Sense Fragments Should Block `collocations_corpus` Fallback (`trap` Sense 15)**:
   - **Root Bug**: [`quiz_patterns.py`](../librarian/linguistics_core/quiz_patterns.py#L1134-L1157) only blocks `collocations_corpus` when a curated sense example ends with `.?!` (`_has_curated_sense_sent`). Consequently, `trap` sense 15's clean curated phrase `"solar panels that trap the sun's heat"` (which slices directly to `... ____ the sun's heat`) failed `_has_curated_sense_sent` and opened the gate to noisy `collocations_corpus` candidates.
   - **Mandatory Fix**: For slot slicing, if a curated `sense_example` / `pattern_bundle_gramexa` contains the target word and slices cleanly into a valid frame, block `collocations_corpus` fallback even when the curated example is a non-punctuated phrase fragment.

### 9.6 PedLex v3 Architecture Direction: OALD 10 as Primary Sense & Collocation Backbone

Empirical inspection of `oaldpex.mdx` (Oxford Advanced Learner's Dictionary, 10th Edition) vs. LDOCE 6 (`wilderness`, `obligation`, `trap`, `celebration`, `sharp`, `charge`) shows that OALD 10 resolves LDOCE 6's structural weaknesses at the dictionary source:

1. **Sense-Locked Assets by Construction (Zero Offline Corpus WSD)**:
   - **Sense-Level CEFR (`li.sense[cefr]`)**: Native `a1`–`c2` grading per sense rather than only headword-level frequency.
   - **Explicit Valency Patterns (`span.cf`)**: Clean, sense-bound syntactic frames with voice and animacy (e.g. `obligation to do something`, `celebration of something`, `in celebration of something`, `be trapped by something`, `trap somebody (into doing something)`), eliminating `gramexa` vs. `colloinexa` conflation.
   - **Sense-Locked Oxford Collocations Dictionary (`unbox="snippet"`) & `extra_examples`**: Embedded directly inside each `li.sense` (`adjective`, `verb + N`, `N + noun`, `preposition`, `phrases`, e.g. `charge[0]` *impose/introduce/levy* vs. `charge[4]` *bring/file/lay*, `trap[0]` *animal/bear* vs. `trap[1]` *lay/set*), plus 852 `synonyms`, 210 `which_word`, 250 `wordfamily`, and 73 `grammar` boxes.
2. **Cleaner Neuro-Symbolic Quiz Split**:
   - Valency-governed senses (`prep`, `to_inf`, `passive`, fixed expressions) lock hard slots directly from `span.cf`.
   - Open semantic-collocation senses (`verb + obj`, `adj + noun`, `verb + adv`) can pass minimal sense-locked collocation pairs from `unbox="snippet"` + inflection/countability constraints directly to the LLM for free, natural sentence generation without brittle long-example slicing.
3. **Minimal LDOCE 6 Supplemental Retention**:
   - Retain only LDOCE 6's `grammar_boxes` (Wiki `Grammar & Usage` cards & Error Traps only — retired from quiz example selection) and `freq_tags` (`S1–S3`/`W1–W3`) / `is_awl`, retiring LDOCE 6's noisy `source == "corpus"` collocations, `language_activator`, and over-fragmented sense tree.

#### Empirical Audit & Parsing Caveats (`oaldpex.mdx`: 293,754 keys / 69,566 real entries)

A stratified 1/25 structural audit (2,782 entries, 3,955 senses, 6,461 examples) and 1,332-example spell/glue scan identified the exact ingestion and slot-projection rules required for PedLex v3:

1. **Sense-Level CEFR Coverage (20.5% — `811 / 3,955` senses)**: Only Oxford 3000/5000 core senses carry `li.sense[cefr]`; ungraded/C2 senses fall through the pure-`pedlex.db` 4-layer CEFR engine (`pedlex_oald_pos_cefr` ∪ `pedlex_oxford_topics` + Longman `S1–S3`/`W1–W3` + OPAL + WordNet C2 tail; `cefrpy` retired).
2. **Missing LDOCE-Exclusive Assets**: OALD 10 has **no** `S1–S3` / `W1–W3` spoken/written frequency bands (needed by `mode="spoken"` listening calibration) and only **73** `unbox="grammar"` boxes — retain LDOCE 6's `freq_tags` (`S1–S3`/`W1–W3`) and `grammar_boxes` as a supplemental layer.
3. **Example Coverage & Cleaning**: **38.5%** (`1,523 / 3,955`) of senses lack primary `ul.examples` (harvest `unbox="extra_examples"` and keep `[DROP_INCOMPLETE_LEXICON]` for 0-example senses). Strip `chn` / `xt` Chinese nodes and `span.gl` parenthetical glosses (**4.4%** of examples), and split or mark `/` non-sentence fragments (**6.0%**, e.g. `wedding/victory celebrations`) so they are not fed raw to `spaCy` slot slicing.
4. **`span.cf` Coverage (19.5%) & `+ adv./prep.` Handling**: `span.cf` contains slash variants (`261`), `to-inf` (`72`), `+ adv./prep.` (`67`), and `+ noun/adj.` (`10`), while open semantic senses rely on the **11,820** entries carrying `unbox="snippet"` collocations.
   - **Never emit `[adv./prep.]` as a `Required Stem Frame` placeholder** (it breaks symbolic preposition valency filtering and L1 verification). Instead, use `be trapped + adv./prep.` as an **upstream parser signal** to lock passive/inflected surface form (`trapped`) and retain the concrete preposition/adverb from the accompanying example (`They were trapped in...` $\rightarrow$ `... were ____ in`).
5. **Redirects (`@@@LINK=`) & DOM Isolation**: **76%** (`223,702 / 293,754`) of keys are `@@@LINK=` redirects, phrasal verbs (`pv-g`, 3,878 entries) and idioms (`idm-g`, 10,656 entries) sit inside parent entries, and 486 `@topic_*` keys are metadata. Strictly isolate `div.entry` vs. `pv-g` / `idm-g` during ingestion, and normalize OALD's compound grammar tags (`[intransitive, transitive]`, `[countable, uncountable]`, `[usually passive]`) via a deterministic `OALD_GRAMMAR_MAP`.
6. **Text Cleanliness (Near-Zero Typos)**: **0.00%** typos or glued words (`0 / 1,332`), **0.00%** punctuation spacing errors, and **0.00%** leftover CJK after stripping `chn`/`xt`. Always extract text with `get_text('')` (not `get_text(' ')`, which injects spurious spaces before punctuation), and normalize `\u2009` thin spaces (`0.43%`, e.g. `£600\u2009000`, `6\u2009p.m.`).

---

## 10. PedLex v3 Production Architecture, Build Pipeline & Golden-Set Benchmark

PedLex v3 (`schema_version=3`, `224.9 MB`, promoted to production `librarian/data/pedlex.db` on `2026-12-16`) transitions the primary dictionary backbone from LDOCE 6 to **OALD 10 (`oaldpex.mdx`)**, eliminating offline corpus collocation WSD noise while retaining LDOCE 6's `grammar_boxes`, `freq_tags` (`S1–S3`/`W1–W3`), and AWL flags as a supplemental layer.

### 10.1 Production SQLite Table Inventory (`pedlex_meta` `schema_version=3`)

| Table | Production Rows | Role in PedLex v3 |
| :--- | ---: | :--- |
| `ldoce` | **286,226** | OALD 10 primary entries + `@@@LINK=` redirects + supplemental LDOCE 6 merges (`freq_tags`: `3,357`, `grammar_boxes`: `592` for Wiki cards & Error Traps only — retired from quiz example selection, `spoken_s1_s3`: `2,719`, calibrated `is_awl`: `1,669` = LDOCE AWL $\cup$ `OPAL W` B1+; legacy `thesaurus`/`language_activator`/`collocations`/`cross_collocations`: `0` rows) and OALD `synonym_groups` (`10,664` matched senses across `30,615` records) |
| `ldoce_sense_cue_index` | **1,367,006** | Inverted cue-to-sense WSD index built from OALD definitions, examples, patterns, and sense-locked collocations |
| `ldoce_phrase_index` | **41,516** | Multi-word phrasal verbs (`pv-g`), idioms (`idm-g`), and sense-pattern phrase index |
| `oxford_thesaurus` | **8,223** (`12,680` records) | Canonical HK OUP OLECT (`Oxford-Learner-s-Thesaurus-English-Chinese-edition.mdx`), 99.80% POS agreement vs `ldoce`, with `opposites`, `group_opposites`, `opp_groups` |
| `pedlex_ote_thesaurus` | **20,588** (`15,675` ant senses) | Oxford Thesaurus of English (`Oxford-Thesaurus-of-English.mdx`, incl. `2,797` `span.subEntry` phrases) + Longman Phrasal Verbs 2nd Ed. (`SIMILAR TO:` / `OPPOSITE:`), sense-level `antonyms` across `9,151` headwords & register-neutral `core_synonyms`, wired into `double_key_collision(pos="phrase")` |
| `pedlex_oxford_topics` | **29,917** | Oxford Topics semantic-field peer index |
| `pedlex_oald_pos_cefr` | **64,779** | Sense/POS-level CEFR calibration table (`57,067` rows backfilled with OALD 10 `fkcefr` tags) |
| `pedlex_collocation_peers` | **162,582** | Distributional collocation bipartite graph peers |
| `pedlex_bbi_valency` | **12,708** | BBI 3rd Edition MDX (`The BBI Combinatory Dictionary of English, 3rd Ed.mdx`), DOM-parsed with `1,911` multi/named `sense_blocks` & `329` `usage_note` rows (legacy PDF retired) |
| `pedlex_error_traps` | **10,702** | Minimal-pair lexical/syntactic error traps (`GRAMBOX_BADEXA`, valency, `<gram>`, L1 traps) |
| `pedlex_cxn_index` | **2,030** | Pre-compiled constructional frames across the 8 lexico-syntactic families |

### 10.2 Build, Verification & Runtime Compatibility

- **Offline Build & Verification**: Orchestrated by `scripts/build_pedlex_v3.py` (with `scripts/pedlex_v3/oald_parser.py`) and verified by `scripts/verify_pedlex_v3.py`.
- **Runtime Compatibility & Calibration**:
  - `pedlex_core.py`, `quiz_patterns.py`, `quiz_skeleton_frames.py`, `wsd_arbiter.py`, and `extraction_expressions_candidates.py` handle OALD 10 `senses[]`, `unbox="snippet"` collocations, 2-word `verb+particle` `pattern` classification as `phrasal verb`, and `See note at ...` xref stub stripping.
  - **2a/2b Concrete Verb-Object Slot Selector**: Open transitive verbs select concrete generic objects (`poss=False > poss=True`) from sense-locked OALD `unbox="snippet"` + `examples`.
  - **OALD `synonym_groups` Double-Key Guard (`distractor_guards_collision.py`)**: `are_oald_synonym_group_peers()` blocks same-group synonym peers (`double_key_synonym_group`) **after** `evaluate_syntactic_slot_clash()` so syntactic/aspectual slot-clash exemptions (e.g. `quick glance` vs. `stare`) remain preserved.
  - **OPAL & Wiki Card Enrichment**: `OPAL W` (B1+) calibrates `is_awl`, `OPAL S` calibrates `mode="spoken"` exemptions in `cefr_calibration.py`, and `vocab_card_enrichment.py` surfaces `thesaurus_note` (`Synonyms (...)`) + `ipa` on Obsidian Wiki cards (with `opal_badge` intentionally omitted from card headers).
  - **OALD 10 Pattern Extraction Upgrades (`oald_parser.py`)**: Now extracts `sensetop > span.cf` (`3,747` rows / `4,524` senses) and syntactic `div.variants[type="alt"] > span.v` (`58` rows / `66` senses, e.g., `cannot/could not abide somebody/something`).
  - **Pure OALD 10 Example Pre-Selection**: `quiz_patterns.py` consumes strictly OALD `pattern_bundles`, OALD `examples`, and monosemous `search_corpus_examples` (retiring legacy Five-Source LDOCE `grammar_boxes` Source 1, `thesaurus`/`language_activator`, old `oxford_thesaurus`, and `wordnet_fallback`).
  - **Fail-Fast `pedlex.db` Enforcement**: `cmd_compile.py` and `cmd_quiz.py` fail fast when `pedlex.db` is missing or disabled (`DISABLE_PEDLEX=1`); offline WordNet extraction fallbacks are retired.

### 10.3 Golden-Set v3 Multi-Level Benchmark (`2026-12-16`)

1. **Symbolic & Blueprint Benchmark (All 5 `GOLDEN_SET_REGISTRY` Units, A1–C1)**:

   | Unit | CEFR | Vocab Extracted (`ipa` / `thes` / `gbox` / `colloc`) | Vocab Blueprints (3/3 Dist / Frame) | Translation Blueprints (Trap / 0 Dup) | Discourse Cloze (Blanks / L1 Defects) |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | `Book_1_Unit_1_Passage_A` | A1 | 23 (`18/10/8/12`) | `10/10` (`10/10`, `10/10`) | `5/5` (`5/5`, `0`) | `10` (`0`) |
   | `Book_1_Unit_2_Passage_A` | A2 | 24 (`19/10/9/15`) | `10/10` (`10/10`, `10/10`) | `5/5` (`5/5`, `0`) | `10` (`0`) |
   | `Book_1_Unit_1_Section_A` | B1 | 25 (`20/15/8/16`) | `10/10` (`10/10`, `10/10`) | `5/5` (`5/5`, `0`) | `10` (`0`) |
   | `Book_3_Unit_6_Section_A` | B2 | 25 (`20/13/3/11`) | `10/10` (`10/10`, `10/10`) | `5/5` (`5/5`, `0`) | `10` (`0`) |
   | `Book_4_Unit_1_Section_A` | C1 | 24 (`19/3/3/4`) | `10/10` (`10/10`, `10/10`) | `5/5` (`5/5`, `0`) | `10` (`0`) |

2. **End-to-End Real LLM Generation & L1 Audit (`gemma4:31b-it-qat`, A2 / B1 / C1)**:
   - Fresh `compile -t vocabulary,grammar` + `quiz -t vocabulary,cloze,translation` on isolated source copies of `Book_1_Unit_2_Passage_A` (A2), `Book_1_Unit_1_Section_A` (B1), and `Book_4_Unit_1_Section_A` (C1) produced **73 / 73** valid items across 9 handouts (`vocabulary`: 10/10/10, `cloze`: 8/10/10, `translation`: 5/5/5) with **0 L1 code-gate defects**.
   - Existing `lexis golden-set` regression suite: **5 / 5 units passed**, **25 handouts audited (0 defects)**, **0 extraction defects**.

3. **Known Legacy Test-Suite Stratification & Recalibration Debt**:
   - Full `pytest` baseline against PedLex v3 records `1075 passed, 276 failed` (across 49 files), primarily due to legacy LDOCE6-specific hardcoded sense indices (`sense_idx == 0`) and LDOCE6-only definition strings/examples. As of `2026-12-19`, all **42 words** in `librarian/data/pedlex_cxn_sense_whitelist.json` have been recalibrated to OALD v3 sense indices (e.g. `mind.V_GERUND_ONLY: [5, 6]`, `device.N_SHELL_TO_DO: [4]`), though legacy rows in the offline `pedlex_cxn_index` SQLite table (e.g. `device`) still await table rebuild. Dedicated v3 compatibility and golden suites (`tests/test_pedlex_v3_compat.py`, `tests/test_golden_set_e2e.py`, `tests/test_oald_frame_slot_golden.py`) serve as the active PedLex v3 regression gate.

### 10.4 Deferred Lexicon Enrichments (Offline Local-LLM Extraction Backlog)

- **Confusable Word Pairs from `Collins English Usage (En-En).mdx` & `PEU4.E.mdx` (Audited `2026-12-27`, Deferred)**:
  - **Existing Baseline (`pedlex_error_traps`)**: `3,216` `translation_ready=1` minimal-pair traps (`2,594` `COMMON_ERROR_CORPUS` + `622` `GRAMBOX_RULE_TRAP`).
  - **Right/Wrong Contrast Sentences (Low ROI — Keep in GoldenDict-ng)**: `PEU4.E.mdx` yields only `~183` inline `(not ...)` pairs and `Collins English Usage` yields `1,583` prose-embedded negative-rule sentences (`You do not say/use ...`) with substantial overlap against `COMMON_ERROR_CORPUS` and high regex extraction noise.
  - **Raw Confusable Word Groups (`361` single-word groups from Collins `X - Y` ∪ PEU4 `X and Y`)**:
    - `216` same-POS `double_key_collision` groups (~60%): mixes true synonyms (`afraid/frightened`, `almost/nearly`) with valency-contrasting pairs (`accuse of` vs. `charge with`, `accept` vs. `agree`).
    - `101` same-POS non-double-key groups (~28%): mixes clean pairs (`borrow/lend`, `beat/win`, `beside/besides`, `chef/chief`, `aural/oral`) with function-word synonyms (`although/though`, `anybody/anyone`) and minor-POS misclassifications (`beach/coast/shore`, `bus/coach`).
    - `38` clean cross-POS traps (~10%): `advice/advise`, `breath/breathe`, `device/devise`, `confidant/confident`, `athletic/athletics`.
    - `6` dropped grammar-meta topics (~2%): e.g., `adverbs/adverbials`.
  - **Planned Future Extraction Design**: Do **not** ingest via headword-only heuristics. When prioritized, run a one-time offline local-LLM classification pass reading the full Collins/PEU4 entry prose to tag each group into `drop_synonym` / `valency_pair` / `semantic_paronym` / `cross_pos_trap`, writing a declarative `librarian/data/confusable_pairs.json` to feed `symbolic_synform` seeds in `LexicalDistractorProposer` and `confused_with` fallback traps in `quiz_translation.py`.





