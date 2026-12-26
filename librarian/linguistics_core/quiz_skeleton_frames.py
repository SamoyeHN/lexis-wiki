"""
Syntactic slot-frame projection, OALD pattern normalization, and psych-verb helpers
supporting the 5-stage assembly pipeline in `quiz_skeleton_assembly.py`.
"""

import json
import logging
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from .quiz_skeleton_assembly import QuizSkeletonAssemblyMixin
from .quiz_skeleton_context import CXN_ANCHOR_TYPES, SkeletonContext


_ADJ_FRAME_SKIP_ANCHORS = frozenset({
    "partitive", "discourse", "correlative", "quantifier",
    "fronted_inv", "npi", "lv_triad", "correl_pair", "it_extrapos", "mandative_subj",
})

_ADJ_FRAME_PREPS = frozenset({
    "at", "of", "with", "for", "from", "in", "on", "about", "against", "into", "upon", "to",
})

_ADJ_FRAME_NON_NOUN_NEXT = frozenset({
    "than", "as", "that", "which", "who", "whom", "whose", "when", "where", "while",
    "if", "because", "although", "though", "unless", "until", "since", "and", "or",
    "but", "yet", "so", "nor", "enough", "too", "very", "not", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "can", "could", "shall", "should", "may", "might", "must",
    "by", "between", "among", "through", "over", "under", "toward", "towards",
})

_ADJ_FRAME_NON_VERB_AFTER_TO = frozenset({
    "the", "a", "an", "his", "her", "their", "my", "your", "our", "its", "this",
    "that", "these", "those", "some", "any", "each", "every", "no", "someone",
    "somebody", "something", "anyone", "anybody", "anything", "everyone",
    "everybody", "nobody", "nothing", "him", "them", "us", "me", "you", "it",
})

_ADJ_FRAME_COMMON_INF_VERBS = frozenset({
    "be", "have", "do", "run", "use", "make", "get", "go", "see", "find",
    "work", "read", "drive", "operate", "clean", "reach", "understand",
    "say", "take", "give", "keep", "know", "learn", "handle", "manage",
})


class QuizSkeletonFramesMixin(QuizSkeletonAssemblyMixin):
    _NPI_POLARITY_RE = re.compile(
        r"\b(?:can't|can’t|cannot|couldn't|couldn’t|don't|don’t|doesn't|doesn’t|didn't|didn’t|won't|won’t|wouldn't|wouldn’t|never|hardly|not)\b|\?",
        re.IGNORECASE,
    )

    @classmethod
    def is_npi_polarity_sense(cls, sense: Optional[Dict[str, Any]]) -> bool:
        """Detect negative/modal-polarity-bound verb senses via definition cues or >=75% negative/question examples."""
        if not isinstance(sense, dict):
            return False
        defn = str(sense.get("definition") or "").lower()
        if any(cue in defn for cue in ("in negative sentences", "can't ", "can’t ", "cannot ")):
            return True
        examples: List[str] = []
        seen: Set[str] = set()
        for raw_ex in list(sense.get("examples") or []) + [
            pb.get("example")
            for pb in (sense.get("pattern_bundles") or [])
            if isinstance(pb, dict) and pb.get("example")
        ]:
            ex_s = str(raw_ex or "").strip()
            if ex_s and ex_s not in seen:
                seen.add(ex_s)
                examples.append(ex_s)
        if len(examples) < 2:
            return False
        neg_count = sum(1 for ex in examples if cls._NPI_POLARITY_RE.search(ex))
        return (neg_count / len(examples)) >= 0.75

    @classmethod
    def _reconcile_adj_anchor_with_frame(
        cls,
        cloze_slot_frame: Optional[str],
        anchor: Optional[str],
        anchor_type: Optional[str],
    ) -> Tuple[Optional[str], Optional[str]]:
        """Reconcile an adjective item's `anchor`/`anchor_type` with its finalized `cloze_slot_frame`."""
        if not cloze_slot_frame or "____" not in cloze_slot_frame:
            return anchor, anchor_type
        if anchor_type in _ADJ_FRAME_SKIP_ANCHORS:
            return anchor, anchor_type

        after = cloze_slot_frame.split("____", 1)[1].strip()
        m_to = re.match(r"^to\s+(?:\[(verb)\]|([a-z]+))\b", after, re.I)
        if m_to:
            nxt2 = (m_to.group(2) or "").lower()
            is_inf = bool(m_to.group(1) or nxt2 == "do")
            if not is_inf and nxt2 and not nxt2.endswith("ing") and nxt2 not in _ADJ_FRAME_NON_VERB_AFTER_TO:
                if nxt2 in _ADJ_FRAME_COMMON_INF_VERBS:
                    is_inf = True
                elif hasattr(cls, "get_ldoce_entry"):
                    ent = cls.get_ldoce_entry(nxt2)
                    if isinstance(ent, dict) and str(ent.get("pos") or "").strip().lower() == "verb":
                        is_inf = True
            if is_inf:
                if anchor_type == "modified_noun":
                    return "to", "to_inf"
                return anchor, anchor_type

        m_first = re.match(r"^([a-z]+)\b", after, re.I)
        first_tok = m_first.group(1).lower() if m_first else ""
        if first_tok in _ADJ_FRAME_PREPS:
            if anchor_type in ("modified_noun", "verb_copula", "predicative", None, "", "collocation"):
                return first_tok, "prep"
            return anchor, anchor_type

        if not after or not first_tok or first_tok in _ADJ_FRAME_NON_NOUN_NEXT:
            if anchor_type == "modified_noun":
                if not after:
                    _before_toks = re.findall(r"[a-zA-Z]+", cloze_slot_frame.split("____", 1)[0])
                    _prev_tok = _before_toks[-1].lower() if _before_toks else ""
                    _non_noun_prev = {
                        "be", "is", "are", "was", "were", "been", "being", "am",
                        "become", "became", "feel", "felt", "seem", "seemed",
                        "look", "looked", "remain", "remained", "stay", "stayed",
                        "get", "got", "appear", "appeared", "sound", "sounded",
                        "grow", "grew", "very", "so", "quite", "rather", "too",
                        "more", "most", "extremely", "highly", "fairly", "as",
                    }
                    if (
                        _prev_tok
                        and _prev_tok not in _non_noun_prev
                        and not (len(_before_toks) >= 2 and _before_toks[-2].lower() == "to")
                    ):
                        return anchor, "modified_noun"
                return anchor, "verb_copula"
            return anchor, anchor_type

        if anchor_type in ("prep", "verb_copula", "predicative", "to_inf"):
            return first_tok, "modified_noun"
        return anchor, anchor_type

    @classmethod
    def _reconcile_verb_anchor_with_frame(
        cls,
        cloze_slot_frame: Optional[str],
        anchor: Optional[str],
        anchor_type: Optional[str],
    ) -> Tuple[Optional[str], Optional[str]]:
        """Reconcile a verb item's `anchor`/`anchor_type` with its finalized `cloze_slot_frame` (`sb_to_do` / `to_inf`)."""
        if not cloze_slot_frame or "____" not in cloze_slot_frame:
            return anchor, anchor_type
        if re.search(
            r"_{2,}\s+(?:\[?(?:someone|sb|person/group|something/someone|someone/something)\]?)\s+(?:not\s+)?to\s+(?:\[verb\]|[a-z]+)",
            cloze_slot_frame,
            flags=re.IGNORECASE,
        ):
            return "to", "sb_to_do"
        if re.search(
            r"_{2,}\s+(?:not\s+)?to\s+(?:\[verb\]|[a-z]+)",
            cloze_slot_frame,
            flags=re.IGNORECASE,
        ):
            return "to", "to_inf"
        return anchor, anchor_type

    @classmethod
    def _is_fallback_heavy_skeleton(cls, skel: Dict[str, Any]) -> Tuple[bool, int, List[str]]:
        """Evaluate Gate 3 fallback-heavy status on a skeleton after distractor proposal."""
        target_low = str(skel.get("target_word") or "").strip().lower()
        dist_list = [
            str(o)
            for o in (skel.get("prescribed_options") or [])
            if str(o).strip().lower() != target_low
        ]
        dist_meta = skel.get("distractor_mechanisms") or {}
        cloze_slot_frame = str(skel.get("cloze_slot_frame") or "").strip()
        anchor_downgrade = skel.get("anchor_downgrade")

        fallback_dist_count = sum(
            1 for d_w in dist_list if str(dist_meta.get(d_w) or "").endswith("fallback")
        )
        bare_frame_zero_content = bool(
            not cloze_slot_frame
            or re.match(
                r"^\.\.\.\s*(?:a|an|the|each|every|his|her|their|its|our|my|your|another)?\s*_{2,}\s*$",
                cloze_slot_frame,
                re.IGNORECASE,
            )
        )
        should_drop = bool(
            dist_list
            and (
                (anchor_downgrade == "sense_recognition" and fallback_dist_count == len(dist_list))
                or fallback_dist_count >= 2
                or (bare_frame_zero_content and fallback_dist_count >= 1)
            )
        )
        return should_drop, fallback_dist_count, dist_list

    @classmethod
    def is_object_experiencer_psych_verb(cls, lemma: str) -> bool:
        """Detect Object-Experiencer Psych-Verbs via LDOCE + WordNet dual signals (zero wordlists)."""
        w = (lemma or "").strip().lower()
        if not w or " " in w:
            return False
        wn = cls.get_wordnet()
        if not wn:
            return False
        v_syns = wn.synsets(w, "v")
        if not any(s.lexfile() in {"verb.emotion", "verb.cognition"} for s in v_syns if s.lexfile()):
            return False

        if w.endswith("e"):
            ed_form = w + "d"
        elif w.endswith("y") and len(w) > 2 and w[-2] not in "aeiou":
            ed_form = w[:-1] + "ied"
        else:
            ed_form = w + "ed"
        ed_ent = cls.get_ldoce_entry(ed_form) or {}
        has_ed_adj = (
            ed_ent.get("pos") == "adjective"
            or any((s.get("pos") or "").startswith("adj") for s in (ed_ent.get("senses") or []))
            or bool(cls.get_oald_ed_adj_entry(ed_form))
        )
        v_ent = cls.get_ldoce_entry(w) or {}
        v_epos = str(v_ent.get("pos") or "").lower()
        v_defs: List[str] = []
        for s in v_ent.get("senses") or []:
            s_pos = str(s.get("pos") or v_epos).lower()
            if not s_pos.startswith("v"):
                continue
            defn = str(s.get("definition") or "").lower()
            if defn:
                v_defs.append(defn)
            if len(v_defs) >= 2:
                break

        _psych_def_re = re.compile(
            r"\b(?:make someone (?:feel|want|laugh|smile|believe|think)|"
            r"if (?:someone or )?something \w+s? you|"
            r"feel|feeling|afraid|angry|annoyed|happy|unhappy|surprise|surprised|"
            r"interest|interested|confuse|confused|embarrass|ashamed|anxious|"
            r"attracted|upset|excited|bored|admiration|amused|frightened|shocked|laugh|smile)\b",
            re.IGNORECASE,
        )
        if not any(_psych_def_re.search(d) for d in v_defs):
            return False

        if has_ed_adj:
            return True

        return any(
            re.search(r"\bmake someone feel\b|\bif (?:someone or )?something \w+s? you\b", d)
            for d in v_defs
        )

    @classmethod
    def _psych_verb_lemma_from_ed_adj(cls, adj_word: str) -> Optional[str]:
        """Map an '-ed' participial adjective back to its Object-Experiencer Psych-Verb lemma."""
        w = (adj_word or "").strip().lower()
        if not w or " " in w or not w.endswith("ed") or len(w) < 5:
            return None
        cands = [w[:-1], w[:-2]]
        if w.endswith("ied") and len(w) > 4:
            cands.append(w[:-3] + "y")
        for cand in cands:
            if cand and cls.is_object_experiencer_psych_verb(cand):
                return cand
        return None

    @classmethod
    def _psych_verb_lemma_from_ing_adj(cls, adj_word: str) -> Optional[str]:
        """Map an '-ing' participial adjective back to its Object-Experiencer Psych-Verb lemma."""
        w = (adj_word or "").strip().lower()
        if not w or " " in w or not w.endswith("ing") or len(w) < 6:
            return None
        stem = w[:-3]
        cands = [stem, stem + "e"]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            cands.append(stem[:-1])
        for cand in cands:
            if cand and cls.is_object_experiencer_psych_verb(cand):
                return cand
        return None

    @classmethod
    def _get_psych_domain_pools(cls) -> Dict[str, List[str]]:
        """Build cached domain pools of Object-Experiencer Psych-Verbs and their -ed/-ing adjectives from PedLex."""
        cached = getattr(cls, "_psych_domain_pools_cache", None)
        if cached is not None:
            return cached
        pools: Dict[str, List[str]] = {"verb": [], "ed_adj": [], "ing_adj": []}
        if cls._ldoce_conn is None:
            cls.get_ldoce_entry("the")
        if not cls._ldoce_conn:
            cls._psych_domain_pools_cache = pools
            return pools
        try:
            cur = cls._ldoce_conn.cursor()
            if cls._ldoce_table_exists("pedlex_oald_pos_cefr"):
                cur.execute(
                    "SELECT word FROM pedlex_oald_pos_cefr WHERE pos = 'verb' AND min_cefr IN ('A1', 'A2', 'B1', 'B2', 'C1')"
                )
            else:
                cur.execute("SELECT word FROM ldoce WHERE pos_all LIKE '%verb%'")
            cand_verbs = [r[0].strip().lower() for r in cur.fetchall() if r[0] and r[0].isalpha()]
        except Exception:
            cand_verbs = []

        wn_pool = cls.get_wordnet()
        _causative_psych_re = re.compile(
            r"\b(?:make someone (?:feel|laugh|smile|extremely afraid|very angry)|"
            r"if (?:someone or )?something \w+s? you|"
            r"cause someone to feel|"
            r"give someone (?:great )?(?:satisfaction|enjoyment|pleasure)|"
            r"surprise someone|confuse someone|frighten)\b",
            re.IGNORECASE,
        )

        def _is_emotion_psych_verb(v: str) -> bool:
            if v == "affect" or not cls.is_object_experiencer_psych_verb(v):
                return False
            if wn_pool and not any(s.lexfile() == "verb.emotion" for s in wn_pool.synsets(v, "v") if s.lexfile()):
                return False
            v_ent = cls.get_ldoce_entry(v) or {}
            v_epos = str(v_ent.get("pos") or "").lower()
            for s in v_ent.get("senses") or []:
                s_pos = str(s.get("pos") or v_epos).lower()
                if s_pos.startswith("v"):
                    return bool(_causative_psych_re.search(str(s.get("definition") or "")))
            return False

        psych_verbs = sorted({v for v in cand_verbs if _is_emotion_psych_verb(v)})
        ed_adjs: List[str] = []
        ing_adjs: List[str] = []
        for v in psych_verbs:
            ed_f = v + "d" if v.endswith("e") else (v[:-1] + "ied" if v.endswith("y") and len(v) > 2 and v[-2] not in "aeiou" else v + "ed")
            ed_ent = cls.get_ldoce_entry(ed_f) or {}
            ed_exact = str(ed_ent.get("word") or "").strip().lower() == ed_f
            if (
                ed_exact and (
                    ed_ent.get("pos") == "adjective"
                    or any((s.get("pos") or "").startswith("adj") for s in (ed_ent.get("senses") or []))
                )
            ) or bool(cls.get_oald_ed_adj_entry(ed_f)):
                ed_adjs.append(ed_f)

            ing_f = (v[:-1] + "ing") if (v.endswith("e") and not v.endswith("ee")) else (v + "ing")
            ing_ent = cls.get_ldoce_entry(ing_f) or {}
            ing_exact = str(ing_ent.get("word") or "").strip().lower() == ing_f
            if ing_exact and (ing_ent.get("pos") == "adjective" or any((s.get("pos") or "").startswith("adj") for s in (ing_ent.get("senses") or []))):
                ing_adjs.append(ing_f)

        pools = {
            "verb": psych_verbs,
            "ed_adj": sorted(set(ed_adjs)),
            "ing_adj": sorted(set(ing_adjs)),
        }
        cls._psych_domain_pools_cache = pools
        return pools

    @classmethod
    def normalize_oald_pattern(
        cls,
        raw_pattern: str,
        *,
        is_cxn_family: bool = False,
    ) -> Optional[str]:
        """Normalize OALD 10 / LDOCE 6 pattern metasyntax into a clean intermediate frame."""
        pat = (raw_pattern or "").strip()
        if not pat:
            return None
        # Skip sentence-glued noise (e.g. "absurdly low/high Prices seem absurdly low to Western tourists.")
        if re.search(r"[.!?]\s+[A-Z]", pat) or re.search(
            r"\b[a-z/]+\s+[A-Z][a-z]+(?:\s+\S+){3,}[.!?]\s*$", pat
        ):
            return None

        # 1. Strip glosses and dialect/register labels
        p_clean = re.sub(r"\(\s*=[^)]*\)", "", pat)
        p_clean = re.sub(
            r"\b(?:American|British|Australian|North American)\s+English\b",
            "",
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(
            r"\b(?:formal|informal|spoken|written|technical|literary|dialect)\b",
            "",
            p_clean,
            flags=re.IGNORECASE,
        )
        # Missing space before opening paren (e.g. "it is agreed(that)…", excluding "a(n)")
        p_clean = re.sub(r"\b(?!a\()([a-zA-Z]+)\(", r"\1 (", p_clean)

        # 2. Ellipsis (`…` / `...`) normalization
        # Trailing ellipsis after `etc` -> `etc.`
        p_clean = re.sub(r"\betc\.?\s*(?:…|\.\.\.)+\.?", "etc.", p_clean, flags=re.IGNORECASE)
        # Trailing ellipsis after prepositions (inside parens or at end) -> `prep [something]`
        p_clean = re.sub(
            r"\b(from|to|into|of|in|on|with|for|about|at|by|as|against|over|under)\s*(?:…|\.\.\.)(?=\s|\)|$)",
            r"\1 [something]",
            p_clean,
            flags=re.IGNORECASE,
        )
        # Trailing ellipsis after clause introducers (`that…`, `whether…`, `if…`) -> strip ellipsis
        p_clean = re.sub(r"\b(that|whether|if)\s*(?:…|\.\.\.)(?=\s|\)|$)", r"\1", p_clean, flags=re.IGNORECASE)
        # Any remaining trailing ellipsis at end of pattern
        p_clean = re.sub(r"(?:…|\.\.\.)\s*$", "", p_clean).strip()
        # Reject mid-phrase gap ellipses (`a ... b`) for non-cxn patterns
        if not is_cxn_family and ("..." in p_clean or "…" in p_clean):
            return None

        # 3. `+` grammar meta-suffixes (before optional paren unwrapping so empty `()` can be cleaned)
        # Strip leading grammar-stub prefixes (e.g. "adv. + named", "prep. + there")
        p_clean = re.sub(
            r"^(?:adv|prep|adj|noun)\.?\s*\+\s*",
            "",
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(r"\+\s*noun\b\.?(?=\s|\)|$)", "[noun]", p_clean, flags=re.IGNORECASE)
        p_clean = re.sub(r"\+\s*adj\.?(?=\s|\)|$)", "[adj]", p_clean, flags=re.IGNORECASE)
        p_clean = re.sub(
            r"\+\s*(?:adv|prep|adj|noun|speech)(?:\.?/?\s*(?:adv|prep|adj|noun|speech))*\.?(?=\s|\)|$)",
            "",
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(r"\(\s*\)", "", p_clean)

        # 4. Optional parentheses `(...)` & leading `(be)`
        p_clean = re.sub(r"^\(\s*be\s*\)\s+", "be ", p_clean, flags=re.IGNORECASE)
        # Copula slashed with causative/transitive verb sharing an object slot
        # (e.g. "be/leave somebody scarred" -> "be scarred", never "be somebody scarred")
        p_clean = re.sub(
            r"^\s*(be|get|become)/[a-z]+\s+(?:somebody|someone|something|sb|sth)(?:/(?:somebody|someone|something|sb|sth))?\s+",
            r"\1 ",
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(
            r"\(\s*doing\s*\)\s+(?:something|\[sth\]|sth)\b",
            "[(doing) something]",
            p_clean,
            flags=re.IGNORECASE,
        )
        # Adjacent optional prepositional phrases: `(to somebody) (from something)` -> keep first, drop second PP
        p_clean = re.sub(
            r"\(([^()]+)\)\s*\((?:to|from|for|with|in|on|at|by|of|about|into|onto)\b[^()]*\)\s*$",
            r"\1",
            p_clean,
            flags=re.IGNORECASE,
        )
        # Strip trailing optional single-word particles in parentheses (e.g. `join (A and B) (up)` -> `join (A and B)`)
        # so optional dictionary particles are never forced as mandatory syntax.
        p_clean = re.sub(
            r"\s*\((?:up|down|out|in|on|off|away|back)\)\s*$",
            "",
            p_clean,
            flags=re.IGNORECASE,
        )
        # Unwrap remaining optional grammatical parens (`(A and B)`, `(to something)`, `(from [something])`)
        p_clean = re.sub(
            r"\((?!should\)|doing\))([^()]+)\)",
            r"\1",
            p_clean,
        )
        p_clean = re.sub(r"\s{2,}", " ", p_clean).strip()

        # 5. Comma / `etc.` enumerations
        # 5a. Infinitive verb enumerations: `to be, have, etc.` / `to see, find, learn, etc.` / `to see, find, learn, discover`
        p_clean = re.sub(
            r"\bto\s+[a-z]+(?:\s*,\s*[a-z]+)+(?:\s*,\s*etc\.?)?",
            "to [verb]",
            p_clean,
            flags=re.IGNORECASE,
        )
        # 5b. wh-clause / if-whether enumerations: `what, which, whether, etc.`, `if, whether, etc.`
        p_clean = re.sub(
            r"\bif\s*,\s*whether(?:\s*,\s*etc\.?)?",
            "whether [clause]",
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(
            r"\b(?:what|which|whether|how|where|when|why|who|if)(?:\s*,\s*(?:what|which|whether|how|where|when|why|who|if|that))+(?:\s*,\s*etc\.?)?",
            "[wh-clause]",
            p_clean,
            flags=re.IGNORECASE,
        )
        # 5c. Remaining `, etc.` / `etc.`
        p_clean = re.sub(r",?\s*\betc\.?(?=\s|$)", "", p_clean, flags=re.IGNORECASE)
        p_clean = re.sub(r"\[(verb|wh-clause|noun|adj)\]\.", r"[\1]", p_clean)
        p_clean = re.sub(r"\s{2,}", " ", p_clean).strip()

        # 6. Capital slot variables `A` / `B` (case-sensitive!)
        p_clean = re.sub(r"\bA\s+and\s+B\b", "[something] and [something]", p_clean)
        p_clean = re.sub(r"^(?:A|B)(?=\s+(?:is|are|was|were|be)\b)", "[something]", p_clean)
        p_clean = re.sub(
            r"(?<=\s)A(?=\s+(?:to|onto|into|from|with|for|and|or|in|on|at|over|under|as|against|through|across|away|up|down|out|off|back|by)\b|\s*$)",
            "[something]",
            p_clean,
        )
        p_clean = re.sub(r"(?<=\s)B(?=\s|$)", "[something]", p_clean)

        # 7. Slashed negative-modal pairs where one side fuses `not` (e.g. `cannot/could not` -> `cannot`)
        p_clean = re.sub(r"\bcannot/could\s+not\b", "cannot", p_clean, flags=re.IGNORECASE)
        p_clean = re.sub(r"\bcan/could\s+not\b", "cannot", p_clean, flags=re.IGNORECASE)
        p_clean = re.sub(r"\bwill/would\s+not\b", "will not", p_clean, flags=re.IGNORECASE)
        p_clean = re.sub(r"\b(?:cannot|can't|couldn't)\s+not\b", "cannot", p_clean, flags=re.IGNORECASE)

        return p_clean

    @classmethod
    def _project_dictionary_pattern_to_frame(
        cls,
        raw_pattern: str,
        final_target: str,
        base_word: str,
        canonical_pos: str,
        *,
        verb_form_tag: Optional[str] = None,
        is_plural_noun: bool = False,
        is_cxn_family: bool = False,
        resolved_obj_anim: str = "[someone/something]",
        nlp: Any = None,
    ) -> Optional[str]:
        """Project a native LDOCE / OALD pattern bundle into a normalized single-blank SlotFrame."""
        p_clean = cls.normalize_oald_pattern(raw_pattern, is_cxn_family=is_cxn_family)
        if not p_clean or len(p_clean.split()) < 2:
            return None
        if "/" in p_clean:
            _slash_parts = [sp.strip() for sp in p_clean.split("/") if sp.strip()]
            bw_l = (base_word or final_target or "").strip().lower()
            if (
                len(_slash_parts) >= 2
                and len(_slash_parts[0].split()) >= 2
                and bw_l
                and re.search(rf"\b{re.escape(bw_l)}\b", _slash_parts[1].lower())
            ):
                p_clean = _slash_parts[0]
        if not p_clean or len(p_clean.split()) < 2:
            return None

        # 2. Metasyntax placeholder unification
        p_clean = re.sub(
            r"\[(?:someone's|somebody's|sb's|one's)\]|(?<![\[/])\b(?:someone's|somebody's|sb's|one's|my|your|our)\b(?![\]/])",
            "[someone's]",
            p_clean,
            flags=re.IGNORECASE,
        )
        slash_obj_repl = (
            resolved_obj_anim
            if resolved_obj_anim in ("[someone]", "[something]", "[someone/something]", "[something/someone]")
            else "[someone/something]"
        )
        p_clean = re.sub(
            r"\[(?:sb/sth|sth/sb|somebody/something|something/somebody|someone/something|something/someone)(?:/(?:yourself|oneself|somebody|something|someone|sb|sth))*\]"
            r"|\b(?:somebody|something|someone|sb|sth)(?:/(?:somebody|something|someone|sb|sth|yourself|oneself))+\b",
            slash_obj_repl,
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(
            r"\b(in|of|about|with|from|for|to|on|at|by)\s+(?:something|sth)(?:/|\s+)doing\s+(?:something|sth)\b",
            r"\1 [something]",
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(r"\bdoing\s+(?:something|\[sth\])\b", "[doing something]", p_clean, flags=re.IGNORECASE)
        p_clean = re.sub(r"\[doing\s+sth\]", "[doing something]", p_clean, flags=re.IGNORECASE)
        sb_repl = "[sb]" if is_cxn_family else "[someone]"
        sth_repl = "[sth]" if is_cxn_family else "[something]"
        p_clean = re.sub(
            r"\[sb\]|(?<![\[/])\b(?:somebody|someone|sb)\b(?![\]/'])",
            sb_repl,
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(
            r"\[sth\]|(?<![\[/])\b(?:something|sth)\b(?![\]/])",
            sth_repl,
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(
            r"\bto\s+do\s+(?:something|\[something\]|\[sth\])",
            "to do [sth]",
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(
            r"\[(?!(?:sb|sth|someone|something|someone's|something/someone|someone/something|\(doing\) something|doing something|doing sth|V-base|verb|noun|adj|wh-clause|clause|close|great|special)\]).*?\]",
            "",
            p_clean,
            flags=re.IGNORECASE,
        )
        p_clean = re.sub(r"\s{2,}", " ", p_clean).strip()

        # 3. Resolve non-placeholder slash alternatives outside [...] (take first/highest-freq option)
        if "/" in p_clean:
            p_clean = re.sub(r"\b([a-z]+)(?:/[a-z]+)*/out\s+of\b", r"\1", p_clean, flags=re.IGNORECASE)
            p_clean = re.sub(
                r"(\[[^\]]+\])/(?:(?:with|by|for|to|in|on|at|of|from|about|as|into)\s+)?(?:\[[^\]]+\]|that\b|[a-z]+)",
                r"\1",
                p_clean,
                flags=re.IGNORECASE,
            )
            p_clean = re.sub(
                r"(?<!\[)\b([a-zA-Z'-]+)(?:/[a-zA-Z'-]+)+(?![a-zA-Z'\[\]/])",
                r"\1",
                p_clean,
            )

        # 4. Finite-ize leading `be ` (never emit raw `be ____`)
        p_clean = re.sub(
            r"^be\s+",
            "was " if verb_form_tag == "VBD" else "is ",
            p_clean,
            flags=re.IGNORECASE,
        ).strip()

        # 5. Single-blank masking (`count=1` only; reject missing-target or duplicate-target patterns)
        bw_low = (base_word or final_target or "").strip().lower()
        ft_low = (final_target or bw_low).strip().lower()
        w_lemma = nlp(bw_low)[0].lemma_.lower() if (nlp and bw_low and " " not in bw_low) else bw_low
        target_forms = set(cls.inflected_forms(bw_low)) | {bw_low, ft_low, w_lemma}
        if w_lemma and w_lemma != bw_low and " " not in w_lemma:
            target_forms |= set(cls.inflected_forms(w_lemma))
        sorted_forms = sorted((f for f in target_forms if f), key=len, reverse=True)
        if not sorted_forms:
            return None
        t_pat = r"\b(?:" + "|".join(re.escape(f) for f in sorted_forms) + r")\b"
        matches = list(re.finditer(t_pat, p_clean, flags=re.IGNORECASE))
        if len(matches) != 1:
            return None

        m = matches[0]
        frame = (p_clean[: m.start()] + "____" + p_clean[m.end() :]).strip()
        if is_plural_noun:
            frame = re.sub(r"\b(?:a|an)\s+_{2,}\b", "____", frame, flags=re.IGNORECASE).strip()
        if re.match(r"^(?:a|an|the|to)?\s*_{2,}\s*$", frame, flags=re.IGNORECASE):
            return None
        if re.search(r"\b(?:that|whether)\s*$", frame, flags=re.IGNORECASE):
            frame = f"{frame.rstrip()} [clause]"
        if not frame.startswith("...") and not frame.lower().startswith("it "):
            frame = f"... {frame}"
        return frame

    _NOUN_COLLOC_FANOUT_CACHE: Optional[Dict[Tuple[str, str], int]] = None
    _ADJ_COLLOC_FANOUT_CACHE: Optional[Dict[Tuple[str, str], int]] = None
    _VERB_COLLOC_FANOUT_CACHE: Optional[Dict[Tuple[str, str], int]] = None
    _ADV_COLLOC_FANOUT_CACHE: Optional[Dict[Tuple[str, str], int]] = None

    @classmethod
    def _ensure_colloc_fanout_caches(
        cls,
    ) -> Tuple[
        Dict[Tuple[str, str], int],
        Dict[Tuple[str, str], int],
        Dict[Tuple[str, str], int],
        Dict[Tuple[str, str], int],
    ]:
        """Lazily scan `ldoce` once to count distinct noun/adj/verb/adv headwords sharing each (bucket, cue)."""
        if (
            cls._NOUN_COLLOC_FANOUT_CACHE is not None
            and cls._ADJ_COLLOC_FANOUT_CACHE is not None
            and cls._VERB_COLLOC_FANOUT_CACHE is not None
            and cls._ADV_COLLOC_FANOUT_CACHE is not None
        ):
            return (
                cls._NOUN_COLLOC_FANOUT_CACHE,
                cls._ADJ_COLLOC_FANOUT_CACHE,
                cls._VERB_COLLOC_FANOUT_CACHE,
                cls._ADV_COLLOC_FANOUT_CACHE,
            )
        if hasattr(cls, "_is_ldoce_disabled") and cls._is_ldoce_disabled():
            return {}, {}, {}, {}
        if getattr(cls, "_ldoce_conn", None) is None and hasattr(cls, "get_ldoce_entry"):
            cls.get_ldoce_entry("the")
        conn = getattr(cls, "_ldoce_conn", None)
        if conn is None:
            return {}, {}, {}, {}
        noun_buckets = ("verb_obj", "subj_verb", "adjective", "noun_mod", "noun_after")
        adj_buckets = ("with_nouns", "adverb")
        verb_buckets = ("obj_nouns", "subj_nouns", "adverb")
        adv_buckets = ("verbs", "adjective")
        noun_counts: Counter = Counter()
        adj_counts: Counter = Counter()
        verb_counts: Counter = Counter()
        adv_counts: Counter = Counter()
        try:
            for w, dj in conn.execute("SELECT word, data_json FROM ldoce"):
                if not dj or not w or " " in w:
                    continue
                try:
                    data = json.loads(dj)
                except Exception:
                    continue
                seen_noun: Set[Tuple[str, str]] = set()
                seen_adj: Set[Tuple[str, str]] = set()
                seen_verb: Set[Tuple[str, str]] = set()
                seen_adv: Set[Tuple[str, str]] = set()
                for s in (data.get("senses") or []):
                    if not isinstance(s, dict):
                        continue
                    colls = s.get("collocations")
                    if not isinstance(colls, dict):
                        continue
                    sp = str(s.get("pos") or "").strip().lower()
                    if sp in ("noun", "n"):
                        for bk in noun_buckets:
                            for raw_it in (colls.get(bk) or []):
                                cue = re.sub(r"\s+", " ", str(raw_it or "").strip().lower())
                                if cue:
                                    seen_noun.add((bk, cue))
                    elif sp in ("adjective", "adj"):
                        for bk in adj_buckets:
                            for raw_it in (colls.get(bk) or []):
                                cue = re.sub(r"\s+", " ", str(raw_it or "").strip().lower())
                                if cue:
                                    seen_adj.add((bk, cue))
                    elif sp in ("verb", "v"):
                        for bk in verb_buckets:
                            for raw_it in (colls.get(bk) or []):
                                cue = re.sub(r"\s+", " ", str(raw_it or "").strip().lower())
                                if cue:
                                    seen_verb.add((bk, cue))
                    elif sp in ("adverb", "adv"):
                        for bk in adv_buckets:
                            for raw_it in (colls.get(bk) or []):
                                cue = re.sub(r"\s+", " ", str(raw_it or "").strip().lower())
                                if cue:
                                    seen_adv.add((bk, cue))
                for pair in seen_noun:
                    noun_counts[pair] += 1
                for pair in seen_adj:
                    adj_counts[pair] += 1
                for pair in seen_verb:
                    verb_counts[pair] += 1
                for pair in seen_adv:
                    adv_counts[pair] += 1
        except Exception:
            return {}, {}, {}, {}
        cls._NOUN_COLLOC_FANOUT_CACHE = dict(noun_counts)
        cls._ADJ_COLLOC_FANOUT_CACHE = dict(adj_counts)
        cls._VERB_COLLOC_FANOUT_CACHE = dict(verb_counts)
        cls._ADV_COLLOC_FANOUT_CACHE = dict(adv_counts)
        return (
            cls._NOUN_COLLOC_FANOUT_CACHE,
            cls._ADJ_COLLOC_FANOUT_CACHE,
            cls._VERB_COLLOC_FANOUT_CACHE,
            cls._ADV_COLLOC_FANOUT_CACHE,
        )

    @classmethod
    def _get_noun_colloc_fanout(cls) -> Dict[Tuple[str, str], int]:
        """Return distinct single-word noun fan-out counts per (bucket, cue) in pedlex.db."""
        return cls._ensure_colloc_fanout_caches()[0]

    @classmethod
    def _get_adj_colloc_fanout(cls) -> Dict[Tuple[str, str], int]:
        """Return distinct single-word adjective fan-out counts per (bucket, cue) in pedlex.db."""
        return cls._ensure_colloc_fanout_caches()[1]

    @classmethod
    def _get_verb_colloc_fanout(cls) -> Dict[Tuple[str, str], int]:
        """Return distinct single-word verb fan-out counts per (bucket, cue) in pedlex.db."""
        return cls._ensure_colloc_fanout_caches()[2]

    @classmethod
    def _get_adv_colloc_fanout(cls) -> Dict[Tuple[str, str], int]:
        """Return distinct single-word adverb fan-out counts per (bucket, cue) in pedlex.db."""
        return cls._ensure_colloc_fanout_caches()[3]

    @classmethod
    def _project_sense_minimal_slot(
        cls,
        locked_sense: Optional[Dict[str, Any]],
        final_target: str,
        base_word: str,
        canonical_pos: str,
        *,
        distractors: Optional[List[str]] = None,
        is_plural_noun: bool = False,
        is_pure_uncountable: bool = False,
        has_mixed_vc_initials: bool = False,
        is_attributive_only_adj: bool = False,
        best_pattern: Optional[str] = None,
        only_example_fragments: bool = False,
        allow_left_prep_fallback: bool = True,
    ) -> Optional[str]:
        """Rescue missing/downgraded slot frames using OALD sense-locked minimal collocations.

        Priority:
          1. `locked_sense["example_fragments"]` (100% sense-locked, slash-expanded).
          2. `N to do something` left-boundary completion for nouns (preserves infinitive valency).
          3. IDF-sorted open-class collocations (`noun_after`, `subj_verb`, `verb_obj`,
             `adjective`, `with_nouns`, `obj_nouns`, `subj_nouns`, `verbs`, `adverb`).

        Note: `locked_sense["collocations"]["phrases"]` is intentionally excluded from
        single-word slot projection across all POS because OALD stores fixed idioms,
        binomials, and set phrases there (e.g., `pen and ink`, `absent without leave`).
        """
        if not isinstance(locked_sense, dict) or not final_target or not base_word:
            return None
        ft_low = final_target.strip().lower()
        bw_low = base_word.strip().lower()
        dist_lows = {str(d or "").strip().lower() for d in (distractors or []) if str(d or "").strip()}
        target_forms = [ft_low] if ft_low != bw_low else [bw_low]
        t_pat = r"\b(?:" + "|".join(re.escape(f) for f in target_forms) + r")\b"
        _stop = {
            "the", "a", "an", "to", "in", "on", "at", "of", "for", "with",
            "by", "from", "as", "is", "was", "are", "were", "be", "been",
            "being", "no", "not", "your", "his", "her", "their", "its", "our",
        }

        def _expand_slash_variants(raw_phrase: str) -> List[str]:
            s = re.sub(r"\s+", " ", str(raw_phrase or "")).strip()
            if not s or "..." in s or "…" in s or re.search(r"\d", s):
                return []
            s = re.sub(
                r"\b(?:somebody|someone|sb)[’']s\b",
                "[someone's]",
                s,
                flags=re.IGNORECASE,
            )
            if re.search(r"\b(?:i|my|me|you|your)\b", s, re.IGNORECASE):
                return []
            m_sl = re.search(r"([a-zA-Z'-]+(?:/[a-zA-Z'-]+)+)", s)
            if not m_sl:
                return [s]
            alts = [a.strip() for a in m_sl.group(1).split("/") if a.strip()]
            out: List[str] = []
            for alt in alts:
                cand = s[: m_sl.start()] + alt + s[m_sl.end() :]
                cand = re.sub(r"\b([a-zA-Z'-]+)(?:/[a-zA-Z'-]+)+", r"\1", cand)
                out.append(cand)
            return out

        def _mask_and_validate(cand: str) -> Optional[Tuple[int, str]]:
            words = cand.split()
            if not (2 <= len(words) <= 6):
                return None
            # Proper-noun guard: reject capitalized words (except sentence-initial function words)
            _init_func = {"A", "An", "The", "To", "In", "On", "At"}
            for w_idx, w_tok in enumerate(words):
                if w_tok[:1].isupper() and not (w_idx == 0 and w_tok in _init_func):
                    return None
            matches = list(re.finditer(t_pat, cand, flags=re.IGNORECASE))
            if len(matches) != 1:
                return None
            m = matches[0]
            frame = (cand[: m.start()] + "____" + cand[m.end() :]).strip()
            if canonical_pos == "verb" and ft_low != bw_low:
                frame = re.sub(r"^to\s+", "", frame, flags=re.IGNORECASE).strip()
            if is_plural_noun:
                frame = re.sub(r"\b(?:a|an)\s+_{2,}\b", "____", frame, flags=re.IGNORECASE).strip()
            elif has_mixed_vc_initials and canonical_pos in ("noun", "adj"):
                frame = re.sub(r"\b(?:a|an)\s+_{2,}\b", "a(n) ____", frame, flags=re.IGNORECASE).strip()
            if canonical_pos == "noun" and is_pure_uncountable:
                if re.search(r"\b(?:a|an|a\(n\))\s+_{2,}\b", frame, flags=re.IGNORECASE):
                    return None
            if canonical_pos == "adj":
                after_blank = frame.split("____", 1)[1] if "____" in frame else ""
                after_words = re.findall(r"[a-z]+", after_blank.lower())
                if is_attributive_only_adj and not after_words:
                    return None
                if not after_words:
                    before_blank = frame.split("____", 1)[0].lower()
                    before_content = [t for t in re.findall(r"[a-z]+", before_blank) if t not in _stop]
                    _deg_advs = {
                        "very", "quite", "really", "rather", "fairly", "pretty",
                        "little", "bit", "slightly", "extremely", "highly", "so", "too",
                    }
                    _link_verbs = {
                        "remain", "stay", "keep", "become", "seem", "feel",
                        "look", "sound", "grow", "turn",
                    }
                    if before_content and all(t in _deg_advs for t in before_content) and not any(t in _link_verbs for t in before_content):
                        return None
            if re.match(r"^(?:a|an|a\(n\)|the|to)?\s*_{2,}\s*$", frame, flags=re.IGNORECASE):
                return None
            if not frame.startswith("..."):
                frame = f"... {frame}"
            non_blank = re.sub(r"_{2,}", " ", frame).lower()
            if any(re.search(rf"\b{re.escape(dl)}\b", non_blank) for dl in dist_lows):
                return None
            if not cls.validate_cloze_slot_frame_roundtrip(frame, final_target, canonical_pos)[0]:
                return None
            # Reject pre-nominal compound modifier slots for nouns (e.g. 'a ____ conversation' where adjectives collide).
            # Exempt verbs attested in this sense's own `subj_verb` collocations (e.g. 'the telephone rings' where spaCy mis-tags 'rings' as NNS).
            if canonical_pos == "noun" and hasattr(cls, "get_spacy"):
                _sv_heads = {
                    str(sv).strip().lower().split()[0]
                    for sv in ((locked_sense.get("collocations") or {}).get("subj_verb") or ())
                    if str(sv).strip()
                }
                try:
                    _probe = re.sub(r"^\.\.\.\s*", "", frame).replace("____", final_target)
                    _probe = re.sub(r"\ba\(n\)\b", "a", _probe, flags=re.IGNORECASE)
                    _doc = cls.get_spacy()(_probe)
                    if any(
                        tok.text.lower() in (ft_low, bw_low)
                        and tok.dep_ == "compound"
                        and tok.head.lemma_.lower() not in _sv_heads
                        and (not hasattr(cls, "_surface_lemma") or (cls._surface_lemma(tok.head.text.lower()) or "") not in _sv_heads)
                        for tok in _doc
                    ):
                        return None
                except Exception:
                    pass
            # Score double-key collisions against distractors using nearest content neighbor
            content_toks = [t for t in re.findall(r"[a-z]{3,}", non_blank) if t not in _stop]
            col_cnt = 0
            if content_toks and dist_lows:
                nb = content_toks[0]
                atype = "verb" if canonical_pos == "noun" else "collocation"
                for dl in dist_lows:
                    has_sc, _ = cls.evaluate_syntactic_slot_clash(
                        bw_low, dl, anchor=nb, anchor_type=atype, pos=canonical_pos
                    )
                    if not has_sc and cls.double_key_collision(
                        bw_low, dl, anchor=nb, anchor_type=atype, pos=canonical_pos
                    )[0]:
                        col_cnt += 1
            return (col_cnt, frame)

        def _pick_best(raw_list: List[str]) -> Optional[str]:
            scored: List[Tuple[int, int, str]] = []
            idx = 0
            for raw_item in raw_list:
                for variant in _expand_slash_variants(raw_item):
                    res = _mask_and_validate(variant)
                    if res is not None:
                        scored.append((res[0], idx, res[1]))
                        idx += 1
                        if res[0] == 0:
                            return res[1]
            if scored:
                scored.sort(key=lambda x: (x[0], x[1]))
                return scored[0][2]
            return None

        # Tier 1: OALD sense-locked example_fragments
        frags = [str(f).strip() for f in (locked_sense.get("example_fragments") or []) if str(f).strip()]
        if frags:
            hit = _pick_best(frags)
            if hit:
                return hit
        if only_example_fragments:
            return None

        # OALD `collocations.phrases` stores fixed set phrases/idioms/binomials (e.g. 'pen and ink',
        # 'absent without leave') and must NOT be projected as single-word cloze frames.
        col_dict = locked_sense.get("collocations")

        # Tier 2B+: `N to do something` left-boundary completion for nouns (preserve infinitive valency)
        if canonical_pos == "noun" and best_pattern and re.search(r"\bto\s+(?:do\s+something|\[verb\])", best_pattern, re.I):
            cands: List[str] = []
            prep_list = (
                [str(p).strip().lower() for p in (col_dict.get("preposition") or [])]
                if isinstance(col_dict, dict)
                else []
            )
            for p_col in prep_list:
                m_pc = re.match(rf"^([a-z]+)\s+{re.escape(bw_low)}$", p_col)
                if m_pc:
                    prep_w = m_pc.group(1)
                    cands.append(f"... {prep_w} no ____ to [verb]")
                    cands.append(f"... {prep_w} ____ to [verb]")
            if is_pure_uncountable:
                cands.append("... the ____ to [verb]")
            elif not is_plural_noun:
                cands.append("... a(n) ____ to [verb]" if has_mixed_vc_initials else "... a ____ to [verb]")
                cands.append("... the ____ to [verb]")
            for c_frame in cands:
                if cls.validate_cloze_slot_frame_roundtrip(c_frame, final_target, canonical_pos)[0]:
                    return c_frame

        # Tier 2B: Sense-locked OALD `patterns` prepositional frames strictly outrank secondary `collocations["preposition"]`
        # (e.g. `inadequate for something` beats `collocations.preposition=['at', 'for']`;
        #  `plea for something` beats `collocations.preposition=['despite a/the plea', 'plea by', 'plea from']`).
        if canonical_pos in ("adj", "noun"):
            _pat_pool: List[str] = []
            if best_pattern:
                _pat_pool.append(str(best_pattern).strip())
            for _p_item in (locked_sense.get("patterns") or []):
                _ps = str(_p_item or "").strip()
                if _ps and _ps not in _pat_pool:
                    _pat_pool.append(_ps)
            _pat_cands: List[str] = []
            for _ps in _pat_pool:
                _ps_clean = re.sub(r"\([^)]*\)", " ", _ps)
                _ps_clean = re.sub(r"\s+", " ", _ps_clean).strip().lower()
                if canonical_pos == "adj" and not is_attributive_only_adj:
                    _m_pa = re.match(
                        rf"^{re.escape(bw_low)}\s+(to|with|from|for|in|on|at|about|of|by)\s+(?:something|somebody|someone|sth|sb)\b",
                        _ps_clean,
                    )
                    if _m_pa:
                        _pat_cands.append(f"is {ft_low} {_m_pa.group(1)} [something]")
                elif canonical_pos == "noun":
                    _m_pn = re.match(
                        rf"^{re.escape(bw_low)}\s+(to|with|from|for|in|on|at|about|by)\s+(?:something|somebody|someone|sth|sb)\b",
                        _ps_clean,
                    )
                    if _m_pn:
                        _det_p = "" if (is_plural_noun or is_pure_uncountable) else ("a(n) " if has_mixed_vc_initials else "a ")
                        _pat_cands.append(f"{_det_p}{ft_low} {_m_pn.group(1)} [something]")
            if _pat_cands:
                _pat_hit = _pick_best(_pat_cands)
                if _pat_hit:
                    return _pat_hit

        # Tier 2C: Informative OALD collocations synthesis (preposition, noun verb_obj / adjective)
        # Never synthesize trivial `very ____` or `be ____` for adjectives.
        # Allow narrow shared sibling-sense clusters (1-3 indices); block wide shared boxes.
        is_shared_col = bool(locked_sense.get("is_shared_snippet"))
        shared_indices = locked_sense.get("shared_sense_indices") or []
        allow_shared_col = (
            is_shared_col
            and isinstance(shared_indices, (list, tuple))
            and 1 <= len(shared_indices) <= 3
        )
        if isinstance(col_dict, dict) and (not is_shared_col or allow_shared_col):
            _cefr_ok_set = {"A1", "A2", "B1", "B2"}

            def _is_accessible_colloc_word(w_cand: str) -> bool:
                toks_c = re.findall(r"[a-z]+", w_cand.lower())
                if not toks_c:
                    return False
                if hasattr(cls, "get_cefr_level"):
                    for tk_c in toks_c:
                        lvl = cls.get_cefr_level(tk_c)
                        if lvl and str(lvl).upper() not in _cefr_ok_set:
                            return False
                return True

            synth_cands: List[str] = []
            right_prep_cands: List[Tuple[int, str]] = []
            left_prep_cands: List[str] = []
            attested_preps: Set[str] = set()
            if canonical_pos == "noun":
                for pat_p in (locked_sense.get("patterns") or []):
                    m_pat_p = re.match(
                        rf"^{re.escape(bw_low)}\s+([a-z]+)\b",
                        re.sub(r"\s+", " ", str(pat_p or "")).strip().lower(),
                    )
                    if m_pat_p and m_pat_p.group(1) != "of":
                        attested_preps.add(m_pat_p.group(1))
                if hasattr(cls, "get_valency_profile"):
                    try:
                        vp = cls.get_valency_profile(bw_low, pos="noun")
                        if vp and vp.bbi_post_preps:
                            attested_preps.update(p for p in vp.bbi_post_preps if p != "of")
                    except Exception:
                        pass
            # 2C-1: Preposition collocations — for nouns, split right-valency (N + prep) from left-prep (prep + N) fallback
            for p_raw in (col_dict.get("preposition") or []):
                p_str = re.sub(r"\s+", " ", str(p_raw or "")).strip().lower()
                if not p_str or "..." in p_str or "…" in p_str:
                    continue
                if "/" in p_str:
                    p_str = re.sub(r"\b([a-z]+)(?:/[a-z]+)+\b", r"\1", p_str)
                if canonical_pos == "noun":
                    if re.search(rf"\b{re.escape(bw_low)}\b", p_str):
                        if p_str.startswith(bw_low + " "):
                            prep_tail = p_str[len(bw_low) :].strip()
                            head_prep = prep_tail.split()[0] if prep_tail else ""
                            det_p = "" if (is_plural_noun or is_pure_uncountable) else ("a(n) " if has_mixed_vc_initials else "a ")
                            prio_p = 0 if head_prep in attested_preps else (2 if head_prep == "of" else 1)
                            right_prep_cands.append((prio_p, f"{det_p}{ft_low} {prep_tail} [something]"))
                        else:
                            left_prep_cands.append(p_str.replace(bw_low, ft_low, 1))
                elif canonical_pos == "adj" and not is_attributive_only_adj:
                    if re.fullmatch(r"(?:to|with|from|for|in|on|at|about|of|by)", p_str):
                        synth_cands.append(f"is {ft_low} {p_str} [something]")
            right_prep_cands.sort(key=lambda x: x[0])
            right_prep_cands = [c for _, c in right_prep_cands]

            # 2C-2 (Noun): right-valency > noun_after / subj_verb > IDF-sorted verb_obj / noun_mod / adjective > left-prep fallback
            if canonical_pos == "noun":
                fanout = cls._get_noun_colloc_fanout()
                noun_after_scored: List[Tuple[int, str]] = []
                for n_raw in (col_dict.get("noun_after") or []):
                    n_str = re.sub(r"\s+", " ", str(n_raw or "")).strip().lower()
                    if not n_str or "/" in n_str or "-" in n_str or len(n_str.split()) != 1:
                        continue
                    if not _is_accessible_colloc_word(n_str):
                        continue
                    noun_after_scored.append((fanout.get(("noun_after", n_str), 999), f"{n_str} {ft_low}"))
                noun_after_scored.sort(key=lambda x: x[0])

                _subj_light_verbs = {
                    "be", "have", "get", "go", "come", "seem", "become", "exist", "occur", "happen", "appear",
                }
                subj_verb_scored: List[Tuple[int, str]] = []
                for sv_raw in (col_dict.get("subj_verb") or []):
                    sv_str = re.sub(r"\s+", " ", str(sv_raw or "")).strip().lower()
                    if not sv_str or "/" in sv_str or re.search(r"\b(?:somebody|someone|something|sb|sth)\b", sv_str):
                        continue
                    sv_parts = sv_str.split()
                    if not (1 <= len(sv_parts) <= 2) or sv_parts[0] in _subj_light_verbs or not _is_accessible_colloc_word(sv_str):
                        continue
                    v0 = sv_parts[0]
                    # Keep base verb for plural nouns (natural S-V agreement, avoids lie->lay homograph);
                    # use narrative past tense (VBD) for singular/uncountable nouns.
                    if is_plural_noun:
                        v0_inf = v0
                    else:
                        v0_inf = (cls._inflect_verb(v0, "VBD") or v0) if hasattr(cls, "_inflect_verb") else v0
                    sv_phrase = " ".join([v0_inf] + sv_parts[1:])
                    det_sv = "" if (is_plural_noun or is_pure_uncountable) else "the "
                    subj_verb_scored.append((fanout.get(("subj_verb", sv_str), 999), f"{det_sv}{ft_low} {sv_phrase}"))
                subj_verb_scored.sort(key=lambda x: x[0])

                idf_scored: List[Tuple[int, int, str]] = []
                _light_verbs = {"be", "have", "get", "do", "make", "take", "give"}
                for v_raw in (col_dict.get("verb_obj") or col_dict.get("verbs") or []):
                    v_str = re.sub(r"\s+", " ", str(v_raw or "")).strip().lower()
                    if not v_str or "/" in v_str or re.search(r"\b(?:somebody|someone|something|sb|sth)\b", v_str):
                        continue
                    if len(v_str.split()) > 2 or v_str in _light_verbs or not _is_accessible_colloc_word(v_str):
                        continue
                    det_v = "" if (is_plural_noun or is_pure_uncountable) else ("a(n) " if has_mixed_vc_initials else "a ")
                    idf_scored.append((fanout.get(("verb_obj", v_str), 999), 0, f"{v_str} {det_v}{ft_low}"))
                for a_raw in (col_dict.get("adjective") or []):
                    a_str = re.sub(r"\s+", " ", str(a_raw or "")).strip().lower()
                    if not a_str or "/" in a_str or "-" in a_str or len(a_str.split()) != 1:
                        continue
                    if not _is_accessible_colloc_word(a_str):
                        continue
                    if is_plural_noun or is_pure_uncountable:
                        a_phrase = f"{a_str} {ft_low}"
                    else:
                        art_a = "an" if a_str[0] in "aeiou" else "a"
                        a_phrase = f"{art_a} {a_str} {ft_low}"
                    idf_scored.append((fanout.get(("adjective", a_str), 999), 2, a_phrase))
                idf_scored.sort(key=lambda x: (x[0], x[1]))

                synth_cands = (
                    right_prep_cands
                    + [p for _, p in noun_after_scored]
                    + [p for _, p in subj_verb_scored]
                    + [p for _, _, p in idf_scored]
                    + (left_prep_cands if allow_left_prep_fallback else [])
                )

            # 2C-3: Adjective `with_nouns` (IDF-sorted ascending) + 2C-4: specific linking verbs / low-fanout adverbs
            if canonical_pos == "adj":
                adj_fanout = cls._get_adj_colloc_fanout()
                _adj_gram_low = str(locked_sense.get("grammar") or "").lower()
                _is_pred_only = "not before noun" in _adj_gram_low or "usually after verb" in _adj_gram_low
                if not _is_pred_only:
                    wn_scored: List[Tuple[int, str]] = []
                    for n_raw in (col_dict.get("with_nouns") or []):
                        n_str = re.sub(r"\s+", " ", str(n_raw or "")).strip().lower()
                        if not n_str or "/" in n_str or "-" in n_str or len(n_str.split()) != 1:
                            continue
                        if not _is_accessible_colloc_word(n_str):
                            continue
                        n_is_unc = bool(
                            hasattr(cls, "_is_primarily_uncountable_noun")
                            and cls._is_primarily_uncountable_noun(n_str)
                        )
                        if n_is_unc:
                            n_phrase = f"{ft_low} {n_str}"
                        elif has_mixed_vc_initials:
                            n_phrase = f"a(n) {ft_low} {n_str}"
                        else:
                            art_adj = "an" if ft_low[:1] in "aeiou" else "a"
                            n_phrase = f"{art_adj} {ft_low} {n_str}"
                        wn_scored.append((adj_fanout.get(("with_nouns", n_str), 999), n_phrase))
                    wn_scored.sort(key=lambda x: x[0])
                    synth_cands.extend(p for _, p in wn_scored)

                # 2C-4: Specific linking verbs & ultra-specific collocation adverbs (fan-out <= 5)
                if not is_attributive_only_adj:
                    _specific_link_verbs = {"remain", "stay", "fall", "grow", "prove", "turn", "keep"}
                    for v_raw in (col_dict.get("verbs") or []):
                        v_str = re.sub(r"\s+", " ", str(v_raw or "")).strip().lower()
                        if v_str in _specific_link_verbs and _is_accessible_colloc_word(v_str):
                            synth_cands.append(f"{v_str} {ft_low}")
                adv_scored: List[Tuple[int, str]] = []
                for adv_raw in (col_dict.get("adverb") or []):
                    adv_str = re.sub(r"\s+", " ", str(adv_raw or "")).strip().lower()
                    if not adv_str or "/" in adv_str or "-" in adv_str or len(adv_str.split()) != 1:
                        continue
                    if not _is_accessible_colloc_word(adv_str):
                        continue
                    adv_fo = adj_fanout.get(("adverb", adv_str), 999)
                    if adv_fo <= 5:
                        adv_scored.append((adv_fo, f"{adv_str} {ft_low}"))
                adv_scored.sort(key=lambda x: x[0])
                synth_cands.extend(p for _, p in adv_scored)

            # 2C-V: Verb `obj_nouns` > `subj_nouns` > ultra-specific `adverb` (fan-out <= 3).
            # Never use `verb_obj` for verbs (contains modals/catenatives like 'can', 'must', 'want to').
            if canonical_pos == "verb":
                verb_fanout = cls._get_verb_colloc_fanout()
                obj_scored: List[Tuple[int, str]] = []
                for n_raw in (col_dict.get("obj_nouns") or []):
                    n_str = re.sub(r"\s+", " ", str(n_raw or "")).strip().lower()
                    if not n_str or "/" in n_str or "-" in n_str or len(n_str.split()) != 1:
                        continue
                    if not _is_accessible_colloc_word(n_str):
                        continue
                    n_unc = bool(
                        hasattr(cls, "_is_primarily_uncountable_noun")
                        and cls._is_primarily_uncountable_noun(n_str)
                    )
                    n_phrase = f"{ft_low} {n_str}" if n_unc else f"{ft_low} the {n_str}"
                    obj_scored.append((verb_fanout.get(("obj_nouns", n_str), 999), n_phrase))
                obj_scored.sort(key=lambda x: x[0])
                synth_cands.extend(p for _, p in obj_scored)

                if not ft_low.endswith("ing"):
                    subj_scored: List[Tuple[int, str]] = []
                    for n_raw in (col_dict.get("subj_nouns") or []):
                        n_str = re.sub(r"\s+", " ", str(n_raw or "")).strip().lower()
                        if not n_str or "/" in n_str or "-" in n_str or len(n_str.split()) != 1:
                            continue
                        if not _is_accessible_colloc_word(n_str):
                            continue
                        n_unc = bool(
                            hasattr(cls, "_is_primarily_uncountable_noun")
                            and cls._is_primarily_uncountable_noun(n_str)
                        )
                        n_phrase = f"{n_str} {ft_low}" if n_unc else f"the {n_str} {ft_low}"
                        subj_scored.append((verb_fanout.get(("subj_nouns", n_str), 999), n_phrase))
                    subj_scored.sort(key=lambda x: x[0])
                    synth_cands.extend(p for _, p in subj_scored)

                _ls_gram = str(locked_sense.get("grammar") or "").lower()
                _vp_v = cls.get_valency_profile(bw_low, pos="verb") if hasattr(cls, "get_valency_profile") else None
                _is_vt_gram = bool(
                    re.search(r"\btransitive\b", _ls_gram) and not re.search(r"\bintransitive\b", _ls_gram)
                )
                _is_vt_bbi = bool(
                    _vp_v
                    and ("tr" in _vp_v.comp_patterns or "D" in _vp_v.verb_codes)
                    and not _vp_v.has_verb_code("I")
                    and not _vp_v.bbi_post_preps
                )
                _can_i_verb = not ((_is_vt_gram or _is_vt_bbi) and not ft_low.endswith("ed"))
                v_adv_scored: List[Tuple[int, str]] = []
                for adv_raw in ((col_dict.get("adverb") or []) if _can_i_verb else []):
                    adv_str = re.sub(r"\s+", " ", str(adv_raw or "")).strip().lower()
                    if not adv_str or "/" in adv_str or "-" in adv_str or len(adv_str.split()) != 1:
                        continue
                    if not _is_accessible_colloc_word(adv_str):
                        continue
                    adv_fo = verb_fanout.get(("adverb", adv_str), 999)
                    if adv_fo <= 3:
                        v_adv_scored.append((adv_fo, f"{ft_low} {adv_str}"))
                v_adv_scored.sort(key=lambda x: x[0])
                synth_cands.extend(p for _, p in v_adv_scored)

            # 2C-Adv: Adverb `verbs` (narrative past VBD) & `adjective` merged and sorted by ascending fan-out
            if canonical_pos == "adv":
                adv_fanout = cls._get_adv_colloc_fanout()
                _adv_light_verbs = {
                    "be", "have", "get", "do", "make", "say", "go", "come",
                    "look", "seem", "feel", "become", "take", "give",
                }
                adv_pair_scored: List[Tuple[int, int, str]] = []
                for v_raw in (col_dict.get("verbs") or []):
                    v_str = re.sub(r"\s+", " ", str(v_raw or "")).strip().lower()
                    if not v_str or "/" in v_str or "-" in v_str or len(v_str.split()) != 1:
                        continue
                    if v_str in _adv_light_verbs or not _is_accessible_colloc_word(v_str):
                        continue
                    v_past = (cls._inflect_verb(v_str, "VBD") or v_str) if hasattr(cls, "_inflect_verb") else v_str
                    adv_pair_scored.append((adv_fanout.get(("verbs", v_str), 999), 0, f"{v_past} {ft_low}"))
                for a_raw in (col_dict.get("adjective") or []):
                    a_str = re.sub(r"\s+", " ", str(a_raw or "")).strip().lower()
                    if not a_str or "/" in a_str or "-" in a_str or len(a_str.split()) != 1:
                        continue
                    if not _is_accessible_colloc_word(a_str):
                        continue
                    adv_pair_scored.append((adv_fanout.get(("adjective", a_str), 999), 1, f"{ft_low} {a_str}"))
                adv_pair_scored.sort(key=lambda x: (x[0], x[1]))
                synth_cands.extend(p for _, _, p in adv_pair_scored)

            if synth_cands:
                if allow_shared_col:
                    sense_evidence_txt = " ".join(
                        [str(locked_sense.get("definition") or "")]
                        + [str(e) for e in (locked_sense.get("examples") or [])]
                    ).lower()
                    _ev_toks = set(re.findall(r"[a-z]{3,}", sense_evidence_txt))
                    _has_lem = hasattr(cls, "lemma_of")
                    _ev_lemmas = _ev_toks | (
                        {(cls.lemma_of(t) or t).lower() for t in _ev_toks} if _has_lem else set()
                    )
                    ev_cands = [
                        sc for sc in synth_cands
                        if any(
                            ct in _ev_lemmas or (_has_lem and (cls.lemma_of(ct) or ct).lower() in _ev_lemmas)
                            for ct in re.findall(r"[a-z]{3,}", sc.lower())
                            if ct not in _stop and ct not in (bw_low, ft_low, "something", "someone")
                        )
                    ]
                    if ev_cands:
                        hit = _pick_best(ev_cands)
                        if hit:
                            return hit
                hit = _pick_best(synth_cands)
                if hit:
                    return hit

        return None
