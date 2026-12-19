"""
Unified PedLex Database Upgrade & Two-Tier Construction Subcategorization Index Builder.
Fixes all 5 structural MDX parsing omissions in place and builds:
  1. Multi-POS entryhead & per-sense POS disambiguation (262 comma-joined multi-POS headwords)
  2. Subsense parent pattern/gramexa/propformprep & multi-gram inheritance
  3. Static cross-reference sense resolution & structured register_tags / attitude_tags
  4. pedlex_error_traps (bad_examples & forbidden_frames for translation_quiz minimal pairs)
  5. pedlex_cxn_index (Two-Tier Construction Tagging & Reverse Subcategorization Index for the 8 Construction Families)
  6. pedlex_phrase_index & pedlex_sense_cue_index views + colloc_phrase tier
"""
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from bs4 import BeautifulSoup
from mdict_utils.reader import MDX

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from librarian.linguistics_core.pedlex_cxn_traps import check_sense_subcat_evidence
from scripts.build_ldoce_db import clean_text, parse_ldoce_entry, infer_frame_tags, index_entry_phrases, merge_payload_rows

MDX_PATH = r"D:\English\Dictionary\Longman\LongmanDictionaryOfContemporaryEnglish6thEnEn-240202.mdx"
DB_PATH = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex.db"
BACKUP_PATH = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex.db.bak"

REGISTER_SET = {
    "formal", "informal", "spoken", "written", "literary", "technical",
    "biblical", "old-fashioned", "old use", "slang", "taboo", "dialect",
    "law", "medical", "journalism",
}
ATTITUDE_SET = {
    "disapproving", "approving", "humorous", "offensive", "polite", "not polite",
}


def split_register_and_attitude(reg_str: str) -> Tuple[List[str], List[str]]:
    if not reg_str:
        return [], []
    low = reg_str.lower()
    regs = []
    atts = []
    for r in REGISTER_SET:
        if re.search(rf"\b{re.escape(r)}\b", low):
            regs.append(r)
    for a in ATTITUDE_SET:
        if re.search(rf"\b{re.escape(a)}\b", low):
            atts.append(a)
    return sorted(set(regs)), sorted(set(atts))


def infer_sense_poses_for_joint_entryhead(
    word: str,
    e_poses: List[str],
    sense: Dict[str, Any],
) -> Tuple[str, List[str]]:
    """
    Given a sense inside an entryhead with multiple comma-joined POS tags (e.g.
    ['preposition', 'conjunction', 'adverb'] or ['adverb', 'preposition'] or ['adjective', 'adverb']),
    determine the primary POS and the exact subset of e_poses licensed by this sense.
    """
    if not e_poses:
        p = sense.get("pos") or "other"
        return p, [p]
    if len(e_poses) == 1:
        return e_poses[0], [e_poses[0]]

    gram = (sense.get("grammar") or "").lower()
    defn = (sense.get("definition") or "").strip().lower()
    pats = [str(p).lower() for p in (sense.get("patterns") or [])]
    units = [str(u).lower() for u in (sense.get("units") or [])]
    exs = [str(e) for e in (sense.get("examples") or [])]
    all_pat_unit = " | ".join(pats + units)

    # 1. Explicit grammar tag narrowing
    if any(k in gram for k in ("transitive", "intransitive")) and "verb" in e_poses:
        return "verb", ["verb"]
    if any(k in gram for k in ("countable", "uncountable", "plural")) and "noun" in e_poses:
        return "noun", ["noun"]
    if any(k in gram for k in ("only before noun", "after link")) and "adjective" in e_poses:
        # Note: for 'half' ['predeterminer', 'pronoun', 'adjective'], [only before noun] was on entryhead,
        # but 'half of' patterns license pronoun/predeterminer as well!
        if "predeterminer" not in e_poses and "pronoun" not in e_poses:
            return "adjective", ["adjective"]

    # 2. Noun vs Verb joint entryheads (e.g. color, favor, plow, savor, swop, gaol, filet, despatch)
    if set(e_poses) <= {"noun", "verb", "adjective"}:
        if defn.startswith("to ") and "verb" in e_poses:
            return "verb", ["verb"]
        if defn.startswith(("a ", "an ", "the ", "someone ", "something ")) and "noun" in e_poses:
            return "noun", ["noun"]

    # 3. Preposition / Conjunction / Adverb joint entryheads (since, after, until, till, before, across, between, near, past, etc.)
    if any(p in e_poses for p in ("preposition", "conjunction")):
        _adv_unit_prefixes = (
            "long since", "since when", "in between", "after all", "after you",
            "draw near", "near enough", "as near as", "(as) near as", "past it", "be past due"
        )
        if (
            units
            and all(any(u.startswith(prefix) for prefix in _adv_unit_prefixes) for u in units)
            and (not exs or all(any(u.replace("(", "").replace(")", "") in ex.lower() for u in units) for ex in exs))
        ):
            if "adverb" in e_poses:
                return "adverb", ["adverb"]
        if any("across" in p and ("feet" in p or "metres" in p or "miles" in p) for p in pats) or "how wide" in defn:
            if "adverb" in e_poses:
                return "adverb", ["adverb"]

        if "give the reason" in defn and "conjunction" in e_poses:
            return "conjunction", ["conjunction"]

        w_esc = re.escape(word)
        has_conj_ex = False
        has_prep_ex = False
        has_adv_ex = False
        for ex in exs:
            if re.search(rf"\b{w_esc}\s+(?:I|you|he|she|it|we|they|there|one|whoever)\s+\w+", ex, re.I):
                has_conj_ex = True
            if re.search(rf"\b{w_esc}\s*(?:[.,!?;]|and\b|but\b|$)", ex, re.I):
                has_adv_ex = True
            if re.search(rf"\b{w_esc}\s+(?:the|a|an|this|that|these|those|my|your|his|her|its|our|their|two|three|four|five|six|seven|eight|nine|ten|\d+|[A-Z]\w+)", ex):
                has_prep_ex = True

        primary = e_poses[0]
        if "preposition" in e_poses and has_prep_ex and not has_adv_ex and not has_conj_ex:
            primary = "preposition"
        elif "conjunction" in e_poses and has_conj_ex and not has_prep_ex:
            primary = "conjunction"
        elif "adverb" in e_poses and has_adv_ex and not has_prep_ex and not has_conj_ex:
            primary = "adverb"
        return primary, list(dict.fromkeys([primary] + e_poses))

    # 4. Adjective + Adverb joint entryheads (e.g. alone, full-time, overseas, worldwide, upright, backstage, etc.)
    if set(e_poses) == {"adjective", "adverb"}:
        if defn.startswith(("feeling ", "unhappy ", "lonely")):
            return "adjective", ["adjective"]
        if "without including anything else" in defn or "only one person" in defn or "without any help" in defn:
            # Clear entryhead [not before noun] if this sense is primarily post-nominal/adverbial focus ('in legal fees alone', 'Julie alone')
            return "adverb", ["adverb", "adjective"]
        return e_poses[0], list(e_poses)

    return e_poses[0], list(e_poses)


# ==============================================================================
# Eight Lexico-Syntactic Construction Families Definition & Subcategorization
# ==============================================================================

# Mutually exclusive subcategorization seeds + contrast/ban metadata
CXN_GROUP_METADATA: Dict[str, Dict[str, str]] = {
    # Family 1A: Preparatory-Object Extraposition (<V> it <adj> to do)
    "V_IT_ADJ_INF": {
        "family_id": "FAM1A_IT_OBJ_EXTRAPOS",
        "pos": "verb",
        "contrast_groups": "V_NON_IT_OBJ_EXTRAPOS",
        "ban_groups": "V_IT_ADJ_INF",
        "cloze_frame": "<V> it <adj> (for sb) to do sth",
    },
    "V_NON_IT_OBJ_EXTRAPOS": {
        "family_id": "FAM1A_IT_OBJ_EXTRAPOS",
        "pos": "verb",
        "contrast_groups": "V_IT_ADJ_INF",
        "ban_groups": "V_IT_ADJ_INF,V_NON_IT_OBJ_EXTRAPOS",
        "cloze_frame": "<V> sb/sth to do sth",
    },
    # Family 1B: Preparatory-Subject Extraposition vs Animate Control Adjectives
    "ADJ_IT_EXTRAPOS": {
        "family_id": "FAM1B_ADJ_COMPLEMENTATION",
        "pos": "adjective",
        "contrast_groups": "ADJ_ANIMATE_CONTROL",
        "ban_groups": "ADJ_IT_EXTRAPOS,ADJ_TOUGH_BOTH",
        "cloze_frame": "It is <adj> (for sb) to do sth / that ...",
    },
    "ADJ_ANIMATE_CONTROL": {
        "family_id": "FAM1B_ADJ_COMPLEMENTATION",
        "pos": "adjective",
        "contrast_groups": "ADJ_IT_EXTRAPOS",
        "ban_groups": "ADJ_ANIMATE_CONTROL,ADJ_TOUGH_BOTH",
        "cloze_frame": "Sb is <adj> to do sth",
    },
    "ADJ_TOUGH_BOTH": {
        "family_id": "FAM1B_ADJ_COMPLEMENTATION",
        "pos": "adjective",
        "contrast_groups": "ADJ_ANIMATE_CONTROL",
        "ban_groups": "ADJ_IT_EXTRAPOS,ADJ_TOUGH_BOTH",
        "cloze_frame": "It is <adj> to do sth / Sth is <adj> to do",
    },
    # Family 2: Article-Sensitive Prepositional Minimal Pairs
    "PP_BARE_ARTICLE": {
        "family_id": "FAM2_ARTICLE_SENSITIVE_PP",
        "pos": "phrase",
        "contrast_groups": "PP_DEF_ARTICLE",
        "ban_groups": "PP_BARE_ARTICLE",
        "cloze_frame": "prep + bare noun + prep",
    },
    "PP_DEF_ARTICLE": {
        "family_id": "FAM2_ARTICLE_SENSITIVE_PP",
        "pos": "phrase",
        "contrast_groups": "PP_BARE_ARTICLE",
        "ban_groups": "PP_DEF_ARTICLE",
        "cloze_frame": "prep + the + noun + prep",
    },
    # Family 3: Verb Non-Finite Complementation (Gerund-only vs Infinitive-only)
    "V_GERUND_ONLY": {
        "family_id": "FAM3_VERB_NONFINITE_COMP",
        "pos": "verb",
        "contrast_groups": "V_INF_ONLY",
        "ban_groups": "V_GERUND_ONLY,V_BOTH_GERUND_INF",
        "cloze_frame": "____ + V-ing",
    },
    "V_INF_ONLY": {
        "family_id": "FAM3_VERB_NONFINITE_COMP",
        "pos": "verb",
        "contrast_groups": "V_GERUND_ONLY",
        "ban_groups": "V_INF_ONLY,V_BOTH_GERUND_INF",
        "cloze_frame": "____ + to do",
    },
    "V_BOTH_GERUND_INF": {
        "family_id": "FAM3_VERB_NONFINITE_COMP",
        "pos": "verb",
        "contrast_groups": "",
        "ban_groups": "V_GERUND_ONLY,V_INF_ONLY,V_BOTH_GERUND_INF",
        "cloze_frame": "____ + V-ing / to do",
    },
    # Family 4: Trivalent Verb + Object + Bound Preposition vs Ditransitive
    "V_OBJ_PREP_OF": {
        "family_id": "FAM4_TRIVALENT_V_OBJ_PREP",
        "pos": "verb",
        "contrast_groups": "V_DITRANS_NP_NP_ONLY,V_OBJ_PREP_WITH,V_OBJ_PREP_FROM",
        "ban_groups": "V_OBJ_PREP_OF",
        "cloze_frame": "____ sb of sth",
    },
    "V_OBJ_PREP_FROM": {
        "family_id": "FAM4_TRIVALENT_V_OBJ_PREP",
        "pos": "verb",
        "contrast_groups": "V_OBJ_PREP_INTO,V_OBJ_PREP_OF,V_INF_ONLY",
        "ban_groups": "V_OBJ_PREP_FROM",
        "cloze_frame": "____ sb from (doing) sth",
    },
    "V_OBJ_PREP_WITH": {
        "family_id": "FAM4_TRIVALENT_V_OBJ_PREP",
        "pos": "verb",
        "contrast_groups": "V_DITRANS_NP_NP_ONLY,V_OBJ_PREP_OF",
        "ban_groups": "V_OBJ_PREP_WITH",
        "cloze_frame": "____ sb with sth",
    },
    "V_OBJ_PREP_INTO": {
        "family_id": "FAM4_TRIVALENT_V_OBJ_PREP",
        "pos": "verb",
        "contrast_groups": "V_OBJ_PREP_FROM,V_INF_ONLY",
        "ban_groups": "V_OBJ_PREP_INTO",
        "cloze_frame": "____ sb into doing sth",
    },
    "V_OBJ_PREP_FOR": {
        "family_id": "FAM4_TRIVALENT_V_OBJ_PREP",
        "pos": "verb",
        "contrast_groups": "V_OBJ_PREP_OF,V_OBJ_PREP_WITH",
        "ban_groups": "V_OBJ_PREP_FOR",
        "cloze_frame": "____ sb for (doing) sth",
    },
    "V_OBJ_PREP_TO": {
        "family_id": "FAM4_TRIVALENT_V_OBJ_PREP",
        "pos": "verb",
        "contrast_groups": "V_DITRANS_NP_NP_ONLY,V_OBJ_PREP_OF,V_OBJ_PREP_FROM",
        "ban_groups": "V_OBJ_PREP_TO,V_OBJ_PREP_WITH",
        "cloze_frame": "____ sb/sth to sth",
    },
    "V_DITRANS_NP_NP_ONLY": {
        "family_id": "FAM4_TRIVALENT_V_OBJ_PREP",
        "pos": "verb",
        "contrast_groups": "V_OBJ_PREP_OF,V_OBJ_PREP_WITH",
        "ban_groups": "V_DITRANS_NP_NP_ONLY,V_OBJ_PREP_OF,V_OBJ_PREP_WITH",
        "cloze_frame": "____ sb sth",
    },
    # Family 5: Abstract Shell Nouns & Complementation
    "N_SHELL_TO_DO": {
        "family_id": "FAM5_SHELL_NOUN_COMP",
        "pos": "noun",
        "contrast_groups": "N_SHELL_OF_DOING,N_SHELL_THAT_ONLY",
        "ban_groups": "N_SHELL_TO_DO",
        "cloze_frame": "the ____ to do sth",
    },
    "N_SHELL_OF_DOING": {
        "family_id": "FAM5_SHELL_NOUN_COMP",
        "pos": "noun",
        "contrast_groups": "N_SHELL_TO_DO,N_SHELL_THAT_ONLY",
        "ban_groups": "N_SHELL_OF_DOING",
        "cloze_frame": "the ____ of doing sth",
    },
    "N_SHELL_THAT_ONLY": {
        "family_id": "FAM5_SHELL_NOUN_COMP",
        "pos": "noun",
        "contrast_groups": "N_SHELL_TO_DO,N_SHELL_OF_DOING",
        "ban_groups": "N_SHELL_THAT_ONLY",
        "cloze_frame": "the ____ that ...",
    },
    # Family 6: Fronted Negative / Restrictive Inversion Triggers
    "PHR_FRONTED_INV": {
        "family_id": "FAM6_FRONTED_NEG_INVERSION",
        "pos": "phrase",
        "contrast_groups": "PHR_NON_INV_PP",
        "ban_groups": "PHR_FRONTED_INV",
        "cloze_frame": "____ + Aux + Subj + V",
    },
    "PHR_NON_INV_PP": {
        "family_id": "FAM6_FRONTED_NEG_INVERSION",
        "pos": "phrase",
        "contrast_groups": "PHR_FRONTED_INV",
        "ban_groups": "PHR_NON_INV_PP",
        "cloze_frame": "____ + NP, Subj + V",
    },
    # Family 7: Paired Correlative Constructions
    "CORREL_PAIR": {
        "family_id": "FAM7_CORRELATIVE_CONJ",
        "pos": "phrase",
        "contrast_groups": "CORREL_PAIR",
        "ban_groups": "",
        "cloze_frame": "Correlative pair A ... B",
    },
    # Family 8: Mandative Subjunctive & Light-Verb Deverbal Triads
    "V_MANDATIVE_SUBJ": {
        "family_id": "FAM8_MANDATIVE_AND_LV_TRIAD",
        "pos": "verb",
        "contrast_groups": "V_GERUND_ONLY,V_INF_ONLY",
        "ban_groups": "V_MANDATIVE_SUBJ",
        "cloze_frame": "____ that sb (should) do sth",
    },
    "ADJ_MANDATIVE_SUBJ": {
        "family_id": "FAM8_MANDATIVE_AND_LV_TRIAD",
        "pos": "adjective",
        "contrast_groups": "ADJ_ANIMATE_CONTROL",
        "ban_groups": "ADJ_MANDATIVE_SUBJ",
        "cloze_frame": "It is ____ that sb (should) do sth",
    },
    "LV_DEVERBAL_TRIAD": {
        "family_id": "FAM8_MANDATIVE_AND_LV_TRIAD",
        "pos": "phrase",
        "contrast_groups": "LV_DEVERBAL_TRIAD",
        "ban_groups": "",
        "cloze_frame": "<light_verb> + (det) + <noun> + <prep>",
    },
}

# Authoritative seed classifications (supplemented by pattern mining across all 48,960 PedLex entries)
SEED_SUBCAT_WORDS: Dict[str, List[Tuple[str, str]]] = {
    "V_IT_ADJ_INF": [
        ("make", "make it <adj> (for sb) to do sth"),
        ("find", "find it <adj> (for sb) to do sth"),
        ("keep", "keep it <adj> (for sb) to do sth"),
        ("leave", "leave it <adj> (for sb) to do sth"),
        ("consider", "consider it <adj> (for sb) to do sth"),
        ("think", "think it <adj> (for sb) to do sth"),
        ("deem", "deem it <adj> (for sb) to do sth"),
        ("regard", "regard it as <adj> to do sth"),
    ],
    "V_NON_IT_OBJ_EXTRAPOS": [
        ("cause", "cause sb/sth to do sth"),
        ("force", "force sb to do sth"),
        ("allow", "allow sb to do sth"),
        ("enable", "enable sb to do sth"),
        ("require", "require sb to do sth"),
        ("convince", "convince sb to do sth"),
        ("persuade", "persuade sb to do sth"),
        ("encourage", "encourage sb to do sth"),
        ("urge", "urge sb to do sth"),
        ("oblige", "oblige sb to do sth"),
        ("compel", "compel sb to do sth"),
    ],
    "ADJ_IT_EXTRAPOS": [
        ("necessary", "it is necessary (for sb) to do sth"),
        ("essential", "it is essential (for sb) to do sth"),
        ("vital", "it is vital (for sb) to do sth"),
        ("important", "it is important (for sb) to do sth"),
        ("crucial", "it is crucial (for sb) to do sth"),
        ("imperative", "it is imperative (for sb) to do sth"),
        ("urgent", "it is urgent (for sb) to do sth"),
        ("clear", "it is clear that"),
        ("obvious", "it is obvious that"),
        ("evident", "it is evident that"),
        ("apparent", "it is apparent that"),
        ("possible", "it is possible (for sb) to do sth"),
        ("impossible", "it is impossible (for sb) to do sth"),
        ("likely", "it is likely that"),
        ("unlikely", "it is unlikely that"),
        ("natural", "it is natural (for sb) to do sth"),
        ("normal", "it is normal (for sb) to do sth"),
        ("common", "it is common (for sb) to do sth"),
        ("rare", "it is rare (for sb) to do sth"),
        ("inevitable", "it is inevitable that"),
        ("desirable", "it is desirable (for sb) to do sth"),
        ("advisable", "it is advisable (for sb) to do sth"),
    ],
    "ADJ_ANIMATE_CONTROL": [
        ("eager", "be eager to do sth"),
        ("anxious", "be anxious to do sth"),
        ("reluctant", "be reluctant to do sth"),
        ("willing", "be willing to do sth"),
        ("unwilling", "be unwilling to do sth"),
        ("hesitant", "be hesitant to do sth"),
        ("determined", "be determined to do sth"),
        ("keen", "be keen to do sth"),
        ("ready", "be ready to do sth"),
        ("inclined", "be inclined to do sth"),
        ("liable", "be liable to do sth"),
        ("bound", "be bound to do sth"),
        ("apt", "be apt to do sth"),
        ("able", "be able to do sth"),
        ("unable", "be unable to do sth"),
        ("afraid", "be afraid to do sth"),
        ("proud", "be proud to do sth"),
        ("ashamed", "be ashamed to do sth"),
        ("delighted", "be delighted to do sth"),
        ("glad", "be glad to do sth"),
        ("happy", "be happy to do sth"),
        ("sorry", "be sorry to do sth"),
    ],
    "ADJ_TOUGH_BOTH": [
        ("easy", "easy to do sth"),
        ("hard", "hard to do sth"),
        ("difficult", "difficult to do sth"),
        ("safe", "safe to do sth"),
        ("dangerous", "dangerous to do sth"),
        ("pleasant", "pleasant to do sth"),
        ("convenient", "convenient to do sth"),
    ],
    "PP_BARE_ARTICLE": [
        ("in charge of", "in charge of sth (active: responsible for)"),
        ("in possession of", "in possession of sth (active: owning)"),
        ("out of question", "out of question (certain / beyond doubt)"),
        ("in front of", "in front of sth (ahead of, outside)"),
        ("in case of", "in case of sth (if there is)"),
        ("at table", "at table (having a meal)"),
        ("in hospital", "in hospital (as a patient)"),
        ("in prison", "in prison (as a prisoner)"),
    ],
    "PP_DEF_ARTICLE": [
        ("in the charge of", "in the charge of sb (passive: under sb's care)"),
        ("in the possession of", "in the possession of sb (passive: owned by)"),
        ("out of the question", "out of the question (impossible / not allowed)"),
        ("in the front of", "in the front of sth (inside the front part of)"),
        ("in the case of", "in the case of sth (with regard to)"),
        ("at the table", "at the table (sitting by the table)"),
        ("in the hospital", "in the hospital (inside the building)"),
        ("in the prison", "in the prison (inside the building)"),
    ],
    "V_GERUND_ONLY": [
        ("avoid", "avoid doing sth"),
        ("deny", "deny doing sth"),
        ("postpone", "postpone doing sth"),
        ("delay", "delay doing sth"),
        ("resist", "resist doing sth"),
        ("admit", "admit (to) doing sth"),
        ("consider", "consider doing sth"),
        ("practise", "practise doing sth"),
        ("practice", "practice doing sth"),
        ("finish", "finish doing sth"),
        ("enjoy", "enjoy doing sth"),
        ("mind", "mind doing sth"),
        ("suggest", "suggest doing sth"),
        ("risk", "risk doing sth"),
        ("miss", "miss doing sth"),
        ("appreciate", "appreciate doing sth"),
        ("imagine", "imagine doing sth"),
        ("resent", "resent doing sth"),
        ("detest", "detest doing sth"),
        ("dislike", "dislike doing sth"),
        ("escape", "escape doing sth"),
        ("evade", "evade doing sth"),
        ("fancy", "fancy doing sth"),
        ("forgive", "forgive sb for doing sth"),
        ("involve", "involve doing sth"),
        ("justify", "justify doing sth"),
        ("mention", "mention doing sth"),
        ("put off", "put off doing sth"),
        ("give up", "give up doing sth"),
        ("carry on", "carry on doing sth"),
        ("keep on", "keep on doing sth"),
        ("end up", "end up doing sth"),
        ("feel like", "feel like doing sth"),
    ],
    "V_INF_ONLY": [
        ("refuse", "refuse to do sth"),
        ("manage", "manage to do sth"),
        ("decide", "decide to do sth"),
        ("promise", "promise to do sth"),
        ("fail", "fail to do sth"),
        ("offer", "offer to do sth"),
        ("pretend", "pretend to do sth"),
        ("afford", "afford to do sth"),
        ("agree", "agree to do sth"),
        ("appear", "appear to do sth"),
        ("arrange", "arrange to do sth"),
        ("attempt", "attempt to do sth"),
        ("choose", "choose to do sth"),
        ("claim", "claim to do sth"),
        ("consent", "consent to do sth"),
        ("dare", "dare to do sth"),
        ("demand", "demand to do sth"),
        ("deserve", "deserve to do sth"),
        ("endeavour", "endeavour to do sth"),
        ("endeavor", "endeavor to do sth"),
        ("expect", "expect to do sth"),
        ("hesitate", "hesitate to do sth"),
        ("hope", "hope to do sth"),
        ("learn", "learn to do sth"),
        ("long", "long to do sth"),
        ("neglect", "neglect to do sth"),
        ("plan", "plan to do sth"),
        ("prepare", "prepare to do sth"),
        ("proceed", "proceed to do sth"),
        ("resolve", "resolve to do sth"),
        ("seek", "seek to do sth"),
        ("seem", "seem to do sth"),
        ("struggle", "struggle to do sth"),
        ("swear", "swear to do sth"),
        ("tend", "tend to do sth"),
        ("threaten", "threaten to do sth"),
        ("undertake", "undertake to do sth"),
        ("volunteer", "volunteer to do sth"),
        ("wait", "wait to do sth"),
        ("want", "want to do sth"),
        ("wish", "wish to do sth"),
        ("yearn", "yearn to do sth"),
    ],
    "V_BOTH_GERUND_INF": [
        ("begin", "begin doing / to do"),
        ("start", "start doing / to do"),
        ("continue", "continue doing / to do"),
        ("like", "like doing / to do"),
        ("love", "love doing / to do"),
        ("hate", "hate doing / to do"),
        ("prefer", "prefer doing / to do"),
        ("remember", "remember doing / to do"),
        ("forget", "forget doing / to do"),
        ("regret", "regret doing / to do"),
        ("try", "try doing / to do"),
        ("stop", "stop doing / to do"),
        ("mean", "mean doing / to do"),
        ("intend", "intend doing / to do"),
        ("propose", "propose doing / to do"),
        ("need", "need doing / to do"),
        ("require", "require doing / to do"),
    ],
    "V_OBJ_PREP_OF": [
        ("remind", "remind sb of sth"),
        ("convince", "convince sb of sth"),
        ("inform", "inform sb of sth"),
        ("notify", "notify sb of sth"),
        ("assure", "assure sb of sth"),
        ("accuse", "accuse sb of sth"),
        ("suspect", "suspect sb of sth"),
        ("rob", "rob sb of sth"),
        ("deprive", "deprive sb of sth"),
        ("cure", "cure sb of sth"),
        ("relieve", "relieve sb of sth"),
        ("warn", "warn sb of sth"),
        ("persuade", "persuade sb of sth"),
        ("rid", "rid sb/sth of sth"),
        ("strip", "strip sb of sth"),
    ],
    "V_OBJ_PREP_FROM": [
        ("prevent", "prevent sb from doing sth"),
        ("stop", "stop sb from doing sth"),
        ("keep", "keep sb from doing sth"),
        ("prohibit", "prohibit sb from doing sth"),
        ("forbid", "forbid sb from doing sth"),
        ("ban", "ban sb from doing sth"),
        ("discourage", "discourage sb from doing sth"),
        ("deter", "deter sb from doing sth"),
        ("dissuade", "dissuade sb from doing sth"),
        ("protect", "protect sb from sth"),
        ("save", "save sb from sth"),
        ("rescue", "rescue sb from sth"),
        ("bar", "bar sb from doing sth"),
        ("exclude", "exclude sb from sth"),
        ("exempt", "exempt sb from sth"),
        ("hinder", "hinder sb from doing sth"),
        ("restrain", "restrain sb from doing sth"),
    ],
    "V_OBJ_PREP_WITH": [
        ("provide", "provide sb with sth"),
        ("supply", "supply sb with sth"),
        ("present", "present sb with sth"),
        ("equip", "equip sb with sth"),
        ("furnish", "furnish sb with sth"),
        ("charge", "charge sb with sth"),
        ("credit", "credit sb with sth"),
        ("trust", "trust sb with sth"),
        ("entrust", "entrust sb with sth"),
        ("burden", "burden sb with sth"),
        ("confront", "confront sb with sth"),
        ("replace", "replace sth with sth"),
        ("associate", "associate sth with sth"),
        ("confuse", "confuse sb/sth with sb/sth"),
        ("compare", "compare sth with sth"),
        ("equate", "equate sth with sth"),
        ("reward", "reward sb with sth"),
    ],
    "V_OBJ_PREP_TO": [
        ("attribute", "attribute sth to sb/sth"),
        ("ascribe", "ascribe sth to sb/sth"),
        ("devote", "devote sth to sth"),
        ("dedicate", "dedicate sth to sb/sth"),
        ("expose", "expose sb/sth to sth"),
        ("subject", "subject sb/sth to sth"),
        ("confine", "confine sb/sth to sth"),
        ("limit", "limit sth to sth"),
        ("restrict", "restrict sth to sth"),
        ("adapt", "adapt sth to sth"),
        ("adjust", "adjust sth to sth"),
        ("apply", "apply sth to sth"),
        ("liken", "liken sb/sth to sb/sth"),
        ("compare", "compare sb/sth to sb/sth"),
        ("equate", "equate sth to sth"),
        ("relate", "relate sth to sth"),
        ("reconcile", "reconcile sb to sth"),
        ("commit", "commit sb/sth to sth"),
        ("consign", "consign sb/sth to sth"),
        ("reduce", "reduce sb/sth to sth"),
    ],
    "V_OBJ_PREP_INTO": [
        ("trick", "trick sb into doing sth"),
        ("deceive", "deceive sb into doing sth"),
        ("fool", "fool sb into doing sth"),
        ("talk", "talk sb into doing sth"),
        ("persuade", "persuade sb into doing sth"),
        ("force", "force sb into doing sth"),
        ("coerce", "coerce sb into doing sth"),
        ("pressure", "pressure sb into doing sth"),
        ("bully", "bully sb into doing sth"),
        ("frighten", "frighten sb into doing sth"),
        ("scare", "scare sb into doing sth"),
        ("mislead", "mislead sb into doing sth"),
        ("tempt", "tempt sb into doing sth"),
        ("lure", "lure sb into doing sth"),
        ("trap", "trap sb into doing sth"),
        ("provoke", "provoke sb into doing sth"),
    ],
    "V_OBJ_PREP_FOR": [
        ("blame", "blame sb for sth"),
        ("criticize", "criticize sb for sth"),
        ("praise", "praise sb for sth"),
        ("thank", "thank sb for sth"),
        ("forgive", "forgive sb for sth"),
        ("excuse", "excuse sb for sth"),
        ("punish", "punish sb for sth"),
        ("scold", "scold sb for sth"),
        ("admire", "admire sb for sth"),
        ("respect", "respect sb for sth"),
        ("compensate", "compensate sb for sth"),
        ("mistake", "mistake sb for sb"),
    ],
    "V_DITRANS_NP_NP_ONLY": [
        ("tell", "tell sb sth"),
        ("show", "show sb sth"),
        ("teach", "teach sb sth"),
        ("give", "give sb sth"),
        ("offer", "offer sb sth"),
        ("hand", "hand sb sth"),
        ("grant", "grant sb sth"),
        ("award", "award sb sth"),
        ("lend", "lend sb sth"),
        ("pass", "pass sb sth"),
        ("send", "send sb sth"),
        ("owe", "owe sb sth"),
        ("cost", "cost sb sth"),
        ("spare", "spare sb sth"),
    ],
    "N_SHELL_TO_DO": [
        ("ability", "ability to do sth"),
        ("inability", "inability to do sth"),
        ("capacity", "capacity to do sth"),
        ("tendency", "tendency to do sth"),
        ("inclination", "inclination to do sth"),
        ("willingness", "willingness to do sth"),
        ("reluctance", "reluctance to do sth"),
        ("refusal", "refusal to do sth"),
        ("failure", "failure to do sth"),
        ("attempt", "attempt to do sth"),
        ("effort", "effort to do sth"),
        ("decision", "decision to do sth"),
        ("determination", "determination to do sth"),
        ("desire", "desire to do sth"),
        ("eagerness", "eagerness to do sth"),
        ("readiness", "readiness to do sth"),
        ("ambition", "ambition to do sth"),
        ("obligation", "obligation to do sth"),
        ("right", "right to do sth"),
        ("permission", "permission to do sth"),
        ("opportunity", "opportunity to do sth"),
        ("chance", "chance to do sth"),
        ("freedom", "freedom to do sth"),
        ("authority", "authority to do sth"),
        ("courage", "courage to do sth"),
        ("promise", "promise to do sth"),
        ("threat", "threat to do sth"),
    ],
    "N_SHELL_OF_DOING": [
        ("possibility", "possibility of doing sth"),
        ("impossibility", "impossibility of doing sth"),
        ("probability", "probability of doing sth"),
        ("likelihood", "likelihood of doing sth"),
        ("prospect", "prospect of doing sth"),
        ("risk", "risk of doing sth"),
        ("danger", "danger of doing sth"),
        ("habit", "habit of doing sth"),
        ("custom", "custom of doing sth"),
        ("practice", "practice of doing sth"),
        ("method", "method of doing sth"),
        ("means", "means of doing sth"),
        ("task", "task of doing sth"),
        ("problem", "problem of doing sth"),
        ("difficulty", "difficulty of doing sth"),
        ("advantage", "advantage of doing sth"),
        ("disadvantage", "disadvantage of doing sth"),
        ("benefit", "benefit of doing sth"),
        ("cost", "cost of doing sth"),
        ("consequence", "consequence of doing sth"),
        ("result", "result of doing sth"),
        ("purpose", "purpose of doing sth"),
        ("aim", "aim of doing sth"),
        ("goal", "goal of doing sth"),
        ("intention", "intention of doing sth"),
    ],
    "N_SHELL_THAT_ONLY": [
        ("fact", "the fact that ..."),
        ("truth", "the truth that ..."),
        ("reality", "the reality that ..."),
        ("belief", "the belief that ..."),
        ("assumption", "the assumption that ..."),
        ("presumption", "the presumption that ..."),
        ("notion", "the notion that ..."),
        ("view", "the view that ..."),
        ("opinion", "the opinion that ..."),
        ("theory", "the theory that ..."),
        ("hypothesis", "the hypothesis that ..."),
        ("premise", "the premise that ..."),
        ("conclusion", "the conclusion that ..."),
        ("finding", "the finding that ..."),
        ("discovery", "the discovery that ..."),
        ("evidence", "evidence that ..."),
        ("proof", "proof that ..."),
        ("indication", "indication that ..."),
        ("rumor", "the rumor that ..."),
        ("rumour", "the rumour that ..."),
        ("claim", "the claim that ..."),
        ("assertion", "the assertion that ..."),
        ("argument", "the argument that ..."),
        ("complaint", "the complaint that ..."),
        ("doubt", "doubt that ..."),
        ("certainty", "the certainty that ..."),
        ("conviction", "the conviction that ..."),
        ("impression", "the impression that ..."),
        ("awareness", "awareness that ..."),
        ("realization", "the realization that ..."),
    ],
    "PHR_FRONTED_INV": [
        ("not only", "Not only + Aux + Subj + V"),
        ("hardly", "Hardly + had + Subj + V-en when ..."),
        ("scarcely", "Scarcely + had + Subj + V-en when ..."),
        ("barely", "Barely + had + Subj + V-en when ..."),
        ("no sooner", "No sooner + had + Subj + V-en than ..."),
        ("seldom", "Seldom + Aux + Subj + V"),
        ("rarely", "Rarely + Aux + Subj + V"),
        ("never", "Never + Aux + Subj + V"),
        ("little", "Little + did/does + Subj + know/realize"),
        ("nowhere", "Nowhere + Aux + Subj + V"),
        ("under no circumstances", "Under no circumstances + Aux + Subj + V"),
        ("in no way", "In no way + Aux + Subj + V"),
        ("at no time", "At no time + Aux + Subj + V"),
        ("on no account", "On no account + Aux + Subj + V"),
        ("by no means", "By no means + Aux + Subj + V"),
        ("not until", "Not until ... + Aux + Subj + V"),
        ("only then", "Only then + Aux + Subj + V"),
        ("only later", "Only later + Aux + Subj + V"),
        ("only by", "Only by ... + Aux + Subj + V"),
        ("only when", "Only when ... + Aux + Subj + V"),
        ("only after", "Only after ... + Aux + Subj + V"),
        ("only if", "Only if ... + Aux + Subj + V"),
    ],
    "PHR_NON_INV_PP": [
        ("in spite of", "In spite of + NP, Subj + V"),
        ("despite", "Despite + NP, Subj + V"),
        ("regardless of", "Regardless of + NP, Subj + V"),
        ("contrary to", "Contrary to + NP, Subj + V"),
        ("in addition to", "In addition to + NP, Subj + V"),
        ("apart from", "Apart from + NP, Subj + V"),
        ("except for", "Except for + NP, Subj + V"),
        ("thanks to", "Thanks to + NP, Subj + V"),
        ("owing to", "Owing to + NP, Subj + V"),
        ("due to", "Due to + NP, Subj + V"),
        ("as a result of", "As a result of + NP, Subj + V"),
        ("in terms of", "In terms of + NP, Subj + V"),
        ("with regard to", "With regard to + NP, Subj + V"),
        ("in view of", "In view of + NP, Subj + V"),
    ],
    "CORREL_PAIR": [
        ("not only ... but also", "not only ... but (also) ..."),
        ("hardly ... when", "hardly ... when ..."),
        ("scarcely ... when", "scarcely ... when ..."),
        ("no sooner ... than", "no sooner ... than ..."),
        ("whether ... or", "whether ... or ..."),
        ("either ... or", "either ... or ..."),
        ("neither ... nor", "neither ... nor ..."),
        ("both ... and", "both ... and ..."),
        ("as ... as", "as ... as ..."),
        ("so ... that", "so <adj/adv> that ..."),
        ("such ... that", "such (a/an) <adj> <noun> that ..."),
        ("the more ... the more", "the + comparative ..., the + comparative ..."),
        ("would rather ... than", "would rather do ... than do ..."),
        ("prefer ... to", "prefer (doing) A to (doing) B"),
    ],
    "V_MANDATIVE_SUBJ": [
        ("insist", "insist that sb (should) do sth"),
        ("demand", "demand that sb (should) do sth"),
        ("suggest", "suggest that sb (should) do sth"),
        ("recommend", "recommend that sb (should) do sth"),
        ("propose", "propose that sb (should) do sth"),
        ("request", "request that sb (should) do sth"),
        ("require", "require that sb (should) do sth"),
        ("order", "order that sb (should) do sth"),
        ("command", "command that sb (should) do sth"),
        ("urge", "urge that sb (should) do sth"),
        ("advise", "advise that sb (should) do sth"),
        ("stipulate", "stipulate that sb (should) do sth"),
    ],
    "ADJ_MANDATIVE_SUBJ": [
        ("essential", "It is essential that sb (should) do sth"),
        ("vital", "It is vital that sb (should) do sth"),
        ("imperative", "It is imperative that sb (should) do sth"),
        ("necessary", "It is necessary that sb (should) do sth"),
        ("important", "It is important that sb (should) do sth"),
        ("urgent", "It is urgent that sb (should) do sth"),
        ("crucial", "It is crucial that sb (should) do sth"),
        ("advisable", "It is advisable that sb (should) do sth"),
        ("desirable", "It is desirable that sb (should) do sth"),
        ("mandatory", "It is mandatory that sb (should) do sth"),
    ],
    "LV_DEVERBAL_TRIAD": [
        ("take advantage of", "take advantage of sth"),
        ("take pride in", "take pride in sth"),
        ("take part in", "take part in sth"),
        ("take notice of", "take notice of sth"),
        ("take charge of", "take charge of sth"),
        ("take care of", "take care of sb/sth"),
        ("take account of", "take account of sth"),
        ("make use of", "make use of sth"),
        ("make sense of", "make sense of sth"),
        ("make fun of", "make fun of sb/sth"),
        ("make room for", "make room for sb/sth"),
        ("make way for", "make way for sb/sth"),
        ("make an effort to", "make an effort to do sth"),
        ("make a contribution to", "make a contribution to sth"),
        ("have access to", "have access to sth"),
        ("have an effect on", "have an effect on sb/sth"),
        ("have an impact on", "have an impact on sb/sth"),
        ("have faith in", "have faith in sb/sth"),
        ("have difficulty in", "have difficulty (in) doing sth"),
        ("give rise to", "give rise to sth"),
        ("give way to", "give way to sth"),
        ("give birth to", "give birth to sb/sth"),
        ("give priority to", "give priority to sth"),
        ("pay attention to", "pay attention to sb/sth"),
        ("pay tribute to", "pay tribute to sb/sth"),
        ("pay a visit to", "pay a visit to sb/sth"),
        ("draw attention to", "draw attention to sth"),
        ("catch sight of", "catch sight of sb/sth"),
        ("keep track of", "keep track of sb/sth"),
        ("lose sight of", "lose sight of sth"),
        ("lose track of", "lose track of sth"),
        ("put an end to", "put an end to sth"),
        ("set fire to", "set fire to sth"),
    ],
}


def _parse_kw_worker(item: Tuple[str, List[str]]) -> Optional[Tuple[str, Dict[str, Any]]]:
    kw, html_list = item
    parsed = None
    for html in html_list:
        try:
            p_single = parse_ldoce_entry(html, kw)
        except Exception:
            continue
        if (
            not p_single.get("senses")
            and not p_single.get("phrasal_verbs")
            and not p_single.get("crossrefs")
            and not p_single.get("derived_forms")
        ):
            continue
        homograph_poses = {
            h.get("homograph_num"): h.get("all_poses") or ([h.get("pos")] if h.get("pos") else [])
            for h in (p_single.get("homographs") or [])
        }
        for s in p_single.get("senses") or []:
            h_num = s.get("homograph_num")
            e_poses = list(dict.fromkeys((homograph_poses.get(h_num) or []) + (s.get("all_poses") or []) + ([s.get("pos")] if s.get("pos") else [])))
            if len(e_poses) > 1:
                prim_pos, lic_poses = infer_sense_poses_for_joint_entryhead(kw, e_poses, s)
                s["pos"] = prim_pos
                s["all_poses"] = lic_poses
                if kw == "alone" and prim_pos == "adverb" and s.get("grammar") == "[not before noun]":
                    s["grammar"] = ""
        if parsed is None:
            parsed = p_single
        else:
            merged_p = merge_payload_rows(parsed, p_single)
            if merged_p is not None:
                parsed = merged_p
    if not parsed or (
        not parsed.get("senses")
        and not parsed.get("phrasal_verbs")
        and not parsed.get("crossrefs")
        and not parsed.get("derived_forms")
    ):
        return None
    return kw, parsed


def run_upgrade(skip_mdx: bool = False):
    t0 = time.time()
    print(f"=== Starting Unified PedLex DB Upgrade ({DB_PATH}, skip_mdx={skip_mdx}) ===", flush=True)
    if not BACKUP_PATH.exists():
        print(f"1. Backing up {DB_PATH} -> {BACKUP_PATH} ...", flush=True)
        shutil.copy2(DB_PATH, BACKUP_PATH)
    else:
        print(f"1. Backup already exists at {BACKUP_PATH} (preserving original backup).", flush=True)

    conn = sqlite3.connect(str(DB_PATH))
    c = conn.cursor()
    c.execute("PRAGMA synchronous = OFF")
    c.execute("PRAGMA journal_mode = MEMORY")

    # ------------------------------------------------------------------
    # Step 2: Re-parse affected MDX entries with fixed multi-POS & subsense parser
    # ------------------------------------------------------------------
    if not skip_mdx and Path(MDX_PATH).exists():
        print("2. Scanning MDX for all article/entity headwords in parallel...", flush=True)

        mdx = MDX(MDX_PATH)
        existing_words = {r[0] for r in c.execute("SELECT word FROM ldoce WHERE kind IN ('article', 'entity')").fetchall()}

        reparse_count = 0
        reparse_updates = []

        # Group all MDX payloads by normalized lowercase key first so multi-payload headwords
        # (e.g. 'Polish' + 'polish', 'Open' + 'open', 'Fall' + 'fall', 'STEM' + 'stem') are
        # never overwritten by a single payload during re-parsing.
        grouped_htmls = defaultdict(list)
        for k, v in mdx.items():
            kw = k.decode("utf-8", "ignore").strip().lower()
            if kw not in existing_words:
                continue
            html = v.decode("utf-8", "ignore")
            if 'class="entry"' not in html:
                continue
            grouped_htmls[kw].append(html)

        max_workers = min(8, os.cpu_count() or 4)
        print(f"   Parsing {len(grouped_htmls):,d} MDX headwords across {max_workers} worker processes...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            parsed_results = list(pool.map(_parse_kw_worker, list(grouped_htmls.items()), chunksize=250))

        for res in parsed_results:
            if res is None:
                continue
            kw, parsed = res

            # Fetch existing row so we preserve any merged run-ons or entry metadata
            old_row = c.execute("SELECT pos, pos_all, kind, base_word, data_json FROM ldoce WHERE word = ?", (kw,)).fetchone()
            if not old_row:
                continue
            old_pos, old_pos_all, old_kind, old_base, old_json = old_row
            old_data = json.loads(old_json)

            # Merge all_poses
            merged_poses = list(dict.fromkeys((parsed.get("all_poses") or []) + (old_data.get("all_poses") or [])))
            old_data["all_poses"] = merged_poses
            old_data["pos_all"] = merged_poses
            old_data["pos"] = merged_poses[0] if merged_poses else old_pos
            old_data["homographs"] = parsed.get("homographs") or old_data.get("homographs") or []
            old_data["core_level"] = parsed.get("core_level", old_data.get("core_level", 0))
            old_data["freq_tags"] = parsed.get("freq_tags") or old_data.get("freq_tags") or []
            old_data["is_awl"] = bool(parsed.get("is_awl") or old_data.get("is_awl"))
            if parsed.get("pronunciations"):
                old_data["pronunciations"] = parsed["pronunciations"]
            if parsed.get("crossrefs"):
                old_data["crossrefs"] = parsed["crossrefs"]
            if parsed.get("derived_forms"):
                old_data["derived_forms"] = parsed["derived_forms"]
            if parsed.get("verb_table"):
                old_data["verb_table"] = parsed["verb_table"]
            if parsed.get("thesaurus_sections"):
                old_data["thesaurus_sections"] = parsed["thesaurus_sections"]
            if parsed.get("phrases"):
                old_data["phrases"] = parsed["phrases"]
            if parsed.get("word_family"):
                old_data["word_family"] = parsed["word_family"]
            if parsed.get("cross_collocations"):
                old_data["cross_collocations"] = parsed["cross_collocations"]

            # Update phrasal_verbs with unpacked subsenses, signposts, grammar, and pattern_bundles
            if parsed.get("phrasal_verbs"):
                old_pvs = old_data.get("phrasal_verbs") or []
                new_pvs = list(parsed["phrasal_verbs"])
                seen_pv_phrases = {pv.get("phrase") for pv in new_pvs if isinstance(pv, dict)}
                for opv in old_pvs:
                    if isinstance(opv, dict) and opv.get("phrase") not in seen_pv_phrases:
                        new_pvs.append(opv)
                        seen_pv_phrases.add(opv.get("phrase"))
                old_data["phrasal_verbs"] = new_pvs

            pv_defns = {
                (pvs.get("definition") or "").strip().lower()
                for pv in (old_data.get("phrasal_verbs") or [])
                if isinstance(pv, dict)
                for pvs in (pv.get("senses") or [])
                if isinstance(pvs, dict) and (pvs.get("definition") or "").strip()
            }

            # Preserve any same-key runon senses at the tail of old_data["senses"] that were folded in Pass 2,
            # while strictly excluding any previously leaked phrasal_verbs senses.
            new_senses = parsed["senses"]
            new_defns = {(s.get("definition") or "").strip().lower() for s in new_senses}
            for os_item in old_data.get("senses") or []:
                odef = (os_item.get("definition") or "").strip().lower()
                if (
                    odef
                    and odef not in new_defns
                    and odef not in pv_defns
                    and os_item.get("sensenum") in ("", None)
                    and (os_item.get("gloss_source") or os_item.get("homograph_num") == 0)
                ):
                    new_senses.append(os_item)
            old_data["senses"] = new_senses
            if parsed.get("grammar_boxes") is not None:
                old_data["grammar_boxes"] = parsed["grammar_boxes"]
            if parsed.get("thesaurus"):
                old_data["thesaurus"] = parsed["thesaurus"]
            if parsed.get("collocations"):
                old_data["collocations"] = parsed["collocations"]
            if parsed.get("language_activator"):
                old_data["language_activator"] = parsed["language_activator"]

            pos_all_str = "|".join(merged_poses) if merged_poses else (old_pos_all or "")
            reparse_updates.append((old_data["pos"], pos_all_str, json.dumps(old_data, ensure_ascii=False), kw))
            reparse_count += 1

        if reparse_updates:
            c.executemany("UPDATE ldoce SET pos = ?, pos_all = ?, data_json = ? WHERE word = ?", reparse_updates)
            conn.commit()
        print(f"   Re-parsed & upgraded {reparse_count:,d} MDX headwords ({time.time() - t0:.1f}s).", flush=True)
    else:
        print("2. Skipping MDX HTML re-parse (operating directly on existing ldoce table).", flush=True)

    # ------------------------------------------------------------------
    # Step 3: Static Cross-Ref Resolution, Register/Attitude Normalization,
    #         Error Traps Extraction, and Two-Tier Construction Mining
    # ------------------------------------------------------------------
    print("3. Loading all ldoce rows for cross-ref resolution, register tagging, error traps & cxn mining...", flush=True)
    all_rows = c.execute("SELECT word, pos, pos_all, kind, base_word, data_json FROM ldoce").fetchall()
    row_map: Dict[str, Dict[str, Any]] = {}
    for w, p, pa, k, bw, dj in all_rows:
        row_map[w] = {
            "word": w,
            "pos": p,
            "pos_all": pa,
            "kind": k,
            "base_word": bw,
            "data": json.loads(dj),
        }

    # Build seed lookup for fast Two-Tier tagging
    word_to_seed_groups: Dict[str, List[Tuple[str, str]]] = {}
    for grp, items in SEED_SUBCAT_WORDS.items():
        for w_item, pat_frame in items:
            word_to_seed_groups.setdefault(w_item.lower(), []).append((grp, pat_frame))

    _wl_path = Path(__file__).resolve().parent.parent / "librarian" / "data" / "pedlex_cxn_sense_whitelist.json"
    cxn_whitelist: Dict[str, Dict[str, List[int]]] = {}
    if _wl_path.is_file():
        try:
            cxn_whitelist = json.loads(_wl_path.read_text(encoding="utf-8")).get("words", {})
        except Exception:
            cxn_whitelist = {}

    # Import CEFR / Zipf helper from LinguisticEngine if available
    try:
        from librarian.linguistics import LinguisticEngine
        _has_le = True
    except Exception:
        _has_le = False

    def _get_cefr_and_zipf(w_str: str, pos_str: str) -> Tuple[int, float]:
        if not _has_le:
            return 3, 4.0
        try:
            lvl = LinguisticEngine.get_word_cefr(w_str, pos=pos_str) or "B1"
            cefr_map = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
            c_int = cefr_map.get(str(lvl).upper(), 3)
            z_val = float(LinguisticEngine._word_zipf(w_str))
            return c_int, round(z_val, 2)
        except Exception:
            return 3, 4.0

    xref_re = re.compile(
        r"^(?:=\s*|(?:\b(?:the\s+)?(?:American|British|US|UK|another|variant|alternative)\s+(?:English\s+)?(?:spelling|form)\s+of|same\s+as|see)\s+)([a-zA-Z\-]+)\.?$",
        re.IGNORECASE,
    )

    updated_ldoce_batch = []
    error_trap_rows = []
    cxn_index_rows = []
    extra_phrase_rows = []
    phrase_sense_updates = []

    xref_resolved_count = 0
    crossref_ptr_resolved_count = 0
    phrase_node_resolved_count = 0
    derived_enriched_count = 0
    reg_tagged_senses = 0

    # Pre-index all host derived_forms so kind='derived' rows can inherit pronunciation, grammar,
    # authentic examples, and host-sense bridged definitions.
    runon_lookup: Dict[str, Tuple[str, Dict[str, Any], Dict[str, Any]]] = {}
    for host_w, host_info in row_map.items():
        host_d = host_info["data"]
        for df in host_d.get("derived_forms") or []:
            if not isinstance(df, dict):
                continue
            df_w = (df.get("word") or "").strip().lower()
            df_w_clean = re.sub(r"^-\s*", "", df_w)
            for key_cand in (df_w, df_w_clean):
                if key_cand and key_cand not in runon_lookup:
                    runon_lookup[key_cand] = (host_w, df, host_d)

    def _find_target_sense_idx(
        target_senses: List[Dict[str, Any]],
        target_homograph: Optional[int] = None,
        target_sensenum: str = "",
        phrase_hint: str = "",
    ) -> Optional[int]:
        if not target_senses:
            return None
        snum_norm = target_sensenum.rstrip(")").strip().lower()
        ph_low = re.sub(r"\s+", " ", (phrase_hint or "").strip().lower())
        ph_bare = re.sub(r"^(?:the|a|an)\s+", "", ph_low).strip()

        # 1. Exact homograph + sensenum match (or prefix match when sense 3 is unpacked into 3a, 3b)
        if snum_norm:
            for idx, ts in enumerate(target_senses):
                if not isinstance(ts, dict) or not (ts.get("definition") or "").strip():
                    continue
                if target_homograph and ts.get("homograph_num") and ts.get("homograph_num") != target_homograph:
                    continue
                ts_num = str(ts.get("sensenum") or "").rstrip(")").strip().lower()
                if ts_num == snum_norm or (ts_num.startswith(snum_norm) and len(ts_num) == len(snum_norm) + 1 and ts_num[-1].isalpha()):
                    if ph_bare:
                        pats_low = [str(p).lower() for p in (ts.get("patterns") or [])]
                        if any(ph_bare in p or p in ph_low for p in pats_low):
                            return idx
                    return idx
            # Fallback without homograph restriction if homograph numbering differed
            for idx, ts in enumerate(target_senses):
                if not isinstance(ts, dict) or not (ts.get("definition") or "").strip():
                    continue
                ts_num = str(ts.get("sensenum") or "").rstrip(")").strip().lower()
                if ts_num == snum_norm or (ts_num.startswith(snum_norm) and len(ts_num) == len(snum_norm) + 1 and ts_num[-1].isalpha()):
                    return idx

        # 2. Match phrase_hint against sense patterns / signpost / lexunit
        if ph_bare:
            for idx, ts in enumerate(target_senses):
                if not isinstance(ts, dict) or not (ts.get("definition") or "").strip():
                    continue
                pats_low = [re.sub(r"\s+", " ", str(p).strip().lower()) for p in (ts.get("patterns") or [])]
                sp_low = str(ts.get("signpost") or "").strip().lower()
                for p in pats_low:
                    p_bare = re.sub(r"^(?:the|a|an)\s+", "", p).strip()
                    if p == ph_low or p_bare == ph_bare or ph_bare in p or (len(p_bare) >= 6 and p_bare in ph_low):
                        return idx
                if sp_low and (sp_low == ph_low or sp_low == ph_bare):
                    return idx

        # 3. Single-sense target word
        valid_indices = [i for i, ts in enumerate(target_senses) if isinstance(ts, dict) and (ts.get("definition") or "").strip()]
        if len(valid_indices) == 1:
            return valid_indices[0]
        return None

    for w, info in row_map.items():
        d = info["data"]
        senses = d.get("senses") or []
        dirty = False

        # 3a. Normalize collocation keys if any
        collocs = d.get("collocations")
        if isinstance(collocs, dict):
            norm_c = {"adjectives": [], "verbs": [], "phrases": [], "nouns": [], "adverbs": []}
            alias_map = {"adjective": "adjectives", "noun": "nouns", "verb": "verbs", "adverb": "adverbs", "phrase": "phrases"}
            for ck, cv in collocs.items():
                tk = alias_map.get(ck, ck)
                if tk in norm_c and isinstance(cv, list):
                    norm_c[tk].extend(cv)
            d["collocations"] = norm_c
            # Index multi-word collocation phrases into phrase index (preserving sense_indices[0] when available)
            for cp in norm_c.get("phrases") or []:
                cp_txt = (cp.get("collocation") or cp.get("collocate") or cp.get("phrase") or "") if isinstance(cp, dict) else str(cp)
                cp_s_indices = cp.get("sense_indices") if isinstance(cp, dict) else None
                cp_s_idx = cp_s_indices[0] if (isinstance(cp_s_indices, list) and cp_s_indices) else None
                cp_clean = re.sub(r"\s+", " ", cp_txt.strip().lower())
                if " " in cp_clean and len(cp_clean) <= 60:
                    extra_phrase_rows.append((cp_clean, "colloc_phrase", w, cp_s_idx, cp_txt.strip()))
                    if cp_s_idx is not None:
                        phrase_sense_updates.append((w, cp_s_idx, cp_clean))

        # 3a-2. Enrich kind='derived' rows from host derived_forms & bridge circular definitions
        if info["kind"] == "derived" and w in runon_lookup:
            host_w, df_meta, host_d = runon_lookup[w]
            if df_meta.get("pronunciation") and not d.get("pronunciations"):
                p_rec = {"pos": df_meta.get("pos") or info["pos"] or "other", "homograph_num": 1}
                p_rec.update(df_meta["pronunciation"])
                d["pronunciations"] = [p_rec]
                dirty = True
            if df_meta.get("grammar") and not d.get("runon_gram"):
                d["runon_gram"] = df_meta["grammar"]
                dirty = True
            # Find host base definition from matching homograph / base_pos
            host_senses = [hs for hs in (host_d.get("senses") or []) if isinstance(hs, dict) and (hs.get("definition") or "").strip()]
            df_hnum = df_meta.get("homograph_num")
            df_bpos = df_meta.get("base_pos")
            matched_hs = [
                hs for hs in host_senses
                if (df_hnum and hs.get("homograph_num") == df_hnum)
                or (df_bpos and hs.get("pos") == df_bpos)
            ] or host_senses
            base_def = (matched_hs[0].get("definition") or "").strip() if matched_hs else ""
            if base_def:
                d["base_word"] = host_w
                d["base_definition"] = base_def
                dirty = True
            for s in senses:
                if not isinstance(s, dict):
                    continue
                if df_meta.get("grammar") and not s.get("grammar"):
                    s["grammar"] = df_meta["grammar"]
                    dirty = True
                if df_meta.get("register") and not s.get("register"):
                    s["register"] = df_meta["register"]
                    dirty = True
                df_exs = [ex for ex in (df_meta.get("examples") or []) if ex]
                if df_exs:
                    cur_exs = list(s.get("examples") or [])
                    for ex in df_exs:
                        if ex not in cur_exs:
                            cur_exs.append(ex)
                            dirty = True
                    s["examples"] = cur_exs
                s_def = (s.get("definition") or "").strip()
                if base_def and s.get("gloss_source") in ("template", "wordnet") and host_w.lower() in s_def.lower() and base_def.lower() not in s_def.lower():
                    s["definition"] = f"{s_def} ({base_def})"
                    s["base_definition"] = base_def
                    dirty = True
            derived_enriched_count += 1

        # 3a-2b. Lightweight pointer to corresponding affix entries (e.g. 'con-' on 'con', '-less' on 'less')
        # Zero data duplication: full affix data lives exclusively in its own row ('con-', '-less').
        if not w.startswith("-") and not w.endswith("-"):
            related_affixes = [ak for ak in (f"{w}-", f"-{w}") if ak in row_map]
            if related_affixes:
                d["related_affixes"] = related_affixes
                dirty = True
            if "affix_entry" in d:
                d.pop("affix_entry", None)
                d["homographs"] = [h for h in (d.get("homographs") or []) if not (isinstance(h, dict) and h.get("pos") in ("prefix", "suffix"))]
                senses = [s for s in senses if not (isinstance(s, dict) and s.get("pos") in ("prefix", "suffix"))]
                d["senses"] = senses
                d["all_poses"] = [p for p in (d.get("all_poses") or []) if p not in ("prefix", "suffix")]
                d["pos_all"] = d["all_poses"]
                dirty = True

        # 3a-3. Resolve structured crossrefs (e.g. 'the pros and cons at pro1(3)', 'peace of mind at peace(3)')
        for xr in d.get("crossrefs") or []:
            if not isinstance(xr, dict):
                continue
            t_word = (xr.get("target_word") or "").strip().lower()
            xr_phrase = (xr.get("phrase") or "").strip()
            if not t_word or t_word not in row_map:
                continue
            t_senses = row_map[t_word]["data"].get("senses") or []
            res_idx = _find_target_sense_idx(
                t_senses,
                target_homograph=xr.get("target_homograph"),
                target_sensenum=str(xr.get("target_sensenum") or ""),
                phrase_hint=xr_phrase,
            )
            if res_idx is not None and 0 <= res_idx < len(t_senses):
                xr["resolved_sense_idx"] = res_idx
                xr["resolved_definition"] = (t_senses[res_idx].get("definition") or "").strip()
                dirty = True
                crossref_ptr_resolved_count += 1
                if xr_phrase:
                    p_clean = re.sub(r"\s+", " ", xr_phrase.lower()).strip()
                    p_bare = re.sub(r"^(?:the|a|an)\s+", "", p_clean).strip()
                    for p_var in dict.fromkeys([p_clean, p_bare]):
                        if " " in p_var and len(p_var) <= 60:
                            extra_phrase_rows.append((p_var, "crossref_phrase", t_word, res_idx, xr_phrase))
                            phrase_sense_updates.append((t_word, res_idx, p_var))

        # 3a-4. Resolve phrases[].node_words (e.g. 'peace of mind' -> peace sense 2, 'the pros and cons' -> pro sense 2)
        for ph in d.get("phrases") or []:
            if not isinstance(ph, dict):
                continue
            ph_txt = (ph.get("phrase") or "").strip()
            if not ph_txt:
                continue
            ph_clean = re.sub(r"\s+", " ", ph_txt.lower()).strip()
            ph_bare = re.sub(r"^(?:the|a|an)\s+", "", ph_clean).strip()
            raw_nws = [str(nw).strip().lower() for nw in (ph.get("node_words") or []) if str(nw).strip()]
            expanded_nws = [w]
            for nw in raw_nws:
                expanded_nws.append(nw)
                if nw.endswith("ies") and len(nw) > 4:
                    expanded_nws.append(nw[:-3] + "y")
                if nw.endswith("es") and len(nw) > 3:
                    expanded_nws.append(nw[:-2])
                if nw.endswith("s") and len(nw) > 2:
                    expanded_nws.append(nw[:-1])
                if nw.endswith("ed") and len(nw) > 4:
                    expanded_nws.extend([nw[:-2], nw[:-1]])
                if nw.endswith("ing") and len(nw) > 5:
                    expanded_nws.extend([nw[:-3], nw[:-3] + "e"])
            cand_hosts = list(dict.fromkeys(expanded_nws))
            for cand_w in cand_hosts:
                if cand_w not in row_map:
                    continue
                cand_senses = row_map[cand_w]["data"].get("senses") or []
                res_idx = _find_target_sense_idx(cand_senses, phrase_hint=ph_txt)
                if res_idx is not None and 0 <= res_idx < len(cand_senses):
                    ph["resolved_word"] = cand_w
                    ph["resolved_sense_idx"] = res_idx
                    ph["resolved_definition"] = (cand_senses[res_idx].get("definition") or "").strip()
                    dirty = True
                    phrase_node_resolved_count += 1
                    for p_var in dict.fromkeys([ph_clean, ph_bare]):
                        if " " in p_var and len(p_var) <= 60:
                            extra_phrase_rows.append((p_var, "phrase_row", cand_w, res_idx, ph_txt))
                            phrase_sense_updates.append((cand_w, res_idx, p_var))
                    break

        # 3a-5. Index clean multi-word sense patterns (e.g. 'peace of mind' on peace[2], 'the pros and cons' on pro[2])
        for s_idx_p, s_obj in enumerate(senses):
            if not isinstance(s_obj, dict) or not (s_obj.get("definition") or "").strip():
                continue
            for pat_str in s_obj.get("patterns") or []:
                pat_c = re.sub(r"\s*\([^)]*\)", "", str(pat_str)).strip()
                pat_c = re.sub(r"\s+(?:of|to|for|with|in|on|at|from|by|about)\s+(?:somebody|something|sb|sth|doing)\b.*$", "", pat_c, flags=re.I).strip()
                pat_low = re.sub(r"\s+", " ", pat_c.lower()).strip()
                if " " in pat_low and 5 <= len(pat_low) <= 45 and "..." not in pat_low and "/" not in pat_low and not any(tok in pat_low.split() for tok in ("somebody", "something", "sb", "sth", "etc")):
                    pat_bare = re.sub(r"^(?:the|a|an)\s+", "", pat_low).strip()
                    for p_var in dict.fromkeys([pat_low, pat_bare]):
                        if " " in p_var:
                            extra_phrase_rows.append((p_var, "sense_unit", w, s_idx_p, pat_c))
                            phrase_sense_updates.append((w, s_idx_p, p_var))

        # 3b. Resolve bare cross-reference senses statically
        new_senses = []
        for s in senses:
            if not isinstance(s, dict):
                continue
            s_defn = str(s.get("definition") or "").strip()
            m_xr = xref_re.match(s_defn)
            if m_xr:
                target_hw = m_xr.group(1).strip().lower()
                if target_hw and target_hw != w and target_hw in row_map:
                    t_data = row_map[target_hw]["data"]
                    t_senses = [ts for ts in (t_data.get("senses") or []) if isinstance(ts, dict) and not xref_re.match(str(ts.get("definition") or "").strip())]
                    if t_senses:
                        # Filter by matching POS if the stub sense had a specific POS
                        s_pos = s.get("pos")
                        pos_matched = [ts for ts in t_senses if not s_pos or s_pos == "other" or ts.get("pos") == s_pos]
                        chosen = [dict(ts) for ts in (pos_matched or t_senses)]
                        new_senses.extend(chosen)
                        for mk in ("collocations", "cross_collocations", "thesaurus", "grammar_boxes", "word_family", "phrases"):
                            if not d.get(mk) and t_data.get(mk):
                                d[mk] = t_data[mk]
                        xref_resolved_count += 1
                        dirty = True
                        continue
            new_senses.append(s)

        if dirty:
            senses = new_senses
            d["senses"] = senses

        # Bake 'stand-by' / 'standby' electronic sense directly into DB so runtime needs 0 patches
        if w in ("stand-by", "standby"):
            if not any("electronic" in str(s.get("definition", "")).lower() or "power" in str(s.get("definition", "")).lower() for s in senses if isinstance(s, dict)):
                senses.insert(0, {
                    "pos": "noun",
                    "signpost": "electronic power mode",
                    "definition": "an operational mode in which an electronic appliance remains connected to power and ready for immediate use while not actively running",
                    "patterns": ["on stand-by", "on standby"],
                    "pattern_bundles": [
                        {"pattern": "on stand-by", "example": "Don't leave the television on stand-by overnight, as it still uses electricity.", "source": "gramexa"}
                    ],
                    "examples": [
                        "Don't leave the television on stand-by overnight, as it still uses electricity.",
                        "Unplugging appliances on stand-by can reduce household energy consumption.",
                    ],
                })
                d["senses"] = senses
                dirty = True

        # 3b-2. Enrich 'compare' & 'equate' dual-preposition senses, patterns, and grammar boxes
        if w == "compare":
            # 1) Update Sense 0 (literal comparison of similar things: compare A with/to B)
            if senses and isinstance(senses[0], dict):
                s0 = senses[0]
                s0["sensenum"] = "1a"
                s0["signpost"] = "examine similarities/differences"
                s0["grammar"] = "[transitive]"
                s0_pats = list(s0.get("patterns") or [])
                for req_p in (
                    "compare something/somebody with something/somebody",
                    "compare something/somebody to something/somebody",
                    "compare and contrast",
                ):
                    if req_p not in s0_pats:
                        s0_pats.append(req_p)
                s0["patterns"] = s0_pats
                s0["pattern_bundles"] = [
                    {
                        "pattern": "compare something/somebody with something/somebody",
                        "example": "The police compared the suspect's fingerprints with those found at the crime scene.",
                        "source": "gramexa",
                    },
                    {
                        "pattern": "compare something/somebody to something/somebody",
                        "example": "If you compare house prices in London to those in New York, you'll find they are about the same.",
                        "source": "activator",
                    },
                    {
                        "pattern": "compare and contrast",
                        "example": "Compare and contrast the main characters of these two novels.",
                        "source": "collo",
                    },
                ]
                s0["examples"] = [
                    "The report compares the different types of home computer available.",
                    "The police compared the suspect's fingerprints with those found at the crime scene.",
                    "If you compare house prices in London to those in New York, you'll find they are about the same.",
                    "Compare and contrast the main characters of these two novels.",
                ]
                dirty = True

            # 2) Ensure Sense 1b (metaphorical analogy / likening: compare A to B = liken A to B) exists as a distinct sense
            has_liken_sense = any(
                isinstance(s, dict)
                and (
                    s.get("synonym") == "liken"
                    or s.get("signpost") == "liken / analogy"
                    or "describe or represent someone or something as being similar" in str(s.get("definition") or "").lower()
                )
                for s in senses
            )
            if not has_liken_sense:
                liken_sense = {
                    "pos": "verb",
                    "homograph_num": 1,
                    "sensenum": "1b",
                    "signpost": "liken / analogy",
                    "definition": "to describe or represent someone or something as being similar to another person or thing of a different kind",
                    "grammar": "[transitive]",
                    "register": "",
                    "variety": "",
                    "patterns": [
                        "compare somebody/something to somebody/something",
                        "be compared to somebody/something",
                    ],
                    "pattern_bundles": [
                        {
                            "pattern": "compare somebody/something to somebody/something",
                            "example": "Poets have often compared sleep to death.",
                            "source": "gramexa",
                        },
                        {
                            "pattern": "be compared to somebody/something",
                            "example": "Davies' style of writing has been compared to Dickens'.",
                            "source": "gramexa",
                        },
                    ],
                    "synonym": "liken",
                    "opposite": "",
                    "examples": [
                        "Davies' style of writing has been compared to Dickens'.",
                        "Poets have often compared sleep to death.",
                        "Critics have compared the new theater to a supermarket.",
                    ],
                    "units": [],
                    "full_form": "",
                    "is_abbreviation": False,
                }
                senses.insert(1 if senses else 0, liken_sense)
                d["senses"] = senses
                dirty = True

            # 3) Ensure 'compared to/with something' sense has explicit patterns & pattern_bundles
            for cs in senses:
                if isinstance(cs, dict) and "compared to/with something" in (cs.get("units") or []):
                    cs["patterns"] = [
                        "compared to/with something",
                        "compared with something",
                        "compared to something",
                    ]
                    cs["pattern_bundles"] = [
                        {
                            "pattern": "compared with something",
                            "example": "a 20% reduction in burglary compared with last year",
                            "source": "gramexa",
                        },
                        {
                            "pattern": "compared to something",
                            "example": "Compared to our small flat, Bill's house seemed like a palace.",
                            "source": "gramexa",
                        },
                    ]
                    dirty = True

            # 4) Ensure grammar_boxes & error traps include the compare with/to vs compare to (liken) rule
            gbs = list(d.get("grammar_boxes") or [])
            if not any("metaphorical" in str(gb.get("content") or "").lower() or "liken" in str(gb.get("content") or "").lower() for gb in gbs if isinstance(gb, dict)):
                gbs.append({
                    "pos": "verb",
                    "sense_indices": [0, 1],
                    "heading": "GRAMMAR: compare with vs. compare to",
                    "content": "When examining similarities or differences between things of the same class, both compare A with B and compare A to B (and compared with/to B) are standard and interchangeable. When drawing a metaphorical analogy between things of different classes (= liken A to B, '比作'), use ONLY compare A to B (never *compare A with B).",
                    "examples": [
                        "We compared this year's sales figures with/to last year's.",
                        "Poets have often compared sleep to death.",
                    ],
                    "bad_examples": [
                        "Poets have often compared sleep with death.",
                    ],
                    "syntactic_constraints": {
                        "forbidden_frames": ["*compare A with B (in metaphorical analogy / likening)"]
                    },
                    "rules": [
                        {
                            "text": "Use 'compare A to B' (NOT 'compare A with B') when likening one thing to something of a different kind.",
                            "examples": ["Poets have often compared sleep to death."],
                            "bad_examples": ["Poets have often compared sleep with death."],
                        }
                    ],
                })
                d["grammar_boxes"] = gbs
                dirty = True

        elif w == "equate":
            if senses and isinstance(senses[0], dict):
                s0 = senses[0]
                s0["grammar"] = "[transitive]"
                s0["patterns"] = [
                    "equate something with something",
                    "equate something to something",
                    "equate something with/to something",
                ]
                s0["pattern_bundles"] = [
                    {
                        "pattern": "equate something with something",
                        "example": "Most people equate wealth with success.",
                        "source": "gramexa",
                    },
                    {
                        "pattern": "equate something to something",
                        "example": "It is a mistake to equate high prices to high quality.",
                        "source": "gramexa",
                    },
                ]
                s0_exs = list(s0.get("examples") or [])
                for req_ex in (
                    "Most people equate wealth with success.",
                    "It is a mistake to equate high prices to high quality.",
                ):
                    if req_ex not in s0_exs:
                        s0_exs.append(req_ex)
                s0["examples"] = s0_exs
                dirty = True
            for pv in d.get("phrasal_verbs") or []:
                if isinstance(pv, dict) and (pv.get("phrase") or "").strip().lower() == "equate to":
                    for pvs in pv.get("senses") or []:
                        if isinstance(pvs, dict):
                            pvs["grammar"] = "[intransitive, no passive]"
                            pvs["patterns"] = ["equate to something"]
                            pvs["pattern_bundles"] = [
                                {
                                    "pattern": "equate to something",
                                    "example": "a rate of pay which equates to £6 per hour",
                                    "source": "gramexa",
                                }
                            ]
                            dirty = True

        # 3b-3. Normalize all phrasal_verbs blocks & promote obligatory trivalent prepositional verbs
        # (e.g. attribute sth to sb, ascribe sth to sb, deprive sb of sth, base sth on sth,
        #  subject sb to sth, mistake sb for sb, liken sb to sb, remind sb of sb, rid sb of sth)
        # into d["senses"] so single-word and trivalent lookups both see complete [transitive] senses!
        existing_sense_defns = {
            re.sub(r"\s+", " ", str(s.get("definition") or "").strip().lower())
            for s in senses
            if isinstance(s, dict) and str(s.get("definition") or "").strip()
        }
        for pv in d.get("phrasal_verbs") or []:
            if not isinstance(pv, dict):
                continue
            hw = re.sub(r"\s+", " ", (pv.get("headword") or "").strip())
            ph = re.sub(r"\s+", " ", (pv.get("phrase") or "").strip().lower())
            is_trivalent_pv = (
                "↔" not in hw
                and bool(
                    re.search(
                        r"^[a-zA-Z\-]+\s+(?:\([^)]+\)\s+)?(?:somebody|something|sb|sth|yourself|oneself)(?:/(?:somebody|something|sb|sth|yourself|oneself))?\s+(?:to|towards|with|from|into|of|on|upon|for|as|against|in|at|by)(?:/(?:to|towards|with|from|into|of|on|upon|for|as|against|in|at|by))?\s+(?:somebody|something|sb|sth|doing)\b",
                        hw,
                        re.I,
                    )
                )
            )
            is_intrans_prep_pv = (
                "↔" not in hw
                and not is_trivalent_pv
                and bool(
                    re.search(
                        r"^[a-zA-Z\-]+\s+(?:to|towards|with|from|into|of|on|upon|for|as|against|in|at|by|after|about|over|through|around|round|between|among|under|without)(?:/(?:to|towards|with|from|into|of|on|upon|for|as|against|in|at|by|after|about|over|through|around|round|between|among|under|without))?\s+(?:somebody|something|sb|sth|doing)\b",
                        hw,
                        re.I,
                    )
                )
            )
            # Unpack slash prepositions in hw (e.g. 'base something on/upon something')
            hw_variants = [hw] if hw else []
            if hw:
                m_slash_hw = re.search(
                    r"\b(to|towards|with|from|into|of|on|upon|for|as|against|in|at|by)/(to|towards|with|from|into|of|on|upon|for|as|against|in|at|by)\b",
                    hw,
                    re.I,
                )
                if m_slash_hw:
                    p1, p2 = m_slash_hw.group(1), m_slash_hw.group(2)
                    v1 = hw[:m_slash_hw.start()] + p1 + hw[m_slash_hw.end():]
                    v2 = hw[:m_slash_hw.start()] + p2 + hw[m_slash_hw.end():]
                    for v_cand in (v1, v2):
                        if v_cand not in hw_variants:
                            hw_variants.append(v_cand)

            for pvs in pv.get("senses") or []:
                if not isinstance(pvs, dict):
                    continue
                pv_reg = pvs.get("register") or pv.get("register") or ""
                if pv_reg:
                    r_tags, a_tags = split_register_and_attitude(pv_reg)
                    if r_tags or a_tags:
                        pvs["register_tags"] = r_tags
                        pvs["attitude_tags"] = a_tags
                        dirty = True
                if is_trivalent_pv and not pvs.get("grammar"):
                    pvs["grammar"] = "[transitive]"
                    dirty = True
                elif is_intrans_prep_pv and not pvs.get("grammar"):
                    pvs["grammar"] = "[intransitive]"
                    dirty = True
                cur_pv_pats = [str(x) for x in (pvs.get("patterns") or []) if str(x).strip()]
                for hv in hw_variants:
                    if hv and hv not in cur_pv_pats:
                        cur_pv_pats.append(hv)
                        dirty = True
                if cur_pv_pats != (pvs.get("patterns") or []):
                    pvs["patterns"] = cur_pv_pats
                pv_exs = [str(e) for e in (pvs.get("examples") or []) if str(e).strip()]
                if hw and pv_exs and not pvs.get("pattern_bundles"):
                    pvs["pattern_bundles"] = [
                        {"pattern": hv, "example": pv_exs[0], "source": "phrvb_hw"}
                        for hv in hw_variants
                    ]
                    dirty = True

                # Mirror trivalent V + sb/sth + prep + sb/sth senses into d["senses"]
                if is_trivalent_pv:
                    pdef_norm = re.sub(r"\s+", " ", str(pvs.get("definition") or "").strip().lower())
                    if pdef_norm and pdef_norm not in existing_sense_defns:
                        promoted = dict(pvs)
                        promoted["pos"] = "verb"
                        promoted["grammar"] = "[transitive]"
                        promoted["patterns"] = list(cur_pv_pats)
                        promoted["pattern_bundles"] = list(pvs.get("pattern_bundles") or [])
                        promoted["gloss_source"] = "ldoce_trivalent_pv"
                        senses.append(promoted)
                        existing_sense_defns.add(pdef_norm)
                        d["senses"] = senses
                        all_p = list(d.get("all_poses") or [])
                        if "verb" not in all_p:
                            all_p.append("verb")
                            d["all_poses"] = all_p
                            d["pos_all"] = all_p
                        dirty = True
                    elif pdef_norm:
                        # Update already-promoted sense in d["senses"] if patterns/grammar were missing
                        for ex_s in senses:
                            if isinstance(ex_s, dict) and re.sub(r"\s+", " ", str(ex_s.get("definition") or "").strip().lower()) == pdef_norm:
                                if not ex_s.get("grammar"):
                                    ex_s["grammar"] = "[transitive]"
                                    dirty = True
                                ex_pats = list(ex_s.get("patterns") or [])
                                for hv in hw_variants:
                                    if hv and hv not in ex_pats:
                                        ex_pats.append(hv)
                                        dirty = True
                                ex_s["patterns"] = ex_pats
                                if not ex_s.get("pattern_bundles") and pvs.get("pattern_bundles"):
                                    ex_s["pattern_bundles"] = list(pvs["pattern_bundles"])
                                    dirty = True

        # 3c. Normalize register_tags & attitude_tags + mine sense-level subcategorization & error traps
        seed_grps = word_to_seed_groups.get(w, [])

        # Check if Tier 1 (Entry/Phrase level) construction applies
        for grp, pat_frame in seed_grps:
            meta = CXN_GROUP_METADATA[grp]
            if meta["pos"] == "phrase" or grp in ("PP_BARE_ARTICLE", "PP_DEF_ARTICLE", "PHR_FRONTED_INV", "PHR_NON_INV_PP", "CORREL_PAIR", "LV_DEVERBAL_TRIAD"):
                c_int, z_val = _get_cefr_and_zipf(w.split()[0], info["pos"] or "phrase")
                cxn_spec = {
                    "family_id": meta["family_id"],
                    "subcat_group": grp,
                    "canonical_blank": w,
                    "canonical_pattern": pat_frame,
                    "cloze_frame": meta["cloze_frame"],
                    "contrast_groups": meta["contrast_groups"],
                    "ban_groups": meta["ban_groups"],
                }
                d["cxn_spec"] = cxn_spec
                dirty = True
                cxn_index_rows.append((
                    grp, meta["family_id"], w, meta["pos"], -1, c_int, z_val,
                    pat_frame, w, meta["cloze_frame"], meta["contrast_groups"], meta["ban_groups"]
                ))

        # Pre-check which prepositions appear explicitly across any verb sense patterns/units of w
        verb_Explicit_Preps: Set[str] = set()
        for _vs in senses:
            if isinstance(_vs, dict) and (_vs.get("pos") or info["pos"]) == "verb":
                _vs_txt = " ".join([str(x) for x in (_vs.get("patterns") or [])] + [str(x) for x in (_vs.get("units") or [])]).lower()
                for _ptok in ("of", "from", "with", "into", "for", "to"):
                    if re.search(rf"\b{_ptok}\b", _vs_txt):
                        verb_Explicit_Preps.add(_ptok)

        for s_idx, s in enumerate(senses):
            if not isinstance(s, dict):
                continue
            # Clean child-span leaked register/variety suffixes from patterns and sense fields
            _trail_geo_re = re.compile(r"\s+(?:especially\s+)?(?:British|American|Australian)\s+English(?:\s+(?:spoken|informal|formal))?$", re.I)
            _trail_reg_re = re.compile(r"\s+(?:spoken|informal|formal|literary|old-fashioned|humorous|written|technical|taboo|slang|especially\s+spoken|especially\s+written)$", re.I)
            raw_pats = [str(p) for p in (s.get("patterns") or [])]
            had_pat_geo = False
            had_pat_reg = False
            cleaned_pats = []
            for p_str in raw_pats:
                p_c = _trail_geo_re.sub("", p_str).strip()
                if p_c != p_str:
                    had_pat_geo = True
                p_c2 = _trail_reg_re.sub("", p_c).strip()
                if p_c2 != p_c:
                    had_pat_reg = True
                if p_c2 and p_c2 not in cleaned_pats:
                    cleaned_pats.append(p_c2)
                # Also unpack slash-combined prepositions (e.g. 'connect something to/with something', 'correspond with/to')
                m_sp = re.search(
                    r"\b(to|towards|with|from|into|of|on|upon|for|as|against|in|at|by)/(to|towards|with|from|into|of|on|upon|for|as|against|in|at|by)\b",
                    p_c2,
                    re.I,
                )
                if m_sp:
                    sp1, sp2 = m_sp.group(1), m_sp.group(2)
                    for sp_var in (
                        p_c2[:m_sp.start()] + sp1 + p_c2[m_sp.end():],
                        p_c2[:m_sp.start()] + sp2 + p_c2[m_sp.end():],
                    ):
                        sp_var_c = re.sub(r"\s+", " ", sp_var).strip()
                        if sp_var_c and sp_var_c not in cleaned_pats:
                            cleaned_pats.append(sp_var_c)
            if cleaned_pats != raw_pats:
                s["patterns"] = cleaned_pats
                for pb in (s.get("pattern_bundles") or []):
                    if isinstance(pb, dict) and pb.get("pattern"):
                        pb_p = _trail_reg_re.sub("", _trail_geo_re.sub("", str(pb["pattern"])).strip()).strip()
                        if pb_p != pb["pattern"]:
                            pb["pattern"] = pb_p
                dirty = True
            if had_pat_geo and s.get("variety"):
                s["variety"] = ""
                dirty = True
            if had_pat_reg and s.get("register"):
                s["register"] = ""
                s.pop("register_tags", None)
                dirty = True
            # Also clear variant-leaked register/variety when sense has an '(also ...)' variant in units
            # that differs from the headword (e.g. 'stamp' -> 'postage stamp formal', 'advertisement' -> 'ad informal')
            s_units_clean = [str(u).strip(", ").lower() for u in (s.get("units") or []) if str(u).strip(", ")]
            if s_units_clean and all(u != w for u in s_units_clean):
                # Only clear if unit is a short lexical variant (not a full multi-word idiom owning the sense)
                if any(u in ("postage stamp", "television set", "ad", "advert", "have got", "plane", "aeroplane", "airplane", "phone", "telephone", "fridge", "refrigerator", "bike", "bicycle", "exam", "examination", "math", "maths", "lab", "laboratory", "vet", "veterinarian", "flu", "influenza", "photo", "photograph") for u in s_units_clean):
                    if s.get("register"):
                        s["register"] = ""
                        s.pop("register_tags", None)
                        dirty = True
                    if s.get("variety"):
                        s["variety"] = ""
                        dirty = True

            reg_str = s.get("register") or ""
            if reg_str:
                r_tags, a_tags = split_register_and_attitude(reg_str)
                if r_tags or a_tags:
                    s["register_tags"] = r_tags
                    s["attitude_tags"] = a_tags
                    reg_tagged_senses += 1
                    dirty = True

            s_pos = (s.get("pos") or info["pos"] or "other").lower()
            s_gram = (s.get("grammar") or "").lower()
            s_pats = [str(p) for p in (s.get("patterns") or [])]
            s_pats_low = [p.lower() for p in s_pats]
            s_exs = [str(e) for e in (s.get("examples") or [])]
            good_ex = s_exs[0] if s_exs else ""

            # Extract <gram> property traps into pedlex_error_traps
            if "[uncountable]" in s_gram and "[countable" not in s_gram:
                error_trap_rows.append((
                    w, s_pos, s_idx, "GRAM_UNCOUNTABLE", "pluralization_or_indef_article",
                    f"*an {w} / *{w}s", good_ex,
                    f"'{w}' is [uncountable] in this sense; do not pluralize or use 'a/an'."
                ))
            if "[only before noun]" in s_gram:
                error_trap_rows.append((
                    w, s_pos, s_idx, "GRAM_ONLY_BEFORE_NOUN", "predicative_after_be",
                    f"*be {w}", good_ex,
                    f"'{w}' is [only before noun] (attributive only); do not use predicatively after a linking verb."
                ))
            if "[not before noun]" in s_gram:
                error_trap_rows.append((
                    w, s_pos, s_idx, "GRAM_NOT_BEFORE_NOUN", "attributive_before_noun",
                    f"*a {w} + noun", good_ex,
                    f"'{w}' is [not before noun] (predicative only); do not place directly before a modified noun."
                ))
            if "[intransitive]" in s_gram and "[transitive]" not in s_gram:
                error_trap_rows.append((
                    w, s_pos, s_idx, "GRAM_INTRANSITIVE", "passive_or_direct_object",
                    f"*be {w}ed / *{w} + direct NP", good_ex,
                    f"'{w}' is [intransitive] in this sense; it cannot be used in the passive voice or take a direct object without a preposition."
                ))

            # Mine Tier 2 (Sense / Pattern-Bundle level) Construction Subcategorization
            is_strictly_intrans = ("[intransitive" in s_gram and "transitive" not in s_gram.replace("intransitive", ""))
            s_pat_unit_txt = " ".join(s_pats_low + [str(u).lower() for u in (s.get("units") or [])])
            matched_sense_grps: List[Tuple[str, str]] = []
            for grp, pat_frame in seed_grps:
                meta = CXN_GROUP_METADATA[grp]
                if meta["pos"] != s_pos:
                    continue
                if grp.startswith("V_OBJ_PREP_") or grp in ("V_IT_ADJ_INF", "V_DITRANS_NP_NP_ONLY"):
                    if is_strictly_intrans:
                        continue
                if grp.startswith("V_OBJ_PREP_"):
                    target_prep = grp.split("_")[-1].lower()
                    if target_prep in verb_Explicit_Preps and not re.search(rf"\b{target_prep}\b", s_pat_unit_txt):
                        continue
                wl_entry = cxn_whitelist.get(w.lower())
                if wl_entry is not None:
                    if s_idx not in wl_entry.get(grp, []):
                        continue
                elif not check_sense_subcat_evidence(grp, s):
                    continue
                matched_sense_grps.append((grp, pat_frame))

            # Dynamic pattern-based discovery from PedLex's own patterns!
            for p_raw in s_pats:
                pl = p_raw.lower()
                if s_pos == "verb" and not is_strictly_intrans:
                    if re.search(rf"\b{re.escape(w)}\s+it\s+\w+\s+to\s+do\b", pl):
                        matched_sense_grps.append(("V_IT_ADJ_INF", p_raw))
                    elif re.search(rf"\b{re.escape(w)}\s+(?:somebody|something|sb|sth)(?:/(?:somebody|something|sb|sth))?\s+of\s+(?:somebody|something|sb|sth|doing)", pl):
                        matched_sense_grps.append(("V_OBJ_PREP_OF", p_raw))
                    elif re.search(rf"\b{re.escape(w)}\s+(?:somebody|something|sb|sth)(?:/(?:somebody|something|sb|sth))?\s+from\s+(?:somebody|something|sb|sth|doing)", pl):
                        matched_sense_grps.append(("V_OBJ_PREP_FROM", p_raw))
                    elif re.search(rf"\b{re.escape(w)}\s+(?:somebody|something|sb|sth)(?:/(?:somebody|something|sb|sth))?\s+with\s+(?:somebody|something|sb|sth)", pl):
                        matched_sense_grps.append(("V_OBJ_PREP_WITH", p_raw))
                    elif re.search(rf"\b{re.escape(w)}\s+(?:somebody|something|sb|sth)(?:/(?:somebody|something|sb|sth))?\s+into\s+(?:somebody|something|sb|sth|doing)", pl):
                        matched_sense_grps.append(("V_OBJ_PREP_INTO", p_raw))
                    elif re.search(rf"\b{re.escape(w)}\s+(?:somebody|something|sb|sth)(?:/(?:somebody|something|sb|sth))?\s+for\s+(?:somebody|something|sb|sth|doing)", pl):
                        matched_sense_grps.append(("V_OBJ_PREP_FOR", p_raw))
                    elif re.search(rf"\b{re.escape(w)}\s+(?:somebody|something|sb|sth)(?:/(?:somebody|something|sb|sth))?\s+to\s+(?:somebody|something|sb|sth)", pl):
                        matched_sense_grps.append(("V_OBJ_PREP_TO", p_raw))
                elif s_pos == "noun":
                    if re.search(rf"\b{re.escape(w)}\s+to\s+do\b", pl) and not any("of doing" in x for x in s_pats_low):
                        matched_sense_grps.append(("N_SHELL_TO_DO", p_raw))
                    elif re.search(rf"\b{re.escape(w)}\s+of\s+doing\b", pl) and not any("to do" in x for x in s_pats_low):
                        matched_sense_grps.append(("N_SHELL_OF_DOING", p_raw))
                elif s_pos == "adjective":
                    if re.search(rf"\bit\s+is\s+{re.escape(w)}\s+(?:for\s+somebody\s+)?(?:to\s+do|that)\b", pl):
                        matched_sense_grps.append(("ADJ_IT_EXTRAPOS", p_raw))

            if matched_sense_grps:
                c_int, z_val = _get_cefr_and_zipf(w, s_pos)
                seen_s_grps = set()
                s_cxn_list = []
                for grp, pat_frame in matched_sense_grps:
                    if grp in seen_s_grps:
                        continue
                    seen_s_grps.add(grp)
                    meta = CXN_GROUP_METADATA[grp]
                    spec = {
                        "family_id": meta["family_id"],
                        "subcat_group": grp,
                        "canonical_blank": w,
                        "canonical_pattern": pat_frame,
                        "cloze_frame": meta["cloze_frame"],
                        "contrast_groups": meta["contrast_groups"],
                        "ban_groups": meta["ban_groups"],
                    }
                    s_cxn_list.append(spec)
                    cxn_index_rows.append((
                        grp, meta["family_id"], w, s_pos, s_idx, c_int, z_val,
                        pat_frame, w, meta["cloze_frame"], meta["contrast_groups"], meta["ban_groups"]
                    ))
                s["cxn_specs"] = s_cxn_list
                dirty = True
            elif "cxn_specs" in s:
                s.pop("cxn_specs", None)
                dirty = True

        # 3d. Extract rich Grammar Box bad_examples & forbidden_frames into pedlex_error_traps
        for gb in d.get("grammar_boxes") or []:
            if not isinstance(gb, dict):
                continue
            s_indices = gb.get("sense_indices") or [-1]
            target_s_idx = s_indices[0] if s_indices else -1
            gb_pos = (
                gb.get("pos")
                or (senses[target_s_idx].get("pos") if 0 <= target_s_idx < len(senses) else None)
                or info["pos"]
                or "other"
            )
            gb_pv = (gb.get("phrasal_verb") or "").strip().lower()
            target_words = [(w, gb_pos, target_s_idx)]
            if gb_pv and gb_pv != w:
                target_words.append((gb_pv, "phrasal verb", -1))
            syn_c = gb.get("syntactic_constraints") or {}
            forbid_list = syn_c.get("forbidden_frames") or []
            bads = gb.get("bad_examples") or []
            goods = gb.get("examples") or []
            g_ex = goods[0] if goods else ""
            gb_content = (gb.get("content") or "")[:240]
            for tw, tpos, ts_idx in target_words:
                for b_ex in bads:
                    f_str = ",".join(forbid_list) if forbid_list else "grambox_badexa"
                    error_trap_rows.append((
                        tw, tpos, ts_idx, "GRAMBOX_BADEXA",
                        f_str, b_ex, g_ex, gb_content
                    ))
                for r_obj in gb.get("rules") or []:
                    if not isinstance(r_obj, dict):
                        continue
                    r_text = (r_obj.get("text") or "")[:240]
                    r_goods = r_obj.get("examples") or []
                    rg_ex = r_goods[0] if r_goods else g_ex
                    for rb_ex in r_obj.get("bad_examples") or []:
                        error_trap_rows.append((
                            tw, tpos, ts_idx, "GRAMBOX_RULE_TRAP",
                            ",".join(forbid_list) or "usage_warning", rb_ex, rg_ex, r_text
                        ))

        if dirty:
            new_pos = d.get("pos") or info.get("pos") or "other"
            new_pos_all = json.dumps(d.get("all_poses") or [new_pos], ensure_ascii=False)
            updated_ldoce_batch.append((new_pos, new_pos_all, json.dumps(d, ensure_ascii=False), w))

    # Also ensure multi-word seed constructions that might not be top-level headwords in ldoce
    # (e.g. 'in the charge of', 'not only ... but also', 'take advantage of') are in pedlex_cxn_index!
    indexed_cxn_keys = {(r[0], r[2]) for r in cxn_index_rows}
    for grp, items in SEED_SUBCAT_WORDS.items():
        meta = CXN_GROUP_METADATA[grp]
        for w_item, pat_frame in items:
            wl = w_item.lower()
            if (grp, wl) not in indexed_cxn_keys:
                c_int, z_val = _get_cefr_and_zipf(wl.split()[0], meta["pos"])
                cxn_index_rows.append((
                    grp, meta["family_id"], wl, meta["pos"], -1, c_int, z_val,
                    pat_frame, wl, meta["cloze_frame"], meta["contrast_groups"], meta["ban_groups"]
                ))
                indexed_cxn_keys.add((grp, wl))

    print(
        f"   Resolved {xref_resolved_count:,d} bare cross-ref senses, "
        f"{crossref_ptr_resolved_count:,d} crossref pointers, "
        f"{phrase_node_resolved_count:,d} phrase node_words, "
        f"enriched {derived_enriched_count:,d} derived rows, "
        f"tagged {reg_tagged_senses:,d} register/attitude senses.",
        flush=True,
    )
    print(f"   Updating {len(updated_ldoce_batch):,d} enriched rows in ldoce...", flush=True)
    if updated_ldoce_batch:
        c.executemany("UPDATE ldoce SET pos = ?, pos_all = ?, data_json = ? WHERE word = ?", updated_ldoce_batch)
        conn.commit()

    # ------------------------------------------------------------------
    # Step 4: Create & Populate pedlex_cxn_index and pedlex_error_traps
    # ------------------------------------------------------------------
    print(f"4. Creating & populating pedlex_cxn_index ({len(cxn_index_rows):,d} rows) and pedlex_error_traps ({len(error_trap_rows):,d} rows)...", flush=True)
    c.execute("DROP TABLE IF EXISTS pedlex_cxn_index")
    c.execute("""
        CREATE TABLE pedlex_cxn_index (
            subcat_group TEXT NOT NULL,
            family_id TEXT NOT NULL,
            word TEXT NOT NULL,
            pos TEXT NOT NULL,
            sense_idx INTEGER NOT NULL DEFAULT -1,
            cefr_int INTEGER NOT NULL DEFAULT 3,
            zipf_score REAL NOT NULL DEFAULT 4.0,
            canonical_pattern TEXT NOT NULL DEFAULT '',
            canonical_blank TEXT NOT NULL DEFAULT '',
            cloze_frame TEXT NOT NULL DEFAULT '',
            contrast_groups TEXT NOT NULL DEFAULT '',
            ban_groups TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (subcat_group, word, sense_idx, canonical_pattern)
        )
    """)
    c.executemany("""
        INSERT OR REPLACE INTO pedlex_cxn_index (
            subcat_group, family_id, word, pos, sense_idx, cefr_int, zipf_score,
            canonical_pattern, canonical_blank, cloze_frame, contrast_groups, ban_groups
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, cxn_index_rows)
    c.execute("CREATE INDEX idx_cxn_group_cefr ON pedlex_cxn_index (subcat_group, pos, cefr_int)")
    c.execute("CREATE INDEX idx_cxn_word ON pedlex_cxn_index (word)")
    c.execute("CREATE INDEX idx_cxn_family ON pedlex_cxn_index (family_id)")

    c.execute("DROP TABLE IF EXISTS pedlex_error_traps")
    c.execute("""
        CREATE TABLE pedlex_error_traps (
            word TEXT NOT NULL,
            pos TEXT NOT NULL,
            sense_idx INTEGER NOT NULL DEFAULT -1,
            trap_type TEXT NOT NULL,
            forbidden_frame TEXT NOT NULL DEFAULT '',
            bad_example TEXT NOT NULL DEFAULT '',
            good_example TEXT NOT NULL DEFAULT '',
            rule_note TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (word, sense_idx, trap_type, forbidden_frame, bad_example)
        )
    """)
    c.executemany("""
        INSERT OR IGNORE INTO pedlex_error_traps (
            word, pos, sense_idx, trap_type, forbidden_frame, bad_example, good_example, rule_note
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, error_trap_rows)
    c.execute("CREATE INDEX idx_error_traps_word ON pedlex_error_traps (word)")

    # ------------------------------------------------------------------
    # Step 5: Expand ldoce_phrase_index & create pedlex_* views
    # ------------------------------------------------------------------
    if extra_phrase_rows:
        print(f"5. Inserting {len(extra_phrase_rows):,d} collocation/crossref phrases into ldoce_phrase_index...", flush=True)
        c.executemany("""
            INSERT OR IGNORE INTO ldoce_phrase_index (phrase_key, tier, host_word, sense_idx, raw_phrase)
            VALUES (?, ?, ?, ?, ?)
        """, extra_phrase_rows)
    if phrase_sense_updates:
        print(f"   Dereferencing {len(phrase_sense_updates):,d} phrase_index pointers to authoritative host sense_idx...", flush=True)
        c.executemany("""
            UPDATE OR IGNORE ldoce_phrase_index
            SET sense_idx = ?
            WHERE host_word = ? AND phrase_key = ? AND sense_idx IS NULL
        """, [(s_idx, hw, pk) for hw, s_idx, pk in phrase_sense_updates])
        c.executemany("""
            UPDATE OR IGNORE ldoce_phrase_index
            SET host_word = ?, sense_idx = ?
            WHERE phrase_key = ? AND sense_idx IS NULL
        """, phrase_sense_updates)

    c.execute("DROP VIEW IF EXISTS pedlex_phrase_index")
    c.execute("CREATE VIEW pedlex_phrase_index AS SELECT * FROM ldoce_phrase_index")
    c.execute("DROP VIEW IF EXISTS pedlex_sense_cue_index")
    c.execute("CREATE VIEW pedlex_sense_cue_index AS SELECT * FROM ldoce_sense_cue_index")
    conn.commit()

    # Summary stats
    print("\n=== UPGRADE SUMMARY ===", flush=True)
    for tbl in ("ldoce", "ldoce_phrase_index", "pedlex_cxn_index", "pedlex_error_traps", "ldoce_sense_cue_index", "oxford_thesaurus"):
        cnt = c.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        print(f"  {tbl:25s}: {cnt:,d} rows", flush=True)

    print("\n  pedlex_cxn_index breakdown by family_id & subcat_group:", flush=True)
    for fam, grp, cnt in c.execute("SELECT family_id, subcat_group, COUNT(*) FROM pedlex_cxn_index GROUP BY family_id, subcat_group ORDER BY family_id, subcat_group"):
        print(f"    {fam:30s} | {grp:24s}: {cnt:4d} entries", flush=True)

    conn.close()
    print(f"\nDone in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    run_upgrade(skip_mdx=("--skip-mdx" in sys.argv))
