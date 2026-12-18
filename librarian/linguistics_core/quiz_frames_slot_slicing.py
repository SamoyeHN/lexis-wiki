"""
Cloze slot frame derivation from authentic dictionary examples.
"""

import dataclasses
import re
from typing import Any, Dict, List, Optional, Set, Tuple




@dataclasses.dataclass
class _SlotSlicingContext:
    """Shared syntactic parse state and helpers for per-POS X-bar slot projection."""

    engine_cls: Any
    nlp: Any
    doc: Any
    ex_clean: str
    ft_low: str
    bw_low: str
    t_forms: Set[str]
    canonical_pos: str
    anchor: Optional[str]
    anchor_type: Optional[str]
    is_copula_adj: bool
    is_attributive_only_adj: bool
    is_plural_noun: bool
    is_pure_uncountable_target: bool
    is_target_strictly_countable: bool
    is_singular_only_noun: bool
    has_mixed_vc_initials: bool
    has_uncountable_contrast_foil: bool
    verb_form_tag: Optional[str]
    forbidden_words: Optional[Set[str]]
    patient_ontology_slot: Optional[str]
    locked_sense: Optional[Dict[str, Any]] = None
    best_pattern: Optional[str] = None
    t_start_i: Optional[int] = None
    t_end_i: Optional[int] = None
    t_tok: Any = None

    def is_forbidden(self, word_str: str) -> bool:
        if not word_str or not self.forbidden_words:
            return False
        return self.engine_cls._in_forbidden_word_set(word_str.lower(), self.forbidden_words)

    def normalize_det(self, det_str: str, det_tok_obj=None) -> str:
        if det_tok_obj is not None and det_tok_obj.dep_ == "poss" and det_tok_obj.pos_ in ("NOUN", "PROPN", "ADJ"):
            return self.det_surface(det_tok_obj, head_tok=self.t_tok)
        d_l = (det_str or "").strip().lower()
        if not d_l:
            return ""
        if d_l in ("my", "your", "our"):
            return "[someone's]"
        if self.canonical_pos == "noun":
            if self.is_plural_noun:
                if d_l in ("a", "an", "each", "every", "one"):
                    return ""
            elif self.has_mixed_vc_initials and d_l in ("a", "an"):
                return "a(n)"
        elif self.canonical_pos == "adj":
            if self.has_mixed_vc_initials and d_l in ("a", "an"):
                return "a(n)"
        return d_l

    def det_surface(self, tok, *, head_tok=None) -> str:
        """Render a det/poss child token faithfully without dropping 's or injecting unsafe 'their'."""
        if tok is None:
            return ""
        if tok.dep_ == "poss" and tok.pos_ == "NOUN" and not self.is_forbidden(tok.lemma_.lower()):
            p_det = next(
                (c.text.lower() for c in tok.children if c.dep_ == "det" and c.i < tok.i and not self.is_forbidden(c.lemma_.lower())),
                "",
            )
            case_s = next((c.text for c in tok.children if c.dep_ == "case" and c.i > tok.i), "'s")
            return f"{p_det} {tok.text.lower()}{case_s}".strip()
        if tok.dep_ == "poss" and tok.pos_ in ("NOUN", "PROPN", "ADJ"):
            if tok.ent_type_ == "PERSON":
                return "[someone's]"
            if head_tok is not None and (
                head_tok.tag_ in ("NNS", "NNPS")
                or self.engine_cls._is_primarily_uncountable_noun(head_tok.lemma_.lower())
            ):
                return ""
            return "the"
        t_l = tok.text.strip().lower()
        if tok.dep_ == "poss" and t_l in ("my", "your", "our"):
            return "[someone's]"
        if t_l.endswith(("'s", "’s")):
            return "[someone's]" if tok.ent_type_ == "PERSON" else t_l
        return t_l

    def tok_surface(self, t) -> str:
        """Preserve original casing for proper nouns and acronyms; lowercase common words."""
        if t is None:
            return ""
        if t.pos_ == "PROPN" or (t.i > 0 and t.text and t.text[0].isupper()):
            return t.text
        return t.text.lower()

    def has_intervening_blocker(
        self,
        left_tok,
        right_tok,
        *,
        allow_neg: bool = False,
    ) -> bool:
        """Return True if tokens strictly between left_tok and right_tok block direct dependency projection."""
        if left_tok is None or right_tok is None or right_tok.i <= left_tok.i:
            return True
        if any(
            c.dep_ in ("dobj", "obj", "iobj") and left_tok.i < c.i < right_tok.i
            for c in left_tok.children
        ):
            return True
        for t in self.doc[left_tok.i + 1 : right_tok.i]:
            if t.text in (",", ";", ":", "(", ")", "—", "–", '"', "'", ".", "!", "?"):
                return True
            if (
                t.pos_ == "SCONJ"
                or (t.pos_ == "CCONJ" and not (t.dep_ == "cc" and t.head.dep_ == "amod"))
                or (t.pos_ == "VERB" and t.dep_ != "amod")
            ):
                return True
            if t.head == left_tok and t.dep_ in (
                "dobj", "obj", "iobj", "nsubj", "nsubjpass", "attr", "oprd"
            ):
                return True
            if not allow_neg and (
                t.dep_ == "neg" or t.text.lower() in ("not", "never", "n't")
            ):
                return True
        return False

    def render_contiguous_span(
        self,
        left_i: int,
        right_i: int,
        *,
        leading_ellipsis: bool = True,
        trailing_ellipsis: bool = False,
        det_tok=None,
    ) -> Optional[str]:
        """Project an authentic contiguous span doc[left_i:right_i] with target replaced by ____."""
        if (
            self.t_start_i is None
            or self.t_end_i is None
            or not (0 <= left_i <= self.t_start_i < self.t_end_i <= right_i <= len(self.doc))
        ):
            return None
        parts: List[str] = []
        i = left_i
        while i < right_i:
            if i == self.t_start_i:
                parts.append("____")
                i = self.t_end_i
                continue
            t = self.doc[i]
            if t.text in (".", "!", "?", ";") or self.is_forbidden(t.lemma_.lower()):
                return None
            if det_tok is not None and t.i == det_tok.i and not (det_tok.dep_ == "poss" and det_tok.pos_ in ("NOUN", "PROPN")):
                tok_str = self.normalize_det(t.text, det_tok_obj=t)
                if not tok_str:
                    i += 1
                    continue
            elif (t.dep_ == "poss" or t.tag_ == "PRP$") and t.text.lower() in ("my", "your", "our"):
                tok_str = "[someone's]"
            elif t.pos_ in ("NOUN", "PROPN"):
                tok_str = self.tok_surface(t)
            else:
                tok_str = t.text.lower()
            if parts and (tok_str in (",", "'s", "’s", "n't") or parts[-1] in ("£", "$", "€", "¥")):
                parts[-1] = f"{parts[-1]}{tok_str}"
            else:
                parts.append(tok_str)
            i += 1
        if not parts:
            return None
        if not leading_ellipsis and parts[0] != "____":
            parts[0] = parts[0][:1].upper() + parts[0][1:]
        body = " ".join(parts)
        prefix = "... " if leading_ellipsis else ""
        suffix = " ..." if trailing_ellipsis else ""
        return f"{prefix}{body}{suffix}"

    def pattern_anchor_bounds(self) -> Tuple[Optional[int], Optional[int]]:
        """Return (left_i, right_i) bounds covering lexical/prep tokens of best_pattern near t_tok."""
        if not self.best_pattern or self.t_start_i is None or self.t_end_i is None:
            return None, None
        p_clean = re.sub(r"\([^)]*\)", " ", str(self.best_pattern))
        _ignore = {
            "sb", "sth", "somebody", "something", "someone", "oneself",
            "myself", "yourself", "himself", "herself", "itself", "ourselves", "themselves",
            "do", "doing", "be", "a", "an", "the", "or",
        }
        pat_toks = [
            w for w in re.findall(r"[a-z]+", p_clean.lower())
            if w not in _ignore and w not in self.t_forms and w not in (self.ft_low, self.bw_low)
        ]
        if not pat_toks:
            return None, None
        pat_set = set(pat_toks)
        win_l = max(0, self.t_start_i - 4)
        win_r = min(len(self.doc), self.t_end_i + 5)
        min_l = self.t_start_i
        max_r = self.t_end_i
        matched_any = False
        for t in self.doc[win_l:win_r]:
            if self.t_start_i <= t.i < self.t_end_i:
                continue
            if not t.is_alpha or self.is_forbidden(t.lemma_.lower()):
                continue
            if t.lemma_.lower() not in pat_set and t.text.lower() not in pat_set:
                continue
            lo, hi = (t.i + 1, self.t_start_i) if t.i < self.t_start_i else (self.t_end_i, t.i)
            if any(
                mid.text in (",", ";", ":", "(", ")", "—", "–", ".", "!", "?")
                or mid.pos_ in ("SCONJ", "CCONJ")
                for mid in self.doc[lo:hi]
            ):
                continue
            matched_any = True
            if t.i < min_l:
                min_l = t.i
            if t.i + 1 > max_r:
                max_r = t.i + 1
        return (min_l, max_r) if matched_any else (None, None)

    def extract_dep_aux_chain(self, v_tok=None) -> str:
        """Extract left auxiliary/modal/prep chain governing v_tok via spaCy dependency tree."""
        v_tok = self.t_tok if v_tok is None else v_tok
        if v_tok is None:
            return ""
        _aux_src = (
            v_tok.head
            if v_tok.dep_ == "conj" and not any(c.dep_ in ("aux", "auxpass") for c in v_tok.children)
            else v_tok
        )
        _allowed_auxs = (
            "to", "will", "would", "could", "can", "might", "may", "should", "must",
            "has", "have", "had", "is", "are", "was", "were", "be", "been", "being", "get", "got",
        )
        if self.verb_form_tag == "VBN":
            auxs = [
                c.text.lower()
                for c in sorted(_aux_src.children, key=lambda x: x.i)
                if c.i < v_tok.i
                and c.dep_ in ("aux", "auxpass")
                and c.text.lower() in _allowed_auxs
            ]
            return (" ".join(auxs) + " ") if auxs else ""
        if self.verb_form_tag in ("VB", None):
            mods = [
                c.text.lower()
                for c in sorted(_aux_src.children, key=lambda x: x.i)
                if c.i < v_tok.i
                and (c.tag_ == "MD" or (c.dep_ == "aux" and c.text.lower() == "to"))
                and c.text.lower() in ("to", "will", "would", "could", "can", "might", "may", "should", "must")
            ]
            return (" ".join(mods) + " ") if mods else ""
        if self.verb_form_tag == "VBG":
            auxs = [
                c.text.lower()
                for c in sorted(_aux_src.children, key=lambda x: x.i)
                if c.i < v_tok.i
                and c.dep_ in ("aux", "auxpass")
                and c.text.lower() in _allowed_auxs
            ]
            if auxs:
                return " ".join(auxs) + " "
            prep_h = v_tok.head
            if (
                prep_h is not None
                and prep_h != v_tok
                and prep_h.pos_ == "ADP"
                and prep_h.i < v_tok.i
                and not self.has_intervening_blocker(prep_h, v_tok)
            ):
                p_gov = prep_h.head
                if (
                    p_gov is not None
                    and p_gov != prep_h
                    and p_gov.i == prep_h.i - 1
                    and p_gov.pos_ in ("VERB", "ADJ", "NOUN")
                    and p_gov.is_alpha
                    and not self.is_forbidden(p_gov.lemma_.lower())
                ):
                    return f"{p_gov.text.lower()} {prep_h.text.lower()} "
                return f"{prep_h.text.lower()} "
            if (
                v_tok.dep_ == "xcomp"
                and v_tok.head.pos_ == "VERB"
                and v_tok.head.i == v_tok.i - 1
                and not self.is_forbidden(v_tok.head.lemma_.lower())
            ):
                return f"{v_tok.head.text.lower()} "
        return ""

    def pobj_phrase(self, prep_tok, max_words: int = 5) -> str:
        """Extract a concise, non-forbidden prepositional object NP to anchor bare prep frames."""
        if prep_tok is None:
            return ""
        pobj = next(
            (
                c for c in prep_tok.children
                if c.dep_ == "pobj"
                and c.pos_ in ("NOUN", "PRON", "NUM")
                and c.ent_type_ not in ("GPE", "PERSON", "ORG", "NORP", "LOC")
            ),
            None,
        )
        if pobj is None:
            pcomp = next((c for c in prep_tok.children if c.dep_ == "pcomp" and c.pos_ in ("VERB", "AUX")), None)
            if pcomp is None:
                pcomp = next((c for c in prep_tok.children if c.tag_ == "VBG" or (c.pos_ == "VERB" and c.i > prep_tok.i)), None)
            if pcomp is not None and not self.is_forbidden(pcomp.lemma_.lower()) and pcomp.lemma_.lower() not in self.engine_cls._DELEXICAL_VERBS:
                v_ing = (
                    self.tok_surface(pcomp)
                    if pcomp.tag_ == "VBG" or pcomp.text.lower().endswith("ing")
                    else (self.engine_cls._inflect_verb(pcomp.lemma_.lower(), "VBG") or f"{pcomp.lemma_.lower()}ing")
                )
                v_parts = [v_ing]
                prt = next((c for c in pcomp.children if c.dep_ == "prt" and pcomp.i < c.i), None)
                if prt is not None:
                    v_parts.append(self.tok_surface(prt))
                pcomp_obj = next(
                    (gc for gc in pcomp.children if gc.dep_ in ("dobj", "obj") and gc.pos_ in ("NOUN", "PROPN", "PRON") and gc.i > pcomp.i),
                    None,
                )
                if pcomp_obj is not None:
                    if pcomp_obj.pos_ == "PRON" or pcomp_obj.ent_type_ == "PERSON" or self.is_forbidden(pcomp_obj.lemma_.lower()):
                        is_human = (
                            pcomp_obj.text.lower() in ("him", "her", "me", "us", "you", "them", "someone", "somebody", "anyone", "everyone")
                            or pcomp_obj.ent_type_ == "PERSON"
                        )
                        v_parts.append("[someone]" if is_human else "[something]")
                    else:
                        det_c = next((c for c in pcomp_obj.children if c.dep_ in ("det", "poss") and pcomp.i < c.i < pcomp_obj.i), None)
                        if det_c is not None:
                            d_txt = det_c.text.strip().lower()
                            if d_txt.endswith("'s") or d_txt.endswith("’s") or (det_c.dep_ == "poss" and det_c.pos_ in ("NOUN", "PROPN")):
                                surf = self.det_surface(det_c, head_tok=pcomp_obj)
                                if surf:
                                    v_parts.append(surf)
                            elif d_txt in ("a", "an", "the", "this", "that", "these", "those", "some", "any", "my", "your", "his", "her", "its", "our", "their"):
                                v_parts.append(d_txt)
                        mod_cs = [
                            c for c in pcomp_obj.children
                            if c.dep_ in ("amod", "compound")
                            and pcomp.i < c.i < pcomp_obj.i
                            and c.is_alpha
                            and not self.is_forbidden(c.lemma_.lower())
                        ]
                        mod_cs.sort(key=lambda c: c.i)
                        for c in mod_cs:
                            v_parts.append(self.tok_surface(c))
                        v_parts.append(self.tok_surface(pcomp_obj))
                return " " + " ".join(v_parts[-max_words:])
            return ""
        if pobj.pos_ == "PRON" or pobj.text.lower() == "one" or pobj.ent_type_ == "PERSON" or self.is_forbidden(pobj.lemma_.lower()):
            is_human = (
                pobj.text.lower() in ("him", "her", "me", "us", "you", "them", "someone", "somebody", "anyone", "everyone")
                or pobj.ent_type_ == "PERSON"
            )
            return " [someone]" if is_human else " [something]"
        _q_pobj = self.engine_cls._abstract_quant_np(pobj)
        if _q_pobj:
            return f" {_q_pobj}"
        parts: List[str] = []
        det_c = next((c for c in pobj.children if c.dep_ in ("det", "poss") and prep_tok.i < c.i < pobj.i), None)
        if det_c is not None:
            d_txt = det_c.text.strip().lower()
            if d_txt.endswith("'s") or d_txt.endswith("’s") or (det_c.dep_ == "poss" and det_c.pos_ in ("NOUN", "PROPN")):
                surf = self.det_surface(det_c, head_tok=pobj)
                if surf:
                    parts.append(surf)
            elif d_txt in ("a", "an", "the", "this", "that", "these", "those", "some", "any", "my", "your", "his", "her", "its", "our", "their"):
                parts.append(d_txt)
        mod_cs = [
            c for c in pobj.children
            if c.dep_ in ("amod", "compound")
            and prep_tok.i < c.i < pobj.i
            and c.is_alpha
            and not self.is_forbidden(c.lemma_.lower())
        ]
        mod_cs.sort(key=lambda c: c.i)
        mod_cs = mod_cs[-2:]
        for c in mod_cs:
            parts.append(self.tok_surface(c))
        parts.append(self.tok_surface(pobj))
        return " " + " ".join(parts[-max_words:])


class QuizFramesSlotSlicingMixin:
    @classmethod
    def _abstract_quant_np(cls, tok) -> Optional[str]:
        """Abstracts numeric/money/percent/date NPs into copy-bias-free semantic slots."""
        if tok is None:
            return None
        check_toks = [tok] + [
            c for c in tok.children
            if c.dep_ in ("nummod", "quantmod", "nmod", "compound", "amod")
        ]
        ent_types = {t.ent_type_ for t in check_toks if t.ent_type_}
        texts_low = {t.text.lower() for t in check_toks}
        lemmas_low = {t.lemma_.lower() for t in check_toks}
        if "MONEY" in ent_types or (texts_low & {"$", "£", "€", "¥"}) or (lemmas_low & {"dollar", "pound", "euro", "yuan", "cent"}):
            return "[amount of money]"
        if "PERCENT" in ent_types or (texts_low & {"%", "percent", "percentage"}):
            return "[percentage/amount]"
        if "DATE" in ent_types or "TIME" in ent_types:
            if any(re.fullmatch(r"\d{4}s?", tx) for tx in texts_low):
                return "[year/period]"
            return "[time period]"
        if (
            "CARDINAL" in ent_types
            or "QUANTITY" in ent_types
            or tok.like_num
            or any(t.like_num for t in check_toks)
        ):
            if tok.text.lower() == "one" and (
                tok.dep_ == "pobj"
                or any(c.dep_ in ("acl", "relcl", "prep") for c in tok.children)
            ):
                return None
            return "[number/amount]"
        return None
    _COP_CONTRACTION_MAP = {
        "'s": "is", "’s": "is",
        "'re": "are", "’re": "are",
        "'m": "am", "’m": "am",
        "'ll": "will", "’ll": "will",
        "'d": "would", "’d": "would",
    }
    _INCIDENTAL_VERB_ADVS = frozenset({
        "next", "last", "this", "that", "every", "each", "all", "both",
        "today", "yesterday", "tomorrow", "rather", "instead", "however",
        "therefore", "too", "also", "either", "neither", "then", "still",
        "already", "yet", "just", "even", "only", "almost", "quite",
        "never", "always", "often", "sometimes",
    })

    @classmethod
    def validate_cloze_slot_frame_roundtrip(
        cls,
        frame_str: Optional[str],
        final_target: str,
        canonical_pos: str,
    ) -> Tuple[bool, List[str]]:
        """Round-Trip Plug-Back Self-Check Gate (Principle 3, <1ms, 0 tokens).

        Substitutes `final_target` back into `____` and rejects malformed fragments
        (multiple/missing blanks, double determiners, residual `a very ____`, dangling tails,
        verb-after-determiner, bare `to ____` for nouns, and aux-less `NOUN + VBG + target`).
        """
        if not frame_str or not final_target:
            return False, ["empty frame or target"]
        f_clean = str(frame_str).strip()
        f_low = f_clean.lower()
        tw = final_target.strip()
        pos = (canonical_pos or "").strip().lower()
        reasons: List[str] = []

        if len(re.findall(r"_{2,}", f_clean)) != 1:
            reasons.append("blank count != 1")
        f_inner = re.sub(r"^\.\.\.\s*", "", f_clean)
        f_inner = re.sub(r"\s*\.\.\.$", "", f_inner).strip()
        if "..." in f_inner or "…" in f_inner:
            reasons.append("internal ellipsis")
        if re.search(r"\(\s*=[^)]*\)", f_clean):
            reasons.append("editorial gloss parenthesis")
        f_no_brackets = re.sub(r"\[[^\]]*\]", " ", f_inner)
        f_no_aux_slash = re.sub(
            r"\b(?:is/are|was/were|has/have|do/does)\b", " ", f_no_brackets, flags=re.IGNORECASE
        )
        if re.search(r"[a-z]+/[a-z]+", f_no_aux_slash, re.IGNORECASE):
            reasons.append("unresolved slash enumeration")
        if re.match(r"^(?:\.\.\.\s*)?be\s+", f_low):
            reasons.append("bare uninflected 'be' copula")
        if " " not in tw and len(tw) >= 4 and tw.isalpha():
            tw_low = tw.lower()
            f_lex = re.sub(r"\[[^\]]*\]", " ", re.sub(r"_{2,}", " ", f_clean))
            for tok_w in re.findall(r"\b[a-zA-Z]{4,}\b", f_lex):
                tok_low = tok_w.lower()
                if tok_low == tw_low or cls.shares_derivational_root(tok_low, tw_low):
                    reasons.append(f"target/cognate leakage in frame: '{tok_w}'")
                    break
        if re.search(r"\b(the|a|an|a\(n\)|his|her|their|its|my|our|your|this|that)\s+(the|a|an|a\(n\))\b", f_low):
            reasons.append("double determiner")
        if re.search(r"\ba\s+very\s+_{2,}\b", f_low):
            reasons.append("residual 'a very ____'")
        if re.search(r"\b(?:a|an|a\(n\))\s+(?:most|many|much|more|several|some|any|all|both|each|every)\s+_{2,}\b", f_low):
            reasons.append("article before quantifier + blank")
        if re.search(r"\b(?:and|or|but|that|which|who|a|an|the|a\(n\))\s*$", f_low):
            reasons.append("dangling tail token")
        if re.search(
            r"\b(?:from|in|into|to|for|with|at|on|by|under|over|about|against|between|through)\s+of\b",
            f_low,
        ):
            reasons.append("illegal adjacent double preposition")
        if pos in ("noun", "phrase", "idiom_slot") and re.match(
            r"^(?:\.\.\.\s*)?(?:i|you|he|she|it|we|they|me|him|her|us|them)\s+_{2,}(?:\s*\.\.\.)?$",
            f_low,
        ):
            reasons.append("pronoun-only frame (missing governing verb/anchor)")
        if pos == "verb" and re.search(r"\b(?:the|a|an|a\(n\)|their|his|her|its|our|my)\s+_{2,}\b", f_low):
            reasons.append("verb target directly after determiner")
        if pos == "verb" and " " not in tw and tw.isalpha():
            tw_low_v = tw.lower()
            _INVARIANT_VBN_VERBS = frozenset({
                "bet", "bid", "broadcast", "burst", "cast", "cost", "cut", "fit",
                "forecast", "found", "ground", "hit", "hurt", "let", "offset",
                "outbid", "preset", "put", "quit", "read", "reset", "rid", "set",
                "shed", "shut", "split", "spread", "sublet", "thrust", "upset",
                "wed", "wound", "become", "come", "overcome", "run", "outrun",
            })
            if (
                not tw_low_v.endswith("ing")
                and tw_low_v not in _INVARIANT_VBN_VERBS
                and cls.lemma_of(tw_low_v) == tw_low_v
                and re.search(
                    r"\b(?:is|are|was|were|be|been|being|has|have|had|was/were|is/are|has/have)\s+(?:(?:not|never|also|already|always|often|still|rapidly|gradually|slowly|quickly)\s+)?_{2,}\b",
                    f_low,
                )
            ):
                reasons.append("participle auxiliary before base-form verb")
        if pos == "noun" and re.match(r"^(?:\.\.\.\s*)?to\s+_{2,}\b", f_low):
            reasons.append("noun target directly after bare 'to'")
        if re.match(r"^(?:\.\.\.\s*)?of\s+_{2,}(?:\s*\.\.\.)?$", f_low):
            reasons.append("bare 'of ____' frame (missing governing head)")
        if pos == "adv" and re.match(r"^(?:\.\.\.\s*)?_{2,}\s+than(?:\s*\.\.\.)?$", f_low):
            reasons.append("bare adverb '____ than' frame")
        if pos == "noun" and re.match(r"^(?:\.\.\.\s*)?_{2,}\s+to\s+[a-z]+", f_low):
            reasons.append("bare noun '____ to <verb>' frame (missing governing verb/determiner)")
        if pos == "noun" and " " not in tw and cls.is_morphological_plural_noun(tw):
            if re.search(r"\b(?:a|an|a\(n\)|each|every|another|one)\s+_{2,}\b", f_low):
                reasons.append("singular determiner before plural noun")
            if re.search(r"\b(?:'m|am|is|was)\s+(?:(?!(?:in|on|at|by|for|with|from|to|of|into|over|under|about|against|as)\b)[a-z]+\s+){0,3}_{2,}\b", f_low):
                reasons.append("singular copula before plural noun")
        if pos != "phrase" and " " not in tw:
            if re.match(
                r"^(?:\.\.\.\s*)?_{2,}\s+\[(?:object|something|someone|person/group)\](?:\s*\.\.\.)?$",
                f_low,
            ):
                reasons.append("generic placeholder only frame")
            if pos == "verb" and re.match(r"^(?:\.\.\.\s*)?to\s+_{2,}(?:\s*\.\.\.)?$", f_low):
                reasons.append("bare 'to ____' verb frame (no lexical anchor)")
            ctx_words = re.findall(r"[a-z]+", re.sub(r"_{2,}", " ", f_low))
            if not ctx_words and not (pos in ("adv", "function_word") and f_low == "____, ..."):
                reasons.append("bare blank with no context words")
            elif ctx_words and all(
                w in {
                    "the", "a", "an", "this", "that", "these", "those",
                    "my", "your", "his", "her", "its", "our", "their", "some", "any",
                }
                for w in ctx_words
            ):
                reasons.append("determiner-only frame (no lexical anchor)")
            elif pos in ("verb", "adj") and all(w in cls._INCIDENTAL_VERB_ADVS for w in ctx_words):
                reasons.append("incidental adverb only frame (no syntactic constraint)")

        nlp = cls.get_spacy()
        if nlp is not None and not reasons:
            plugged = re.sub(r"^\.\.\.\s*", "", f_clean)
            plugged = re.sub(r"\s*\.\.\.$", "", plugged)
            plugged = re.sub(r"\[someone's\]", "their", plugged, flags=re.IGNORECASE)
            plugged = re.sub(r"\[(?:someone|sb)\]", "the team", plugged, flags=re.IGNORECASE)
            plugged = re.sub(r"\[(?:something|sth)\]", "the issue", plugged, flags=re.IGNORECASE)
            plugged = re.sub(r"\[(?:something/someone|sb/sth)\]", "the project", plugged, flags=re.IGNORECASE)
            plugged = re.sub(r"\[clause\]", "the plan succeeds", plugged, flags=re.IGNORECASE)
            plugged = re.sub(r"\[doing\s+sth\]", "working", plugged, flags=re.IGNORECASE)
            plugged = re.sub(r"\bto\s+do\s+\[sth\]", "to act", plugged, flags=re.IGNORECASE)
            plugged = re.sub(r"\[verb\s+phrase\]", "succeed", plugged, flags=re.IGNORECASE)
            plugged = re.sub(
                r"\ba\(n\)\s+_{2,}",
                ("an " if tw[:1].lower() in "aeiou" else "a ") + tw,
                plugged,
                flags=re.IGNORECASE,
            )
            plugged = re.sub(r"_{2,}", tw, plugged, count=1)
            doc = nlp(plugged)
            toks = [t for t in doc if not t.is_punct]
            target_last = tw.lower().split()[-1]
            if (
                len(toks) >= 3
                and toks[0].pos_ in ("NOUN", "PROPN")
                and toks[1].tag_ == "VBG"
                and toks[2].text.lower() == target_last
            ):
                reasons.append("aux-less progressive participle before target")
            for idx_t, tok_t in enumerate(toks[:-1]):
                if (
                    tok_t.tag_ in ("NNS", "NNPS")
                    and toks[idx_t + 1].text.lower() in ("is", "was")
                ):
                    reasons.append("plural noun directly before singular copula")
                    break
            if pos == "noun" and " " not in tw and not cls.is_morphological_plural_noun(tw):
                for idx_t, tok_t in enumerate(toks[:-1]):
                    if tok_t.text.lower() == target_last:
                        nxt_t = toks[idx_t + 1]
                        prev_t = toks[idx_t - 1] if idx_t > 0 else None
                        if (
                            nxt_t.pos_ == "VERB"
                            and nxt_t.tag_ in ("VBP", "VB")
                            and nxt_t.dep_ in ("ROOT", "ccomp", "relcl", "advcl")
                            and (
                                prev_t is None
                                or (
                                    prev_t.pos_ not in ("AUX", "ADP")
                                    and prev_t.lemma_.lower() not in ("let", "make", "have", "help", "see", "watch", "hear", "feel")
                                )
                            )
                        ):
                            reasons.append("singular noun before plural/bare verb")
                            break
            if (
                pos == "noun"
                and len(toks) == 3
                and toks[1].text.lower() in ("a", "an", "the")
                and toks[2].text.lower() == target_last
            ):
                _t0_is_verbless_noun = toks[0].pos_ in ("NOUN", "PROPN")
                if not _t0_is_verbless_noun and toks[0].pos_ == "VERB":
                    _t0_ent = cls.get_ldoce_entry(toks[0].text.lower())
                    if _t0_ent and str(_t0_ent.get("pos") or "").split(",")[0].strip().lower() == "noun":
                        _t0_vsenses = [
                            s for h in (_t0_ent.get("homographs") or [])
                            if "verb" in str(h.get("pos") or "").lower()
                            for s in (h.get("senses") or [])
                        ]
                        if not any(
                            "transitive" in str(s.get("grammar") or "").lower()
                            and "intransitive" not in str(s.get("grammar") or "").lower()
                            for s in _t0_vsenses
                        ):
                            _t0_is_verbless_noun = True
                if _t0_is_verbless_noun:
                    reasons.append("verbless noun-determiner-noun fragment")
            if pos == "adj":
                for idx_t, tok_t in enumerate(toks[:-1]):
                    if tok_t.text.lower() == target_last:
                        nxt_t = toks[idx_t + 1]
                        nxt_low = nxt_t.text.lower()
                        nxt_wn = cls._wordnet_pos(nxt_low)
                        if nxt_t.tag_ == "VB" or (
                            nxt_t.tag_ in ("VBP", "NN")
                            and "v" in nxt_wn
                            and "n" not in nxt_wn
                        ):
                            reasons.append("bare infinitive after adjective (missing 'to')")
                            break

        return len(reasons) == 0, reasons

    @classmethod
    def _extract_verb_gramexa_valency(
        cls,
        locked_sense: Optional[Dict[str, Any]],
        base_word: str,
    ) -> Dict[str, Any]:
        """Extract attested verb valency constraints (`to_inf`, `gerund`, `bound_preps`) from `locked_sense` `gramexa`."""
        result: Dict[str, Any] = {
            "takes_to_inf": False,
            "takes_gerund": False,
            "bound_preps": [],
        }
        if not locked_sense or not base_word:
            return result
        bw = base_word.strip().lower()
        if not bw:
            return result
        v_forms = {bw} | set(cls.inflected_forms(bw))
        v_alt = "|".join(re.escape(f) for f in sorted(v_forms, key=len, reverse=True))
        prep_alt = (
            "against|with|for|from|into|to|in|on|of|at|about|over|by|upon|towards|as"
        )
        raw_pats: List[str] = []
        for g in (locked_sense.get("gramexa") or []):
            p = g.get("pattern") if isinstance(g, dict) else str(g)
            if p:
                raw_pats.append(str(p).strip())
        for p in (locked_sense.get("patterns") or []):
            if p:
                raw_pats.append(str(p).strip())

        seen_preps: Set[str] = set()
        for pat in raw_pats:
            p_low = re.sub(r"\s+", " ", pat.lower()).strip()
            if not re.search(rf"\b(?:{v_alt})\b", p_low):
                continue
            # Exclude nominal/support-verb occurrences (e.g. "make a pledge", "the struggle")
            if re.search(rf"\b(?:a|an|the|my|your|his|her|their|our|its|make|made|take|took|give|gave)\s+(?:{v_alt})\b", p_low):
                continue
            if re.search(rf"\b(?:{v_alt})\s+(?:(?:sb|somebody|someone|sth|something|sb/sth)\s+)?to\s+do\b", p_low):
                result["takes_to_inf"] = True
            if re.search(rf"\b(?:{v_alt})\s+(?:\(doing\)|doing\b)", p_low):
                result["takes_gerund"] = True
            for m_p in re.finditer(
                rf"\b(?:{v_alt})\s+(?:(?:sb|somebody|someone|sth|something|sb/sth)\s+)?({prep_alt})\b(?!\s+do\b)",
                p_low,
            ):
                pr = m_p.group(1)
                if pr not in seen_preps:
                    seen_preps.add(pr)
                    result["bound_preps"].append(pr)
        return result

    @classmethod
    def derive_cloze_slot_frame_from_example(
        cls,
        example_text: Optional[str],
        final_target: str,
        base_word: str,
        canonical_pos: str,
        anchor: Optional[str] = None,
        anchor_type: Optional[str] = None,
        is_copula_adj: bool = False,
        is_attributive_only_adj: bool = False,
        is_plural_noun: bool = False,
        is_pure_uncountable_target: bool = False,
        is_target_strictly_countable: bool = False,
        is_singular_only_noun: bool = False,
        has_mixed_vc_initials: bool = False,
        has_uncountable_contrast_foil: bool = False,
        verb_form_tag: Optional[str] = None,
        forbidden_words: Optional[Set[str]] = None,
        patient_ontology_slot: Optional[str] = None,
        locked_sense: Optional[Dict[str, Any]] = None,
        best_pattern: Optional[str] = None,
    ) -> Optional[str]:
        """
        Slices a compact, authentic 2-to-5-word `cloze_slot_frame` directly from the winning example's
        syntactic neighborhood around the target word, gated by `validate_cloze_slot_frame_roundtrip`.
        """
        raw_frame = cls._derive_cloze_slot_frame_raw(
            example_text=example_text,
            final_target=final_target,
            base_word=base_word,
            canonical_pos=canonical_pos,
            anchor=anchor,
            anchor_type=anchor_type,
            is_copula_adj=is_copula_adj,
            is_attributive_only_adj=is_attributive_only_adj,
            is_plural_noun=is_plural_noun,
            is_pure_uncountable_target=is_pure_uncountable_target,
            is_target_strictly_countable=is_target_strictly_countable,
            is_singular_only_noun=is_singular_only_noun,
            has_mixed_vc_initials=has_mixed_vc_initials,
            has_uncountable_contrast_foil=has_uncountable_contrast_foil,
            verb_form_tag=verb_form_tag,
            forbidden_words=forbidden_words,
            patient_ontology_slot=patient_ontology_slot,
            locked_sense=locked_sense,
            best_pattern=best_pattern,
        )
        if not raw_frame:
            return None
        is_ok, _ = cls.validate_cloze_slot_frame_roundtrip(raw_frame, final_target, canonical_pos)
        return raw_frame if is_ok else None

    @classmethod
    def _derive_cloze_slot_frame_raw(
        cls,
        example_text: Optional[str],
        final_target: str,
        base_word: str,
        canonical_pos: str,
        anchor: Optional[str] = None,
        anchor_type: Optional[str] = None,
        is_copula_adj: bool = False,
        is_attributive_only_adj: bool = False,
        is_plural_noun: bool = False,
        is_pure_uncountable_target: bool = False,
        is_target_strictly_countable: bool = False,
        is_singular_only_noun: bool = False,
        has_mixed_vc_initials: bool = False,
        has_uncountable_contrast_foil: bool = False,
        verb_form_tag: Optional[str] = None,
        forbidden_words: Optional[Set[str]] = None,
        patient_ontology_slot: Optional[str] = None,
        locked_sense: Optional[Dict[str, Any]] = None,
        best_pattern: Optional[str] = None,
    ) -> Optional[str]:
        """
        Slices a compact, authentic 2-to-5-word `cloze_slot_frame` directly from the winning example's
        syntactic neighborhood around the target word, guaranteeing at least one concrete left or right
        context word/POS anchor (`... their ____ achievement`, `... take out a ____`, `... ____ to [verb]`,
        `... ____ for`, `... is ____ in`) and zero bare `None` frames.
        """
        if not example_text or not final_target:
            return None
        nlp = cls.get_spacy()
        if not nlp:
            return None

        ex_clean = re.sub(r"\s*\(=[^)]*\)", "", str(example_text))
        ex_clean = re.sub(
            r"\((?:formal|informal|British English|North American English|figurative|literary|spoken|written|old-fashioned|humorous|especially[^)]*)\)",
            "",
            ex_clean,
            flags=re.IGNORECASE,
        )
        # Unwrap short optional grammatical parentheses in OALD examples (e.g., `joining (up)` -> `joining up`)
        ex_clean = re.sub(r"\(([a-zA-Z'-]+(?:\s+[a-zA-Z'-]+)?)\)", r"\1", ex_clean)
        ex_clean = re.sub(r"\s{2,}", " ", ex_clean).strip()
        ft_low = final_target.strip().lower()
        bw_low = (base_word or ft_low).strip().lower()
        t_forms = {ft_low, bw_low} | set(cls.inflected_forms(bw_low)) | set(cls.inflected_forms(ft_low))

        try:
            doc = nlp(ex_clean)
        except Exception:
            return None

        ctx = _SlotSlicingContext(
            engine_cls=cls,
            nlp=nlp,
            doc=doc,
            ex_clean=ex_clean,
            ft_low=ft_low,
            bw_low=bw_low,
            t_forms=t_forms,
            canonical_pos=canonical_pos,
            anchor=anchor,
            anchor_type=anchor_type,
            is_copula_adj=is_copula_adj,
            is_attributive_only_adj=is_attributive_only_adj,
            is_plural_noun=is_plural_noun,
            is_pure_uncountable_target=is_pure_uncountable_target,
            is_target_strictly_countable=is_target_strictly_countable,
            is_singular_only_noun=is_singular_only_noun,
            has_mixed_vc_initials=has_mixed_vc_initials,
            has_uncountable_contrast_foil=has_uncountable_contrast_foil,
            verb_form_tag=verb_form_tag,
            forbidden_words=forbidden_words,
            patient_ontology_slot=patient_ontology_slot,
            locked_sense=locked_sense,
            best_pattern=best_pattern,
        )

        if " " in ctx.ft_low or ctx.canonical_pos == "phrase":
            return cls._slice_phrase_slot(ctx)

        t_start_i, t_end_i, t_tok = cls._find_target_span_in_doc(
            doc, ft_low, base_str=bw_low, t_forms=t_forms
        )
        if t_tok is None or t_start_i is None or t_end_i is None:
            return None
        ctx.t_start_i = t_start_i
        ctx.t_end_i = t_end_i
        ctx.t_tok = t_tok

        if ctx.verb_form_tag is None and ctx.canonical_pos == "verb" and t_tok.tag_ in ("VBG", "VBN", "VBD", "VBZ", "VBP", "VB"):
            ctx.verb_form_tag = t_tok.tag_

        handler = {
            "adj": cls._slice_adj_slot,
            "verb": cls._slice_verb_slot,
            "noun": cls._slice_noun_slot,
            "adv": cls._slice_adv_slot,
        }.get(ctx.canonical_pos)
        result = handler(ctx) if handler is not None else None
        if result and ctx.best_pattern:
            pat_left, pat_right = ctx.pattern_anchor_bounds()
            if pat_left is not None and pat_right is not None and (pat_left < ctx.t_start_i or pat_right > ctx.t_end_i):
                res_low = result.lower()
                missing_anchor = any(
                    not (
                        re.search(rf"\b{re.escape(doc[k].text.lower())}\b", res_low)
                        or re.search(rf"\b{re.escape(doc[k].lemma_.lower())}\b", res_low)
                    )
                    for k in range(pat_left, pat_right)
                    if not (ctx.t_start_i <= k < ctx.t_end_i) and doc[k].is_alpha and doc[k].pos_ not in ("DET",)
                )
                if missing_anchor:
                    res_no_ph = re.sub(r"\[[^\]]*\]", " ", res_low)
                    res_words = [w for w in re.findall(r"[a-z]+", res_no_ph) if w not in ("a", "an", "the")]
                    ext_left, ext_right = pat_left, pat_right
                    for k in range(max(0, ctx.t_start_i - 5), min(len(doc), ctx.t_end_i + 6)):
                        if doc[k].is_alpha and doc[k].text.lower() in res_words:
                            lo, hi = (k + 1, ctx.t_start_i) if k < ctx.t_start_i else (ctx.t_end_i, k)
                            if not any(
                                mid.text in (",", ";", ":", "(", ")", "—", "–", ".", "!", "?")
                                or mid.pos_ in ("SCONJ", "CCONJ")
                                for mid in doc[lo:hi]
                            ):
                                ext_left = min(ext_left, k)
                                ext_right = max(ext_right, k + 1)
                    adj_det = (
                        doc[ext_left]
                        if ext_left == ctx.t_start_i - 1 and doc[ext_left].dep_ in ("det", "poss")
                        else None
                    )
                    widened = ctx.render_contiguous_span(ext_left, ext_right, det_tok=adj_det)
                    _has_left_prep_res = bool(
                        re.match(
                            r"^\.\.\.\s*(?:in|on|at|from|to|for|with|by|into|under|over|out\s+of)\b",
                            result.strip(),
                            re.IGNORECASE,
                        )
                    )
                    _widened_dangling_prep = bool(
                        widened
                        and ctx.canonical_pos == "noun"
                        and (ctx.anchor_type != "prep" or _has_left_prep_res)
                        and not result.rstrip().endswith(
                            (" of", " in", " on", " at", " to", " for", " from", " with", " by")
                        )
                        and re.search(
                            r"_{2,}\s+(?:of|in|on|at|to|for|from|with|by)\s*$",
                            widened,
                            re.IGNORECASE,
                        )
                    )
                    if (
                        widened
                        and not _widened_dangling_prep
                        and all(re.search(rf"\b{re.escape(w)}\b", widened.lower()) for w in res_words)
                        and cls.validate_cloze_slot_frame_roundtrip(widened, final_target, canonical_pos)[0]
                    ):
                        return cls._resolve_dangling_leading_of(widened, ctx)
        return cls._resolve_dangling_leading_of(result, ctx)

    _LIGHT_OF_QUANTIFIERS = frozenset({
        "lot", "lots", "plenty", "kind", "sort", "type", "bit", "couple", "bunch",
        "number", "amount", "deal", "handful", "majority", "minority", "rest", "part",
        "one", "some", "most", "many", "all", "none", "both", "each", "either", "neither", "half",
    })

    @classmethod
    def _resolve_dangling_leading_of(
        cls, frame: Optional[str], ctx: _SlotSlicingContext
    ) -> Optional[str]:
        """Eliminate dangling leading `... of ` frames by projecting the governing head (`N1 + of + PP`) or stripping quantifier `of `."""
        if not frame or not frame.lower().startswith("... of "):
            return frame
        of_tok = next(
            (
                ctx.doc[idx]
                for idx in range(ctx.t_start_i - 1, max(-1, ctx.t_start_i - 6), -1)
                if ctx.doc[idx].text.lower() == "of"
            ),
            None,
        )
        if of_tok is not None and not ctx.has_intervening_blocker(of_tok, ctx.t_tok):
            of_head = of_tok.head
            if (
                of_head is not None
                and of_head != of_tok
                and of_head.i < of_tok.i
                and of_head.pos_ in ("NOUN", "ADJ", "VERB")
                and of_head.is_alpha
                and of_head.lemma_.lower() not in cls._LIGHT_OF_QUANTIFIERS
                and of_head.ent_type_ not in ("PERSON", "GPE", "ORG", "NORP")
                and not ctx.is_forbidden(of_head.lemma_.lower())
                and not ctx.has_intervening_blocker(of_head, of_tok)
            ):
                head_det = (
                    f"{ctx.doc[of_head.i - 1].text.lower()} "
                    if (
                        of_head.i > 0
                        and ctx.doc[of_head.i - 1].text.lower() in ("a", "an", "the")
                        and ctx.doc[of_head.i - 1].head == of_head
                    )
                    else ""
                )
                return f"... {head_det}{of_head.text.lower()} {frame[4:]}"
        stripped = f"... {frame[7:]}"
        return stripped if stripped.strip() != "... ____" else frame

    @classmethod
    def _slice_phrase_slot(cls, ctx: _SlotSlicingContext) -> Optional[str]:
        ft_clean_for_toks = re.sub(
            r"\b(?:one's|oneself|someone's|somebody's|my|your|his|her|its|our|their)\b",
            " ",
            ctx.ft_low,
        )
        ft_toks = [t for t in re.findall(r"[a-z]+", ft_clean_for_toks) if t not in ("sb", "sth", "somebody", "something", "one", "ones")]
        if ft_toks:
            # 1.0 Passive 3-Word Verbal Phrase ('be equipped with', 'be associated with', 'be based on')
            is_passive_3w_phrase = (
                len(ft_toks) >= 3
                and ft_toks[0] in ("be", "get", "feel")
                and (ft_toks[1].endswith("ed") or ft_toks[1].endswith("en") or cls.lemma_of(ft_toks[1]) != ft_toks[1])
            )
            if is_passive_3w_phrase:
                base_v = cls.lemma_of(ft_toks[1])
                prep_w = ft_toks[-1]
                v_tok = None
                for tok in ctx.doc:
                    if (tok.lemma_.lower() == base_v or tok.text.lower() == ft_toks[1]) and tok.pos_ in ("VERB", "AUX"):
                        v_tok = tok
                        break
                p_tok = None
                if v_tok:
                    for tok in ctx.doc:
                        if tok.i > v_tok.i and tok.text.lower() == prep_w and tok.pos_ in ("ADP", "SCONJ"):
                            p_tok = tok
                            break
                if v_tok and p_tok:
                    is_ex_passive = (
                        any(c.dep_ in ("auxpass", "nsubjpass") for c in v_tok.children)
                        or (v_tok.i > 0 and ctx.doc[v_tok.i - 1].text.lower() in ("is", "are", "was", "were", "been", "be", "get", "got"))
                    )
                    prep_anim = cls._resolve_object_animacy_from_example(ctx.ex_clean, prep_w, default_tag="something")
                    if is_ex_passive:
                        pass_subj = next((c for c in v_tok.children if c.dep_ in ("nsubjpass", "nsubj") and c.i < v_tok.i), None)
                        s_text = pass_subj.text.lower() if pass_subj else "something"
                        is_human = (
                            cls._resolve_object_animacy_from_example(ctx.ex_clean, base_v) == "someone"
                            or (pass_subj is not None and cls.is_human_noun(pass_subj.lemma_.lower(), include_groups=True))
                        )
                        slot_label = f"[someone, e.g. {s_text}]" if is_human else f"[something, e.g. {s_text}]"
                        aux_toks = [c.text.lower() for c in v_tok.children if (c.dep_ in ("aux", "auxpass") or c.pos_ == "AUX") and c.i < v_tok.i]
                        aux_str = (" ".join(aux_toks) + " ") if aux_toks else ("will " if ft_toks[0] == "be" else "were/are ")
                        if ft_toks[0] == "be" and any(w in aux_str for w in ("is", "are", "was", "were", "been")):
                            aux_str = "will "
                        return f"... {slot_label} {aux_str}____ {prep_anim}"
                    else:
                        # Active diathesis: Direct object of base_v is the Patient (becomes passive subject)
                        dobj = next((c for c in v_tok.children if c.dep_ in ("dobj", "obj")), None)
                        if not dobj:
                            for tok in ctx.doc[v_tok.i + 1 : p_tok.i]:
                                if tok.pos_ in ("NOUN", "PROPN", "PRON"):
                                    dobj = tok
                                    break
                        d_text = dobj.text.lower() if dobj else "someone"
                        is_human = (
                            cls._resolve_object_animacy_from_example(ctx.ex_clean, base_v) == "someone"
                            or (dobj is not None and cls.is_human_noun(dobj.lemma_.lower(), include_groups=True))
                        )
                        slot_label = f"[someone, e.g. {d_text}]" if is_human else f"[something, e.g. {d_text}]"
                        aux_str = "will " if ft_toks[0] == "be" else "were "
                        return f"... {slot_label} {aux_str}____ {prep_anim}"

            first_lem = ctx.nlp(ft_toks[0])[0].lemma_.lower() if ctx.nlp else ft_toks[0]
            first_forms = {ft_toks[0], first_lem} | set(cls.inflected_forms(ft_toks[0])) | set(cls.inflected_forms(first_lem))
            last_w = ft_toks[-1]
            start_i, end_i = None, None
            for tok in ctx.doc:
                if tok.text.lower() in first_forms or tok.lemma_.lower() in (ft_toks[0], first_lem):
                    if ft_toks[0] in ("a", "an", "the") and len(ft_toks) >= 2:
                        if tok.i + 1 >= len(ctx.doc) or (
                            ctx.doc[tok.i + 1].text.lower() != ft_toks[1]
                            and ctx.doc[tok.i + 1].lemma_.lower() != ft_toks[1]
                        ):
                            continue
                    for j in range(tok.i + len(ft_toks) - 1, min(len(ctx.doc), tok.i + len(ft_toks) + 4)):
                        if ctx.doc[j].text.lower() == last_w or ctx.doc[j].lemma_.lower() == last_w:
                            start_i, end_i = tok.i, j + 1
                            break
                    if start_i is not None:
                        break
            if start_i is not None and end_i is not None:
                _head_ent = cls.get_ldoce_entry(ft_toks[0])
                _head_primary_pos = str((_head_ent or {}).get("pos") or "").strip().lower()
                _is_binomial_or_of_np = (
                    (
                        len(ft_toks) == 3
                        and ft_toks[1] in ("and", "or", "by", "to")
                        and (
                            ft_toks[0] == ft_toks[2]
                            or ft_toks[0] in ("back", "up", "down", "in", "out", "on", "off", "more", "sooner", "now", "first", "day", "time", "side", "face", "hand", "step", "word", "pros", "ups", "odds", "ins")
                        )
                    )
                    or (len(ft_toks) >= 3 and ft_toks[1] == "of")
                )
                is_verbal_phrase = (
                    not _is_binomial_or_of_np
                    and (
                        ctx.doc[start_i].pos_ == "VERB"
                        or (
                            bool(cls._wordnet_pos(ft_toks[0]) & {"v"})
                            and _head_primary_pos not in ("noun", "adjective", "adverb", "preposition", "determiner")
                        )
                    )
                )
                left_aux = ""
                if is_verbal_phrase and start_i > 0 and ctx.verb_form_tag not in ("VBD", "VBZ", "VBG", "VBN"):
                    prev_raw = ctx.doc[start_i - 1].text.lower()
                    if prev_raw == "'ll":
                        left_aux = "will "
                    elif prev_raw == "'d":
                        left_aux = "would "
                    elif prev_raw in ("to", "will", "would", "could", "can", "might", "may", "should", "must", "did", "do", "does"):
                        if prev_raw == "to" and start_i > 1:
                            prev_verb = ctx.doc[start_i - 2]
                            if (
                                prev_verb.pos_ in ("VERB", "ADJ", "NOUN")
                                and prev_verb.is_alpha
                                and not ctx.is_forbidden(prev_verb.lemma_.lower())
                            ):
                                left_aux = f"{prev_verb.text.lower()} to "
                            else:
                                left_aux = "to "
                        else:
                            left_aux = f"{prev_raw} "
                # Copular Adjective Phrase: when phrase head is an adjective followed by a preposition
                # (e.g. 'full of', 'short of', 'proud of', 'fond of'), recover the finite copula from the example
                _head_is_adj = not is_verbal_phrase and not (ft_toks[0].endswith("ed") or ft_toks[0].endswith("en")) and (
                    _head_primary_pos == "adjective" or bool(cls._wordnet_pos(ft_toks[0]) & {"a", "s"})
                )
                if _head_is_adj and not left_aux:
                    target_tok = ctx.doc[start_i]
                    cop_word = None
                    if target_tok.head.pos_ in ("AUX", "VERB") and target_tok.head.lemma_.lower() in ("be", "seem", "feel", "become", "look", "sound", "taste", "smell", "remain", "stay") and target_tok.head.i < start_i:
                        cop_word = target_tok.head.text.lower()
                    if not cop_word:
                        for c in target_tok.children:
                            if (c.dep_ == "cop" or (c.dep_ == "aux" and c.lemma_.lower() in ("be", "seem", "feel", "become", "look", "sound", "remain", "stay"))) and c.i < start_i:
                                cop_word = c.text.lower()
                                break
                    if not cop_word:
                        for anc in target_tok.ancestors:
                            if anc.pos_ in ("AUX", "VERB") and anc.lemma_.lower() in ("be", "seem", "feel", "become", "look", "sound", "taste", "smell", "remain", "stay") and anc.i < start_i:
                                cop_word = anc.text.lower()
                                break
                    if not cop_word:
                        cop_word = "was"
                    cop_word = cls._COP_CONTRACTION_MAP.get(cop_word, cop_word)
                    left_aux = f"{cop_word} "

                # Check if a direct object sits inside a separable phrasal verb ('turned the whole house over', 'wake you up')
                mid_toks = ctx.doc[start_i + 1 : end_i - 1]
                if len(ft_toks) == 2 and last_w in ("up", "down", "out", "in", "off", "on", "away", "back", "over", "through", "around", "along", "aside", "apart") and any(t.pos_ in ("PRON", "NOUN", "PROPN") for t in mid_toks):
                    anim = ctx.patient_ontology_slot or cls._resolve_object_animacy_from_example(ctx.ex_clean, ft_toks[0], default_tag="[sb/sth]")
                    return f"... {left_aux}____ {anim}"
                # If the phrase ends with a transitive preposition ('set out on', 'catch up with', 'listen to', 'take pleasure in')
                if last_w in ("with", "to", "for", "of", "into", "from", "on", "at", "about", "against", "upon", "over", "after") or (last_w == "in" and len(ft_toks) >= 3):
                    if end_i < len(ctx.doc) and ctx.doc[end_i].tag_ == "VBG":
                        gerund_tail = ctx.pobj_phrase(ctx.doc[end_i - 1])
                        if gerund_tail:
                            return f"... {left_aux}____ {gerund_tail.strip()}"
                        return f"... {left_aux}____ [doing something]"
                    anim = ctx.patient_ontology_slot or cls._resolve_object_animacy_from_example(ctx.ex_clean, ctx.ft_low, default_tag="[sb/sth]")
                    if anim and not anim.startswith("["):
                        anim = f"[{anim}]"
                    return f"... {left_aux}____ {anim}"
                # Check if the phrase starts with a verb and takes a direct object or prepositional complement right after `end_i`
                if is_verbal_phrase and end_i < len(ctx.doc):
                    nxt_t = ctx.doc[end_i]
                    _is_2w_adv_pv = (
                        len(ft_toks) == 2
                        and last_w in ("up", "down", "out", "in", "off", "on", "away", "back", "over", "through", "around", "along", "aside", "apart")
                    )
                    # Prepositional complement / locative adjunct:
                    # Find adjacent or closely-following prepositional child (e.g. 'lie down on the bed', 'look back on those days')
                    nxt_prep = None
                    if (
                        nxt_t.pos_ == "ADP"
                        and nxt_t.text.lower() not in ("between", "during", "since", "until", "before", "after", "throughout")
                    ):
                        nxt_prep = nxt_t
                    elif _is_2w_adv_pv:
                        nxt_prep = next(
                            (
                                c for c in ctx.doc[start_i].children
                                if c.dep_ == "prep"
                                and c.i >= end_i
                                and c.pos_ == "ADP"
                                and c.text.lower() not in ("between", "during", "since", "until", "before", "after", "throughout")
                            ),
                            None,
                        )
                    if nxt_prep is not None:
                        pobj_tail = ctx.pobj_phrase(nxt_prep)
                        if not _is_2w_adv_pv or nxt_prep.text.lower() == str(ctx.anchor or "").strip().lower() or pobj_tail:
                            return f"... {left_aux}____ {nxt_prep.text.lower()}{pobj_tail}".strip()
                    has_dobj_after = (
                        nxt_t.dep_ in ("dobj", "obj")
                        or (
                            nxt_t.pos_ in ("DET", "PRON", "NOUN", "PROPN")
                            and nxt_t.text.lower() not in ("all", "every", "each", "both", "today", "yesterday", "tomorrow")
                            and any(t.dep_ in ("dobj", "obj") for t in ctx.doc[end_i : min(len(ctx.doc), end_i + 4)])
                        )
                    )
                    if has_dobj_after:
                        anim = ctx.patient_ontology_slot or cls._resolve_object_animacy_from_example(ctx.ex_clean, ctx.ft_low, default_tag="[sb/sth]")
                        return f"... {left_aux}____ {anim}"
                if is_verbal_phrase:
                    is_pv_passive = any(c.dep_ in ("auxpass", "nsubjpass") for c in ctx.doc[start_i].children)
                    if not is_pv_passive and start_i > 0 and ctx.doc[start_i - 1].text.lower() in ("was", "were", "is", "are", "been", "be", "got", "get"):
                        is_pv_passive = True
                    pv_pass_subj = next(
                        (
                            c for c in ctx.doc[start_i].children
                            if c.dep_ in ("nsubjpass", "nsubj") and c.i < start_i and c.pos_ in ("NOUN", "PROPN") and c.is_alpha and not ctx.is_forbidden(c.lemma_.lower())
                        ),
                        None,
                    )
                    def _format_subj_np(tok, *, default_nn_det: str = "a") -> str:
                        s_low = tok.text.lower()
                        det_cands = [
                            d for d in tok.children
                            if d.dep_ in ("det", "poss") and d.i < tok.i and d.is_alpha
                        ]
                        if det_cands:
                            d_low = det_cands[-1].text.lower()
                            if d_low in ("my", "your", "our"):
                                d_low = default_nn_det if tok.tag_ == "NN" else "the"
                            return f"{d_low} {s_low}"
                        if tok.tag_ == "NN":
                            return f"{default_nn_det} {s_low}"
                        return s_low

                    # Passive-Preserving Frame for VBN verbal phrases ('The lid was firmly nailed down.', 'The elephants were chained up by their legs.'):
                    if is_pv_passive and ctx.verb_form_tag == "VBN":
                        aux_start = pv_pass_subj.i + 1 if pv_pass_subj is not None else max(0, start_i - 3)
                        aux_toks = [
                            t.text.lower()
                            for t in ctx.doc[aux_start : start_i]
                            if t.pos_ == "AUX"
                            or t.dep_ in ("aux", "auxpass", "neg")
                            or t.text.lower() in ("was", "were", "is", "are", "been", "be", "has", "have", "had", "got", "get")
                        ]
                        mid_pv_aux = (" ".join(aux_toks) + " ") if aux_toks else "was/were "
                        if ctx.patient_ontology_slot:
                            mid_pv_aux_norm = re.sub(r"\b(?:was|were)\b", "was/were", mid_pv_aux)
                            mid_pv_aux_norm = re.sub(r"\b(?:is|are)\b", "is/are", mid_pv_aux_norm)
                            mid_pv_aux_norm = re.sub(r"\b(?:has|have)\b", "has/have", mid_pv_aux_norm)
                            return f"... {ctx.patient_ontology_slot} {mid_pv_aux_norm}____"
                        if pv_pass_subj is not None:
                            return f"... {_format_subj_np(pv_pass_subj, default_nn_det='a')} {mid_pv_aux}____"
                    # Deep Passive Projection fallback when options are in base form ('nail down'):
                    if is_pv_passive and ctx.verb_form_tag not in ("VBD", "VBZ", "VBG", "VBN"):
                        if ctx.patient_ontology_slot:
                            return f"... {left_aux or 'to '}____ {ctx.patient_ontology_slot}"
                        if pv_pass_subj is not None:
                            obj_np = _format_subj_np(pv_pass_subj, default_nn_det="the")
                            return f"... {left_aux or 'to '}____ {obj_np}"
                    if left_aux:
                        return f"... {left_aux}____"
                    if ctx.verb_form_tag in ("VBD", "VBZ", "VBP", "VBG", "VBN"):
                        if end_i < len(ctx.doc) and ctx.doc[end_i].is_alpha and not ctx.is_forbidden(ctx.doc[end_i].lemma_.lower()):
                            return f"... ____ {ctx.doc[end_i].text.lower()}"
                        subj_cands = [
                            c for c in ctx.doc[start_i].children
                            if c.dep_ in (("nsubj", "nsubjpass") if ctx.verb_form_tag == "VBN" else ("nsubj",)) and c.i < start_i and c.is_alpha
                        ]
                        subj_tok = subj_cands[-1] if subj_cands else (
                            ctx.doc[start_i - 1]
                            if not is_pv_passive and start_i > 0 and ctx.doc[start_i - 1].is_alpha and ctx.doc[start_i - 1].pos_ in ("NOUN", "PROPN", "PRON")
                            else None
                        )
                        if subj_tok and subj_tok.pos_ in ("NOUN", "PROPN") and not ctx.is_forbidden(subj_tok.lemma_.lower()):
                            mid_pv_aux = ""
                            if ctx.verb_form_tag == "VBN" and subj_tok.i + 1 < start_i:
                                aux_toks = [
                                    t.text.lower()
                                    for t in ctx.doc[subj_tok.i + 1 : start_i]
                                    if t.pos_ in ("AUX", "PART", "ADV") or t.dep_ in ("aux", "auxpass", "neg", "advmod")
                                ]
                                if aux_toks:
                                    mid_pv_aux = " ".join(aux_toks) + " "
                            return f"... {_format_subj_np(subj_tok, default_nn_det='a')} {mid_pv_aux}____"
                        if subj_tok and subj_tok.pos_ == "PRON" and not ctx.is_forbidden(subj_tok.lemma_.lower()):
                            mid_pv_aux = ""
                            if ctx.verb_form_tag == "VBN" and subj_tok.i + 1 < start_i:
                                aux_toks = [
                                    t.text.lower()
                                    for t in ctx.doc[subj_tok.i + 1 : start_i]
                                    if t.pos_ in ("AUX", "PART", "ADV") or t.dep_ in ("aux", "auxpass", "neg", "advmod")
                                ]
                                if aux_toks:
                                    mid_pv_aux = " ".join(aux_toks) + " "
                            return f"... {subj_tok.text.lower()} {mid_pv_aux}____"
                        if ctx.verb_form_tag == "VBN":
                            pre_aux = [
                                t.text.lower()
                                for t in ctx.doc[max(0, start_i - 2) : start_i]
                                if (t.pos_ in ("AUX", "VERB") and t.lemma_.lower() in ("have", "be", "get")) or t.dep_ in ("aux", "auxpass")
                            ]
                            if pre_aux:
                                return f"... {' '.join(pre_aux)} ____"
                        if re.search(r"\bher\b", ctx.ft_low):
                            return "... she ____"
                        if re.search(r"\bhis\b", ctx.ft_low):
                            return "... he ____"
                        if re.search(r"\btheir\b", ctx.ft_low):
                            return "... they ____"
                        return "... someone ____"
                    return "... to ____"
                is_clausal_connector_phrase = (
                    (len(ft_toks) == 3 and ft_toks[0] == "as" and ft_toks[2] == "as")
                    or ctx.ft_low in ("even though", "so that", "in order that", "now that", "provided that", "providing that", "as if", "as though")
                )
                if is_clausal_connector_phrase and end_i < len(ctx.doc) and ctx.doc[end_i].is_alpha and not ctx.is_forbidden(ctx.doc[end_i].lemma_.lower()):
                    return f"... ____ {ctx.doc[end_i].text.lower()}"
                is_self_contained_pp = (
                    ft_toks[0] in ("in", "on", "at", "by", "for", "under", "over", "from", "within", "without", "beyond", "behind", "between", "among", "through", "throughout", "around", "across")
                    or (len(ft_toks) >= 2 and (ft_toks[0], ft_toks[1]) in (("all", "over"), ("out", "of"), ("up", "to"), ("apart", "from"), ("instead", "of"), ("according", "to")))
                )
                if start_i > 0 and ctx.doc[start_i - 1].is_alpha and not ctx.is_forbidden(ctx.doc[start_i - 1].lemma_.lower()):
                    prev_tok = ctx.doc[start_i - 1]
                    prev_w = prev_tok.text.lower()
                    if prev_w in ("and", "or", "got"):
                        return "... have ____"

                    # Mechanism C: Copular PP set phrase subject/complement anchoring
                    if is_self_contained_pp and prev_tok.lemma_.lower() in ("be", "seem", "remain", "stay", "look", "feel", "become"):
                        # Check trailing PP/adjunct after end_i (e.g. 'on the shelf behind them')
                        if end_i < len(ctx.doc) and ctx.doc[end_i].pos_ == "ADP" and not ctx.is_forbidden(ctx.doc[end_i].lemma_.lower()):
                            trail_tail = ctx.pobj_phrase(ctx.doc[end_i])
                            if trail_tail:
                                return f"... {prev_w} ____ {ctx.doc[end_i].text.lower()}{trail_tail}".strip()
                        # Backtrack to subject of copula (e.g. 'the documents were on the shelf')
                        cop_subj = next(
                            (
                                c for c in prev_tok.children
                                if c.dep_ in ("nsubj", "nsubjpass") and c.i < prev_tok.i and c.pos_ in ("NOUN", "PROPN") and not ctx.is_forbidden(c.lemma_.lower())
                            ),
                            None,
                        )
                        if cop_subj is None and prev_tok.dep_ == "cop" and prev_tok.head:
                            cop_subj = next(
                                (
                                    c for c in prev_tok.head.children
                                    if c.dep_ in ("nsubj", "nsubjpass") and c.i < prev_tok.i and c.pos_ in ("NOUN", "PROPN") and not ctx.is_forbidden(c.lemma_.lower())
                                ),
                                None,
                            )
                        if cop_subj is not None:
                            if cop_subj.ent_type_ == "PERSON":
                                subj_phrase = "[someone]"
                            elif cop_subj.pos_ == "NOUN":
                                subj_det = next(
                                    (ctx.det_surface(c, head_tok=cop_subj) for c in cop_subj.children if c.dep_ in ("det", "poss") and c.i < cop_subj.i and not ctx.is_forbidden(c.lemma_.lower())),
                                    "",
                                )
                                subj_phrase = f"{subj_det} {cop_subj.text.lower()}".strip()
                            else:
                                subj_phrase = ""
                            if subj_phrase:
                                return f"... {subj_phrase} {prev_w} ____".strip()

                    # Mechanism D: Governing head backtracking for noun idioms / binomials preceded by article
                    if prev_w in ("the", "a", "an"):
                        if start_i > 1:
                            tok_before_det = ctx.doc[start_i - 2]
                            if tok_before_det.pos_ == "ADP" and start_i > 2:
                                gov_tok = ctx.doc[start_i - 3]
                                if gov_tok.pos_ in ("VERB", "NOUN", "ADJ") and not ctx.is_forbidden(gov_tok.lemma_.lower()):
                                    gov_phrase = f"{gov_tok.text.lower()} {tok_before_det.text.lower()}"
                                    return f"... {gov_phrase} {prev_w} ____"
                            if tok_before_det.pos_ in ("VERB", "ADP") and not ctx.is_forbidden(tok_before_det.lemma_.lower()):
                                return f"... {tok_before_det.text.lower()} {prev_w} ____"

                    if not (is_self_contained_pp and prev_tok.pos_ in ("ADP", "ADJ", "ADV", "DET", "CCONJ", "SCONJ")):
                        return f"... {prev_w} ____"

                # Trailing context after end_i with prepositional object closure
                if end_i < len(ctx.doc) and ctx.doc[end_i].is_alpha and not ctx.is_forbidden(ctx.doc[end_i].lemma_.lower()):
                    nxt_after = ctx.doc[end_i]
                    pobj_tail = ctx.pobj_phrase(nxt_after) if nxt_after.pos_ == "ADP" else ""
                    return f"... ____ {nxt_after.text.lower()}{pobj_tail}".strip()
                if is_self_contained_pp:
                    for v_tok in ctx.doc[ : start_i]:
                        if v_tok.pos_ in ("VERB", "AUX") and v_tok.is_alpha and not ctx.is_forbidden(v_tok.lemma_.lower()):
                            return f"... {v_tok.text.lower()} ... ____"
                    for v_tok in ctx.doc[end_i : ]:
                        if v_tok.pos_ in ("VERB", "AUX") and v_tok.is_alpha and not ctx.is_forbidden(v_tok.lemma_.lower()):
                            return f"... ____ ... {v_tok.text.lower()}"
        return None

    @classmethod
    def _slice_adj_slot(cls, ctx: _SlotSlicingContext) -> Optional[str]:
        if ctx.t_tok.dep_ in ("advmod", "npadvmod") or (
            ctx.t_tok.dep_ in ("dobj", "obj") and ctx.t_tok.pos_ != "ADJ"
        ):
            return None
        eff_head = ctx.t_tok
        while eff_head.dep_ == "conj" and eff_head.head and eff_head.head.pos_ == "ADJ" and eff_head.head.i < eff_head.i:
            eff_head = eff_head.head
        # Check for bound preposition immediately following target span (excluding 'as')
        prep_child = next(
            (
                c for c in list(ctx.t_tok.children) + (list(eff_head.children) if eff_head != ctx.t_tok else [])
                if c.dep_ == "prep"
                and c.i >= ctx.t_end_i
                and c.text.lower() in ("in", "of", "to", "for", "with", "about", "at", "on", "from", "by", "into", "over", "towards", "against")
            ),
            None,
        )
        if prep_child is None and ctx.t_end_i < len(ctx.doc) and ctx.doc[ctx.t_end_i].pos_ == "ADP" and ctx.doc[ctx.t_end_i].text.lower() in (
            "in", "of", "to", "for", "with", "about", "at", "on", "from", "by", "into", "over", "towards", "against"
        ) and eff_head.dep_ != "amod":
            prep_child = ctx.doc[ctx.t_end_i]
        is_verb_conj_with_be = (
            eff_head.dep_ == "conj"
            and eff_head.head is not None
            and eff_head.head.pos_ == "VERB"
            and eff_head.head.i < ctx.t_start_i
            and any(c.dep_ in ("aux", "auxpass") and c.lemma_.lower() == "be" and c.i < eff_head.head.i for c in eff_head.head.children)
        )
        if (
            ctx.is_copula_adj
            or ctx.anchor_type == "verb_copula"
            or (prep_child is not None and eff_head.dep_ != "amod")
            or eff_head.dep_ in ("acomp", "oprd", "xcomp", "ccomp")
            or is_verb_conj_with_be
        ):
            cop_word = ctx.anchor.lower() if (ctx.anchor_type == "verb_copula" and ctx.anchor) else "be"
            gov_v = None
            if eff_head.head and eff_head.head.pos_ in ("AUX", "VERB") and eff_head.head.i < ctx.t_start_i:
                if eff_head.dep_ == "conj" and eff_head.head.pos_ == "VERB":
                    _gov_auxs = sorted(
                        [c for c in eff_head.head.children if c.dep_ in ("aux", "auxpass") and c.i < eff_head.head.i],
                        key=lambda c: c.i,
                    )
                    if _gov_auxs and _gov_auxs[-1].lemma_.lower() == "be":
                        cop_word = " ".join(
                            cls._COP_CONTRACTION_MAP.get(a.text.lower(), a.text.lower()) for a in _gov_auxs
                        )
                        gov_v = eff_head.head
                else:
                    raw_cop = eff_head.head.text.lower()
                    cop_word = cls._COP_CONTRACTION_MAP.get(raw_cop, raw_cop)
                    gov_v = eff_head.head
                    _gov_auxs = sorted(
                        [c for c in gov_v.children if c.dep_ in ("aux", "auxpass") and c.i < gov_v.i],
                        key=lambda c: c.i,
                    )
                    if _gov_auxs:
                        _aux_str = " ".join(cls._COP_CONTRACTION_MAP.get(a.text.lower(), a.text.lower()) for a in _gov_auxs)
                        cop_word = f"{_aux_str} {cop_word}"
            else:
                for c in list(eff_head.children) + list(ctx.t_tok.children):
                    if c.dep_ in ("cop", "aux", "auxpass") and c.i < ctx.t_start_i:
                        raw_cop = c.text.lower()
                        cop_word = cls._COP_CONTRACTION_MAP.get(raw_cop, raw_cop)
                        gov_v = c
                        break

            obj_slot = ""
            if gov_v is not None and gov_v.pos_ == "VERB" and eff_head.dep_ != "conj":
                interv_obj = next(
                    (
                        c for c in gov_v.children
                        if c.dep_ in ("dobj", "obj") and gov_v.i <= c.i < ctx.t_start_i
                    ),
                    None,
                )
                if interv_obj is None:
                    interv_obj = next(
                        (
                            c for c in eff_head.children
                            if c.dep_ in ("nsubj", "dobj") and gov_v.i <= c.i < ctx.t_start_i
                        ),
                        None,
                    )
                if interv_obj is not None:
                    is_human_obj = (
                        interv_obj.text.lower() in ("someone", "somebody", "sb", "her", "him", "them", "us", "me")
                        or interv_obj.ent_type_ == "PERSON"
                        or cls.is_human_noun(interv_obj.lemma_.lower(), include_groups=True)
                    )
                    obj_slot = "[someone] " if is_human_obj else "[something] "

            # Subject ctx.anchor for copula adjectives ('The rocks are slippery' -> '... the rocks are ____')
            subj_prefix = ""
            if gov_v is not None and not obj_slot:
                subj_cand = next((c for c in gov_v.children if c.dep_ in ("nsubj", "nsubjpass") and c.i < ctx.t_start_i), None)
                if subj_cand is None and eff_head.head:
                    subj_cand = next((c for c in eff_head.children if c.dep_ in ("nsubj", "nsubjpass") and c.i < ctx.t_start_i), None)
                if subj_cand is not None:
                    if subj_cand.ent_type_ == "PERSON":
                        subj_prefix = "[someone] "
                    elif subj_cand.pos_ == "NOUN" and not ctx.is_forbidden(subj_cand.lemma_.lower()):
                        s_det = next((ctx.det_surface(c, head_tok=subj_cand) for c in subj_cand.children if c.dep_ in ("det", "poss") and c.i < subj_cand.i), "")
                        if not s_det and subj_cand.tag_ == "NN":
                            s_det = "the"
                        subj_prefix = f"{s_det} {subj_cand.text.lower()} ".strip() + " "

            adv_mod = next((c for c in eff_head.children if c.dep_ == "advmod" and c.i < ctx.t_start_i and c.text.lower() in ("so", "very", "quite", "extremely", "similarly", "increasingly", "highly", "fairly", "rather")), None)
            if adv_mod and not obj_slot:
                cop_word = f"{cop_word} {adv_mod.text.lower()}"

            has_prev_as = (ctx.t_start_i > 0 and ctx.doc[ctx.t_start_i - 1].text.lower() == "as")
            has_next_as = (ctx.t_end_i < len(ctx.doc) and ctx.doc[ctx.t_end_i].text.lower() == "as")
            if has_prev_as and has_next_as:
                correl_tail = "as"
                if ctx.t_end_i + 1 < len(ctx.doc) and ctx.doc[ctx.t_end_i + 1].is_alpha:
                    correl_tail = f"as {ctx.doc[ctx.t_end_i + 1].text.lower()}"
                return f"... {subj_prefix}{cop_word} {obj_slot}as ____ {correl_tail}"

            if prep_child is not None and (ctx.anchor_type != "verb_copula" or cop_word in ("be", "is", "are", "was", "were", "been")):
                return f"... {subj_prefix}{cop_word} {obj_slot}____ {prep_child.text.lower()}{ctx.pobj_phrase(prep_child)}"
            if ctx.anchor_type == "prep" and ctx.anchor and ctx.anchor.lower() != "as":
                return f"... {subj_prefix}{cop_word} {obj_slot}____ {ctx.anchor.lower()}"
            _pred_comp = next(
                (
                    c for c in list(eff_head.children) + list(ctx.t_tok.children)
                    if c.i >= ctx.t_end_i
                    and c.dep_ in ("xcomp", "dobj", "obj", "npadvmod")
                    and not ctx.is_forbidden(c.lemma_.lower())
                ),
                None,
            )
            if _pred_comp is None and ctx.t_end_i < len(ctx.doc) and ctx.doc[ctx.t_end_i].tag_ == "VBG" and not ctx.is_forbidden(ctx.doc[ctx.t_end_i].lemma_.lower()):
                _pred_comp = ctx.doc[ctx.t_end_i]
            if _pred_comp is not None and not ctx.has_intervening_blocker(ctx.t_tok, _pred_comp, allow_neg=True):
                if _pred_comp.tag_ == "VBG" or _pred_comp.pos_ == "VERB":
                    inf_prefix = ""
                    if _pred_comp.tag_ != "VBG":
                        inter_toks = [
                            ctx.doc[k].text.lower()
                            for k in range(ctx.t_end_i, _pred_comp.i)
                            if (
                                ctx.doc[k].text.lower() in ("to", "not", "be", "have")
                                or ctx.doc[k].dep_ in ("aux", "auxpass", "neg")
                                or ctx.doc[k].tag_ == "TO"
                            )
                        ]
                        if inter_toks:
                            inf_prefix = " ".join(inter_toks) + " "
                        elif any(
                            gc.tag_ == "TO" or gc.text.lower() == "to"
                            for gc in _pred_comp.children
                        ):
                            inf_prefix = "to "
                    return f"... {subj_prefix}{cop_word} {obj_slot}____ {inf_prefix}{_pred_comp.text.lower()}".strip()
                if _pred_comp.pos_ in ("NOUN", "PROPN"):
                    _comp_det = next(
                        (dc.text.lower() + " " for dc in _pred_comp.children if dc.dep_ == "det" and dc.i < _pred_comp.i and dc.text.lower() in ("a", "an", "the")),
                        "",
                    )
                    return f"... {subj_prefix}{cop_word} {obj_slot}____ {_comp_det}{_pred_comp.text.lower()}".strip()
            return f"... {subj_prefix}{cop_word} {obj_slot}____".strip()

        _QUANT_OF_HEADS = {
            "lot", "lots", "plenty", "deal", "bit", "amount", "kind", "sort",
            "type", "piece", "pair", "number", "couple", "bunch", "heap", "pile",
        }
        _is_quant_of_left = (
            ctx.t_start_i >= 2
            and ctx.doc[ctx.t_start_i - 1].pos_ == "ADP"
            and ctx.doc[ctx.t_start_i - 1].text.lower() == "of"
            and ctx.doc[ctx.t_start_i - 2].lemma_.lower() in _QUANT_OF_HEADS
        )

        # Attributive pre-nominal `Adj + Noun` (`eff_head.dep_ == "amod"`)
        if eff_head.dep_ in ("amod", "compound") and eff_head.head and eff_head.head.pos_ in ("NOUN", "PROPN") and ctx.t_end_i <= eff_head.head.i:
            head_n = eff_head.head
            head_prep = next(
                (
                    c for c in head_n.children
                    if c.dep_ == "prep"
                    and c.i == head_n.i + 1
                    and c.text.lower() in ("of", "for", "in", "to", "on", "with", "against", "about", "towards", "from", "into")
                ),
                None,
            )
            det_tok = next(
                (c for c in head_n.children if c.dep_ in ("det", "poss") and c.i < ctx.t_start_i),
                None,
            )
            v_gov = None
            if head_n.dep_ in ("dobj", "obj") and head_n.head and head_n.head.pos_ == "VERB" and head_n.head.i < ctx.t_start_i:
                cand_v = head_n.head
                if (
                    cand_v.lemma_.lower() not in cls._DELEXICAL_VERBS
                    and not ctx.is_forbidden(cand_v.lemma_.lower())
                    and not ctx.has_intervening_blocker(cand_v, ctx.t_tok)
                ):
                    v_gov = cand_v

            if head_prep is not None:
                prep_tail = (
                    f" {head_prep.text.lower()}"
                    if v_gov is not None
                    else f" {head_prep.text.lower()}{ctx.pobj_phrase(head_prep, max_words=3)}"
                )
            else:
                prep_tail = ""

            if v_gov is not None:
                left_i = v_gov.i
            elif det_tok is not None and not ctx.has_intervening_blocker(det_tok, ctx.t_tok):
                left_i = det_tok.i
            elif ctx.t_start_i > 0 and ctx.doc[ctx.t_start_i - 1].pos_ == "ADP" and ctx.doc[ctx.t_start_i - 1].is_alpha and not _is_quant_of_left:
                left_i = ctx.t_start_i - 1
            else:
                left_i = ctx.t_start_i

            adj_det_tok = det_tok if (det_tok is not None and det_tok.i == ctx.t_start_i - 1) else None
            span_frame = ctx.render_contiguous_span(left_i, head_n.i + 1, det_tok=adj_det_tok)
            if span_frame:
                return f"{span_frame}{prep_tail}".strip()

            head_txt = "[noun]" if ctx.is_forbidden(head_n.lemma_.lower()) else head_n.text.lower()
            head_txt = f"{head_txt}{prep_tail}"
            det_str = ctx.normalize_det(det_tok.text if det_tok else "", det_tok_obj=det_tok)
            v_pref = f"{v_gov.text.lower()} " if v_gov is not None else ""
            if det_str:
                return f"... {v_pref}{det_str} ____ {head_txt}".strip()
            if ctx.t_start_i > 0 and ctx.doc[ctx.t_start_i - 1].pos_ == "ADP" and ctx.doc[ctx.t_start_i - 1].is_alpha and not _is_quant_of_left:
                return f"... {ctx.doc[ctx.t_start_i - 1].text.lower()} ____ {head_txt}"
            return f"... {v_pref}____ {head_txt}".strip()

        # Postpositive `Noun + Adj` (`the most wonderful resorts imaginable`, `every means possible`)
        if (
            eff_head.dep_ == "amod"
            and eff_head.head
            and eff_head.head.pos_ in ("NOUN", "PROPN")
            and ctx.t_start_i > eff_head.head.i
            and not ctx.has_intervening_blocker(eff_head.head, ctx.t_tok)
        ):
            head_n = eff_head.head
            det_tok = next(
                (c for c in head_n.children if c.dep_ in ("det", "poss") and c.i < head_n.i),
                None,
            )
            mod_lefts = [
                c.left_edge.i
                for c in head_n.children
                if c.dep_ in ("det", "poss", "amod", "compound", "nummod") and c.i < head_n.i
            ]
            left_i = min([head_n.i] + mod_lefts)
            if ctx.t_end_i - left_i > 6 or ctx.has_intervening_blocker(ctx.doc[left_i], ctx.t_tok):
                if det_tok is not None and not ctx.has_intervening_blocker(det_tok, ctx.t_tok):
                    left_i = det_tok.i
                else:
                    left_i = head_n.i
            span_frame = ctx.render_contiguous_span(left_i, ctx.t_end_i, det_tok=det_tok)
            if span_frame:
                return span_frame

        # Postpositive misparse where preceding noun is tagged as `compound` child of target adj
        if (
            ctx.t_start_i > 0
            and ctx.doc[ctx.t_start_i - 1].pos_ in ("NOUN", "PROPN")
            and ctx.doc[ctx.t_start_i - 1].head == ctx.t_tok
            and ctx.doc[ctx.t_start_i - 1].dep_ == "compound"
        ):
            mod_lefts = [
                c.left_edge.i
                for c in ctx.t_tok.children
                if c.dep_ in ("det", "poss", "amod", "compound", "nummod") and c.i < ctx.t_start_i
            ]
            left_i = min([ctx.t_start_i - 1] + mod_lefts)
            if ctx.t_end_i - left_i > 6 or ctx.has_intervening_blocker(ctx.doc[left_i], ctx.t_tok):
                left_i = ctx.t_start_i - 1
            span_frame = ctx.render_contiguous_span(left_i, ctx.t_end_i)
            if span_frame:
                return span_frame

        # Fallback if immediately followed by a noun in surface order
        if ctx.t_end_i < len(ctx.doc) and ctx.doc[ctx.t_end_i].pos_ in ("NOUN", "PROPN"):
            nxt_n = ctx.doc[ctx.t_end_i]
            head_txt = "[noun]" if ctx.is_forbidden(nxt_n.lemma_.lower()) else nxt_n.text.lower()
            prev_det = ctx.doc[ctx.t_start_i - 1].text if (ctx.t_start_i > 0 and ctx.doc[ctx.t_start_i - 1].pos_ in ("DET", "PRON")) else ""
            det_str = ctx.normalize_det(prev_det)
            if det_str:
                return f"... {det_str} ____ {head_txt}"
            if ctx.t_start_i > 0 and ctx.doc[ctx.t_start_i - 1].pos_ == "ADP" and ctx.doc[ctx.t_start_i - 1].is_alpha and not _is_quant_of_left:
                return f"... {ctx.doc[ctx.t_start_i - 1].text.lower()} ____ {head_txt}"
            return f"... ____ {head_txt}"

        if prep_child is not None:
            return f"... ____ {prep_child.text.lower()}"
        if ctx.t_start_i > 0 and ctx.doc[ctx.t_start_i - 1].is_alpha and ctx.doc[ctx.t_start_i - 1].pos_ not in ("NOUN", "PROPN"):
            prev_tok = ctx.doc[ctx.t_start_i - 1]
            if (
                prev_tok == eff_head.head
                or prev_tok.head in (eff_head, ctx.t_tok)
                or prev_tok.text.lower() in ("and", "or")
            ):
                prev_w = cls._COP_CONTRACTION_MAP.get(prev_tok.text.lower(), prev_tok.text.lower())
                if prev_w in ("and", "or") and eff_head.head and eff_head.head.pos_ in ("AUX", "VERB"):
                    prev_w = cls._COP_CONTRACTION_MAP.get(eff_head.head.text.lower(), eff_head.head.text.lower())
                return f"... {prev_w} ____"
        return None

    @classmethod
    def _slice_verb_slot(cls, ctx: _SlotSlicingContext) -> Optional[str]:
        if ctx.t_tok.dep_ == "amod" or (
            ctx.t_tok.dep_ == "compound"
            and ctx.t_tok.head
            and ctx.t_tok.head.pos_ in ("NOUN", "PROPN")
            and ctx.t_tok.i < ctx.t_tok.head.i
        ):
            return None
        _has_verb_dobj_child = any(c.dep_ in ("dobj", "obj") and c.i > ctx.t_tok.i for c in ctx.t_tok.children)
        if ctx.t_tok.pos_ in ("NOUN", "PROPN") and ctx.t_tok.dep_ in ("compound", "pobj", "dobj", "attr") and not _has_verb_dobj_child:
            if ctx.t_tok.dep_ == "pobj" and ctx.t_tok.head and ctx.t_tok.head.pos_ == "ADP" and (ctx.verb_form_tag == "VBG" or ctx.ft_low.endswith("ing")):
                _p_gov = ctx.t_tok.head.head.text.lower() if (ctx.t_tok.head.head and ctx.t_tok.head.head.is_alpha) else ""
                return f"... {_p_gov + ' ' if _p_gov else ''}{ctx.t_tok.head.text.lower()} ____"
            if ctx.t_tok.dep_ == "compound" and ctx.t_tok.head and ctx.t_tok.head.pos_ in ("NOUN", "PROPN"):
                return f"... ____ {ctx.t_tok.head.text.lower()}"
            if ctx.t_tok.dep_ in ("dobj", "obj") and ctx.t_tok.head and ctx.t_tok.head.pos_ in ("VERB", "AUX"):
                return f"... {ctx.t_tok.head.text.lower()} ____"
            if ctx.patient_ontology_slot:
                return f"... ____ {ctx.patient_ontology_slot}"
            return "... ____"
        left_aux = ctx.extract_dep_aux_chain()
        _link_verbs = (
            "be", "get", "seem", "become", "appear", "feel", "look", "remain",
        )
        if not left_aux and ctx.t_tok.i > 0:
            prev_t = ctx.doc[ctx.t_tok.i - 1]
            if (
                ctx.verb_form_tag in ("VBN", "VBG", "VBD")
                and prev_t == ctx.t_tok.head
                and prev_t.lemma_.lower() in _link_verbs
            ):
                left_aux = prev_t.text.lower() + " "
            elif (
                ctx.verb_form_tag in ("VBN", "VBG")
                and prev_t.head == ctx.t_tok
                and prev_t.dep_ == "advmod"
                and not ctx.is_forbidden(prev_t.lemma_.lower())
                and ctx.t_tok.i > 1
                and ctx.doc[ctx.t_tok.i - 2].head == ctx.t_tok
                and (
                    ctx.doc[ctx.t_tok.i - 2].dep_ in ("aux", "auxpass")
                    or ctx.doc[ctx.t_tok.i - 2].lemma_.lower() in _link_verbs
                )
            ):
                left_aux = f"{ctx.doc[ctx.t_tok.i - 2].text.lower()} {prev_t.text.lower()} "

        # Intransitive / Ergative Inchoative / Passive verb flag
        is_tok_passive = (
            any(c.dep_ in ("auxpass", "nsubjpass") for c in ctx.t_tok.children)
            or (ctx.t_tok.tag_ == "VBN" and any(c.dep_ in ("aux", "auxpass") and c.lemma_.lower() in ("be", "get") for c in ctx.t_tok.children))
            or (ctx.verb_form_tag == "VBN" and any(c.dep_ in ("auxpass", "nsubjpass") or (c.dep_ == "aux" and c.lemma_.lower() in ("be", "get")) for c in ctx.t_tok.children))
            or (ctx.t_tok.dep_ == "conj" and any(c.dep_ in ("auxpass", "nsubjpass") for c in ctx.t_tok.head.children))
        )

        # 3a. Infinitive complement (`to + V-base`)
        if (
            ctx.t_tok.i + 2 < len(ctx.doc)
            and ctx.doc[ctx.t_tok.i + 1].text.lower() == "to"
            and (ctx.doc[ctx.t_tok.i + 1].tag_ == "TO" or ctx.doc[ctx.t_tok.i + 2].pos_ in ("VERB", "AUX"))
        ):
            return f"... {left_aux}____ to [verb]"

        # 3b. Bound preposition complement (`pose for`, `correlate with`, `originate in`, `remind sb of`, `endow sb with`)
        _temporal_adj_nouns = {
            "time", "year", "years", "month", "months", "week", "weeks",
            "day", "days", "decade", "decades", "century", "centuries",
            "night", "morning", "evening", "hour", "hours", "moment",
        }
        prep_c = next(
            (
                c for c in ctx.t_tok.children
                if (
                    c.dep_ == "prep"
                    or (
                        c.dep_ == "agent"
                        and (
                            ctx.anchor_type == "prep"
                            or (
                                is_tok_passive
                                and ctx.verb_form_tag == "VBN"
                                and c.i == ctx.t_tok.i + 1
                                and not ctx.patient_ontology_slot
                            )
                        )
                    )
                )
                and not (
                    is_tok_passive
                    and c.text.lower() == "by"
                    and ctx.anchor_type != "prep"
                    and not (
                        ctx.verb_form_tag == "VBN"
                        and c.i == ctx.t_tok.i + 1
                        and not ctx.patient_ontology_slot
                    )
                )
                and not any(ag.dep_ == "agent" and ctx.t_tok.i < ag.i < c.i for ag in ctx.t_tok.children)
                and c.i > ctx.t_tok.i
                and c.text.lower() in ("for", "with", "in", "into", "to", "from", "on", "of", "at", "about", "against", "over", "under", "between", "as", "upon", "towards", "by")
                and not (
                    c.text.lower() in ("over", "for", "in", "at")
                    and not any(mc.dep_ in ("dobj", "obj") and ctx.t_tok.i < mc.i < c.i for mc in ctx.t_tok.children)
                    and any(pc.dep_ == "pobj" and pc.lemma_.lower() in _temporal_adj_nouns for pc in c.children)
                )
            ),
            None,
        )
        if (
            prep_c is not None
            and ctx.anchor_type != "verb_subject"
            and (ctx.anchor_type == "prep" or not any(c.dep_ in ("dobj", "obj") and c.i < prep_c.i for c in ctx.t_tok.children))
        ):
            mid_dobj = next(
                (c for c in ctx.t_tok.children if c.dep_ in ("dobj", "obj") and ctx.t_tok.i < c.i < prep_c.i),
                None,
            )
            if mid_dobj is not None:
                _md_low = mid_dobj.text.lower()
                _q_mid = cls._abstract_quant_np(mid_dobj)
                if _q_mid:
                    _mid_slot = _q_mid
                elif _md_low.endswith(("self", "selves")):
                    _mid_slot = "oneself"
                elif ctx.patient_ontology_slot:
                    _mid_slot = ctx.patient_ontology_slot
                elif _md_low in ("me", "you", "him", "her", "us", "whom", "someone", "somebody", "everyone", "anyone", "nobody") or mid_dobj.ent_type_ == "PERSON":
                    _mid_slot = "[person/group]"
                else:
                    _mid_slot = cls._resolve_object_animacy_from_example(ctx.ex_clean, ctx.ft_low, default_tag="something")
                    if _mid_slot == "someone":
                        _mid_slot = "[person/group]"
                _prep_surf = (
                    "as to"
                    if prep_c.text.lower() == "as" and prep_c.i + 1 < len(ctx.doc) and ctx.doc[prep_c.i + 1].text.lower() == "to"
                    else prep_c.text.lower()
                )
                return f"... {left_aux}____ {_mid_slot} {_prep_surf}"
            _p_aux = left_aux
            if is_tok_passive and not _p_aux:
                if ctx.verb_form_tag in (None, "VB"):
                    return f"... to ____ [person/group] {prep_c.text.lower()}{ctx.pobj_phrase(prep_c)}"
                _p_aux = "was/were "
            return f"... {_p_aux}____ {prep_c.text.lower()}{ctx.pobj_phrase(prep_c)}"

        # 3c. Direct object (`dobj` / `obj` / `oprd`)
        _temporal_np_nouns = {
            "winter", "summer", "spring", "autumn", "fall", "morning", "afternoon",
            "evening", "night", "day", "week", "month", "year", "time", "hour", "minute",
        }
        dobj_c = (
            next(
                (
                    c for c in ctx.t_tok.children
                    if c.dep_ in ("dobj", "obj", "oprd")
                    and c.i > ctx.t_tok.i
                    and c.lemma_.lower() not in _temporal_np_nouns
                ),
                None,
            )
            or next(
                (
                    c for c in ctx.t_tok.children
                    if c.dep_ in ("dobj", "obj", "oprd")
                    and c.i > ctx.t_tok.i
                ),
                None,
            )
            if ctx.anchor_type != "verb_subject"
            else None
        )
        if dobj_c is not None:
            _partitive_quant_lemmas = {
                "ton", "pile", "load", "heap", "stack", "hundred", "thousand", "million",
                "lot", "plenty", "piece", "bit", "drop", "slice", "amount", "quantity",
                "number", "type", "kind", "sort", "series", "range", "variety",
            }
            partitive_of_tail = ""
            if dobj_c.lemma_.lower() in _partitive_quant_lemmas:
                prep_of_c = next(
                    (
                        ch for ch in dobj_c.children
                        if ch.dep_ == "prep" and ch.text.lower() == "of" and ch.i == dobj_c.i + 1
                    ),
                    None,
                )
                if prep_of_c is not None:
                    pobj_of_c = next(
                        (
                            pch for pch in prep_of_c.children
                            if pch.dep_ == "pobj" and pch.pos_ in ("NOUN", "PROPN") and not ctx.is_forbidden(pch.lemma_.lower())
                        ),
                        None,
                    )
                    if pobj_of_c is not None:
                        partitive_of_tail = f" of {ctx.tok_surface(pobj_of_c)}"
            # Check for a trailing particle (`tip his chair back`) or governed trivalent preposition (`attach importance to`)
            trail_prt_or_prep = ""
            if not partitive_of_tail and dobj_c.i + 1 < len(ctx.doc):
                nxt_after_obj = ctx.doc[dobj_c.i + 1]
                if nxt_after_obj.dep_ == "prt" and nxt_after_obj.head == ctx.t_tok:
                    trail_prt_or_prep = f" {nxt_after_obj.text.lower()}"
                elif (
                    nxt_after_obj.dep_ == "prep"
                    and (nxt_after_obj.head == ctx.t_tok or nxt_after_obj.head == dobj_c)
                    and nxt_after_obj.text.lower() in ("to", "into", "onto", "on", "from", "with", "for", "against", "in", "at", "upon", "towards", "as", "about", "between", "over", "under", "through", "behind")
                ):
                    nxt_low = nxt_after_obj.text.lower()
                    if nxt_low == "as" and dobj_c.i + 2 < len(ctx.doc) and ctx.doc[dobj_c.i + 2].text.lower() == "to":
                        trail_prt_or_prep = " as to"
                    else:
                        _pobj_tail = ctx.pobj_phrase(nxt_after_obj, max_words=3) if dobj_c.pos_ in ("NOUN", "PROPN") else ""
                        trail_prt_or_prep = f" {nxt_low}{_pobj_tail}"
            _q_dobj = cls._abstract_quant_np(dobj_c)
            if _q_dobj and not partitive_of_tail:
                return f"... {left_aux}____ {_q_dobj}{trail_prt_or_prep}".strip()
            if not partitive_of_tail and not trail_prt_or_prep:
                _dobj_of = next(
                    (ch for ch in dobj_c.children if ch.dep_ == "prep" and ch.text.lower() == "of" and ch.i == dobj_c.i + 1),
                    None,
                )
                if _dobj_of is not None:
                    trail_prt_or_prep = f" of{ctx.pobj_phrase(_dobj_of, max_words=3)}"
            if ctx.is_forbidden(dobj_c.lemma_.lower()):
                return None
            if dobj_c.pos_ == "PRON" or dobj_c.ent_type_ == "PERSON":
                subj_prefix = ""
                if not left_aux:
                    subj_tok = next(
                        (c for c in ctx.t_tok.children if c.dep_ in ("nsubj", "nsubjpass") and c.i < ctx.t_tok.i),
                        None,
                    )
                    _skip_subj_for_vb = (
                        ctx.verb_form_tag in (None, "VB")
                        and subj_tok is not None
                        and subj_tok.tag_ in ("NN", "NNP", "VBG")
                    )
                    if (
                        subj_tok is not None
                        and not _skip_subj_for_vb
                        and subj_tok.pos_ == "NOUN"
                        and subj_tok.ent_type_ != "PERSON"
                        and not ctx.is_forbidden(subj_tok.lemma_.lower())
                        and subj_tok.lemma_.lower() not in {
                            "thing", "things", "way", "time", "fact", "case", "part", "point",
                            "person", "people", "one",
                        }
                    ):
                        det_c = next(
                            (
                                c for c in subj_tok.children
                                if c.dep_ in ("det", "poss") and c.i < subj_tok.i and not ctx.is_forbidden(c.lemma_.lower())
                            ),
                            None,
                        )
                        s_det = ctx.det_surface(det_c, head_tok=subj_tok) if det_c is not None else ""
                        s_str = f"{s_det} {subj_tok.text.lower()}".strip()
                        if s_str:
                            subj_prefix = f"{s_str} "
                _is_person_obj = (
                    dobj_c.text.lower() in ("him", "her", "me", "us", "them", "someone", "somebody", "anyone", "everyone")
                    or dobj_c.ent_type_ == "PERSON"
                )
                if (
                    ctx.patient_ontology_slot
                    and not partitive_of_tail
                    and (not _is_person_obj or "person" in ctx.patient_ontology_slot.lower())
                ):
                    return f"... {subj_prefix}{left_aux}____ {ctx.patient_ontology_slot}{trail_prt_or_prep}"
                anim = "[person/group]" if _is_person_obj else cls._resolve_object_animacy_from_example(ctx.ex_clean, ctx.ft_low, default_tag="[sb/sth]")
                if anim == "someone":
                    anim = "[person/group]"
                return f"... {subj_prefix}{left_aux}____ {anim}{trail_prt_or_prep}"
            if dobj_c.pos_ in ("NOUN", "PROPN"):
                # Collect determiners/quantifiers/numbers between `ctx.t_tok` and `dobj_c`
                raw_span = list(ctx.doc[ctx.t_tok.i + 1 : dobj_c.i + 1])
                poss_idx = next((idx for idx, t in enumerate(raw_span[:-1]) if t.dep_ == "poss" and t.pos_ in ("NOUN", "PROPN")), None)
                if poss_idx is not None:
                    poss_surf = ctx.det_surface(raw_span[poss_idx], head_tok=dobj_c)
                    after_poss = [
                        ctx.tok_surface(t)
                        for t in raw_span[poss_idx + 1 :]
                        if (t.is_alpha or t.like_num)
                        and not (t.dep_ == "case" and t.text in ("'s", "’s"))
                        and not ctx.is_forbidden(t.lemma_.lower())
                    ]
                    if after_poss:
                        span_toks = ([poss_surf] if poss_surf else []) + after_poss
                    else:
                        span_toks = [ctx.tok_surface(dobj_c)]
                else:
                    span_toks = []
                    for idx, t in enumerate(raw_span):
                        if not (t.is_alpha or t.like_num) or ctx.is_forbidden(t.lemma_.lower()):
                            continue
                        if (
                            idx < len(raw_span) - 1
                            and (t.dep_ == "poss" or t.tag_ == "PRP$")
                            and t.text.lower() in ("my", "your", "his", "her", "our", "their")
                        ):
                            span_toks.append("[someone's]")
                        else:
                            span_toks.append(ctx.tok_surface(t))

                # Enrich short verb frames or inanimate causal subjects with authentic subject noun/pronoun
                subj_prefix = ""
                if not left_aux:
                    subj_tok = next((c for c in ctx.t_tok.children if c.dep_ in ("nsubj", "nsubjpass") and c.i < ctx.t_tok.i), None)
                    _skip_subj_for_vb = (
                        ctx.verb_form_tag in (None, "VB")
                        and subj_tok is not None
                        and (subj_tok.tag_ in ("NN", "NNP", "VBG") or subj_tok.text.lower() in ("he", "she", "it"))
                    )
                    if (
                        subj_tok is not None
                        and not _skip_subj_for_vb
                        and subj_tok.pos_ != "PROPN"
                        and subj_tok.ent_type_ != "PERSON"
                        and not ctx.is_forbidden(subj_tok.lemma_.lower())
                    ):
                        is_short_obj_subj = not trail_prt_or_prep and len(span_toks) <= 2
                        is_causal_inanimate = False
                        if (
                            not is_short_obj_subj
                            and subj_tok.pos_ in ("NOUN", "PROPN", "ADJ")
                            and len(span_toks) <= 3
                            and subj_tok.lemma_.lower() not in {"thing", "things", "way", "time", "fact", "case", "part", "point"}
                        ):
                            wn_s = cls.get_wordnet()
                            s_syns = wn_s.synsets(subj_tok.lemma_.lower(), "n") if wn_s else []
                            if s_syns and s_syns[0].lexfile() in {
                                "noun.substance", "noun.phenomenon", "noun.process",
                                "noun.event", "noun.state", "noun.attribute", "noun.cognition",
                            }:
                                is_causal_inanimate = True
                        if is_short_obj_subj or is_causal_inanimate:
                            if subj_tok.pos_ in ("NOUN", "PROPN") or is_causal_inanimate:
                                s_det = next((ctx.det_surface(c, head_tok=subj_tok) for c in subj_tok.children if c.dep_ in ("det", "poss") and c.i < subj_tok.i and not ctx.is_forbidden(c.lemma_.lower())), "")
                                s_surf = subj_tok.text.lower() if (subj_tok.pos_ in ("NOUN", "ADJ")) else ctx.tok_surface(subj_tok)
                                s_str = f"{s_det} {s_surf}".strip()
                                subj_prefix = f"{s_str} "
                            elif is_short_obj_subj and subj_tok.text.lower() in ("they", "we", "he", "she"):
                                subj_prefix = f"{subj_tok.text.lower()} "

                if 1 <= len(span_toks) <= 4:
                    return f"... {subj_prefix}{left_aux}____ {' '.join(span_toks)}{partitive_of_tail}{trail_prt_or_prep}".strip()
                return f"... {subj_prefix}{left_aux}____ {ctx.tok_surface(dobj_c)}{partitive_of_tail}{trail_prt_or_prep}".strip()

        # 3d. Intransitive / Ergative Inchoative / Passive verb with subject (`the custom ____`, `the lake had ____ overnight`)
        is_tok_passive = any(c.dep_ in ("auxpass", "nsubjpass") for c in ctx.t_tok.children)
        subj_c = next(
            (c for c in ctx.t_tok.children if c.dep_ in ("nsubj", "nsubjpass") and c.i < ctx.t_tok.i),
            None,
        )
        if (
            subj_c is None
            and ctx.t_tok.dep_ == "amod"
            and ctx.t_tok.head.dep_ == "ROOT"
            and ctx.t_tok.head.pos_ in ("NOUN", "PROPN")
            and ctx.t_tok.i > ctx.t_tok.head.i
        ):
            subj_c = ctx.t_tok.head
        xcomp_bridge = ""
        if subj_c is None and ctx.t_tok.dep_ == "xcomp" and ctx.t_tok.head.pos_ in ("VERB", "AUX") and ctx.t_tok.head.i < ctx.t_tok.i:
            subj_c = next(
                (c for c in ctx.t_tok.head.children if c.dep_ in ("nsubj", "nsubjpass") and c.i < ctx.t_tok.head.i),
                None,
            )
            if subj_c is not None:
                bridge_toks = [t.text.lower() for t in ctx.doc[ctx.t_tok.head.i : ctx.t_tok.i] if (t.is_alpha or "'" in t.text) and not ctx.is_forbidden(t.lemma_.lower())]
                if 1 <= len(bridge_toks) <= 3:
                    xcomp_bridge = " ".join(bridge_toks) + " "
        _participle_aux_toks = frozenset({
            "has", "have", "had", "is", "are", "was", "were", "be", "been", "being",
            "'s", "'ve", "'re", "'m",
        })
        _modal_aux_toks = frozenset({
            "will", "would", "can", "could", "may", "might", "should", "must",
            "'ll", "'d", "shall",
        })
        _skip_subj_clause = False
        _mid_aux_override = None
        if subj_c is not None and not ctx.is_forbidden(subj_c.lemma_.lower()):
            mid_aux = left_aux
            aux_span: List[str] = []
            if (not mid_aux or mid_aux.strip().lower() in ("be", "been")) and not xcomp_bridge and subj_c.i + 1 < ctx.t_tok.i:
                aux_span = [
                    t.text.lower()
                    for t in ctx.doc[subj_c.i + 1 : ctx.t_tok.i]
                    if (t.pos_ in ("AUX", "PART") or t.dep_ in ("aux", "auxpass", "neg"))
                ]
                if aux_span:
                    mid_aux = "".join(
                        (tok_s if tok_s.startswith("'") or tok_s == "n't" else f" {tok_s}")
                        for tok_s in aux_span
                    ).strip() + " "
            _mid_toks_low = set(re.findall(r"'?[a-z]+", mid_aux.lower())) if mid_aux else set()
            if not xcomp_bridge and ctx.verb_form_tag in (None, "VB") and (_mid_toks_low & _participle_aux_toks):
                _modals_kept = [t for t in aux_span if t in _modal_aux_toks]
                if _modals_kept:
                    _mid_aux_override = " ".join(_modals_kept) + " "
                else:
                    _skip_subj_clause = True
            elif (
                not xcomp_bridge
                and ctx.verb_form_tag in ("VBD", "VBZ")
                and (_mid_toks_low & (_participle_aux_toks | _modal_aux_toks | {"to"}))
            ):
                _skip_subj_clause = True
            if _mid_aux_override is not None:
                mid_aux = _mid_aux_override
        if subj_c is not None and not ctx.is_forbidden(subj_c.lemma_.lower()) and not _skip_subj_clause:
            post_adv = ""
            if ctx.t_tok.i + 1 < len(ctx.doc):
                nxt_t = ctx.doc[ctx.t_tok.i + 1]
                if (
                    nxt_t.dep_ in ("prt", "advmod")
                    and nxt_t.is_alpha
                    and nxt_t.text.lower() not in cls._INCIDENTAL_VERB_ADVS
                    and not ctx.is_forbidden(nxt_t.lemma_.lower())
                ):
                    post_adv = f" {nxt_t.text.lower()}"
            # Deep Passive Projection: if the verb in the example is passive (`subj_c` is Patient / 受动者)
            # but the quiz options are in active base form (`ctx.verb_form_tag == "VB"`), never place the Patient
            # before a base-form verb (which would invert 受动者 into 施动者); project Patient into the object slot.
            if is_tok_passive and ctx.verb_form_tag not in ("VBD", "VBZ", "VBG", "VBN"):
                if ctx.patient_ontology_slot:
                    return f"... {left_aux}____ {ctx.patient_ontology_slot}{post_adv}"
                if subj_c.pos_ in ("NOUN", "PROPN"):
                    s_det = next((c.text.lower() for c in subj_c.children if c.dep_ in ("det", "poss") and c.i < subj_c.i), "")
                    if not s_det and subj_c.tag_ == "NN":
                        s_det = "the"
                    s_prefix = f"{s_det} {subj_c.text.lower()}".strip()
                    return f"... {left_aux}____ {s_prefix}{post_adv}"
            # Active Transitive Relative-Clause Guard: if `ctx.anchor_type == "object"` in active voice
            # (meaning the direct object was fronted in a relative/wh clause and `subj_c` is the active Agent / 施动者),
            # do not slice a dangling `... [Agent] ____` frame without its object.
            elif not is_tok_passive and ctx.anchor_type == "object":
                if ctx.patient_ontology_slot:
                    return f"... {left_aux}____ {ctx.patient_ontology_slot}{post_adv}"
                if (
                    ctx.t_tok.dep_ == "relcl"
                    and ctx.t_tok.head.pos_ in ("NOUN", "PROPN")
                    and not ctx.is_forbidden(ctx.t_tok.head.lemma_.lower())
                ):
                    rel_det = "the " if ctx.t_tok.head.tag_ == "NN" else ""
                    return f"... {left_aux}____ {rel_det}{ctx.t_tok.head.text.lower()}{post_adv}"
                if ctx.anchor and not ctx.is_forbidden(str(ctx.anchor).lower()):
                    return f"... {left_aux}____ the {str(ctx.anchor).lower()}{post_adv}"
            else:
                if is_tok_passive and ctx.verb_form_tag == "VBN" and ctx.patient_ontology_slot:
                    _raw_p_aux = xcomp_bridge or mid_aux or "was/were "
                    _raw_p_aux = re.sub(r"\b(?:was|were)\b", "was/were", _raw_p_aux)
                    _raw_p_aux = re.sub(r"\b(?:is|are)\b", "is/are", _raw_p_aux)
                    _raw_p_aux = re.sub(r"\b(?:has|have)\b", "has/have", _raw_p_aux)
                    return f"... {ctx.patient_ontology_slot} {_raw_p_aux}____{post_adv}"
                if subj_c.pos_ == "PRON":
                    _aux_raw = xcomp_bridge or mid_aux or ""
                    _aux_exp = re.sub(r"(?i)'ll\b", "will", _aux_raw)
                    _aux_exp = re.sub(r"(?i)'ve\b", "have", _aux_exp)
                    _aux_exp = re.sub(r"(?i)'d\b", "would", _aux_exp)
                    _aux_exp = re.sub(r"(?i)'m\b", "am", _aux_exp)
                    _aux_exp = re.sub(r"(?i)'re\b", "are", _aux_exp)
                    _aux_exp = re.sub(r"(?i)'s\b", "is", _aux_exp)
                    if ctx.patient_ontology_slot and is_tok_passive:
                        _aux_norm = _aux_exp or "was/were "
                        _aux_norm = re.sub(r"\b(?:was|were)\b", "was/were", _aux_norm)
                        _aux_norm = re.sub(r"\b(?:is|are)\b", "is/are", _aux_norm)
                        _aux_norm = re.sub(r"\b(?:has|have)\b", "has/have", _aux_norm)
                        return f"... {ctx.patient_ontology_slot} {_aux_norm}____{post_adv}".replace("  ", " ")
                    if ctx.patient_ontology_slot and subj_c.text.lower() in ("it", "they", "this", "that"):
                        return f"... {ctx.patient_ontology_slot} {_aux_exp}____{post_adv}".replace("  ", " ")
                    _pron_val = cls._extract_verb_gramexa_valency(ctx.locked_sense, ctx.bw_low)
                    if not _aux_exp:
                        for _bp in _pron_val["bound_preps"]:
                            if not ctx.is_forbidden(_bp):
                                return f"... {subj_c.text.lower()} ____ {_bp}"
                        if _pron_val["takes_to_inf"]:
                            return f"... {subj_c.text.lower()} ____ to [verb]"
                        if _pron_val["takes_gerund"]:
                            return f"... {subj_c.text.lower()} ____ [doing something]"
                    if _aux_exp.strip().lower() in ("will", "would", "can", "could", "may", "might", "must", "should"):
                        for _bp in _pron_val["bound_preps"]:
                            if not ctx.is_forbidden(_bp):
                                return f"... {_aux_exp.strip()} ____ {_bp}"
                        return f"... {_aux_exp.strip()} ____"
                    return f"... {subj_c.text.lower()} {_aux_exp}____"
                s_det = next((c.text.lower() for c in subj_c.children if c.dep_ in ("det", "poss") and c.i < subj_c.i), "")
                s_prefix = f"{s_det} {ctx.tok_surface(subj_c)}".strip()
                return f"... {s_prefix} {xcomp_bridge or mid_aux}____{post_adv}"

        v_val = cls._extract_verb_gramexa_valency(ctx.locked_sense, ctx.bw_low)

        def _apply_gramexa_valency_tail(prefix_aux: str) -> Optional[str]:
            for bp in v_val["bound_preps"]:
                if not ctx.is_forbidden(bp):
                    return f"... {prefix_aux}____ {bp}"
            if v_val["takes_to_inf"] and prefix_aux.strip().lower() != "to":
                return f"... {prefix_aux}____ to [verb]"
            if v_val["takes_gerund"]:
                return f"... {prefix_aux}____ [doing something]"
            return None

        if left_aux:
            _val_up = _apply_gramexa_valency_tail(left_aux)
            if _val_up:
                return _val_up
            return f"... {left_aux}____"

        if prep_c is not None:
            return f"... {left_aux}____ {prep_c.text.lower()}"
        if (
            ctx.t_tok.i + 1 < len(ctx.doc)
            and ctx.doc[ctx.t_tok.i + 1].head == ctx.t_tok
            and ctx.doc[ctx.t_tok.i + 1].dep_ in ("prt", "prep", "advmod")
            and ctx.doc[ctx.t_tok.i + 1].is_alpha
            and ctx.doc[ctx.t_tok.i + 1].pos_ in ("ADP", "PART", "ADV")
            and ctx.doc[ctx.t_tok.i + 1].text.lower() not in cls._INCIDENTAL_VERB_ADVS
            and not ctx.is_forbidden(ctx.doc[ctx.t_tok.i + 1].lemma_.lower())
        ):
            return f"... {left_aux}____ {ctx.doc[ctx.t_tok.i + 1].text.lower()}"
        if ctx.anchor and ctx.anchor_type == "prep" and not ctx.is_forbidden(str(ctx.anchor).lower()):
            return f"... {left_aux}____ {str(ctx.anchor).lower()}"
        _val_bare = _apply_gramexa_valency_tail(left_aux)
        if _val_bare:
            return _val_bare
        if (
            ctx.t_tok.i > 0
            and not (ctx.t_tok.i >= 2 and ctx.doc[ctx.t_tok.i - 2].text in ("-", "–"))
            and ctx.doc[ctx.t_tok.i - 1].head == ctx.t_tok
            and ctx.doc[ctx.t_tok.i - 1].dep_ in ("aux", "auxpass", "advmod")
            and ctx.doc[ctx.t_tok.i - 1].is_alpha
            and ctx.doc[ctx.t_tok.i - 1].pos_ in ("AUX", "ADV", "PART")
            and not ctx.is_forbidden(ctx.doc[ctx.t_tok.i - 1].lemma_.lower())
        ):
            return f"... {ctx.doc[ctx.t_tok.i - 1].text.lower()} ____"
        if (
            ctx.t_tok.dep_ == "amod"
            and ctx.t_tok.head.pos_ in ("NOUN", "PROPN")
            and ctx.t_tok.head.i > ctx.t_tok.i
            and not ctx.has_intervening_blocker(ctx.t_tok, ctx.t_tok.head)
            and not ctx.is_forbidden(ctx.t_tok.head.lemma_.lower())
        ):
            _amod_det = next(
                (
                    c for c in ctx.t_tok.head.children
                    if c.dep_ in ("det", "poss") and c.i < ctx.t_tok.i
                ),
                None,
            )
            _amod_left = _amod_det.i if _amod_det is not None else ctx.t_start_i
            _amod_span = ctx.render_contiguous_span(
                _amod_left, ctx.t_tok.head.i + 1, det_tok=_amod_det
            )
            if _amod_span:
                return _amod_span
        if left_aux:
            if ctx.patient_ontology_slot:
                return f"... {left_aux}____ {ctx.patient_ontology_slot}"
            return f"... {left_aux}____".strip()
        return f"... ____ {ctx.patient_ontology_slot}" if ctx.patient_ontology_slot else None

    @classmethod
    def _slice_noun_slot(cls, ctx: _SlotSlicingContext) -> Optional[str]:
        _PRE_NOM_PREPS = {
            "on", "in", "at", "by", "under", "for", "with", "without",
            "from", "into", "over", "out", "off",
        }
        left_prep_tok = None
        for _tk in ctx.doc[ctx.t_start_i : ctx.t_end_i]:
            if _tk.dep_ == "pobj" and _tk.head and _tk.head.dep_ in ("prep", "agent") and _tk.head.i < ctx.t_start_i:
                left_prep_tok = _tk.head
                break
        if left_prep_tok is None and ctx.t_start_i > 0:
            _prev_p = ctx.doc[ctx.t_start_i - 1]
            if (_prev_p.pos_ == "ADP" or _prev_p.dep_ == "prep") and _prev_p.text.lower() in _PRE_NOM_PREPS:
                left_prep_tok = _prev_p

        det_tok = next(
            (c for c in ctx.t_tok.children if c.dep_ in ("det", "poss") and c.i < ctx.t_tok.i),
            None,
        )
        _QUANTIFIER_NON_AMOD = {
            "most", "many", "much", "more", "less", "few", "fewer",
            "several", "some", "any", "all", "both", "each", "every",
            "other", "another", "such",
        }
        _premod_intervals = []
        for c in ctx.t_tok.children:
            if c.dep_ not in ("amod", "compound") or c.i >= ctx.t_start_i:
                continue
            lo = c.left_edge.i
            hi = min(c.right_edge.i, ctx.t_start_i - 1)
            if det_tok is not None and lo <= det_tok.i:
                lo = det_tok.i + 1
            if lo > hi:
                continue
            if lo == hi and ctx.doc[lo].text.lower() in _QUANTIFIER_NON_AMOD:
                continue
            span_toks = ctx.doc[lo : hi + 1]
            if any(
                ctx.is_forbidden(t.lemma_.lower())
                or (t.pos_ == "PROPN" and t.text[:1].isupper())
                or (t.is_punct and t.text not in ("-", "–"))
                or t.dep_ in ("det", "poss")
                for t in span_toks
            ):
                continue
            _premod_intervals.append((lo, hi))
        _premod_intervals.sort(key=lambda iv: iv[1], reverse=True)
        _kept_intervals = []
        _cursor = ctx.t_start_i
        _token_budget = 0
        _MAX_PREMOD_TOKENS = 4
        for lo, hi in _premod_intervals:
            if hi != _cursor - 1:
                continue
            _n_words = sum(1 for t in ctx.doc[lo : hi + 1] if not t.is_punct)
            if _kept_intervals and _token_budget + _n_words > _MAX_PREMOD_TOKENS:
                break
            _kept_intervals.insert(0, (lo, hi))
            _token_budget += _n_words
            _cursor = lo

        amod_tok = None
        amod_txt = ""
        amod_first_i = ctx.t_start_i
        if _kept_intervals:
            amod_first_i = _kept_intervals[0][0]
            amod_tok = ctx.doc[amod_first_i]
            amod_txt = "".join(
                (t.text if (t.ent_type_ == "NORP" and t.text[:1].isupper()) else t.text.lower()) + t.whitespace_
                for t in ctx.doc[amod_first_i : ctx.t_start_i]
            ).strip()
        elif (
            ctx.t_tok.i > 0
            and ctx.doc[ctx.t_tok.i - 1].pos_ == "ADJ"
            and ctx.doc[ctx.t_tok.i - 1].is_alpha
            and ctx.doc[ctx.t_tok.i - 1].text.lower() not in _QUANTIFIER_NON_AMOD
            and not ctx.is_forbidden(ctx.doc[ctx.t_tok.i - 1].lemma_.lower())
        ):
            amod_tok = ctx.doc[ctx.t_tok.i - 1]
            amod_first_i = amod_tok.i
            amod_txt = amod_tok.text.lower()
        if det_tok is None:
            prev_det_i = (amod_first_i - 1) if amod_tok is not None else (ctx.t_tok.i - 1)
            if prev_det_i >= 0 and ctx.doc[prev_det_i].text.lower() in ("a", "an", "the", "each", "every", "his", "her", "their", "its", "our", "my", "your", "no"):
                det_tok = ctx.doc[prev_det_i]
        if left_prep_tok is None and amod_tok is not None and amod_first_i > 0:
            _pre_amod_p = ctx.doc[amod_first_i - 1]
            if (
                (_pre_amod_p.pos_ == "ADP" or _pre_amod_p.dep_ == "prep")
                and _pre_amod_p.text.lower() in _PRE_NOM_PREPS
                and ctx.t_tok.dep_ == "pobj"
                and ctx.t_tok.head == _pre_amod_p
            ):
                left_prep_tok = _pre_amod_p
        if ctx.is_plural_noun or ctx.is_pure_uncountable_target:
            default_noun_det = ""
        elif ctx.is_target_strictly_countable or ctx.has_uncountable_contrast_foil:
            default_noun_det = "a(n)" if ctx.has_mixed_vc_initials else "a"
        else:
            default_noun_det = ""
        det_str = ctx.normalize_det(
            det_tok.text if det_tok else default_noun_det,
            det_tok_obj=det_tok,
        )
        det_for_amod = ""
        if amod_txt:
            if det_tok is not None:
                raw_d = det_tok.text.strip().lower()
                if raw_d.endswith("'s") or raw_d.endswith("’s") or (det_tok.dep_ == "poss" and det_tok.pos_ in ("NOUN", "PROPN", "ADJ")):
                    det_for_amod = ctx.det_surface(det_tok, head_tok=ctx.t_tok)
                elif raw_d in ("a", "an"):
                    if ctx.is_pure_uncountable_target or ctx.is_plural_noun:
                        det_for_amod = ""
                    else:
                        det_for_amod = "an" if amod_txt[0].lower() in "aeiou" else "a"
                else:
                    det_for_amod = ctx.normalize_det(raw_d, det_tok_obj=det_tok)
            elif amod_txt.lower() in ("more", "less", "much", "enough", "greater", "further", "little", "fewer"):
                det_for_amod = ""
            elif not ctx.is_pure_uncountable_target and not ctx.is_plural_noun:
                det_for_amod = ("an" if amod_txt[0].lower() in "aeiou" else "a") if (ctx.is_target_strictly_countable or ctx.has_uncountable_contrast_foil) else ""
        prep_after = next(
            (c for c in ctx.t_tok.children if c.dep_ == "prep" and c.i == ctx.t_tok.i + 1 and c.text.lower() in ("of", "for", "in", "to", "on", "with", "over", "between", "from", "into", "against", "towards", "about", "behind", "throughout", "under", "like")),
            None,
        )

        def _prep_after_tail(p_tok) -> str:
            if p_tok is None:
                return ""
            pobj_txt = ctx.pobj_phrase(p_tok)
            if (
                not pobj_txt
                and p_tok.text.lower() in ("in", "at", "on")
                and any(
                    c.dep_ == "pobj"
                    and (
                        c.pos_ in ("PROPN", "NUM")
                        or c.like_num
                        or c.ent_type_ in ("GPE", "PERSON", "ORG", "NORP", "LOC", "DATE", "TIME")
                    )
                    for c in p_tok.children
                )
            ):
                return ""
            return f" {p_tok.text.lower()}{pobj_txt}"

        prep_tail = _prep_after_tail(prep_after)
        if prep_after is None and ctx.t_tok.i + 1 < len(ctx.doc) and ctx.doc[ctx.t_tok.i + 1].pos_ == "ADP" and ctx.doc[ctx.t_tok.i + 1].text.lower() in ("of", "for", "in", "to", "on", "with", "over", "between", "from", "into", "against", "towards", "about", "behind", "throughout", "under", "like"):
            prep_after = ctx.doc[ctx.t_tok.i + 1]

        # 4.0 Noun + infinitive complement (`a ____ to [verb]`, `several ____ to detect`, or support verb + noun + infinitive `made a ____ to visit`)
        if (
            ctx.t_tok.i + 2 < len(ctx.doc)
            and ctx.doc[ctx.t_tok.i + 1].text.lower() == "to"
            and (ctx.doc[ctx.t_tok.i + 1].tag_ == "TO" or ctx.doc[ctx.t_tok.i + 2].pos_ in ("VERB", "AUX"))
        ):
            d_shell = det_str or (
                ""
                if (ctx.is_pure_uncountable_target or ctx.is_plural_noun)
                else ("a(n)" if ctx.has_mixed_vc_initials else "a")
            )
            v_inf_tok = ctx.doc[ctx.t_tok.i + 2]
            v_inf_lem = v_inf_tok.lemma_.lower()
            inf_tail = f"to {v_inf_tok.text.lower()}" if (ctx.anchor_type != "shell_to_do" and v_inf_lem not in cls._DELEXICAL_VERBS and not ctx.is_forbidden(v_inf_lem)) else "to [verb]"

            # If the target noun is simultaneously the direct object of a support/lexical verb ('made a promise to visit', 'take steps to reduce', 'make an effort to improve')
            # preserve the governing support verb to lock the collocational trajectory!
            _SUPPORT_VERBS_NOUN = {
                "make", "take", "give", "pay", "hold", "lose", "gain", "keep",
                "put", "set", "bear", "lay", "draw", "reach", "strike", "pose", "stand", "fulfill", "fulfil", "break",
            }
            if ctx.t_tok.dep_ in ("dobj", "obj") and ctx.t_tok.head and ctx.t_tok.head.pos_ == "VERB":
                v_head = ctx.t_tok.head
                v_lem = v_head.lemma_.lower()
                if (
                    v_lem not in cls._DELEXICAL_VERBS
                    or v_lem in _SUPPORT_VERBS_NOUN
                ) and not ctx.is_forbidden(v_lem):
                    prt_tok = next((c.text.lower() for c in v_head.children if c.dep_ == "prt" and c.i < ctx.t_tok.i), "")
                    v_surface = v_head.text.lower() if v_head.tag_ in ("VBD", "VBN", "VB", "VBP") else v_lem
                    v_phrase = f"{v_surface} {prt_tok}".strip()
                    np_mid = f"{d_shell} " if d_shell else ""
                    return f"... {v_phrase} {np_mid}____ {inf_tail}"

            if left_prep_tok is not None:
                _p_inf = left_prep_tok.text.lower()
                _d_inf = ctx.normalize_det(det_tok.text, det_tok_obj=det_tok) if det_tok is not None else ""
                return f"... {_p_inf} {_d_inf + ' ' if _d_inf else ''}____ {inf_tail}"

            if d_shell:
                return f"... {d_shell} ____ {inf_tail}"
            return None

        # 4.0b Object-complement noun (`found [something] a(n) ____`, `consider [someone] a ____`)
        if ctx.t_tok.dep_ in ("oprd", "appos") and ctx.t_tok.head:
            _oc_v_head = None
            _oc_obj_tok = None
            if ctx.t_tok.head.pos_ == "VERB" and ctx.t_tok.head.i < ctx.t_tok.i:
                _oc_v_head = ctx.t_tok.head
                _oc_obj_tok = next((c for c in _oc_v_head.children if c.dep_ in ("dobj", "obj") and _oc_v_head.i < c.i < ctx.t_tok.i), None)
            elif ctx.t_tok.head.dep_ in ("dobj", "obj") and ctx.t_tok.head.head and ctx.t_tok.head.head.pos_ == "VERB" and ctx.t_tok.head.head.i < ctx.t_tok.i:
                _oc_obj_tok = ctx.t_tok.head
                _oc_v_head = ctx.t_tok.head.head
            if _oc_v_head is not None and _oc_obj_tok is not None:
                v_lem = _oc_v_head.lemma_.lower()
                if not ctx.is_forbidden(v_lem):
                    prt_tok = next((c.text.lower() for c in _oc_v_head.children if c.dep_ == "prt" and c.i < ctx.t_tok.i), "")
                    v_surface = _oc_v_head.text.lower() if _oc_v_head.tag_ in ("VBD", "VBN", "VB", "VBP") else v_lem
                    v_phrase = f"{v_surface} {prt_tok}".strip()
                    is_human_obj = (
                        _oc_obj_tok.text.lower() in ("someone", "somebody", "sb", "her", "him", "them", "us", "me")
                        or _oc_obj_tok.ent_type_ == "PERSON"
                        or _oc_obj_tok.lemma_.lower() in {
                            "person", "people", "man", "men", "woman", "women", "child", "children",
                            "student", "teacher", "worker", "employee", "colleague", "friend",
                        }
                    )
                    obj_slot = "[someone]" if is_human_obj else "[something]"
                    if amod_txt:
                        np_mid_str = f"{det_for_amod} {amod_txt}".strip()
                        np_mid = f"{np_mid_str} " if np_mid_str else ""
                    else:
                        np_mid = f"{det_str} " if det_str else ""
                    if prep_after is not None:
                        return f"... {v_phrase} {obj_slot} {np_mid}____ {prep_after.text.lower()}{ctx.pobj_phrase(prep_after)}"
                    return f"... {v_phrase} {obj_slot} {np_mid}____"

        # 4a. Direct object of a lexical or support verb (`take out a ____`, `make a large ____ to`, `take a ten-minute ____`)
        _SUPPORT_VERBS_NOUN = {
            "make", "take", "give", "pay", "hold", "lose", "gain", "keep",
            "put", "set", "bear", "lay", "draw", "reach", "strike", "pose", "stand",
        }
        if ctx.t_tok.dep_ in ("dobj", "obj") and ctx.t_tok.head and ctx.t_tok.head.pos_ == "VERB":
            v_head = ctx.t_tok.head
            v_lem = v_head.lemma_.lower()
            if (
                v_lem not in cls._DELEXICAL_VERBS
                or v_lem in _SUPPORT_VERBS_NOUN
                or (v_lem in ("have", "get") and (amod_txt or prep_after is not None))
            ) and not ctx.is_forbidden(v_lem) and not ctx.has_intervening_blocker(v_head, ctx.t_tok):
                prt_tok = next((c.text.lower() for c in v_head.children if c.dep_ == "prt" and c.i < ctx.t_tok.i), "")
                v_surface = v_head.text.lower() if v_head.tag_ in ("VBD", "VBN", "VB", "VBP") else v_lem
                v_phrase = f"{v_surface} {prt_tok}".strip()
                if amod_txt:
                    np_mid_str = f"{det_for_amod} {amod_txt}".strip()
                    np_mid = f"{np_mid_str} " if np_mid_str else ""
                else:
                    np_mid = f"{det_str} " if det_str else ""
                if prep_tail:
                    return f"... {v_phrase} {np_mid}____{prep_tail}"
                return f"... {v_phrase} {np_mid}____"

        # 4a2. Predicate nominal / copular complement (`is a ____`, `was a ____`, `became a ____`)
        if ctx.t_tok.dep_ in ("attr", "oprd") and ctx.t_tok.head and ctx.t_tok.head.pos_ in ("VERB", "AUX"):
            v_head = ctx.t_tok.head
            cop_txt = v_head.text.lower() if v_head.tag_ in ("VBD", "VBZ", "VBP", "VBN", "VB") else v_head.lemma_.lower()
            cop_txt = cls._COP_CONTRACTION_MAP.get(cop_txt, cop_txt)
            if ctx.is_plural_noun and cop_txt in ("am", "is", "was"):
                cop_txt = "were" if cop_txt == "was" else "are"
            _skip_cop = cop_txt == "am" or (
                v_head.lemma_.lower() == "be"
                and bool(amod_txt)
                and any(c.dep_ == "neg" for c in v_head.children)
            )
            if not _skip_cop:
                subj_tok = next((c for c in v_head.children if c.dep_ in ("nsubj", "nsubjpass", "expl") and c.i < ctx.t_tok.i), None)
                s_str = ""
                if subj_tok is not None and not (ctx.is_plural_noun and subj_tok.tag_ in ("NN", "NNP", "PRP")):
                    if subj_tok.dep_ == "expl":
                        s_str = "there "
                    elif subj_tok.pos_ == "NOUN" and not ctx.is_forbidden(subj_tok.lemma_.lower()):
                        has_compound_mod = any(
                            c.dep_ in ("compound", "amod") or c.text == "-"
                            for c in subj_tok.children
                        )
                        adj_hyphen = (
                            (subj_tok.i > 0 and ctx.doc[subj_tok.i - 1].text == "-")
                            or (subj_tok.i + 1 < len(ctx.doc) and ctx.doc[subj_tok.i + 1].text == "-")
                        )
                        num_clash = subj_tok.tag_ in ("NNS", "NNPS") and cop_txt in ("is", "was")
                        if not has_compound_mod and not adj_hyphen and not num_clash:
                            s_det = next((ctx.det_surface(c, head_tok=subj_tok) for c in subj_tok.children if c.dep_ in ("det", "poss") and c.i < subj_tok.i), "")
                            s_str = f"{s_det} {ctx.tok_surface(subj_tok)} ".strip() + " "
                if amod_txt:
                    np_mid_str = f"{det_for_amod} {amod_txt}".strip()
                    np_mid = f"{np_mid_str} " if np_mid_str else ""
                else:
                    np_mid = f"{det_str} " if det_str else ""
                if prep_tail:
                    _s_keep = s_str if s_str.strip().lower() == "there" else ""
                    return f"... {_s_keep}{cop_txt} {np_mid}____{prep_tail}"
                return f"... {s_str}{cop_txt} {np_mid}____".strip()

        # 4b. Pre-nominal adjective modifier + noun (+ optional prep) (`a personal ____ for`, `an economic ____`)
        if amod_tok is not None and amod_txt:
            np_mid = f"{det_for_amod} {amod_txt}".strip()
            if left_prep_tok is not None:
                _keep_prep_tail_after_amod = bool(
                    ctx.anchor_type == "prep"
                    and prep_after is not None
                    and prep_after.text.lower() == str(ctx.anchor or "").strip().lower()
                    and len(prep_tail.split()) < 3
                )
            else:
                _keep_prep_tail_after_amod = bool(
                    prep_tail
                    and not (ctx.anchor_type != "prep" and len(prep_tail.split()) >= 3)
                )
            _eff_prep_tail = prep_tail if _keep_prep_tail_after_amod else ""
            if left_prep_tok is not None:
                _lp = left_prep_tok.text.lower()
                if _eff_prep_tail:
                    return f"... {_lp} {np_mid} ____{_eff_prep_tail}"
                return f"... {_lp} {np_mid} ____"
            if _eff_prep_tail:
                return f"... {np_mid} ____{_eff_prep_tail}"
            # If target noun is direct object of a verb, preserve governing verb (e.g. 'replaces plastic ____', 'boost retail ____')
            if ctx.t_tok.dep_ in ("dobj", "obj") and ctx.t_tok.head and ctx.t_tok.head.pos_ == "VERB" and ctx.t_tok.head.i < ctx.t_tok.i:
                v_head = ctx.t_tok.head
                if (
                    v_head.lemma_.lower() not in cls._DELEXICAL_VERBS
                    and not ctx.is_forbidden(v_head.lemma_.lower())
                    and not ctx.has_intervening_blocker(v_head, ctx.t_tok)
                ):
                    v_str = v_head.text.lower()
                    return f"... {v_str} {np_mid} ____".strip()
            return f"... {np_mid} ____"

        # 4b2. Compound noun pre-modifier / adjunct (`____ sales`, `the ____ industry`, `____ demand for`)
        if ctx.t_tok.dep_ in ("compound", "amod") and ctx.t_tok.head and ctx.t_tok.head.pos_ in ("NOUN", "PROPN") and ctx.t_tok.head.i > ctx.t_tok.i:
            head_n = ctx.t_tok.head
            # Inherit determiner from head noun if it occurs before target token
            head_det = next((c for c in head_n.children if c.dep_ in ("det", "poss") and c.i < ctx.t_tok.i), None)
            if head_det is None and det_tok is not None and det_tok.i < ctx.t_tok.i:
                head_det = det_tok
            
            det_prefix = ""
            if head_det is not None:
                d_norm = ctx.normalize_det(head_det.text, det_tok_obj=head_det)
                if d_norm:
                    det_prefix = f"{d_norm} "

            head_prep = next((c for c in head_n.children if c.dep_ == "prep" and c.i == head_n.i + 1 and c.text.lower() in ("for", "of", "in", "to", "on", "with", "against")), None)
            mid_comp = [ctx.tok_surface(c) for c in head_n.children if c.dep_ in ("compound", "amod") and ctx.t_tok.i < c.i < head_n.i]
            mid_str = f"{' '.join(mid_comp)} " if mid_comp else ""
            head_tail = f"{mid_str}{ctx.tok_surface(head_n)} {head_prep.text.lower()}" if head_prep is not None else f"{mid_str}{ctx.tok_surface(head_n)}"
            return f"... {det_prefix}____ {head_tail}".strip()

        # 4c. Noun + bound preposition (`well in advance of the meeting`, `in advance of`, `the ____ of the copyright laws`, `a ____ of doctors`)
        if prep_tail:
            p_left = ctx.t_tok.head if (ctx.t_tok.dep_ == "pobj" and ctx.t_tok.head and ctx.t_tok.head.pos_ in ("ADP", "SCONJ") and ctx.t_tok.head.i < ctx.t_tok.i) else None
            if p_left is not None and not ctx.is_forbidden(p_left.lemma_.lower()):
                adv_left = next((c.text.lower() for c in p_left.children if c.dep_ == "advmod" and c.i < p_left.i), "")
                if not adv_left and p_left.i > 0 and ctx.doc[p_left.i - 1].text.lower() in ("well", "far", "way", "right", "just", "long"):
                    adv_left = ctx.doc[p_left.i - 1].text.lower()
                p_str = f"{adv_left} {p_left.text.lower()}".strip()
                if det_tok is not None:
                    d_real = ctx.normalize_det(det_tok.text, det_tok_obj=det_tok)
                    p_str = f"{p_str} {d_real}"
                p_gov = p_left.head if (p_left.head and p_left.head.pos_ in ("VERB", "AUX") and p_left.head.i < p_left.i and not ctx.is_forbidden(p_left.head.lemma_.lower())) else None
                if (
                    p_gov is not None
                    and not ctx.has_intervening_blocker(p_gov, p_left)
                    and all(
                        t.dep_ == "advmod" and t.head == p_left and t.text.lower() == adv_left
                        for t in ctx.doc[p_gov.i + 1 : p_left.i]
                    )
                ):
                    gov_txt = p_gov.text.lower()
                    p_str = f"{gov_txt} {p_str}"
                return f"... {p_str} ____{prep_tail}"
            d_pref = det_str or (default_noun_det if not ctx.is_pure_uncountable_target else "")
            return f"... {d_pref + ' ' if d_pref else ''}____{prep_tail}"

        # 4d. Subject of a lexical verb (`the ____ unfolds`, `____ will soon be paying higher airfares`)
        if ctx.t_tok.dep_ in ("nsubj", "nsubjpass") and ctx.t_tok.head and ctx.t_tok.head.pos_ in ("VERB", "AUX") and ctx.t_tok.head.i > ctx.t_tok.i:
            v_head = ctx.t_tok.head
            is_plural = ctx.is_plural_noun or ctx.t_tok.tag_ in ("NNS", "NNPS")
            if det_tok is not None:
                d_pref = ctx.normalize_det(det_tok.text, det_tok_obj=det_tok)
            elif is_plural or ctx.is_pure_uncountable_target:
                d_pref = ""
            else:
                d_pref = det_str or ""
            if v_head.pos_ == "AUX" or v_head.lemma_.lower() in ("be", "have", "do"):
                # Sentence-initial existential/cataphoric 'The <noun> is that ...': preserve full clause-opener frame
                # without leading '...' so the LLM never embeds it mid-clause (e.g. 'in the ____ is').
                if (
                    (det_tok is not None and det_tok.i == 0 or ctx.t_tok.i == 0)
                    and v_head.lemma_.lower() == "be"
                    and v_head.i + 1 < len(ctx.doc)
                    and ctx.doc[v_head.i + 1].text.lower() == "that"
                ):
                    if det_str:
                        return f"{det_str.capitalize()} ____ {v_head.text.lower()} that ..."
                    if ctx.is_plural_noun or ctx.is_pure_uncountable_target:
                        return f"____ {v_head.text.lower()} that ..."
                    return f"The ____ {v_head.text.lower()} that ..."
                if v_head.lemma_.lower() == "be":
                    _be_comp = next(
                        (
                            c for c in v_head.children
                            if c.dep_ in ("acomp", "attr")
                            and c.i > v_head.i
                            and c.is_alpha
                            and c.pos_ in ("ADJ", "NOUN")
                            and c.lemma_.lower() not in {
                                "one", "ones", "something", "someone", "somebody",
                                "thing", "things", "part", "kind", "sort", "way",
                            }
                            and not ctx.is_forbidden(c.lemma_.lower())
                        ),
                        None,
                    )
                    if _be_comp is not None and not ctx.has_intervening_blocker(v_head, _be_comp, allow_neg=True):
                        _span_left = (
                            det_tok.i
                            if det_tok is not None and not ctx.has_intervening_blocker(det_tok, ctx.t_tok)
                            else ctx.t_start_i
                        )
                        _span_4d = ctx.render_contiguous_span(
                            _span_left, _be_comp.i + 1, det_tok=det_tok
                        )
                        if _span_4d:
                            return _span_4d
                        if not any(c.dep_ == "neg" for c in v_head.children):
                            return f"... {d_pref + ' ' if d_pref else ''}____ {v_head.text.lower()} {_be_comp.text.lower()}"
            elif v_head.lemma_.lower() not in cls._DELEXICAL_VERBS and not ctx.is_forbidden(v_head.lemma_.lower()):
                # Collect auxiliary / modal / adverb chain between subject and verb
                aux_mid = ""
                if (
                    ctx.t_tok.i + 1 < v_head.i
                    and not ctx.has_intervening_blocker(ctx.t_tok, v_head, allow_neg=True)
                ):
                    mid_span = ctx.doc[ctx.t_tok.i + 1 : v_head.i]
                    if all(
                        t.pos_ in ("AUX", "PART", "ADV")
                        or t.dep_ in ("aux", "auxpass", "neg", "advmod")
                        for t in mid_span
                    ):
                        aux_mid = " ".join(t.text.lower() for t in mid_span) + " "

                _sv_clash = (
                    not aux_mid
                    and (
                        (not ctx.is_plural_noun and v_head.tag_ in ("VBP", "VB"))
                        or (ctx.is_plural_noun and v_head.tag_ == "VBZ")
                    )
                )
                if not _sv_clash:
                    # Check for direct object / complement of v_head to avoid bleached frames like "... ____ paying"
                    tail_comp = ""
                    dobj = next((c for c in v_head.children if c.dep_ in ("dobj", "obj") and c.i > v_head.i), None)
                    if dobj is not None and dobj.is_alpha and not ctx.is_forbidden(dobj.lemma_.lower()):
                        obj_mods = [
                            ctx.tok_surface(c)
                            for c in dobj.children
                            if c.dep_ in ("det", "amod", "compound") and v_head.i < c.i < dobj.i
                        ]
                        obj_phrase = f"{' '.join(obj_mods)} {ctx.tok_surface(dobj)}".strip()
                        tail_comp = f" {obj_phrase}"
                    elif prep_after_v := next((c for c in v_head.children if c.dep_ == "prep" and c.i == v_head.i + 1 and c.text.lower() in ("for", "to", "on", "in", "with", "from", "about", "against")), None):
                        tail_comp = f" {prep_after_v.text.lower()}"

                    prefix_d = f"{d_pref} " if d_pref else ""
                    return f"... {prefix_d}____ {aux_mid}{v_head.text.lower()}{tail_comp}"

        # 4e. Object of a preposition or passive agent (`in ____`, `on the ____`, `approved by ____`)
        if left_prep_tok is not None:
            p_left = left_prep_tok.text.lower()
            det_in_ex = ctx.normalize_det(det_tok.text, det_tok_obj=det_tok) if det_tok is not None else ""
            # Sentence-initial prepositional adjunct followed by comma: "By convention, ...", "In theory, ..."
            is_initial_prep = (
                left_prep_tok.i == 0
                or getattr(left_prep_tok, "is_sent_start", False)
                or (left_prep_tok.i > 0 and ctx.doc[left_prep_tok.i - 1].text in (".", "!", "?", ";"))
            )
            if is_initial_prep and ctx.t_end_i < len(ctx.doc) and ctx.doc[ctx.t_end_i].text in (",", ";"):
                return f"{p_left.capitalize()} {det_in_ex + ' ' if det_in_ex else ''}____, ..."
            is_parenthetical_pp = (
                (
                    left_prep_tok.i > 0
                    and ctx.doc[left_prep_tok.i - 1].text == ","
                    and ctx.t_end_i < len(ctx.doc)
                    and ctx.doc[ctx.t_end_i].text == ","
                )
                or (
                    p_left == "in"
                    and det_in_ex == "all"
                    and left_prep_tok.i > 0
                    and ctx.doc[left_prep_tok.i - 1].tag_ == "MD"
                )
            )
            if is_parenthetical_pp:
                return f"{p_left.capitalize()} {det_in_ex + ' ' if det_in_ex else ''}____, ..."
            _gov = left_prep_tok.head if (left_prep_tok.head and left_prep_tok.head != left_prep_tok) else None
            if (
                _gov is not None
                and _gov.pos_ in ("VERB", "ADJ", "NOUN")
                and _gov.is_alpha
                and _gov.lemma_.lower() not in cls._DELEXICAL_VERBS
                and _gov.lemma_.lower() not in cls._ANCHOR_STOPWORDS
                and not ctx.is_forbidden(_gov.lemma_.lower())
            ):
                if (
                    not ctx.has_intervening_blocker(_gov, left_prep_tok)
                    and all(
                        t.dep_ in ("advmod", "prt") and t.head in (_gov, left_prep_tok)
                        for t in ctx.doc[_gov.i + 1 : left_prep_tok.i]
                    )
                ):
                    if _gov.pos_ == "ADJ":
                        _adj_head = _gov.head if (_gov.head and _gov.head != _gov) else None
                        span_left = _gov.i
                        if (
                            _adj_head is not None
                            and _adj_head.pos_ in ("AUX", "VERB")
                            and not ctx.has_intervening_blocker(_adj_head, _gov, allow_neg=True)
                            and (
                                _adj_head.tag_ == "VBN"
                                or _adj_head.lemma_.lower() in (
                                    "be", "seem", "remain", "become", "appear", "stay", "feel", "look"
                                )
                            )
                        ):
                            _aux_left = min(
                                (
                                    c.i
                                    for c in _adj_head.children
                                    if c.dep_ in ("auxpass", "aux")
                                    and c.i < _adj_head.i
                                    and not ctx.has_intervening_blocker(c, _adj_head, allow_neg=True)
                                ),
                                default=_adj_head.i,
                            )
                            span_left = _aux_left
                        _span_4e = ctx.render_contiguous_span(
                            span_left, ctx.t_end_i, det_tok=det_tok
                        )
                        if _span_4e:
                            return _span_4e
                    else:
                        span_left = _gov.i
                        if (
                            _gov.pos_ == "VERB"
                            and _gov.tag_ == "VBN"
                            and left_prep_tok.text.lower() != "by"
                            and any(c.dep_ == "auxpass" and c.i < _gov.i for c in _gov.children)
                        ):
                            span_left = min(
                                (
                                    c.i
                                    for c in _gov.children
                                    if c.dep_ in ("auxpass", "aux")
                                    and c.i < _gov.i
                                    and not ctx.has_intervening_blocker(c, _gov, allow_neg=True)
                                ),
                                default=_gov.i,
                            )
                        _span_4e = ctx.render_contiguous_span(
                            span_left, ctx.t_end_i, det_tok=det_tok
                        )
                        if _span_4e:
                            return _span_4e
                d_gov = left_prep_tok.i - _gov.i
                if 2 < d_gov <= 5 and _gov.pos_ == "VERB":
                    # Check for intervening direct object: verb + dobj + prep + ____ (e.g. raised £200 for charity)
                    dobj = next((c for c in _gov.children if c.dep_ in ("dobj", "obj") and _gov.i < c.i < left_prep_tok.i), None)
                    if (
                        dobj is not None
                        and not ctx.is_forbidden(dobj.lemma_.lower())
                        and not any(
                            t.text in (",", ";", ":", "(", ")", "—", "–", '"', "'", ".", "!", "?")
                            or t.pos_ in ("SCONJ", "CCONJ", "VERB")
                            for t in ctx.doc[_gov.i + 1 : ctx.t_tok.i]
                        )
                    ):
                        _span_4e_far = ctx.render_contiguous_span(
                            _gov.i,
                            ctx.t_end_i,
                            det_tok=(det_tok if det_tok is not None and det_tok.i == ctx.t_start_i - 1 else None),
                        )
                        if _span_4e_far:
                            return _span_4e_far
            if p_left == "of":
                if left_prep_tok.i > 0:
                    _prev_n = ctx.doc[left_prep_tok.i - 1]
                    if (
                        _prev_n.is_alpha
                        and _prev_n.pos_ in ("NOUN", "ADJ")
                        and _prev_n.lemma_.lower() not in cls._ANCHOR_STOPWORDS
                        and not ctx.is_forbidden(_prev_n.lemma_.lower())
                    ):
                        _span_of = ctx.render_contiguous_span(
                            _prev_n.i, ctx.t_end_i, det_tok=det_tok
                        )
                        if _span_of:
                            return _span_of
                return None
            return f"... {p_left} {det_in_ex + ' ' if det_in_ex else ''}____"

        # 4f. Compound-modifier noun (`crowdfunding services` -> `... ____ services`)
        _comp_head = None
        if (
            ctx.t_tok.dep_ in ("compound", "amod")
            and ctx.t_tok.head
            and ctx.t_tok.head.pos_ in ("NOUN", "PROPN")
            and ctx.t_tok.head.i > ctx.t_tok.i
        ):
            _comp_head = ctx.t_tok.head
        elif (
            ctx.t_tok.i + 1 < len(ctx.doc)
            and ctx.doc[ctx.t_tok.i + 1].pos_ in ("NOUN", "PROPN")
            and ctx.doc[ctx.t_tok.i + 1].head == ctx.t_tok
            and ctx.doc[ctx.t_tok.i + 1].dep_ in ("dobj", "obj")
        ):
            _comp_head = ctx.doc[ctx.t_tok.i + 1]
        if (
            _comp_head is not None
            and _comp_head.is_alpha
            and not ctx.is_forbidden(_comp_head.lemma_.lower())
        ):
            _comp_det = f"{det_str} " if (det_str and det_tok is not None) else ""
            return f"... {_comp_det}____ {_comp_head.text.lower()}"

        is_plural = ctx.is_plural_noun or ctx.t_tok.tag_ in ("NNS", "NNPS")
        if det_tok is not None:
            d_pref = ctx.normalize_det(det_tok.text, det_tok_obj=det_tok)
        elif is_plural or ctx.is_pure_uncountable_target:
            d_pref = ""
        else:
            d_pref = det_str or ""

        _acl_v = next(
            (
                c for c in ctx.t_tok.children
                if c.dep_ in ("acl", "relcl") and c.pos_ == "VERB" and c.i > ctx.t_tok.i
                and c.lemma_.lower() not in cls._DELEXICAL_VERBS
                and not ctx.is_forbidden(c.lemma_.lower())
            ),
            None,
        )
        if _acl_v is not None:
            rel_prp = next((c.text.lower() for c in _acl_v.children if c.dep_ in ("nsubj", "nsubjpass") and ctx.t_tok.i < c.i < _acl_v.i and c.text.lower() in ("who", "which", "that")), "")
            rel_pref = f"{rel_prp} " if rel_prp else ""
            acl_dobj = next((c for c in _acl_v.children if c.dep_ in ("dobj", "obj") and c.i > _acl_v.i), None)
            acl_tail = f" {ctx.tok_surface(acl_dobj)}" if (acl_dobj and acl_dobj.is_alpha and not ctx.is_forbidden(acl_dobj.lemma_.lower())) else ""
            pref_str = f"{d_pref} " if d_pref else ""
            return f"... {pref_str}____ {rel_pref}{_acl_v.text.lower()}{acl_tail}"
        return None

    @classmethod
    def _slice_adv_slot(cls, ctx: _SlotSlicingContext) -> Optional[str]:
        # 5a. Sentence-initial discourse/conjunctive adverb followed by comma ('Similarly, we find...')
        if (
            (
                ctx.t_tok.i == 0
                or getattr(ctx.t_tok, "is_sent_start", False)
                or (ctx.t_tok.i > 0 and ctx.doc[ctx.t_tok.i - 1].text in (".", "!", "?", ";"))
            )
            and ctx.t_tok.i + 1 < len(ctx.doc)
            and ctx.doc[ctx.t_tok.i + 1].text in (",", ";")
        ):
            return "____, ..."
        # 5b. `hence + the/poss + NP` ('hence the tight security' -> '... ____ the tight security')
        if (
            ctx.ft_low in ("hence", "thus", "notably", "especially", "particularly", "mainly", "mostly", "chiefly", "even", "only")
            and ctx.t_tok.i + 2 < len(ctx.doc)
            and ctx.doc[ctx.t_tok.i + 1].text.lower() in ("the", "his", "her", "their", "our", "its", "this", "that", "these", "those")
        ):
            _np_end = None
            if ctx.doc[ctx.t_tok.i + 2].pos_ in ("NOUN", "PROPN"):
                _np_end = ctx.t_tok.i + 3
            elif (
                ctx.t_tok.i + 3 < len(ctx.doc)
                and ctx.doc[ctx.t_tok.i + 2].pos_ == "ADJ"
                and ctx.doc[ctx.t_tok.i + 3].pos_ in ("NOUN", "PROPN")
            ):
                _np_end = ctx.t_tok.i + 4
            if _np_end is not None:
                _span_5b = ctx.render_contiguous_span(ctx.t_start_i, _np_end)
                if _span_5b:
                    return _span_5b
        # 5b2. Focusing/stance adverb immediately before a subordinating clause marker ('precisely because ...', 'especially when ...')
        _FOCUSING_SCONJ_ADVS = frozenset({
            "precisely", "especially", "particularly", "mainly", "mostly", "chiefly",
            "largely", "primarily", "simply", "merely", "solely", "strictly",
            "partly", "partially", "purely", "just", "only", "even", "notably",
            "specifically", "directly", "exactly", "shortly", "immediately",
            "right", "soon", "long",
        })
        if ctx.t_tok.i + 1 < len(ctx.doc):
            _nxt = ctx.doc[ctx.t_tok.i + 1]
            _nxt_low = _nxt.text.lower()
            if (
                _nxt_low != "than"
                and (ctx.ft_low in _FOCUSING_SCONJ_ADVS or ctx.t_tok.head == _nxt)
                and _nxt.is_alpha
                and not _nxt.text[:1].isupper()
                and not ctx.is_forbidden(_nxt.lemma_.lower())
                and (
                    _nxt.pos_ == "SCONJ"
                    or _nxt.dep_ == "mark"
                    or _nxt_low in (
                        "because", "when", "where", "why", "how", "what",
                        "if", "although", "though", "while", "since",
                        "unless", "until", "before", "after",
                    )
                )
            ):
                return f"... ____ {_nxt_low}"
        # 5c. Immediately following adjective (`looked vaguely familiar` -> `... ____ familiar`) or adjacent modified head (`Adv + Adj/Verb` or `Verb + Adv`)
        if (
            ctx.t_tok.i + 1 < len(ctx.doc)
            and ctx.doc[ctx.t_tok.i + 1].is_alpha
            and ctx.doc[ctx.t_tok.i + 1].pos_ == "ADJ"
            and not ctx.doc[ctx.t_tok.i + 1].text[:1].isupper()
            and ctx.doc[ctx.t_tok.i + 1].lemma_.lower() not in cls._ANCHOR_STOPWORDS
            and not ctx.is_forbidden(ctx.doc[ctx.t_tok.i + 1].lemma_.lower())
        ):
            return f"... ____ {ctx.doc[ctx.t_tok.i + 1].text.lower()}"
        if (
            ctx.t_tok.head
            and ctx.t_tok.head != ctx.t_tok
            and ctx.t_tok.head.is_alpha
            and ctx.t_tok.head.pos_ in ("VERB", "ADJ")
            and ctx.t_tok.head.lemma_.lower() not in cls._ANCHOR_STOPWORDS
            and not ctx.is_forbidden(ctx.t_tok.head.lemma_.lower())
            and abs(ctx.t_tok.i - ctx.t_tok.head.i) == 1
        ):
            if ctx.t_tok.i < ctx.t_tok.head.i:
                return f"... ____ {ctx.t_tok.head.text.lower()}"
            return f"... {ctx.t_tok.head.text.lower()} ____"
        # 5d. Degree/temporal modifier immediately preceding and modifying adverb ('shortly thereafter' -> '... shortly ____')
        if (
            ctx.t_tok.i > 0
            and ctx.doc[ctx.t_tok.i - 1].is_alpha
            and ctx.doc[ctx.t_tok.i - 1].pos_ == "ADV"
            and ctx.doc[ctx.t_tok.i - 1].tag_ not in ("RBR", "RBS")
            and (ctx.doc[ctx.t_tok.i - 1].head == ctx.t_tok or ctx.t_tok.head == ctx.doc[ctx.t_tok.i - 1])
            and not ctx.is_forbidden(ctx.doc[ctx.t_tok.i - 1].lemma_.lower())
            and ctx.doc[ctx.t_tok.i - 1].text.lower() not in (
                "not", "never", "also", "even", "just", "only",
                "more", "less", "most", "least",
            )
        ):
            return f"... {ctx.doc[ctx.t_tok.i - 1].text.lower()} ____"
        # 5e. `Verb + Object (Pronoun/NP) + Clause-Final Adverb` ('We must stop him somehow.' -> '... stop someone ____', 'handle the chemical responsibly' -> '... handle something ____')
        if (
            ctx.t_tok.head
            and ctx.t_tok.head != ctx.t_tok
            and ctx.t_tok.head.is_alpha
            and ctx.t_tok.head.pos_ == "VERB"
            and ctx.t_tok.head.lemma_.lower() not in cls._ANCHOR_STOPWORDS
            and not ctx.is_forbidden(ctx.t_tok.head.lemma_.lower())
            and ctx.t_tok.i > ctx.t_tok.head.i
            and not any(
                t.text in (",", ";", ":", "(", ")", "—", "–") or t.pos_ in ("SCONJ", "CCONJ", "VERB")
                for t in ctx.doc[ctx.t_tok.head.i + 1 : ctx.t_tok.i]
            )
        ):
            _mid_obj = next(
                (
                    c for c in ctx.t_tok.head.children
                    if c.dep_ in ("dobj", "obj", "attr") and ctx.t_tok.head.i < c.i < ctx.t_tok.i
                ),
                None,
            )
            if _mid_obj is not None:
                _obj_slot = (
                    "[person/group]"
                    if (
                        _mid_obj.text.lower() in ("him", "her", "me", "us", "you", "someone", "somebody", "anyone", "everyone")
                        or _mid_obj.ent_type_ == "PERSON"
                    )
                    else "something"
                )
                return f"... {ctx.t_tok.head.text.lower()} {_obj_slot} ____"
            return f"... {ctx.t_tok.head.text.lower()} ____"
        # 5f. Dependency-verified head contiguous span fallback (no blind doc[i±1])
        if (
            ctx.t_tok.head is not None
            and ctx.t_tok.head != ctx.t_tok
            and ctx.t_tok.head.is_alpha
            and ctx.t_tok.head.pos_ in ("VERB", "ADJ", "ADV")
            and ctx.t_tok.head.lemma_.lower() not in cls._ANCHOR_STOPWORDS
            and not ctx.is_forbidden(ctx.t_tok.head.lemma_.lower())
        ):
            if ctx.t_tok.i < ctx.t_tok.head.i and not ctx.has_intervening_blocker(ctx.t_tok, ctx.t_tok.head):
                return ctx.render_contiguous_span(ctx.t_start_i, ctx.t_tok.head.i + 1)
            if ctx.t_tok.head.i < ctx.t_tok.i and not ctx.has_intervening_blocker(ctx.t_tok.head, ctx.t_tok):
                return ctx.render_contiguous_span(ctx.t_tok.head.i, ctx.t_end_i)

        return None
