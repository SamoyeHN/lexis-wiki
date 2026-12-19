# -*- coding: utf-8 -*-
"""Round-trip slot frame validation gate (0-token)."""

import re
from typing import List, Optional, Tuple


class QuizFramesSlotSlicingMixin:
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
            plugged = re.sub(r"\[(?:something/someone|someone/something|sb/sth)\]", "the project", plugged, flags=re.IGNORECASE)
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

