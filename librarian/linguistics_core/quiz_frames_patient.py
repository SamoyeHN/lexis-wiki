"""
Verb patient ontology classification and object animacy resolution.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple


class QuizFramesPatientMixin:
    @classmethod
    def _resolve_object_animacy_from_example(
        cls,
        example_text: Optional[str],
        target_word: str,
        quote: Optional[str] = None,
        default_tag: str = "[sb/sth]",
    ) -> str:
        """
        Resolves object animacy (`someone`, `something`, or `oneself`) directly from the winning example sentence
        (falling back to `quote`) so `cloze_slot_frame` never emits slash choices like `someone/something`,
        `him/her/them`, or `it/them`.
        """
        tag_l = (default_tag or "").strip().lower()
        if tag_l in ("[sb]", "sb", "somebody", "someone"):
            return "someone"
        if tag_l in ("[sth]", "sth", "something"):
            return "something"

        reflexive_pronouns = {
            "himself", "herself", "themselves", "ourselves", "yourself", "yourselves", "oneself", "myself",
        }
        human_pronouns = {
            "him", "her", "me", "us", "you", "whom", "who",
            "someone", "somebody", "anyone", "anybody", "everyone", "everybody", "nobody",
        }

        nlp = cls.get_spacy()
        tw_l = (target_word or "").strip().lower()
        tw_last = tw_l.split()[-1] if tw_l else ""

        for src_txt in (example_text, quote):
            if not src_txt or not nlp:
                continue
            try:
                doc = nlp(src_txt)
                for tok in doc:
                    if tok.text.lower() == tw_last or tok.lemma_.lower() == tw_last:
                        # Check fronted human wh/relative pronoun before the verb/preposition (e.g. 'Guess who I ran into in town today!')
                        if any(pt.text.lower() in ("who", "whom") for pt in doc[:tok.i]):
                            return "someone"
                        # Inspect the 1..4 tokens following the target word/particle
                        window = doc[tok.i + 1 : min(len(doc), tok.i + 5)]
                        for w_tok in window:
                            if w_tok.is_punct:
                                break
                            w_low = w_tok.text.lower()
                            w_lem = w_tok.lemma_.lower()
                            if w_low in reflexive_pronouns:
                                return "oneself"
                            if w_low in human_pronouns or w_tok.ent_type_ == "PERSON" or cls.is_human_noun(w_lem, include_groups=True):
                                return "someone"
                            if w_low in ("it", "this", "that", "which", "what") or (
                                w_tok.pos_ == "NOUN" and not cls.is_human_noun(w_lem, include_groups=True)
                            ):
                                return "something"
            except Exception:
                pass
        return "something"

