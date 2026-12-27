"""
Declarative Grammar Pattern Definitions and DependencyMatcher Engine.
Provides a declarative syntax pattern DSL for zero-token grammar extraction.
"""

from typing import Dict, List, Any, Optional, Tuple, Set
import re
import spacy
from spacy.matcher import DependencyMatcher


# ------------------------------------------------------------------------------
# 1. Declarative Grammar Patterns DSL
# ------------------------------------------------------------------------------
# Each pattern defines:
#   - id: Unique pattern identifier
#   - category: One of the 4 Macro Domains (Rhetoric & Emphasis, Logic & Stance, Cohesion & Framing, Information Packaging)
#   - priority: Integer score (higher priority matched first when selecting representative pattern)
#   - name: Descriptive grammar name
#   - formula_template: COBUILD-style slot formula or formula generator type
#   - tree_patterns: List of dependency pattern specifications for spaCy DependencyMatcher
#   - slot_mapping: Mapping of matched node names to pedagogical slots
# ------------------------------------------------------------------------------

DECLARATIVE_GRAMMAR_PATTERNS: List[Dict[str, Any]] = [
    # =========================================================================
    # A. Rhetoric & Emphasis
    # =========================================================================
    {
        "id": "cleft_it_be_relcl",
        "category": "Rhetoric & Emphasis",
        "priority": 100,
        "name": "It-Cleft Focus Construction",
        "formula": "It + be + [Focal Element] + that/who + [Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "copula", "RIGHT_ATTRS": {"LEMMA": "be"}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "dummy_it", "RIGHT_ATTRS": {"LOWER": "it", "DEP": {"IN": ["nsubj", "expl"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "focal_elem", "RIGHT_ATTRS": {"DEP": {"IN": ["attr", "dobj", "pobj", "prep", "npadvmod"]}, "LOWER": {"NOT_IN": ["time"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "cleft_clause", "RIGHT_ATTRS": {"DEP": {"IN": ["relcl", "ccomp", "advcl"]}}},
            ],
            [
                {"RIGHT_ID": "copula", "RIGHT_ATTRS": {"LEMMA": "be"}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "dummy_it", "RIGHT_ATTRS": {"LOWER": "it", "DEP": {"IN": ["nsubj", "expl"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "focal_elem", "RIGHT_ATTRS": {"DEP": {"IN": ["attr", "dobj", "pobj", "prep"]}, "LOWER": {"NOT_IN": ["time"]}}},
                {"LEFT_ID": "focal_elem", "REL_OP": ">", "RIGHT_ID": "cleft_clause", "RIGHT_ATTRS": {"DEP": "relcl"}},
            ],
            [
                {"RIGHT_ID": "copula", "RIGHT_ATTRS": {"LEMMA": "be"}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "dummy_it", "RIGHT_ATTRS": {"LOWER": "it", "DEP": {"IN": ["nsubj", "expl"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "focal_elem", "RIGHT_ATTRS": {"DEP": {"IN": ["attr", "dobj", "pobj", "prep"]}, "LOWER": {"NOT_IN": ["time"]}}},
                {"LEFT_ID": "focal_elem", "REL_OP": ">>", "RIGHT_ID": "focal_pobj", "RIGHT_ATTRS": {"DEP": "pobj"}},
                {"LEFT_ID": "focal_pobj", "REL_OP": ">", "RIGHT_ID": "cleft_clause", "RIGHT_ATTRS": {"DEP": "relcl"}},
            ]
        ]
    },
    {
        "id": "pseudo_cleft_what_be",
        "category": "Rhetoric & Emphasis",
        "priority": 92,
        "name": "Wh-Cleft (Pseudo-Cleft) Focus Construction",
        "formula": "What + [Clause] + [be] + [Focal Element]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "copula", "RIGHT_ATTRS": {"LEMMA": "be"}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "csubj_verb", "RIGHT_ATTRS": {"DEP": {"IN": ["csubj", "csubjpass", "nsubj"]}}},
                {"LEFT_ID": "csubj_verb", "REL_OP": ">>", "RIGHT_ID": "what_pron", "RIGHT_ATTRS": {"LOWER": "what"}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "focal_comp", "RIGHT_ATTRS": {"DEP": {"IN": ["ccomp", "attr", "acomp", "xcomp"]}}},
            ]
        ]
    },
    {
        "id": "fronted_negative_inversion",
        "category": "Rhetoric & Emphasis",
        "priority": 95,
        "name": "Negative Adverbial Fronted Inversion",
        "formula": "[Negative Adverbial] + [Auxiliary] + [Subject] + [Main Verb]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "root_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "root_verb", "REL_OP": ">", "RIGHT_ID": "aux_verb", "RIGHT_ATTRS": {"DEP": {"IN": ["aux", "auxpass"]}}},
                {"LEFT_ID": "root_verb", "REL_OP": ">", "RIGHT_ID": "subject", "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "nsubjpass"]}}},
                {"LEFT_ID": "root_verb", "REL_OP": ">", "RIGHT_ID": "neg_adv", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["hardly", "scarcely", "seldom", "never", "rarely", "barely", "only", "not", "no"]},
                    "DEP": {"IN": ["advmod", "neg"]}
                }},
            ],
            [
                {"RIGHT_ID": "root_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "root_verb", "REL_OP": ">", "RIGHT_ID": "aux_verb", "RIGHT_ATTRS": {"DEP": {"IN": ["aux", "auxpass"]}}},
                {"LEFT_ID": "root_verb", "REL_OP": ">", "RIGHT_ID": "subject", "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "nsubjpass"]}}},
                {"LEFT_ID": "root_verb", "REL_OP": ">>", "RIGHT_ID": "only_adv", "RIGHT_ATTRS": {"LOWER": "only", "DEP": "advmod"}},
            ],
            [
                {"RIGHT_ID": "root_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "root_verb", "REL_OP": ">", "RIGHT_ID": "neg_conj", "RIGHT_ATTRS": {"LOWER": {"IN": ["neither", "nor"]}}},
            ],
        ]
    },
    {
        "id": "inverted_conditional_subjunctive",
        "category": "Logic & Stance",
        "priority": 94,
        "name": "Inverted Conditional Clause (Had/Were/Should)",
        "formula": "Had/Were/Should + [Subject] + [VP], [Main Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "cond_verb", "RIGHT_ATTRS": {"DEP": {"IN": ["advcl", "ccomp"]}}},
                {"LEFT_ID": "cond_verb", "REL_OP": ">", "RIGHT_ID": "inv_aux", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["have", "shall"]},
                    "DEP": "aux"
                }},
                {"LEFT_ID": "cond_verb", "REL_OP": ">", "RIGHT_ID": "subject", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["nsubj", "nsubjpass"]}
                }},
            ],
            [
                {"RIGHT_ID": "inv_were", "RIGHT_ATTRS": {
                    "LEMMA": "be",
                    "TAG": "VBD",
                    "DEP": {"IN": ["advcl", "ccomp"]}
                }},
                {"LEFT_ID": "inv_were", "REL_OP": ">", "RIGHT_ID": "subject", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["nsubj", "nsubjpass"]}
                }},
                {"LEFT_ID": "inv_were", "REL_OP": ">", "RIGHT_ID": "to_comp", "RIGHT_ATTRS": {
                    "DEP": "xcomp"
                }},
            ]
        ]
    },
    {
        "id": "correlative_not_only_but_also",
        "category": "Rhetoric & Emphasis",
        "priority": 93,
        "name": "Correlative Coordination (Not only... but also)",
        "formula": "[S] + not only + [VP], but (also) + [VP]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "anchor_root", "RIGHT_ATTRS": {}},
                {"LEFT_ID": "anchor_root", "REL_OP": ">>", "RIGHT_ID": "neg_part", "RIGHT_ATTRS": {"LOWER": "not", "DEP": {"IN": ["neg", "advmod", "preconj"]}}},
                {"LEFT_ID": "anchor_root", "REL_OP": ">>", "RIGHT_ID": "coord_conj", "RIGHT_ATTRS": {"LOWER": "but", "POS": "CCONJ"}},
            ]
        ]
    },
    {
        "id": "antithesis_not_but",
        "category": "Rhetoric & Emphasis",
        "priority": 92,
        "name": "Antithesis Parallel Coordination (not... but...)",
        "formula": "[Subject] + [Verb] , not [A] , but [B]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "anchor_root", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "anchor_root", "REL_OP": ">>", "RIGHT_ID": "neg_not", "RIGHT_ATTRS": {"LOWER": "not", "DEP": "neg"}},
                {"LEFT_ID": "anchor_root", "REL_OP": ">>", "RIGHT_ID": "coord_but", "RIGHT_ATTRS": {"LOWER": "but", "POS": "CCONJ"}},
            ]
        ]
    },
    {
        "id": "resultative_so_such_that",
        "category": "Rhetoric & Emphasis",
        "priority": 91,
        "name": "Resultative Degree Constructions (So + Adj / Such + NP + that ...)",
        "formula": "[S] + [be/V] + so + [Adj/Adv] + that + [Result Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "head_pred", "RIGHT_ATTRS": {"POS": {"IN": ["ADJ", "ADV"]}}},
                {"LEFT_ID": "head_pred", "REL_OP": ">", "RIGHT_ID": "so_mod", "RIGHT_ATTRS": {"LOWER": "so", "DEP": "advmod"}},
                {"LEFT_ID": "head_pred", "REL_OP": ">>", "RIGHT_ID": "res_clause", "RIGHT_ATTRS": {"DEP": {"IN": ["ccomp", "advcl"]}}},
                {"LEFT_ID": "res_clause", "REL_OP": ">", "RIGHT_ID": "that_mark", "RIGHT_ATTRS": {"LOWER": "that", "DEP": "mark"}},
            ],
            [
                {"RIGHT_ID": "head_np", "RIGHT_ATTRS": {"POS": {"IN": ["NOUN", "PROPN"]}}},
                {"LEFT_ID": "head_np", "REL_OP": ">>", "RIGHT_ID": "such_mod", "RIGHT_ATTRS": {"LOWER": "such", "DEP": {"IN": ["det", "predet", "amod"]}}},
                {"LEFT_ID": "head_np", "REL_OP": ">>", "RIGHT_ID": "res_clause", "RIGHT_ATTRS": {"DEP": {"IN": ["ccomp", "advcl", "acl", "relcl"]}}},
                {"LEFT_ID": "res_clause", "REL_OP": ">", "RIGHT_ID": "that_mark", "RIGHT_ATTRS": {"LOWER": "that", "DEP": {"IN": ["mark", "dobj", "nsubj"]}}},
            ],
            [
                {"RIGHT_ID": "copula", "RIGHT_ATTRS": {"LEMMA": "be"}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "such_mod", "RIGHT_ATTRS": {"LOWER": "such", "DEP": {"IN": ["nsubj", "acomp", "attr"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "head_np", "RIGHT_ATTRS": {"POS": {"IN": ["NOUN", "PROPN"]}, "DEP": {"IN": ["attr", "nsubj"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">>", "RIGHT_ID": "res_clause", "RIGHT_ATTRS": {"DEP": {"IN": ["ccomp", "advcl"]}}},
                {"LEFT_ID": "res_clause", "REL_OP": ">", "RIGHT_ID": "that_mark", "RIGHT_ATTRS": {"LOWER": "that", "DEP": "mark"}},
            ],
        ]
    },
    {
        "id": "degree_result_too_to",
        "category": "Rhetoric & Emphasis",
        "priority": 84,
        "name": "Excessive Degree Result Infinitive (Too ... to ...)",
        "formula": "[S] + [be/V] + too + [Adj/Adv] + (for sb) + to + [VP]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "head_mod", "RIGHT_ATTRS": {"POS": {"IN": ["ADJ", "ADV"]}}},
                {"LEFT_ID": "head_mod", "REL_OP": ">", "RIGHT_ID": "too_tok", "RIGHT_ATTRS": {"LOWER": "too", "DEP": "advmod"}},
                {"LEFT_ID": "head_mod", "REL_OP": ">", "RIGHT_ID": "inf_v", "RIGHT_ATTRS": {"DEP": {"IN": ["xcomp", "advcl"]}, "TAG": "VB"}},
                {"LEFT_ID": "inf_v", "REL_OP": ">", "RIGHT_ID": "to_tok", "RIGHT_ATTRS": {"LOWER": "to", "DEP": "aux"}},
            ]
        ]
    },

    # =========================================================================
    # B. Logic & Stance
    # =========================================================================
    {
        "id": "concession_clausal",
        "category": "Logic & Stance",
        "priority": 85,
        "name": "Concessive Subordinate Clause",
        "formula": "although/even though/while + [Clause], [Main Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "sub_verb", "RIGHT_ATTRS": {"DEP": "advcl"}},
                {"LEFT_ID": "sub_verb", "REL_OP": ">", "RIGHT_ID": "concessive_marker", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["although", "though", "while", "whereas", "whether"]},
                    "DEP": {"IN": ["mark", "advmod"]}
                }},
            ],
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "matter_tok", "RIGHT_ATTRS": {"LOWER": "matter"}},
                {"LEFT_ID": "matter_tok", "REL_OP": ">", "RIGHT_ID": "no_tok", "RIGHT_ATTRS": {"LOWER": "no"}},
                {"LEFT_ID": "matter_tok", "REL_OP": ">", "RIGHT_ID": "wh_clause", "RIGHT_ATTRS": {"DEP": {"IN": ["ccomp", "advcl", "acl"]}}},
            ],
            [
                {"RIGHT_ID": "sub_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}, "DEP": {"IN": ["advcl", "ccomp"]}}},
                {"LEFT_ID": "sub_verb", "REL_OP": ">", "RIGHT_ID": "head_mod", "RIGHT_ATTRS": {"POS": {"IN": ["ADJ", "ADV"]}}},
                {"LEFT_ID": "head_mod", "REL_OP": ">", "RIGHT_ID": "concessive_marker", "RIGHT_ATTRS": {"LOWER": "however", "DEP": "advmod"}},
                {"LEFT_ID": "sub_verb", "REL_OP": ">", "RIGHT_ID": "sub_subj", "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "nsubjpass"]}}},
            ],
        ]
    },
    {
        "id": "correlative_temporal_no_sooner",
        "category": "Logic & Stance",
        "priority": 88,
        "name": "Immediate Sequence Correlative Clause (No sooner ... than / Hardly ... when)",
        "formula": "[Subject] + no sooner + [VP] + than + [Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "sooner_tok", "RIGHT_ATTRS": {"LOWER": "sooner", "DEP": "advmod"}},
                {"LEFT_ID": "sooner_tok", "REL_OP": ">", "RIGHT_ID": "no_tok", "RIGHT_ATTRS": {"LOWER": "no", "DEP": {"IN": ["neg", "advmod", "det"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "sub_verb", "RIGHT_ATTRS": {"DEP": "advcl"}},
                {"LEFT_ID": "sub_verb", "REL_OP": ">", "RIGHT_ID": "than_tok", "RIGHT_ATTRS": {"LOWER": "than", "DEP": {"IN": ["mark", "prep"]}}},
            ],
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "neg_adv", "RIGHT_ATTRS": {"LOWER": {"IN": ["hardly", "scarcely"]}, "DEP": "advmod"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "sub_verb", "RIGHT_ATTRS": {"DEP": "advcl"}},
                {"LEFT_ID": "sub_verb", "REL_OP": ">", "RIGHT_ID": "when_tok", "RIGHT_ATTRS": {"LOWER": "when", "DEP": {"IN": ["advmod", "mark"]}}},
            ],
        ],
    },
    {
        "id": "conditional_clausal",
        "category": "Logic & Stance",
        "priority": 85,
        "name": "Conditional Subordinate Clause",
        "formula": "if/unless + [Condition Clause], [Result Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "sub_verb", "RIGHT_ATTRS": {"DEP": "advcl"}},
                {"LEFT_ID": "sub_verb", "REL_OP": ">", "RIGHT_ID": "cond_marker", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["if", "unless", "provided", "providing"]},
                    "DEP": "mark"
                }},
            ],
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "cond_adv", "RIGHT_ATTRS": {
                    "LOWER": "long",
                    "DEP": "advmod"
                }},
                {"LEFT_ID": "cond_adv", "REL_OP": ">", "RIGHT_ID": "sub_verb", "RIGHT_ATTRS": {"DEP": "advcl"}},
                {"LEFT_ID": "sub_verb", "REL_OP": ">", "RIGHT_ID": "sub_as", "RIGHT_ATTRS": {
                    "LOWER": "as",
                    "DEP": "mark"
                }},
            ]
        ]
    },
    {
        "id": "causal_clausal",
        "category": "Logic & Stance",
        "priority": 84,
        "name": "Causal Subordinate Clause",
        "formula": "because/since/as + [Cause Clause], [Result Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "sub_verb", "RIGHT_ATTRS": {"DEP": "advcl"}},
                {"LEFT_ID": "sub_verb", "REL_OP": ">", "RIGHT_ID": "causal_marker", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["because", "since"]},
                    "DEP": "mark"
                }},
            ]
        ]
    },
    {
        "id": "mandative_subjunctive",
        "category": "Logic & Stance",
        "priority": 90,
        "name": "Mandative Subjunctive Clause",
        "formula": "[Mandative Trigger] + that + [Subject] + (should) + [Base Verb]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "trigger_verb", "RIGHT_ATTRS": {"POS": "VERB"}},
                {"LEFT_ID": "trigger_verb", "REL_OP": ">", "RIGHT_ID": "subj_clause", "RIGHT_ATTRS": {"DEP": "ccomp"}},
                {"LEFT_ID": "subj_clause", "REL_OP": ">", "RIGHT_ID": "that_mark", "RIGHT_ATTRS": {"LOWER": "that", "DEP": "mark"}},
            ],
            [
                {"RIGHT_ID": "trigger_noun", "RIGHT_ATTRS": {"POS": "NOUN"}},
                {"LEFT_ID": "trigger_noun", "REL_OP": ">", "RIGHT_ID": "subj_clause", "RIGHT_ATTRS": {"DEP": {"IN": ["acl", "ccomp", "appos"]}}},
                {"LEFT_ID": "subj_clause", "REL_OP": ">", "RIGHT_ID": "that_mark", "RIGHT_ATTRS": {"LOWER": "that", "DEP": "mark"}},
            ],
            [
                {"RIGHT_ID": "copula", "RIGHT_ATTRS": {"LEMMA": {"IN": ["be", "remain", "seem", "become"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "trigger_adj", "RIGHT_ATTRS": {"POS": "ADJ", "DEP": "acomp"}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "subj_clause", "RIGHT_ATTRS": {"DEP": "ccomp"}},
                {"LEFT_ID": "subj_clause", "REL_OP": ">", "RIGHT_ID": "that_mark", "RIGHT_ATTRS": {"LOWER": "that", "DEP": "mark"}},
            ],
        ]
    },
    {
        "id": "purpose_clausal",
        "category": "Logic & Stance",
        "priority": 86,
        "name": "Purpose Adverbial Clause (So that / In order that)",
        "formula": "[Main Clause] + so that / in order that + [Purpose Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "purp_v", "RIGHT_ATTRS": {"DEP": "advcl"}},
                {"LEFT_ID": "purp_v", "REL_OP": ">", "RIGHT_ID": "so_tok", "RIGHT_ATTRS": {"LOWER": "so", "DEP": "mark"}},
                {"LEFT_ID": "purp_v", "REL_OP": ">", "RIGHT_ID": "that_tok", "RIGHT_ATTRS": {"LOWER": "that", "DEP": "mark"}},
            ],
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "in_prep", "RIGHT_ATTRS": {"LOWER": "in", "DEP": "prep"}},
                {"LEFT_ID": "in_prep", "REL_OP": ">", "RIGHT_ID": "order_n", "RIGHT_ATTRS": {"LOWER": "order", "DEP": "pobj"}},
                {"LEFT_ID": "order_n", "REL_OP": ">", "RIGHT_ID": "purp_v", "RIGHT_ATTRS": {"DEP": {"IN": ["acl", "ccomp"]}}},
                {"LEFT_ID": "purp_v", "REL_OP": ">", "RIGHT_ID": "that_tok", "RIGHT_ATTRS": {"LOWER": "that", "DEP": "mark"}},
            ],
        ]
    },
    {
        "id": "manner_analogy_as_if",
        "category": "Logic & Stance",
        "priority": 86,
        "name": "Comparative Manner & Subjunctive Analogy (As if / As though)",
        "formula": "[Subject] + [VP] + as if/as though + [Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "sub_v", "RIGHT_ATTRS": {"DEP": {"IN": ["advcl", "ccomp"]}}},
                {"LEFT_ID": "sub_v", "REL_OP": ">", "RIGHT_ID": "as_tok", "RIGHT_ATTRS": {"LOWER": "as", "DEP": "mark"}},
                {"LEFT_ID": "sub_v", "REL_OP": ">", "RIGHT_ID": "if_tok", "RIGHT_ATTRS": {"LOWER": {"IN": ["if", "though"]}, "DEP": "mark"}},
            ]
        ]
    },

    # =========================================================================
    # C. Cohesion & Framing
    # =========================================================================
    {
        "id": "propositional_encapsulation_which",
        "category": "Cohesion & Framing",
        "priority": 90,
        "name": "Propositional Encapsulation (, which + verb + that)",
        "formula": "[Proposition] , which + [Interpretive Verb] + that [Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "interp_verb", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["relcl", "advcl"]},
                    "LEMMA": {"IN": ["mean", "suggest", "indicate", "show", "demonstrate", "prove", "imply", "reveal"]}
                }},
                {"LEFT_ID": "interp_verb", "REL_OP": ">", "RIGHT_ID": "which_subj", "RIGHT_ATTRS": {
                    "LOWER": "which",
                    "DEP": {"IN": ["nsubj", "nsubjpass"]}
                }},
                {"LEFT_ID": "interp_verb", "REL_OP": ">", "RIGHT_ID": "that_comp", "RIGHT_ATTRS": {
                    "DEP": "ccomp"
                }},
            ]
        ]
    },
    {
        "id": "shell_noun_complement",
        "category": "Cohesion & Framing",
        "priority": 80,
        "name": "Shell Noun Complement Clause",
        "formula": "[S] + [V] + the [Shell Noun] + that + [Proposition Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "shell_noun", "RIGHT_ATTRS": {"POS": "NOUN"}},
                {"LEFT_ID": "shell_noun", "REL_OP": ">", "RIGHT_ID": "comp_clause", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["acl", "appos", "ccomp", "relcl"]}
                }},
            ]
        ]
    },

    # =========================================================================
    # D. Information Packaging
    # =========================================================================
    {
        "id": "evaluative_dummy_it_subject",
        "category": "Information Packaging",
        "priority": 85,
        "name": "Evaluative Dummy-It Extraposition",
        "formula": "It + [be] + [Adj/NP] + [to-V] / that + [Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "copula", "RIGHT_ATTRS": {"LEMMA": {"IN": ["be", "remain", "seem", "appear", "prove", "become"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "dummy_it", "RIGHT_ATTRS": {"LOWER": "it", "DEP": {"IN": ["nsubj", "expl"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "eval_adj", "RIGHT_ATTRS": {"DEP": {"IN": ["acomp", "attr", "oprd"]}}},
                {"LEFT_ID": "copula", "REL_OP": ">", "RIGHT_ID": "extraposed_clause", "RIGHT_ATTRS": {"DEP": {"IN": ["ccomp", "csubj", "xcomp", "advcl"]}}},
            ]
        ]
    },
    {
        "id": "preparatory_object_it_clause",
        "category": "Information Packaging",
        "priority": 86,
        "name": "Preparatory Object 'It' Extraposition (see to it / take it for granted / appreciate it)",
        "formula": "[Subject] + [Verb] + (Prep) + it + that/if/when + [Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": "VERB"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "prep_tok", "RIGHT_ATTRS": {"DEP": "prep"}},
                {"LEFT_ID": "prep_tok", "REL_OP": ">", "RIGHT_ID": "prep_it", "RIGHT_ATTRS": {"LOWER": "it", "DEP": "pobj"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "ext_clause", "RIGHT_ATTRS": {"DEP": {"IN": ["ccomp", "advcl"]}}},
                {"LEFT_ID": "ext_clause", "REL_OP": ">", "RIGHT_ID": "that_mark", "RIGHT_ATTRS": {"LOWER": "that", "DEP": "mark"}},
            ],
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"LEMMA": "take", "POS": "VERB"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "dobj_it", "RIGHT_ATTRS": {"LOWER": "it", "DEP": "dobj"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "for_prep", "RIGHT_ATTRS": {"LOWER": "for", "DEP": "prep"}},
                {"LEFT_ID": "for_prep", "REL_OP": ">", "RIGHT_ID": "granted_tok", "RIGHT_ATTRS": {"LOWER": "granted"}},
            ],
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"LEMMA": "owe", "POS": "VERB"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "dobj_it", "RIGHT_ATTRS": {"LOWER": "it", "DEP": "dobj"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "to_prep", "RIGHT_ATTRS": {"LOWER": "to", "DEP": "prep"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "ext_clause", "RIGHT_ATTRS": {"DEP": {"IN": ["ccomp", "advcl"]}}},
                {"LEFT_ID": "ext_clause", "REL_OP": ">", "RIGHT_ID": "that_mark", "RIGHT_ATTRS": {"LOWER": "that", "DEP": "mark"}},
            ],
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": "VERB"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "dobj_it", "RIGHT_ATTRS": {"LOWER": "it", "DEP": "dobj"}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "ext_clause", "RIGHT_ATTRS": {"DEP": "advcl"}},
                {"LEFT_ID": "ext_clause", "REL_OP": ">", "RIGHT_ID": "clause_mark", "RIGHT_ATTRS": {"LOWER": {"IN": ["if", "when"]}, "DEP": {"IN": ["mark", "advmod"]}}},
            ],
        ]
    },
    {
        "id": "complex_transitive_adj_complement",
        "category": "Information Packaging",
        "priority": 80,
        "name": "Complex Transitive Object Complement",
        "formula": "[Subject] + make/find/keep + [Object] + [Adj/Complement]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "causative_verb", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["make", "find", "render", "keep", "leave", "consider"]},
                    "POS": {"IN": ["VERB", "AUX"]}
                }},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "dobj", "RIGHT_ATTRS": {"DEP": "dobj"}},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "adj_comp", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["oprd", "ccomp", "acomp"]},
                    "POS": {"IN": ["ADJ", "NOUN", "PROPN"]}
                }},
            ],
            [
                {"RIGHT_ID": "causative_verb", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["make", "find", "render", "keep", "leave", "consider"]},
                    "POS": {"IN": ["VERB", "AUX"]}
                }},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "adj_comp", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["ccomp", "oprd", "acomp"]},
                    "POS": {"IN": ["ADJ", "NOUN", "PROPN"]}
                }},
                {"LEFT_ID": "adj_comp", "REL_OP": ">", "RIGHT_ID": "obj_subj", "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "nsubjpass", "dobj"]}}},
            ],
            [
                {"RIGHT_ID": "causative_verb", "RIGHT_ATTRS": {"POS": "VERB"}},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "dobj", "RIGHT_ATTRS": {"DEP": "dobj"}},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "adj_comp", "RIGHT_ATTRS": {
                    "DEP": "oprd",
                    "POS": {"IN": ["ADJ", "NOUN", "PROPN"]}
                }},
            ],
        ]
    },
    {
        "id": "causative_bare_infinitive",
        "category": "Information Packaging",
        "priority": 82,
        "name": "Causative Bare-Infinitive Construction",
        "formula": "[Subject] + make/let/have + [Object] + [Bare Infinitive]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "causative_verb", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["make", "let", "have"]},
                    "POS": {"IN": ["VERB", "AUX"]}
                }},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "inf_comp", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["ccomp", "xcomp"]},
                    "TAG": "VB"
                }},
                {"LEFT_ID": "inf_comp", "REL_OP": ">", "RIGHT_ID": "obj_subj", "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "dobj"]}}},
            ],
            [
                {"RIGHT_ID": "causative_verb", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["make", "let", "have"]},
                    "POS": {"IN": ["VERB", "AUX"]}
                }},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "dobj", "RIGHT_ATTRS": {"DEP": "dobj"}},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "inf_comp", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["ccomp", "xcomp"]},
                    "TAG": "VB"
                }},
            ],
            [
                {"RIGHT_ID": "causative_verb", "RIGHT_ATTRS": {"POS": "VERB"}},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "inf_comp", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["ccomp", "xcomp"]},
                    "TAG": "VB"
                }},
                {"LEFT_ID": "inf_comp", "REL_OP": ">", "RIGHT_ID": "obj_subj", "RIGHT_ATTRS": {"DEP": "nsubj"}},
            ],
            [
                {"RIGHT_ID": "causative_verb", "RIGHT_ATTRS": {"POS": "VERB"}},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "dobj", "RIGHT_ATTRS": {"DEP": "dobj"}},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "inf_comp", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["ccomp", "xcomp"]},
                    "TAG": "VB"
                }},
            ],
        ]
    },
    {
        "id": "nonfinite_participial_adjunct",
        "category": "Information Packaging",
        "priority": 75,
        "name": "Non-finite Participial Adjunct",
        "formula": "[V-ing / V-ed Phrase] , [Main Subject] + [Main VP]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "part_verb", "RIGHT_ATTRS": {
                    "DEP": "advcl",
                    "TAG": {"IN": ["VBG", "VBN"]}
                }},
            ]
        ]
    },
    {
        "id": "parataxis_verb_stacking",
        "category": "Information Packaging",
        "priority": 78,
        "name": "Hierarchical Participial Subordination",
        "formula": "[V-ing Phrase], [Subject] + [V2] and [V3]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "part_verb", "RIGHT_ATTRS": {
                    "DEP": "advcl",
                    "TAG": {"IN": ["VBG", "VBN"]}
                }},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "conj_verb", "RIGHT_ATTRS": {
                    "DEP": "conj",
                    "POS": "VERB"
                }},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "cc_and", "RIGHT_ATTRS": {
                    "DEP": "cc",
                    "LOWER": "and"
                }},
            ]
        ]
    },
    {
        "id": "non_restrictive_relative_clause",
        "category": "Information Packaging",
        "priority": 70,
        "name": "Relative Clause",
        "formula": "[NP] + which/that/who + [VP]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "antecedent", "RIGHT_ATTRS": {"POS": {"IN": ["NOUN", "PROPN", "PRON"]}}},
                {"LEFT_ID": "antecedent", "REL_OP": ">", "RIGHT_ID": "rel_verb", "RIGHT_ATTRS": {"DEP": "relcl"}},
                {"LEFT_ID": "rel_verb", "REL_OP": ">", "RIGHT_ID": "rel_pron", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["which", "who", "whom", "whose", "that"]},
                    "DEP": {"IN": ["nsubj", "nsubjpass", "dobj", "pobj"]}
                }},
            ]
        ]
    },
    {
        "id": "piedpipe_prep_rel",
        "category": "Information Packaging",
        "priority": 88,
        "name": "Pied-Piped Prepositional Relative Clause (Prep + which/whom)",
        "formula": "[NP] + [Prep] + which/whom + [Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "antecedent", "RIGHT_ATTRS": {"POS": {"IN": ["NOUN", "PROPN", "PRON"]}}},
                {"LEFT_ID": "antecedent", "REL_OP": ">", "RIGHT_ID": "rel_verb", "RIGHT_ATTRS": {"DEP": {"IN": ["relcl", "acl"]}}},
                {"LEFT_ID": "rel_verb", "REL_OP": ">>", "RIGHT_ID": "pied_prep", "RIGHT_ATTRS": {"DEP": {"IN": ["prep", "agent"]}}},
                {"LEFT_ID": "pied_prep", "REL_OP": ">", "RIGHT_ID": "rel_pron", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["which", "whom", "whose"]},
                    "DEP": {"IN": ["pobj", "poss"]}
                }},
            ]
        ]
    },
    {
        "id": "correlative_comparative_as_as",
        "category": "Rhetoric & Emphasis",
        "priority": 76,
        "name": "Equative & Comparative Correlatives (As ... as / More ... than)",
        "formula": "[Subject] + [VP] + as + [Adj/Adv] + as + [Clause/NP]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "head_mod", "RIGHT_ATTRS": {"POS": {"IN": ["ADJ", "ADV"]}}},
                {"LEFT_ID": "head_mod", "REL_OP": ">", "RIGHT_ID": "as_left", "RIGHT_ATTRS": {"LOWER": "as", "DEP": "advmod"}},
                {"LEFT_ID": "head_mod", "REL_OP": ">>", "RIGHT_ID": "as_right", "RIGHT_ATTRS": {"LOWER": "as", "DEP": {"IN": ["prep", "mark"]}}},
            ]
        ]
    },
    {
        "id": "passive_voice_agentless",
        "category": "Information Packaging",
        "priority": 72,
        "name": "Agentless Passive & Objective Information Packaging",
        "formula": "[Subject] + [be/modal be] + [V-ed]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "pass_verb", "RIGHT_ATTRS": {"POS": "VERB", "TAG": "VBN"}},
                {"LEFT_ID": "pass_verb", "REL_OP": ">", "RIGHT_ID": "aux_be", "RIGHT_ATTRS": {"DEP": "auxpass", "LEMMA": "be"}},
            ]
        ]
    },
    {
        "id": "correlative_comparative_the_the",
        "category": "Information Packaging",
        "priority": 85,
        "name": "Proportional Comparative (The more..., the more...)",
        "formula": "The + [Comparative] ..., the + [Comparative] ...",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_comp", "RIGHT_ATTRS": {"TAG": {"IN": ["JJR", "RBR"]}}},
                {"LEFT_ID": "main_comp", "REL_OP": ">", "RIGHT_ID": "det_the_1", "RIGHT_ATTRS": {"LOWER": "the", "DEP": {"IN": ["det", "advmod"]}}},
            ]
        ]
    },
    {
        "id": "with_compound_construction",
        "category": "Information Packaging",
        "priority": 88,
        "name": "With Absolute / Compound Construction",
        "formula": "[S] + [VP], with + [NP] + [Participle/Adj/PrepP]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "with_prep", "RIGHT_ATTRS": {"LOWER": "with", "DEP": "prep"}},
                {"LEFT_ID": "with_prep", "REL_OP": ">", "RIGHT_ID": "part_pred", "RIGHT_ATTRS": {
                    "DEP": "pcomp",
                    "TAG": {"IN": ["VBG", "VBN", "JJ"]}
                }},
                {"LEFT_ID": "part_pred", "REL_OP": ">", "RIGHT_ID": "obj_subj", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["nsubj", "nsubjpass"]}
                }},
            ]
        ]
    },
    {
        "id": "absolute_construction",
        "category": "Information Packaging",
        "priority": 87,
        "name": "Nominative Absolute Construction",
        "formula": "[NP] + [V-ing / V-ed Phrase] , [Main Subject] + [Main VP]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "main_verb", "RIGHT_ATTRS": {"POS": {"IN": ["VERB", "AUX"]}}},
                {"LEFT_ID": "main_verb", "REL_OP": ">", "RIGHT_ID": "abs_verb", "RIGHT_ATTRS": {
                    "DEP": "advcl",
                    "TAG": {"IN": ["VBG", "VBN"]}
                }},
                {"LEFT_ID": "abs_verb", "REL_OP": ">", "RIGHT_ID": "abs_subj", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["nsubj", "nsubjpass"]}
                }},
            ]
        ]
    },
    {
        "id": "inanimate_subject_packaging",
        "category": "Information Packaging",
        "priority": 83,
        "name": "Inanimate Subject Propositional Packaging",
        "formula": "[Inanimate/Abstract Subject] + [reveal/demonstrate/show] + that + [Clause]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "report_verb", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["reveal", "demonstrate", "show", "indicate", "suggest", "prove", "confirm", "illustrate"]},
                    "POS": {"IN": ["VERB", "AUX"]}
                }},
                {"LEFT_ID": "report_verb", "REL_OP": ">", "RIGHT_ID": "subj_noun", "RIGHT_ATTRS": {
                    "DEP": {"IN": ["nsubj", "nsubjpass"]},
                    "POS": {"IN": ["NOUN", "PROPN"]}
                }},
                {"LEFT_ID": "report_verb", "REL_OP": ">", "RIGHT_ID": "that_comp", "RIGHT_ATTRS": {
                    "DEP": "ccomp"
                }},
            ]
        ]
    },
    {
        "id": "inanimate_causation_enablement",
        "category": "Information Packaging",
        "priority": 82,
        "name": "Inanimate Causation and Enablement",
        "formula": "[Inanimate Subject] + enable/allow/permit + [Object] + to + [VP]",
        "tree_patterns": [
            [
                {"RIGHT_ID": "causative_verb", "RIGHT_ATTRS": {
                    "LEMMA": {"IN": ["enable", "allow", "permit", "lead", "cause", "empower"]},
                    "POS": {"IN": ["VERB", "AUX"]}
                }},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "subj_noun", "RIGHT_ATTRS": {
                    "DEP": "nsubj",
                    "POS": {"IN": ["NOUN", "PROPN"]}
                }},
                {"LEFT_ID": "causative_verb", "REL_OP": ">", "RIGHT_ID": "xcomp_inf", "RIGHT_ATTRS": {
                    "DEP": "xcomp"
                }},
            ]
        ]
    }
]


# ------------------------------------------------------------------------------
# 2. Grammar Pattern Matcher Engine
# ------------------------------------------------------------------------------
class GrammarPatternEngine:
    """
    Compiles and executes declarative DependencyMatcher patterns against spaCy Docs.
    Provides fast (<1ms), zero-token, robust syntactic pattern matching and slot extraction.
    """
    _instance: Optional["GrammarPatternEngine"] = None
    _matcher: Optional[DependencyMatcher] = None
    _pattern_map: Dict[str, Dict[str, Any]] = {}

    def __init__(self, vocab: spacy.vocab.Vocab):
        self.vocab = vocab
        self.matcher = DependencyMatcher(vocab)
        self.pattern_map: Dict[str, Dict[str, Any]] = {}
        self._compile_patterns()

    def _compile_patterns(self):
        """Compiles declarative patterns into the DependencyMatcher."""
        for pat in DECLARATIVE_GRAMMAR_PATTERNS:
            pat_id = pat["id"]
            self.pattern_map[pat_id] = pat
            tree_patterns = pat.get("tree_patterns", [])
            if tree_patterns:
                try:
                    self.matcher.add(pat_id, tree_patterns)
                except Exception as e:
                    # Keep compilation fault-tolerant
                    pass

    @classmethod
    def get_engine(cls, nlp: spacy.language.Language) -> "GrammarPatternEngine":
        """Singleton accessor for engine instance bound to vocabulary."""
        if cls._instance is None or cls._instance.vocab != nlp.vocab:
            cls._instance = cls(nlp.vocab)
        return cls._instance

    def match_sentence(self, doc: spacy.tokens.Doc) -> List[Dict[str, Any]]:
        """
        Matches doc against compiled dependency trees.
        Returns list of matched patterns sorted by priority descending, with dynamically resolved formulas.
        """
        matches = self.matcher(doc)
        if not matches:
            return []

        matched_results: List[Dict[str, Any]] = []
        seen_ids: Set[str] = set()

        for match_id, token_indices in matches:
            string_id = self.vocab.strings[match_id]
            if string_id in seen_ids:
                continue
            pattern_meta = self.pattern_map.get(string_id, {})
            base_formula = pattern_meta.get("formula", "[Subject] + [VP]")

            # Semantic/topological validation for inversion:
            # In genuine fronted inversion, the negative adverbial must appear BEFORE the subject and aux
            if string_id == "fronted_negative_inversion":
                if len(doc) and doc[-1].text == "?":
                    continue
                tokens = [doc[i] for i in token_indices]
                neg_conj = next((t for t in tokens if t.lower_ in ("neither", "nor")), None)
                if neg_conj:
                    _INV_AUX = {
                        "is", "are", "was", "were", "do", "does", "did",
                        "can", "could", "will", "would", "have", "has", "had",
                        "should", "may", "might", "must",
                    }
                    if not (
                        neg_conj.i + 2 < len(doc)
                        and doc[neg_conj.i + 1].lower_ in _INV_AUX
                        and doc[neg_conj.i + 2].pos_ in ("PRON", "PROPN", "NOUN", "DET")
                    ):
                        continue
                    inv_end = neg_conj.i + 2
                    if inv_end + 1 < len(doc) and doc[inv_end + 1].pos_ in ("VERB", "AUX", "NOUN", "PROPN"):
                        inv_end += 1
                    token_indices = list(range(neg_conj.i, inv_end + 1))
                else:
                    neg_adv = next((t for t in tokens if t.dep_ in ("advmod", "neg") and t.lower_ in ("hardly", "scarcely", "seldom", "never", "rarely", "barely", "only", "not", "no")), None)
                    subj = next((t for t in tokens if t.dep_ in ("nsubj", "nsubjpass")), None)
                    aux = next((t for t in tokens if t.dep_ in ("aux", "auxpass")), None)
                    root_v = next((t for t in tokens if t not in (neg_adv, subj, aux) and t.pos_ in ("VERB", "AUX")), None)
                    if neg_adv and subj and aux:
                        if not (neg_adv.i < aux.i < subj.i):
                            continue
                        if neg_adv.lower_ == "only":
                            if not (root_v and subj.i < root_v.i):
                                continue
                            if not (neg_adv.i == 0 or doc[neg_adv.i - 1].text.lower() in (",", ";", "—", "-", "and", "but", "that", ":")):
                                continue
                    else:
                        continue

            # Topological validation for inverted conditional subjunctive:
            # The auxiliary verb (Had / Were / Should) must strictly precede the subject (aux.i < subj.i)
            # This prevents false positives on standard past perfect (e.g. "I had switched")
            if string_id == "inverted_conditional_subjunctive":
                tokens = [doc[i] for i in token_indices]
                inv_aux = next((t for t in tokens if t.lower_ in ("had", "were", "should")), None)
                subj = next((t for t in tokens if t.dep_ in ("nsubj", "nsubjpass")), None)
                if inv_aux and subj:
                    if not (inv_aux.i < subj.i):
                        continue
                    # Must also NOT have an ordinary subordinate conjunction (mark) introducing it
                    head_verb = inv_aux.head if inv_aux.pos_ == "AUX" and inv_aux.dep_ == "aux" else inv_aux
                    if any(c.dep_ == "mark" for c in head_verb.children):
                        continue
                else:
                    continue

            # Semantic/topological validation for antithesis coordination (not... but...):
            # 'not' must strictly precede 'but' (not.i < but.i) to prevent '..., but not ...' from misfiring,
            # and must NOT be 'not only/merely/just/simply' (which belongs to correlative_not_only_but_also).
            if string_id == "antithesis_not_but":
                tokens = [doc[i] for i in token_indices]
                not_tok = next((t for t in tokens if t.lower_ == "not" and t.dep_ == "neg"), None)
                but_tok = next((t for t in tokens if t.lower_ == "but" and t.pos_ == "CCONJ"), None)
                if not_tok and but_tok:
                    if not (not_tok.i < but_tok.i):
                        continue
                    next_after_not = doc[not_tok.i + 1].lower_ if not_tok.i + 1 < len(doc) else ""
                    if next_after_not in ("only", "merely", "just", "simply"):
                        continue
                    # Reject cross-clause scope mismatch (e.g., 'not' inside a subordinate/relative clause
                    # while 'but' coordinates at the matrix level, or vice versa), unless 'not' directly
                    # negates a preposition ('not on X') and 'but' is immediately followed by a parallel preposition ('but on Y').
                    def _clause_verb(tok):
                        cur = tok.head
                        while cur != cur.head and cur.pos_ not in ("VERB", "AUX"):
                            cur = cur.head
                        return cur
                    but_next_is_prep = (but_tok.i + 1 < len(doc) and doc[but_tok.i + 1].pos_ == "ADP")
                    if _clause_verb(not_tok) != _clause_verb(but_tok) and not (not_tok.head.pos_ == "ADP" and but_next_is_prep):
                        continue
                    # Reject compound sentences where 'but' coordinates a finite clause with its own subject
                    # or modal/tense auxiliary (e.g., "Students are not dumb, but they are being misled.")
                    conj_Sibs = [c for c in but_tok.head.children if c.dep_ == "conj" and c.i > but_tok.i]
                    if any(
                        any(gc.dep_ in ("nsubj", "nsubjpass", "csubj", "expl", "aux", "auxpass") for gc in cs.children)
                        for cs in conj_Sibs
                    ):
                        continue
                    # Reject imperative or mismatched VP contrast ("You will not be able to..., but sample them!")
                    if but_tok.head.pos_ == "AUX" and any(cs.pos_ == "VERB" for cs in conj_Sibs):
                        continue
                else:
                    continue

            if string_id == "resultative_so_such_that":
                tokens = [doc[i] for i in token_indices]
                deg_tok = next((t for t in tokens if t.lower_ in ("so", "such")), None)
                that_tok = next((t for t in tokens if t.lower_ == "that"), None)
                if not deg_tok or not that_tok or deg_tok.i >= that_tok.i:
                    continue
                if deg_tok.lower_ == "so" and that_tok.i == deg_tok.i + 1:
                    continue
                if any(t.text == "," for t in doc[deg_tok.i : that_tok.i]) and not (
                    deg_tok.lower_ == "such" and deg_tok.i == 0
                ):
                    continue

            # Semantic/topological validation for it-cleft sentences:
            # The subordinate cleft clause must be introduced by a relative/subordinate marker (that, who, whom, etc.),
            # the copula must NOT have an adjectival complement (acomp, e.g., "It is also true that..."),
            # and the focal element must be a substantive phrase (not a bare discourse adverb or extraposition noun).
            if string_id == "cleft_it_be_relcl":
                tokens = [doc[i] for i in token_indices]
                copula = next((t for t in tokens if t.lemma_ == "be"), None)
                cleft_clause = next((t for t in tokens if t != copula and t.dep_ in ("relcl", "ccomp", "advcl")), None)
                focal_elem = next((t for t in tokens if t != copula and t != cleft_clause and t.lower_ != "it"), None)
                if copula and any(c.dep_ == "acomp" for c in copula.children):
                    continue
                _EXTRAPOSITION_NOUNS = {
                    "surprise", "wonder", "secret", "doubt", "coincidence", "accident",
                    "pity", "shame", "mystery", "fact", "truth", "news", "use", "good",
                    "point", "time", "question", "matter"
                }
                if (
                    not focal_elem
                    or focal_elem.lower_ in ("also", "not", "never", "even", "only", "still", "just", "merely")
                    or focal_elem.lemma_.lower() in _EXTRAPOSITION_NOUNS
                ):
                    continue
                if cleft_clause:
                    if any(
                        c.lower_ in ("though", "although", "because", "since", "if", "unless", "while", "whereas")
                        for c in cleft_clause.children
                    ):
                        continue
                    has_cleft_marker = any(
                        c.lower_ in ("that", "who", "whom", "which")
                        or (c.lower_ in ("where", "when") and cleft_clause.dep_ != "advcl")
                        for c in cleft_clause.children
                    )
                    if not has_cleft_marker:
                        continue
                else:
                    continue

            # Semantic validation for concession_clausal, conditional_clausal, and causal_clausal:
            # 1. Subjectless 'If/While/Though/Although + V-ing/V-ed/Adj' (e.g. 'If living in the U.S., ...',
            #    'While working in Shilidian, ...', 'Though sometimes disguised, ...') is a reduced non-finite adjunct,
            #    not a finite '[Subordinator] + [Subject] + [VP]' clause.
            # 2. Unpunctuated post-posed 'while + Subject + be + V-ing' (e.g. '...while she was driving away') is a temporal
            #    simultaneous background clause, not a concessive or contrastive clause.
            if string_id in ("concession_clausal", "conditional_clausal", "causal_clausal"):
                tokens = [doc[i] for i in token_indices]
                mark_tok = next((t for t in tokens if t.dep_ in ("mark", "advmod")), None)
                sub_v = next((t for t in tokens if t != mark_tok and t.dep_ == "advcl"), None)
                main_v = next((t for t in tokens if t != mark_tok and t != sub_v), None)
                if sub_v and not any(c.dep_ in ("nsubj", "nsubjpass", "expl", "csubj", "csubjpass") for c in sub_v.children):
                    continue
                if (
                    string_id == "conditional_clausal"
                    and mark_tok
                    and mark_tok.lower_ == "if"
                    and mark_tok.i > 0
                    and doc[mark_tok.i - 1].lower_ == "as"
                ):
                    continue
                if string_id == "concession_clausal" and mark_tok and mark_tok.lemma_.lower() == "while" and sub_v and sub_v.tag_ in ("VBG", "VBN"):
                    is_active_prog = (
                        sub_v.tag_ == "VBG"
                        and any(c.dep_ == "aux" and c.lemma_.lower() == "be" for c in sub_v.children)
                    )
                    is_passive_prog = (
                        sub_v.tag_ == "VBN"
                        and any(
                            c.dep_ in ("aux", "auxpass") and c.lemma_.lower() == "be" and c.tag_ == "VBG"
                            for c in sub_v.children
                        )
                    )
                    if is_active_prog or is_passive_prog:
                        continue
                if string_id == "concession_clausal":
                    no_tok = next((t for t in tokens if t.lower_ == "no"), None)
                    matter_tok = next((t for t in tokens if t.lower_ == "matter"), None)
                    if no_tok and matter_tok:
                        if not (
                            no_tok.i + 1 == matter_tok.i
                            and matter_tok.i + 1 < len(doc)
                            and doc[matter_tok.i + 1].lower_ in ("how", "what", "where", "when", "who", "which")
                        ):
                            continue
                    if mark_tok and mark_tok.lemma_.lower() == "whether":
                        if not sub_v or not any(t.lower_ == "or" for t in sub_v.subtree):
                            continue
                    hov_tok = next((t for t in tokens if t.lower_ == "however"), None)
                    if hov_tok:
                        mod_tok = next((t for t in tokens if t.pos_ in ("ADJ", "ADV") and t != hov_tok), None)
                        subj_tok = next((t for t in tokens if t.dep_ in ("nsubj", "nsubjpass")), None)
                        if not (mod_tok and subj_tok and hov_tok.i + 1 == mod_tok.i and mod_tok.i < subj_tok.i):
                            continue

            if string_id == "correlative_temporal_no_sooner":
                tokens = [doc[i] for i in token_indices]
                no_tok = next((t for t in tokens if t.lower_ == "no"), None)
                sooner_tok = next((t for t in tokens if t.lower_ == "sooner"), None)
                than_tok = next((t for t in tokens if t.lower_ == "than"), None)
                neg_adv = next((t for t in tokens if t.lower_ in ("hardly", "scarcely")), None)
                when_tok = next((t for t in tokens if t.lower_ == "when"), None)
                sub_v = next((t for t in tokens if t.dep_ == "advcl"), None)
                if no_tok and sooner_tok:
                    if not (no_tok.i > 0 and no_tok.i + 1 == sooner_tok.i and than_tok and sooner_tok.i < than_tok.i):
                        continue
                elif neg_adv:
                    if not (
                        neg_adv.i > 0
                        and when_tok
                        and neg_adv.i < when_tok.i
                        and sub_v
                        and any(c.dep_ in ("nsubj", "nsubjpass", "expl") for c in sub_v.children)
                    ):
                        continue
                else:
                    continue

            if string_id == "purpose_clausal":
                tokens = [doc[i] for i in token_indices]
                that_tok = next((t for t in tokens if t.lower_ == "that" and t.dep_ == "mark"), None)
                purp_v = that_tok.head if that_tok else None
                so_tok = next((t for t in tokens if t.lower_ == "so" and t.dep_ == "mark"), None)
                in_prep = next((t for t in tokens if t.lower_ == "in" and t.dep_ == "prep"), None)
                order_n = next((t for t in tokens if t.lower_ == "order" and t.dep_ == "pobj"), None)
                if not purp_v or not any(c.dep_ in ("nsubj", "nsubjpass", "expl", "csubj") for c in purp_v.children):
                    continue
                if so_tok:
                    if not (that_tok and so_tok.i + 1 == that_tok.i):
                        continue
                elif in_prep and order_n:
                    if not (that_tok and in_prep.i + 1 == order_n.i and order_n.i + 1 == that_tok.i):
                        continue
                else:
                    continue

            if string_id == "manner_analogy_as_if":
                tokens = [doc[i] for i in token_indices]
                as_tok = next((t for t in tokens if t.lower_ == "as" and t.dep_ == "mark"), None)
                if_tok = next((t for t in tokens if t.lower_ in ("if", "though") and t.dep_ == "mark"), None)
                if not (as_tok and if_tok and as_tok.i + 1 == if_tok.i):
                    continue

            if string_id == "degree_result_too_to":
                tokens = [doc[i] for i in token_indices]
                too_tok = next((t for t in tokens if t.lower_ == "too" and t.dep_ == "advmod"), None)
                head_mod = next((t for t in tokens if t != too_tok and t.pos_ in ("ADJ", "ADV")), None)
                to_tok = next((t for t in tokens if t.lower_ == "to" and t.dep_ == "aux"), None)
                inf_v = to_tok.head if to_tok else None
                if not (
                    too_tok and head_mod and to_tok and inf_v
                    and too_tok.i < head_mod.i < to_tok.i < inf_v.i
                    and (head_mod.i - too_tok.i) <= 2
                    and (to_tok.i - head_mod.i) <= 5
                ):
                    continue

            # Semantic validation for nonfinite participial adjunct and parataxis verb stacking:
            # Must NOT be introduced by interrogative/subordinating adverbs/marks like 'why', 'how', 'when', 'if', 'because'
            # Must NOT have finite auxiliary verbs (e.g. 'was presented' -> finite passive, not nonfinite participle;
            # note that non-finite 'having' or 'being' as in 'Having seen...' or 'Being delayed...' are valid non-finite auxiliaries!)
            if string_id in ("nonfinite_participial_adjunct", "parataxis_verb_stacking"):
                tokens = [doc[i] for i in token_indices]
                part_v = next((t for t in tokens if t.dep_ == "advcl" and t.tag_ in ("VBG", "VBN")), None)
                main_v = next((t for t in tokens if t != part_v and t.pos_ in ("VERB", "AUX")), None)
                if not part_v:
                    continue
                if part_v:
                    if part_v.tag_ == "VBG" and part_v.head and part_v.head.lemma_.lower() == "be":
                        continue
                    has_subordinator = any(
                        child.dep_ == "mark"
                        or (child.dep_ == "advmod" and child.lemma_.lower() in ("why", "how", "when", "where"))
                        for child in part_v.children
                    )
                    has_finite_aux = any(
                        child.dep_ in ("aux", "auxpass") and child.lower_ not in ("having", "being")
                        for child in part_v.children
                    )
                    # If part_v has a mark or adverbial subordinator, or finite auxiliary, it is not a bare nonfinite participial adjunct
                    if has_subordinator or has_finite_aux:
                        continue
                    # Also check if it's introduced by a 'why/how' attached to its head
                    if part_v.head and any(c.lemma_.lower() in ("why", "how", "that") and c.i < part_v.i for c in part_v.head.children):
                        continue
                    # Post-positioned participial adjuncts ('[S] + [VP], [V-ing Phrase]') require a comma boundary
                    # separating them from the matrix clause (preventing uncommaed V-ing complements like 'have trouble sleeping',
                    # 'go shopping', or 'spend time reading' from being misparsed as clausal adjuncts).
                    if part_v.tag_ == "VBG" and part_v.head and part_v.i > part_v.head.i:
                        if not any(t.text == "," for t in doc[part_v.head.i : part_v.i]):
                            continue
                    # Reject attributive adjectives misparsed as advcl (e.g. 'their sweet, loving Zoey back')
                    if part_v.i + 1 < len(doc) and doc[part_v.i + 1].pos_ in ("NOUN", "PROPN") and doc[part_v.i + 1].dep_ in ("dobj", "pobj", "nsubj", "attr"):
                        continue
                    has_verbal_dep = any(
                        c.dep_ in ("dobj", "prep", "advmod", "acomp", "xcomp", "ccomp", "prt", "agent", "npadvmod", "oprd", "conj")
                        for c in part_v.children
                    )
                    if not has_verbal_dep:
                        continue
                    # If the matrix verb has no genuine pre-verbal subject (or its only subject is inside the V-ing subtree),
                    # a fronted VBG clause (e.g. "Having a child... or volunteering... is...") is a Gerundial Subject Nominalization!
                    prev_ok_for_gerund = (
                        part_v.i == 0
                        or doc[part_v.i - 1].text.lower() in (",", ";", ":", '"', "'", "why", "how", "that", "and", "but", "or")
                    ) and not (part_v.i > 0 and doc[part_v.i - 1].pos_ in ("NOUN", "PROPN", "PRON"))
                    if main_v and part_v.tag_ == "VBG" and part_v.i < main_v.i and prev_ok_for_gerund:
                        part_subtree = set(part_v.subtree)
                        has_independent_subj = any(
                            c.dep_ in ("nsubj", "nsubjpass", "expl") and c not in part_subtree
                            for c in main_v.children
                        )
                        if not has_independent_subj:
                            string_id = "gerund_subject_nominalization"
                            pattern_meta = {
                                "category": "Information Packaging",
                                "priority": 82,
                                "name": "Gerundial Subject Nominalization",
                            }
                            base_formula = "[V-ing / Gerund Phrase] + [Predicate Verb] + [Complement/Object]"

            # Topological & BBI validation for mandative_subjunctive:
            # Verify mandative trigger via BBI L_subj/that_subj (with offline core fallback)
            # and strictly require subjunctive morphology (should + VB, bare be, or bare active VB).
            if string_id == "mandative_subjunctive":
                tokens = [doc[i] for i in token_indices]
                that_tok = next((t for t in tokens if t.lower_ == "that" and t.dep_ == "mark"), None)
                clause_tok = that_tok.head if that_tok else None
                if not clause_tok:
                    continue
                subj_tok = next(
                    (c for c in clause_tok.children if c.dep_ in ("nsubj", "nsubjpass", "expl", "csubj")),
                    None,
                )
                if not subj_tok:
                    continue

                adj_trig = next((t for t in tokens if t.pos_ == "ADJ" and t.dep_ == "acomp"), None)
                noun_trig = next((t for t in tokens if t.pos_ == "NOUN" and t != clause_tok), None)
                verb_trig = next((t for t in tokens if t.pos_ == "VERB" and t != clause_tok), None)

                _CORE_SUBJ_VERBS = {
                    "insist", "suggest", "demand", "recommend", "require", "propose",
                    "order", "urge", "advise", "request", "command", "mandate",
                }
                _CORE_SUBJ_NOUNS = {
                    "requirement", "demand", "suggestion", "recommendation", "proposal",
                    "insistence", "order", "request", "command", "directive", "motion", "resolution",
                }
                _CORE_SUBJ_ADJS = {
                    "essential", "vital", "crucial", "imperative", "important",
                    "necessary", "urgent", "advisable", "desirable", "preferable",
                }

                trigger_ok = False
                try:
                    from .linguistics import LinguisticEngine
                    pedlex_off = LinguisticEngine._is_ldoce_disabled()
                except Exception:
                    pedlex_off = True

                if adj_trig:
                    t_lem = adj_trig.lemma_.lower()
                    if pedlex_off:
                        trigger_ok = t_lem in _CORE_SUBJ_ADJS
                    else:
                        bbi = LinguisticEngine.get_bbi_valency(t_lem, "adjective")
                        trigger_ok = bool(bbi and "that_subj" in (bbi.get("comp_patterns") or []))
                elif noun_trig:
                    t_lem = noun_trig.lemma_.lower()
                    if pedlex_off:
                        trigger_ok = t_lem in _CORE_SUBJ_NOUNS
                    else:
                        bbi = LinguisticEngine.get_bbi_valency(t_lem, "noun")
                        trigger_ok = bool(bbi and "that_subj" in (bbi.get("comp_patterns") or []))
                elif verb_trig:
                    t_lem = verb_trig.lemma_.lower()
                    if pedlex_off:
                        trigger_ok = t_lem in _CORE_SUBJ_VERBS
                    else:
                        bbi = LinguisticEngine.get_bbi_valency(t_lem, "verb")
                        trigger_ok = bool(bbi and "L_subj" in (bbi.get("verb_codes") or []))

                if not trigger_ok:
                    continue

                aux_children = [c for c in clause_tok.children if c.dep_ in ("aux", "auxpass")]
                other_modals = any(
                    c.tag_ == "MD" and c.lower_ != "should" for c in aux_children
                )
                if other_modals:
                    continue

                is_should_subj = any(c.lower_ == "should" and c.dep_ == "aux" for c in aux_children)
                is_bare_be_subj = (
                    (clause_tok.lower_ == "be" and clause_tok.tag_ == "VB")
                    or any(c.lower_ == "be" and c.tag_ == "VB" and c.dep_ in ("auxpass", "aux") for c in aux_children)
                )
                is_bare_active_subj = False
                if not aux_children:
                    if clause_tok.tag_ == "VB":
                        is_bare_active_subj = True
                    elif (
                        clause_tok.tag_ == "VBP"
                        and clause_tok.text.lower() == clause_tok.lemma_.lower()
                        and (
                            subj_tok.tag_ in ("NN", "NNP")
                            or subj_tok.lower_ in (
                                "he", "she", "it", "everyone", "everybody",
                                "someone", "anyone", "nobody", "each", "one",
                            )
                        )
                    ):
                        is_bare_active_subj = True
                    elif (
                        any(c.lower_ == "not" and c.dep_ == "neg" for c in clause_tok.children)
                        and clause_tok.tag_ in ("VB", "VBP")
                    ):
                        is_bare_active_subj = True

                if not (is_should_subj or is_bare_be_subj or is_bare_active_subj):
                    continue

            # Topological & BBI validation for complex_transitive_adj_complement:
            # Core 6 verbs work unconditionally; extended verbs require BBI verb_codes N or M.
            if string_id == "correlative_comparative_the_the":
                _comp_the_idxs = [
                    i for i in range(len(doc) - 1)
                    if doc[i].lower_ == "the"
                    and (
                        doc[i + 1].tag_ in ("JJR", "RBR")
                        or doc[i + 1].lower_ in (
                            "more", "less", "further", "farther", "better", "worse",
                            "sooner", "faster", "harder", "higher", "lower", "longer",
                            "older", "bigger", "smaller", "closer", "easier", "greater",
                        )
                    )
                ]
                if len(_comp_the_idxs) < 2 or not any(
                    t.text == "," for t in doc[_comp_the_idxs[0] + 1 : _comp_the_idxs[-1]]
                ):
                    continue

            if string_id == "preparatory_object_it_clause":
                tokens = [doc[i] for i in token_indices]
                main_v = tokens[0]
                it_tok = next((t for t in tokens if t.lower_ == "it"), None)
                prep_tok = next((t for t in tokens if t.dep_ == "prep"), None)
                that_tok = next((t for t in tokens if t.lower_ == "that" and t.dep_ == "mark"), None)
                granted_tok = next((t for t in tokens if t.lower_ == "granted"), None)
                clause_mark = next((t for t in tokens if t.lower_ in ("if", "when")), None)
                if not it_tok:
                    continue
                if granted_tok:
                    if not (
                        main_v.i < it_tok.i < granted_tok.i
                        and granted_tok.i + 1 < len(doc)
                        and doc[granted_tok.i + 1].lower_ == "that"
                    ):
                        continue
                elif main_v.lemma_.lower() == "owe" and that_tok:
                    if not (main_v.i < it_tok.i < that_tok.i):
                        continue
                elif prep_tok and that_tok:
                    if not (main_v.i < prep_tok.i < it_tok.i and it_tok.i + 1 == that_tok.i):
                        continue
                elif clause_mark:
                    _AFF_IT_VERBS = {"appreciate", "hate", "love", "like", "dislike", "prefer", "resent", "enjoy"}
                    if not (
                        it_tok.i + 1 == clause_mark.i
                        and (main_v.lemma_.lower() in _AFF_IT_VERBS or main_v.text.lower().startswith("hate"))
                    ):
                        continue
                else:
                    continue

            if string_id == "complex_transitive_adj_complement":
                tokens = [doc[i] for i in token_indices]
                verb_tok = next((t for t in tokens if t.pos_ in ("VERB", "AUX")), None)
                if not verb_tok:
                    continue
                v_lemma = verb_tok.lemma_.lower()
                if v_lemma not in {"make", "find", "render", "keep", "leave", "consider"}:
                    try:
                        from .linguistics import LinguisticEngine
                        bbi = LinguisticEngine.get_bbi_valency(v_lemma, "verb")
                        v_codes = set((bbi or {}).get("verb_codes") or [])
                        if not (v_codes & {"N", "M"}):
                            continue
                    except Exception:
                        continue

            # Topological validation for shell_noun_complement:
            # Verify syntactically (and via BBI that_clause / strict PedLex [that] attestation)
            # that the clause is an appositive complement rather than a relative, temporal/manner, or resultative clause.
            if string_id == "shell_noun_complement":
                tokens = [doc[i] for i in token_indices]
                shell_tok = next((t for t in tokens if t.pos_ == "NOUN"), None)
                comp_tok = next((t for t in tokens if t != shell_tok), None)
                if not shell_tok or not comp_tok:
                    continue
                if any(c.lower_ in ("such", "so") for c in shell_tok.children):
                    continue
                sh_lemma = shell_tok.lemma_.lower()
                # Exclude fixed subordinating conjunction ("in order that") and it-cleft ("by chance that")
                if (sh_lemma == "order" and shell_tok.head.lower_ == "in") or (
                    sh_lemma == "chance" and shell_tok.head.lower_ == "by"
                ):
                    continue
                _NON_SHELL_RELADV_NOUNS = {
                    "time", "day", "year", "month", "week", "hour", "moment", "minute", "second",
                    "night", "morning", "evening", "afternoon", "way", "manner", "place", "point",
                    "extent", "degree", "case", "instance", "spot", "area", "region", "period",
                }
                if sh_lemma in _NON_SHELL_RELADV_NOUNS:
                    continue
                _CONCRETE_PHYSICAL_LEXFILES = {
                    "noun.artifact", "noun.object", "noun.substance", "noun.body",
                    "noun.animal", "noun.plant", "noun.food", "noun.person",
                }
                try:
                    from .linguistics import LinguisticEngine
                    wn = LinguisticEngine.get_wordnet()
                    if wn:
                        _sh_syns = wn.synsets(sh_lemma, pos="n")
                        if _sh_syns and getattr(_sh_syns[0], "lexfile", lambda: "")() in _CONCRETE_PHYSICAL_LEXFILES:
                            continue
                except Exception:
                    pass
                # Reject relative clauses whose subject is a relative pronoun (e.g. "things that fascinate...")
                if any(
                    c.dep_ in ("nsubj", "nsubjpass") and c.lower_ in ("that", "which", "who", "whom")
                    for c in comp_tok.children
                ):
                    continue
                has_comp_subj = any(
                    c.dep_ in ("nsubj", "nsubjpass", "expl", "csubj")
                    and c.lower_ not in ("that", "which", "who", "whom")
                    for c in comp_tok.children
                )
                of_prep = next((c for c in shell_tok.children if c.dep_ == "prep" and c.lower_ == "of"), None)
                has_of_gerund = bool(
                    of_prep is not None
                    and comp_tok.dep_ == "pcomp"
                    and comp_tok.head == of_prep
                    and comp_tok.tag_ == "VBG"
                )
                if not has_comp_subj and not has_of_gerund:
                    continue

                has_mark = any(
                    c.dep_ == "mark" and c.lower_ in ("that", "whether")
                    for c in comp_tok.children
                )
                has_saturated_obj = (
                    any(c.dep_ == "dobj" and c.lower_ == "that" for c in comp_tok.children)
                    and any(
                        c.dep_ in ("dobj", "attr", "acomp", "ccomp") and c.lower_ != "that"
                        for c in comp_tok.children
                    )
                )

                is_attested_shell_noun = False
                pedlex_disabled = False
                try:
                    from .linguistics import LinguisticEngine
                    pedlex_disabled = LinguisticEngine._is_ldoce_disabled()
                    if not pedlex_disabled:
                        bbi = LinguisticEngine.get_bbi_valency(sh_lemma, "noun")
                        if bbi and (set(bbi.get("comp_patterns") or []) & {"that_clause", "that_subj"}):
                            is_attested_shell_noun = True
                        else:
                            ent = LinguisticEngine.get_ldoce_entry(sh_lemma) or {}
                            _n_that_re = re.compile(rf"\b{re.escape(sh_lemma)}\s*\(?that\b")
                            for s_item in (ent.get("senses") or []):
                                gram_s = str(s_item.get("grammar") or "").lower()
                                if "that" in gram_s:
                                    is_attested_shell_noun = True
                                    break
                                for p_item in (s_item.get("patterns") or []) + (s_item.get("gramexa") or []):
                                    p_str = (
                                        str(p_item.get("pattern") if isinstance(p_item, dict) else p_item).lower()
                                    )
                                    if _n_that_re.search(p_str):
                                        is_attested_shell_noun = True
                                        break
                                if is_attested_shell_noun:
                                    break
                except Exception:
                    pedlex_disabled = True

                if not has_of_gerund:
                    if not (has_mark or has_saturated_obj or (is_attested_shell_noun and any(c.lower_ == "that" for c in comp_tok.children))):
                        continue
                    if not pedlex_disabled and not is_attested_shell_noun and sh_lemma != "difference":
                        continue

            # Topological validation for absolute construction:
            # The independent participial construction must NOT be introduced by subordinating conjunctions (mark)
            # and should not have auxiliary verbs (like "was exhausted") which indicate a finite subordinate clause.
            if string_id == "absolute_construction":
                tokens = [doc[i] for i in token_indices]
                abs_v = next((t for t in tokens if t.dep_ in ("advcl", "acl", "pcomp") and t.tag_ in ("VBG", "VBN")), None)
                if not abs_v:
                    continue
                has_subordinator = any(child.dep_ == "mark" for child in abs_v.children)
                has_aux = any(child.dep_ in ("aux", "auxpass") and child.lower_ not in ("having", "being") for child in abs_v.children)
                if has_subordinator or has_aux:
                    continue
                main_v = next((t for t in tokens if t != abs_v and t.pos_ in ("VERB", "AUX")), None)
                abs_subj = next((t for t in tokens if t != abs_v and t != main_v and t.dep_ in ("nsubj", "nsubjpass")), None)
                if not main_v or not abs_subj:
                    continue
                if not any(c.dep_ in ("nsubj", "nsubjpass", "expl", "csubj") and c != abs_subj for c in main_v.children):
                    continue

            if string_id == "correlative_not_only_but_also":
                tokens = [doc[i] for i in token_indices]
                neg_tok = next((t for t in tokens if t.lemma_.lower() == "not"), None)
                cc_tok = next((t for t in tokens if t.lemma_.lower() == "but"), None)
                if not neg_tok or not cc_tok or neg_tok.i >= cc_tok.i:
                    continue
                next_after_neg = doc[neg_tok.i + 1].lower_ if neg_tok.i + 1 < len(doc) else ""
                if next_after_neg not in ("only", "merely", "just", "simply"):
                    continue

            if string_id == "pseudo_cleft_what_be":
                tokens = [doc[i] for i in token_indices]
                cop_tok = next((t for t in tokens if t.lemma_ == "be"), None)
                what_tok = next((t for t in tokens if t.lower_ == "what"), None)
                focal_tok = next((t for t in tokens if t != cop_tok and t != what_tok and t.dep_ in ("ccomp", "attr", "acomp", "xcomp")), None)
                if not cop_tok or not what_tok or not focal_tok or not (what_tok.i < cop_tok.i < focal_tok.i):
                    continue

            if string_id == "piedpipe_prep_rel":
                tokens = [doc[i] for i in token_indices]
                ant_tok = tokens[0] if tokens else None
                rel_v = next((t for t in tokens if t.dep_ in ("relcl", "acl")), None)
                prep_tok = next((t for t in tokens if t.dep_ in ("prep", "agent")), None)
                pron_tok = next((t for t in tokens if t.lemma_.lower() in ("which", "whom", "whose")), None)
                if not (ant_tok and rel_v and prep_tok and pron_tok and ant_tok.i < prep_tok.i < pron_tok.i < rel_v.i):
                    continue

            if string_id == "evaluative_dummy_it_subject":
                tokens = [doc[i] for i in token_indices]
                cop_tok = next((t for t in tokens if t.lemma_ in ("be", "remain", "seem", "appear", "prove", "become")), None)
                eval_tok = next((t for t in tokens if t != cop_tok and t.dep_ in ("acomp", "attr", "oprd") and t.pos_ in ("ADJ", "NOUN")), None)
                ext_tok = next((t for t in tokens if t != cop_tok and t != eval_tok and t.dep_ in ("ccomp", "csubj", "xcomp")), None)
                if not cop_tok or not eval_tok or not ext_tok or ext_tok.i <= eval_tok.i:
                    continue
                _AMBIENT_PREDS = {
                    "daylight", "dark", "night", "morning", "afternoon", "evening", "noon", "midnight",
                    "dawn", "dusk", "winter", "summer", "spring", "autumn", "fall", "cold", "hot", "warm",
                    "cool", "sunny", "rainy", "snowy", "windy", "cloudy", "late", "early", "o'clock"
                }
                if eval_tok.lemma_.lower() in _AMBIENT_PREDS:
                    continue
                if any(c.dep_ == "advmod" and c.lower_ in ("when", "where") for c in cop_tok.children):
                    continue
                if ext_tok.tag_ in ("VBG", "VBN"):
                    continue
                has_to_or_comp = any(
                    (c.lower_ == "to" and c.dep_ in ("aux", "mark"))
                    or (c.lower_ in ("that", "whether", "if", "how", "why", "what", "who") and c.dep_ in ("mark", "advmod", "nsubj", "dobj"))
                    for c in ext_tok.children
                ) or any(
                    t.lower_ in ("that", "to", "whether")
                    for t in doc[eval_tok.i + 1 : ext_tok.i + 1]
                )
                if not has_to_or_comp:
                    continue

            if string_id == "causative_bare_infinitive":
                if re.search(r"\bwhat\s+makes?\s+(?:you|me|us|them|him|her)\s+think\b", doc.text, re.I):
                    continue
                tokens_c = [doc[i] for i in token_indices]
                caus_v = next((t for t in tokens_c if t.lemma_.lower() == "let"), None)
                if caus_v and any(t.lower_ in ("us", "'s") for t in tokens_c if t != caus_v):
                    continue
                inf_tok = next((t for t in tokens_c if t.dep_ in ("ccomp", "xcomp") and t.tag_ == "VB"), None)
                caus_tok = next((t for t in tokens_c if t != inf_tok and t.pos_ in ("VERB", "AUX")), None)
                if not caus_tok or not inf_tok or inf_tok.i <= caus_tok.i:
                    continue
                c_lem = caus_tok.lemma_.lower()
                if c_lem not in ("make", "let", "have"):
                    if c_lem == "know":
                        continue
                    try:
                        from .linguistics import LinguisticEngine
                        bbi = LinguisticEngine.get_bbi_valency(c_lem, "verb")
                        if not (bbi and "I" in (bbi.get("verb_codes") or [])):
                            continue
                    except Exception:
                        continue
                if any(c.dep_ in ("aux", "auxpass", "mark") for c in inf_tok.children) or any(
                    t.lower_ == "to" for t in doc[caus_tok.i + 1 : inf_tok.i]
                ):
                    continue
                if not any(
                    (t.dep_ == "dobj" and t.head == caus_tok) or (t.dep_ in ("nsubj", "nsubjpass") and t.head == inf_tok)
                    for t in doc[caus_tok.i + 1 : inf_tok.i]
                ):
                    continue

            if string_id == "complex_transitive_adj_complement":
                tokens = [doc[i] for i in token_indices]
                v_tok = next((t for t in tokens if t.lemma_.lower() in ("make", "find", "render", "keep", "leave", "consider")), None)
                comp_tok = next((t for t in tokens if t != v_tok and t.dep_ in ("oprd", "ccomp", "acomp")), None)
                if v_tok and comp_tok:
                    if comp_tok.i <= v_tok.i or comp_tok.i - v_tok.i > 6:
                        continue
                    if comp_tok.dep_ == "conj" or (comp_tok.i > 0 and doc[comp_tok.i - 1].lower_ in ("and", "or", "but")):
                        continue
                    span_between = doc[v_tok.i + 1 : comp_tok.i]
                    if any(t.lower_ in ("because", "since", "although", "though", "while", "when", "if", "especially", "including", ";") for t in span_between):
                        continue
                    if comp_tok.pos_ == "NOUN" and any(t.lower_ in ("of", "especially") for t in span_between):
                        continue

            if string_id in ("inanimate_subject_packaging", "inanimate_causation_enablement"):
                tokens = [doc[i] for i in token_indices]
                subj_tok = next((t for t in tokens if t.dep_ in ("nsubj", "nsubjpass") and t.pos_ in ("NOUN", "PROPN")), None)
                if subj_tok:
                    from .linguistics import LinguisticEngine
                    s_lem = subj_tok.lemma_.lower()
                    if subj_tok.ent_type_ == "PERSON" or LinguisticEngine.is_human_noun(s_lem, include_groups=True):
                        continue
                if string_id == "inanimate_subject_packaging":
                    ccomp_tok = next((t for t in tokens if t.dep_ == "ccomp"), None)
                    if (
                        not ccomp_tok
                        or ccomp_tok.pos_ not in ("VERB", "AUX")
                        or not any(c.lower_ == "that" and c.dep_ == "mark" for c in ccomp_tok.children)
                    ):
                        continue

            if string_id == "correlative_comparative_as_as":
                tokens = [doc[i] for i in token_indices]
                head_mod = next((t for t in tokens if t.pos_ in ("ADJ", "ADV") and t.lower_ != "as"), None)
                as_toks = sorted([t for t in tokens if t.lower_ == "as"], key=lambda t: t.i)
                if not head_mod or len(as_toks) < 2:
                    continue
                as_left, as_right = as_toks[0], as_toks[-1]
                if not (as_left.i < head_mod.i < as_right.i) or (as_right.i - as_left.i) > 4:
                    continue
                if head_mod.lower_ in ("long", "well", "far", "soon"):
                    continue

            if string_id == "passive_voice_agentless":
                tokens = [doc[i] for i in token_indices]
                pass_v = next((t for t in tokens if t.pos_ == "VERB" and t.tag_ == "VBN"), None)
                if not pass_v:
                    continue
                if (
                    pass_v.text.lower() == "used"
                    and pass_v.i + 1 < len(doc)
                    and doc[pass_v.i + 1].text.lower() == "to"
                ):
                    continue
                has_by_agent = any(c.dep_ == "agent" for c in pass_v.children)
                if not has_by_agent:
                    from .linguistics import LinguisticEngine
                    if LinguisticEngine.is_stative_participle(pass_v.text.lower(), pass_v.lemma_.lower()):
                        continue

            # Resolve dynamic slots based on actual tokens in the sentence
            resolved_formula = self._resolve_formula(string_id, base_formula, doc, token_indices)
            seen_ids.add(string_id)
            matched_span = ""
            if token_indices:
                span_txt = re.sub(r"\s+", " ", doc[min(token_indices) : max(token_indices) + 1].text).strip()
                matched_span = span_txt[:137] + "..." if len(span_txt) > 140 else span_txt

            matched_results.append({
                "pattern_id": string_id,
                "category": pattern_meta.get("category", "Information Packaging"),
                "priority": pattern_meta.get("priority", 50),
                "name": pattern_meta.get("name", "Syntactic Pattern"),
                "formula": resolved_formula,
                "token_indices": token_indices,
                "matched_tokens": [doc[i].text for i in token_indices],
                "matched_span": matched_span,
            })

        # Suppress subordinate relative_clause matches whose relcl verb or antecedent is part of
        # an enclosing cleft_it_be_relcl or resultative_so_such_that construction
        higher_order_tokens: Set[int] = set()
        for r in matched_results:
            if r["pattern_id"] in ("cleft_it_be_relcl", "resultative_so_such_that", "piedpipe_prep_rel", "shell_noun_complement"):
                higher_order_tokens.update(r["token_indices"])
        if higher_order_tokens:
            matched_results = [
                r for r in matched_results
                if not (r["pattern_id"] == "non_restrictive_relative_clause" and (set(r["token_indices"]) & higher_order_tokens))
            ]
        if any(r["pattern_id"] == "parataxis_verb_stacking" for r in matched_results):
            matched_results = [
                r for r in matched_results
                if r["pattern_id"] != "nonfinite_participial_adjunct"
            ]

        # Sort by priority descending
        matched_results.sort(key=lambda x: x["priority"], reverse=True)
        return matched_results

    def _resolve_formula(self, pattern_id: str, base_formula: str, doc: spacy.tokens.Doc, token_indices: List[int]) -> str:
        """Dynamically adapts the COBUILD formula to the sentence's actual lexical triggers."""
        try:
            tokens = [doc[i] for i in token_indices]
            if pattern_id == "fronted_negative_inversion":
                if any(t.lower_ == "only" for t in tokens):
                    return "Only + [Adverbial] + [Aux] + [Subject] + [VP]"
                neg_conj = next((t for t in tokens if t.lower_ in ("neither", "nor")), None)
                if neg_conj:
                    return f"{neg_conj.text.capitalize()} + [Aux/be] + [Subject] + [VP]"
                neg_adv = next((t for t in tokens if t.dep_ in ("advmod", "neg")), tokens[0])
                return f"{neg_adv.text.capitalize()} + [aux/be] + [Subject] + [VP]"
            elif pattern_id == "degree_result_too_to":
                head_mod = next((t for t in tokens if t.pos_ in ("ADJ", "ADV") and t.lower_ != "too"), None)
                to_tok = next((t for t in tokens if t.lower_ == "to" and t.dep_ == "aux"), None)
                if head_mod and to_tok and any(t.lower_ == "for" for t in doc[head_mod.i + 1 : to_tok.i]):
                    return "[S] + [be/V] + too + [Adj/Adv] + for [sb] + to + [VP]"
                return "[S] + [be/V] + too + [Adj/Adv] + to + [VP]"
            elif pattern_id == "purpose_clausal":
                if any(t.lower_ == "order" for t in tokens):
                    return "[Main Clause] + in order that + [Purpose Clause]"
                return "[Main Clause] + so that + [Purpose Clause]"
            elif pattern_id == "manner_analogy_as_if":
                if_tok = next((t for t in tokens if t.lower_ in ("if", "though") and t.dep_ == "mark"), None)
                kw = if_tok.lower_ if if_tok else "if"
                return f"[Subject] + [VP] + as {kw} + [Clause]"
            elif pattern_id == "resultative_so_such_that":
                has_such = any(t.lower_ == "such" for t in tokens)
                if has_such:
                    if doc and doc[0].lower_ == "such":
                        return "Such + [be] + [NP] + that + [Result Clause]"
                    return "[S] + [be/V] + such + [NP] + that + [Result Clause]"
                return "[S] + [be/V] + so + [Adj/Adv] + that + [Result Clause]"
            elif pattern_id == "concession_clausal":
                no_tok = next((t for t in tokens if t.lower_ == "no"), None)
                matter_tok = next((t for t in tokens if t.lower_ == "matter"), None)
                if no_tok and matter_tok and matter_tok.i + 1 < len(doc):
                    wh_w = doc[matter_tok.i + 1].lower_
                    return f"No matter {wh_w} + [Clause], [Subject] + [VP]"
                if any(t.lower_ == "however" for t in tokens):
                    return "However + [Adj/Adv] + [Subject] + [VP], [Main Clause]"
                marker = next((t for t in tokens if t.dep_ in ("mark", "advmod")), tokens[0])
                if marker.lower_ == "whether":
                    return "Whether + [Clause A] + or + [B], [Main Clause]"
                sub_v = next((t for t in tokens if t != marker and t.dep_ == "advcl"), None)
                main_v = next((t for t in tokens if t != marker and t != sub_v), None)
                next_tok = doc[marker.i + 1].lower_ if marker.i + 1 < len(doc) else ""
                prev_tok = doc[marker.i - 1].lower_ if marker.i > 0 else ""
                if marker.lower_ == "even" and next_tok in ("if", "though"):
                    m_str = f"Even {next_tok}"
                elif prev_tok == "even" and marker.lower_ in ("if", "though"):
                    m_str = f"Even {marker.lower_}"
                else:
                    m_str = marker.text.capitalize()
                if main_v and marker.i > main_v.i and marker.lemma_.lower() in ("while", "whereas"):
                    return f"[Subject] + [VP], {marker.lower_} + [Clause]"
                return f"{m_str} + [Clause], [Subject] + [VP]"
            elif pattern_id == "correlative_temporal_no_sooner":
                if any(t.lower_ == "sooner" for t in tokens):
                    return "[Subject] + no sooner + [VP] + than + [Clause]"
                return "[Subject] + hardly/scarcely + [VP] + when + [Clause]"
            elif pattern_id == "conditional_clausal":
                doc_text_low = doc.text.lower()
                if "so long as" in doc_text_low:
                    return "So long as + [Clause], [Subject] + [VP]"
                if "as long as" in doc_text_low:
                    return "As long as + [Clause], [Subject] + [VP]"
                if "provided that" in doc_text_low:
                    return "Provided that + [Clause], [Subject] + [VP]"
                if "on condition that" in doc_text_low:
                    return "On condition that + [Clause], [Subject] + [VP]"
                marker = next((t for t in tokens if t.dep_ == "mark"), tokens[0])
                prev_tok = doc[marker.i - 1].lower_ if marker.i > 0 else ""
                if prev_tok == "even" and marker.lower_ == "if":
                    return "Even if + [Clause], [Subject] + [VP]"
                return f"{marker.text.capitalize()} + [Clause], [Subject] + [VP]"
            elif pattern_id == "propositional_encapsulation_which":
                interp = next((t for t in tokens if t.pos_ in ("VERB", "AUX")), None)
                v_lemma = interp.lemma_.lower() if interp else "suggest"
                if v_lemma.endswith("y") and len(v_lemma) > 1 and v_lemma[-2] not in "aeiou":
                    v_3sg = f"{v_lemma[:-1]}ies"
                elif v_lemma.endswith(("s", "sh", "ch", "x", "z", "o")):
                    v_3sg = f"{v_lemma}es"
                else:
                    v_3sg = f"{v_lemma}s"
                return f", which + {v_3sg} + that + [Proposition Clause]"
            elif pattern_id == "shell_noun_complement":
                shell = next((t for t in tokens if t.pos_ == "NOUN"), None)
                n_lemma = shell.lemma_.lower() if shell else "fact"
                return f"The + {n_lemma} + that/of + [Proposition Clause]"
            elif pattern_id == "piedpipe_prep_rel":
                prep_tok = next((t for t in tokens if t.dep_ in ("prep", "agent")), None)
                pron_tok = next((t for t in tokens if t.lemma_.lower() in ("which", "whom", "whose")), None)
                p_str = prep_tok.lower_ if prep_tok else "in"
                w_str = pron_tok.lower_ if pron_tok else "which"
                return f"[NP] + {p_str} + {w_str} + [Clause]"
            elif pattern_id == "pseudo_cleft_what_be":
                focal_tok = next((t for t in tokens if t.dep_ in ("ccomp", "attr", "acomp", "xcomp")), None)
                if focal_tok and any(c.lower_ == "that" and c.dep_ == "mark" for c in focal_tok.children):
                    return "What + [Clause] + is/was + that + [Clause]"
                return "What + [Clause] + is/was + [Focal Element]"
            elif pattern_id == "mandative_subjunctive":
                that_tok = next((t for t in tokens if t.lower_ == "that" and t.dep_ == "mark"), None)
                clause_tok = that_tok.head if that_tok else None
                has_should = bool(
                    clause_tok and any(c.lower_ == "should" and c.dep_ == "aux" for c in clause_tok.children)
                )
                aux_slot = "should + [Base Verb]" if has_should else "[Base Verb]"
                adj_tok = next((t for t in tokens if t.pos_ == "ADJ" and t.dep_ == "acomp"), None)
                noun_tok = next((t for t in tokens if t.pos_ == "NOUN" and t != clause_tok), None)
                verb_tok = next((t for t in tokens if t.pos_ == "VERB" and t != clause_tok), None)
                if adj_tok:
                    return f"It + [be] + {adj_tok.lemma_.lower()} + that + [Subject] + {aux_slot}"
                if noun_tok:
                    return f"The + {noun_tok.lemma_.lower()} + that + [Subject] + {aux_slot}"
                v_lem = verb_tok.lemma_.lower() if verb_tok else "suggest"
                return f"[Subject] + {v_lem} + that + [Subject] + {aux_slot}"
            elif pattern_id == "preparatory_object_it_clause":
                main_v = tokens[0]
                prep_tok = next((t for t in tokens if t.dep_ == "prep"), None)
                clause_mark = next((t for t in tokens if t.lower_ in ("if", "when")), None)
                if any(t.lower_ == "granted" for t in tokens):
                    return "[Subject] + take it for granted + that + [Clause]"
                if main_v.lemma_.lower() == "owe":
                    return "[Subject] + owe it to [sb] + that + [Clause]"
                if prep_tok:
                    return f"[Subject] + {main_v.lemma_.lower()} {prep_tok.lower_} it + that + [Clause]"
                if clause_mark:
                    v_lem = "hate" if main_v.text.lower().startswith("hate") else main_v.lemma_.lower()
                    return f"[Subject] + {v_lem} it + {clause_mark.lower_} + [Clause]"
                return base_formula
            elif pattern_id == "complex_transitive_adj_complement":
                caus = next((t for t in tokens if t.pos_ in ("VERB", "AUX")), None)
                v_lemma = caus.lemma_.lower() if caus else "make"
                comp = next((t for t in tokens if t != caus and t.dep_ in ("oprd", "ccomp", "acomp")), None)
                comp_slot = "[Noun/NP]" if comp and comp.pos_ in ("NOUN", "PROPN") else "[Adj]"
                return f"[Subject] + {v_lemma} + [Object] + {comp_slot}"
            elif pattern_id == "causative_bare_infinitive":
                caus = next((t for t in tokens if t.pos_ in ("VERB", "AUX") and t.dep_ not in ("ccomp", "xcomp")), None)
                v_lemma = caus.lemma_.lower() if caus else "make"
                return f"[Subject] + {v_lemma} + [Object] + [Bare Infinitive]"
            elif pattern_id == "non_restrictive_relative_clause":
                rel_pron = next((t for t in tokens if t.lemma_.lower() in ("which", "who", "whom", "whose", "that")), None)
                pron_str = rel_pron.text.lower() if rel_pron else "which/who"
                antecedent = next((t for t in tokens if t.dep_ != "relcl" and t.pos_ in ("NOUN", "PROPN", "PRON")), None)
                has_comma = False
                if rel_pron and rel_pron.i > 0:
                    prev_tok = doc[rel_pron.i - 1]
                    if prev_tok.text == ",":
                        has_comma = True
                if has_comma:
                    return f"[NP], {pron_str} + [VP]"
                else:
                    return f"[NP] + {pron_str} + [VP]"
            elif pattern_id == "nonfinite_participial_adjunct":
                part = next((t for t in tokens if t.dep_ == "advcl" and t.tag_ in ("VBG", "VBN")), None)
                if part:
                    has_having = any(c.dep_ in ("aux", "auxpass") and c.lower_ == "having" for c in part.children)
                    has_being = any(c.dep_ in ("aux", "auxpass") and c.lower_ == "being" for c in part.children)
                    if has_having:
                        v_type = "Having + V-ed"
                    elif has_being:
                        v_type = "Being + V-ed"
                    elif part.tag_ == "VBG":
                        v_type = "V-ing"
                    else:
                        v_type = "V-ed"
                    main_v = next((t for t in tokens if t != part and t.pos_ in ("VERB", "AUX")), None)
                    if main_v and part.i < main_v.i:
                        return f"[{v_type} Phrase], [Subject] + [VP]"
                    else:
                        return f"[Subject] + [VP], [{v_type} Phrase]"
            elif pattern_id == "cleft_it_be_relcl":
                return "It + [be] + [Focal Element] + that/who + [Clause]"
            elif pattern_id == "antithesis_not_but":
                not_tok = next((t for t in tokens if t.lower_ == "not"), None)
                if not_tok and not_tok.head.pos_ == "ADP":
                    return "[Subject] + [VP], not + [PrepP], but + [PrepP]"
                if not_tok and not_tok.head.lemma_ == "be":
                    return "[Subject] + [be] + not + [NP/Adj], but + [NP/Adj]"
                if not_tok and not_tok.head.pos_ == "VERB":
                    return "[Subject] + [Aux] + not + [VP], but + [VP]"
                return "[Subject] + [VP], not + [PrepP/NP], but + [PrepP/NP]"
            elif pattern_id == "evaluative_dummy_it_subject":
                return "It + [be] + [Evaluative Adj] + to-V/that + [Clause]"
            elif pattern_id == "correlative_not_only_but_also":
                if re.search(r"(?:^|[,;—–-]\s*)not\s+only\s+(?:can|could|will|would|shall|should|may|might|must|do|does|did|have|has|had|am|is|are|was|were)\b", doc.text.lower()):
                    return "Not only + [Aux] + [Subject] + [VP], but + [Subject] + [also] + [VP]"
                if re.search(r"\balso\b", doc.text.lower()):
                    return "[Subject] + not only + [VP], but also + [VP]"
                return "[Subject] + not only + [VP], but (also) + [VP]"
            elif pattern_id == "inverted_conditional_subjunctive":
                inv_tok = next((t for t in tokens if t.lower_ in ("had", "were", "should")), None)
                first_w = inv_tok.text.capitalize() if inv_tok else "Had"
                return f"{first_w} + [Subject] + [VP], [Main Clause]"
            elif pattern_id == "with_compound_construction":
                return "[S] + [VP], with + [NP] + [Participle/Adj/PrepP]"
            elif pattern_id == "absolute_construction":
                return "[NP] + [V-ing / V-ed Phrase], [Main Subject] + [Main VP]"
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
        return base_formula

