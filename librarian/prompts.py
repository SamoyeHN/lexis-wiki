import json
import re
from pathlib import Path
from typing import Dict, Tuple, Type, Union

from .schemas import (
    get_json_schema,
    VocabularyExtraction,
    ExpressionsExtraction,
    GrammarExtraction,
    SummaryExtraction,
    VocabularyQuiz,
    ReadingQuiz,
    TranslationQuiz,
    ListeningQuiz,
    VideoQuiz,
    MindMapExtraction,
    QuizQualityAuditReport,
    DiscourseClozeQuiz,
)

class Prompts:
    # Internal hard-coded schemas (Fallback)
    INTERNAL_SCHEMAS = {
        "extract_vocabulary": VocabularyExtraction,
        "extract_expressions": ExpressionsExtraction,
        "extract_grammar": GrammarExtraction,
        "extract_summary": SummaryExtraction,
        "extract_mindmap": MindMapExtraction,
        "vocabulary_quiz": VocabularyQuiz,
        "cloze_quiz": DiscourseClozeQuiz,
        "reading_quiz": ReadingQuiz,
        "translation_quiz": TranslationQuiz,
        "listening_quiz": ListeningQuiz,
        "video_quiz": VideoQuiz,
        "expert_audit": QuizQualityAuditReport,
        "expert_audit_vocabulary": QuizQualityAuditReport,
        "expert_audit_grammar": QuizQualityAuditReport,
        "expert_audit_reading": QuizQualityAuditReport,
        "expert_audit_translation": QuizQualityAuditReport,
        "expert_audit_video": QuizQualityAuditReport,
        "expert_audit_listening": QuizQualityAuditReport,
    }

    @classmethod
    def get(cls, name: str) -> Tuple[str, Union[Type, Dict]]:
        """
        Dynamically loads a prompt and schema directly from librarian/prompts/.
        1. Loads .md prompt from librarian/prompts/<name>.md.
        2. Loads .json schema from librarian/prompts/<name>.json if present.
        3. Falls back to internal Python dataclass if .json is missing.
        """
        md_path = Path(__file__).parent / "prompts" / f"{name}.md"
        json_path = Path(__file__).parent / "prompts" / f"{name}.json"
        if not md_path.exists() and name == "cloze_quiz":
            md_path = Path(__file__).parent / "prompts" / "vocabulary_quiz.md"

        # 1. Load Prompt Text (.md)
        prompt_text = ""
        if md_path.exists():
            with open(md_path, "r", encoding="utf-8") as f:
                prompt_text = f.read()
            # Strip YAML if present (for backward compatibility)
            if prompt_text.startswith("---"):
                prompt_text = re.sub(r"^---\s*\n.*?\n---\s*\n", "", prompt_text, flags=re.DOTALL)
        
        # 2. Load Schema (.json)
        schema_out = cls.INTERNAL_SCHEMAS.get(name) # Default to internal dataclass
        
        if json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    schema_out = json.load(f)
            except Exception as e:
                print(f"Warning: Failed to load JSON schema from {json_path}: {e}")

        return prompt_text.strip(), schema_out

    # Hand-managed .md prompts that have NO entry in the templates dict of
    # get_default_template (a lookup falls back to the generic stub).
    # sync_factory_from_code must SKIP regenerating their .md, otherwise it
    # would clobber the full hand-written audit prompts (incl. the 1-based
    # item_index pin) with that stub. Their .json schema is still synced.
    _HAND_MANAGED_TEMPLATES = {
        "listening_quiz",
        "expert_audit_translation",
        "expert_audit_vocabulary",
        "expert_audit_grammar",
        "expert_audit_reading",
        "expert_audit_video",
        "expert_audit_listening",
    }

    @classmethod
    def sync_factory_from_code(cls) -> Tuple[bool, str]:
        """
        Regenerates the internal factory .json and .md files based on the 
        dataclasses defined in schemas.py. Writes files only if content changes
        to preserve modification timestamps.
        """
        factory_dir = Path(__file__).parent / "prompts"
        factory_dir.mkdir(parents=True, exist_ok=True)
        
        files_updated = 0
        for name, dataclass_cls in cls.INTERNAL_SCHEMAS.items():
            json_path = factory_dir / f"{name}.json"
            if name in cls._HAND_MANAGED_TEMPLATES and json_path.exists():
                # Hand-managed modality-specific audit prompt and schema: keep
                # both existing .json (cured_question & trap_type) and .md untouched.
                continue

            # 1. Generate JSON Schema
            schema_dict = get_json_schema(dataclass_cls, include_descriptions=False)
            schema_str = json.dumps(schema_dict, indent=2, ensure_ascii=False)
            
            json_changed = True
            if json_path.exists():
                try:
                    existing_json = json_path.read_text(encoding="utf-8")
                    existing_dict = json.loads(existing_json)
                    if existing_dict == schema_dict:
                        json_changed = False
                except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                    pass
            
            if json_changed:
                with open(json_path, "w", encoding="utf-8") as f:
                    f.write(schema_str)
                files_updated += 1

        return True, f"Successfully synchronized {files_updated} factory schema files from Python code in {factory_dir}"

    @staticmethod
    def get_default_template(name: str) -> str:
        """Load prompt text directly from librarian/prompts/<name>.md (single source of truth)."""
        prompts_dir = Path(__file__).parent / "prompts"
        md_path = prompts_dir / f"{name}.md"
        if not md_path.exists() and name == "cloze_quiz":
            md_path = prompts_dir / "vocabulary_quiz.md"
        if md_path.exists():
            text = md_path.read_text(encoding="utf-8")
            if text.startswith("---"):
                text = re.sub(r"^---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL)
            return text.strip()
        return "Analyze the content.\n\nCONTENT:\n{content}\n"

    # Property redirects for compatibility (renamed to snake_case)
    @property
    def extract_vocabulary(self): return self.get("extract_vocabulary")[0]
    @property
    def extract_grammar(self): return self.get("extract_grammar")[0]
    @property
    def extract_summary(self): return self.get("extract_summary")[0]
