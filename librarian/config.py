import json
import os
from pathlib import Path
import time
from typing import Any

MAX_READING_QUESTIONS = 10

DEFAULT_CONFIG = {
    "api_type": "ollama", # "ollama", "llama_cpp", or "openai"
    "api_url": "http://localhost:11434",
    "api_key": "ollama", # Required for OpenAI
    "model": "gemma4:e4b",
    "wiki_dir": "wiki",
    "quiz_defaults": {
        "vocabulary": {
            "count": 10,
            "mode": "cloze"
        },
        "cloze": {
            "count": 10
        },
        "reading": {
            "count": 5
        },
        "translation": {
            "count": 5
        },
        "listening": {
            "count": 5
        },
        "video": {
            "count": 5
        }
    },
    "compile_defaults": {
        "vocabulary": 20,
        "expressions": 5,
        "grammar": 5,
        "concepts": 3,
        "max_parallel": 1
    },
    "tts_engine": "edge",
    "tts_voice_a": "en-US-AriaNeural",
    "tts_voice_b": "en-GB-RyanNeural",
    "target_language": "Simplified Chinese",
    "enforce_gbnf": False,
    "enable_expert_audit": False,
    "enable_llm_distractor_rerank": True,
    "enable_llm_lexical_distractors": True,
    "enable_llm_vocab_selection": True,
    "enable_llm_grammar_review": True,
    "enable_llm_reading_preselect": True,
    "enable_llm_cloze": True,
    "enable_stem_first_vocab_quiz": True,
    "judge_model": "",
    "num_ctx": 16384,
    "max_tokens": 8192,
    "enable_authentic_cloze": True,
    "disable_pedlex": False,
    "disable_ldoce": False,
    "dashboard_port": 8000,
    "export_dir": ""
}

class Config:
    def __init__(self):
        self.data = DEFAULT_CONFIG.copy()
        self.project_root = self.find_project_root()
        self._config_mtime = 0.0
        self._last_stat_check = 0.0
        self.load_config()
        self.ensure_dirs()

    def find_project_root(self):
        """Searches upwards for wiki_config.json to determine the project root."""
        # 1. Search upwards from the current working directory first
        cwd = Path.cwd().resolve()
        for parent in [cwd] + list(cwd.parents):
            if (parent / "wiki_config.json").exists():
                return parent

        # 2. Fallback to searching upwards from the file's directory
        current = Path(__file__).resolve().parent
        for parent in [current] + list(current.parents):
            if (parent / "wiki_config.json").exists():
                return parent
        # Fallback to the directory containing the package if not found
        return current.parent

    def _maybe_reload(self):
        now = time.monotonic()
        if (now - self._last_stat_check) < 0.5:
            return
        self._last_stat_check = now
        self.load_config()

    def load_config(self):
        self._last_stat_check = time.monotonic()
        config_path = self.project_root / "wiki_config.json"
        if config_path.exists():
            try:
                current_mtime = config_path.stat().st_mtime
                if current_mtime != self._config_mtime:
                    with open(config_path, "r", encoding="utf-8") as f:
                        user_config = json.load(f)
                        
                        # Migration: ollama_url -> api_url
                        if "ollama_url" in user_config and "api_url" not in user_config:
                            user_config["api_url"] = user_config.pop("ollama_url")
                        if isinstance(user_config.get("api_url"), str):
                            user_config["api_url"] = user_config["api_url"].strip().rstrip("/")
                        for legacy_key in ("tts_url", "tts_model", "tts_api_key", "pedlex_distribution"):
                            user_config.pop(legacy_key, None)
                        
                        self.data.update(user_config)
                        self.data["quiz_defaults"] = self._clamp_quiz_defaults(self.data.get("quiz_defaults"))
                    self._config_mtime = current_mtime
            except (OSError, json.JSONDecodeError) as e:
                print(f"Warning: Could not load {config_path}: {e}")

    def ensure_dirs(self):
        """Create the wiki base directory if it doesn't exist."""
        try:
            self.wiki_content_path.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"Warning: Could not create directories: {e}")

    def seed_sample_unit(self):
        """Ensure the built-in Rosetta_Stone sample unit exists under wiki/Rosetta_Stone/sources/."""
        try:
            sample_src = Path(__file__).resolve().parent / "data" / "samples" / "Rosetta_Stone.txt"
            target_src = self.wiki_content_path / "Rosetta_Stone" / "sources" / "Rosetta_Stone.txt"
            if sample_src.exists() and not target_src.exists():
                target_src.parent.mkdir(parents=True, exist_ok=True)
                target_src.write_text(sample_src.read_text(encoding="utf-8"), encoding="utf-8")
        except OSError as e:
            print(f"Warning: Could not seed sample unit: {e}")

    def initialize_project(self, target_path=None):
        """Creates a new project structure in the target path (idempotent)."""
        target_path = Path(target_path or os.getcwd()).resolve()
        target_path.mkdir(parents=True, exist_ok=True)
        config_path = target_path / "wiki_config.json"
        
        if config_path.exists():
            # Already initialized — make sure the standard folders exist
            # and treat this as a success so setup scripts can be re-run.
            self.project_root = target_path
            self.load_config()
            self.ensure_dirs()
            self.seed_sample_unit()
            return True, f"Already initialized at {target_path} (nothing to do)"

        try:
            # 1. Create config file using the latest DEFAULT_CONFIG
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(DEFAULT_CONFIG, f, indent=4)
            
            # 2. Re-initialize self with the new root
            self.project_root = target_path
            self.load_config()
            self.ensure_dirs()
            self.seed_sample_unit()

            return True, f"Successfully initialized project at {target_path} (wiki/ structure created)"
        except (OSError, TypeError, ValueError) as e:
            return False, str(e)

    def update_model(self, model_name):
        """Updates the model in the config file."""
        return self.update_config("model", model_name)

    @staticmethod
    def _normalize_model_key(name) -> str:
        s = str(name or "").strip().lower()
        for ch in (":", "/", "-", "_", "."):
            s = s.replace(ch, "")
        return s

    @staticmethod
    def _clamp_quiz_defaults(qd: Any) -> Any:
        """Clamp reading question count to [0, MAX_READING_QUESTIONS]."""
        if not isinstance(qd, dict) or "reading" not in qd:
            return qd
        clamped = dict(qd)
        r_val = clamped.get("reading")
        if isinstance(r_val, dict):
            r_copy = dict(r_val)
            try:
                cnt = int(r_copy.get("count", 5))
            except (TypeError, ValueError):
                cnt = 5
            r_copy["count"] = max(0, min(cnt, MAX_READING_QUESTIONS))
            clamped["reading"] = r_copy
        elif isinstance(r_val, (int, float)):
            clamped["reading"] = max(0, min(int(r_val), MAX_READING_QUESTIONS))
        return clamped

    def update_config(self, key, value):
        """Generic config update helper."""
        self.load_config()
        config_path = self.project_root / "wiki_config.json"
        if key == "api_url" and isinstance(value, str):
            value = value.strip().rstrip("/")
        if key == "judge_model":
            j_str = str(value or "").strip()
            active_m = str(self.data.get("model") or "").strip()
            if j_str and active_m and self._normalize_model_key(j_str) == self._normalize_model_key(active_m):
                return (
                    False,
                    "judge_model cannot be the same as the active generation model; please choose a different model or leave blank to disable L2 audit.",
                )
            value = j_str
        elif key == "model":
            m_str = str(value or "").strip()
            cur_judge = str(self.data.get("judge_model") or "").strip()
            if m_str and cur_judge and self._normalize_model_key(m_str) == self._normalize_model_key(cur_judge):
                self.data["judge_model"] = ""
        elif key == "quiz_defaults":
            value = self._clamp_quiz_defaults(value)
        self.data[key] = value
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=4)
            if config_path.exists():
                self._config_mtime = config_path.stat().st_mtime
            return True, f"{key} updated to {value}"
        except (OSError, TypeError, ValueError) as e:
            return False, str(e)

    def get(self, key, default=None):
        self._maybe_reload()
        return self.data.get(key, default)

    def get_quiz_config(self, quiz_type: str, param: str, default=None):
        """
        Hierarchical getter for quiz configurations supporting both modern nested
        and legacy flat settings:
        1. Checks quiz_defaults[quiz_type][param] (e.g. quiz_defaults.vocabulary.mode)
        2. Checks quiz_defaults[quiz_type] if param is 'count'
        3. Falls back to top-level key (e.g. enable_authentic_cloze, count, etc.)
        4. Returns default
        """
        self._maybe_reload()
        qd = self.data.get("quiz_defaults", {})
        type_cfg = qd.get(quiz_type)

        if isinstance(type_cfg, dict):
            if param in type_cfg:
                val = type_cfg[param]
                if quiz_type == "reading" and param == "count":
                    try:
                        return max(0, min(int(val), MAX_READING_QUESTIONS))
                    except (TypeError, ValueError):
                        return 5
                return val
        elif param == "count" and isinstance(type_cfg, (int, float)):
            cnt = int(type_cfg)
            return max(0, min(cnt, MAX_READING_QUESTIONS)) if quiz_type == "reading" else cnt

        # Fallback to mapped top-level keys
        top_level_fallbacks = {
            "mode": "enable_authentic_cloze",
            "enable_authentic_cloze": "enable_authentic_cloze",
            "cefr_level": "cefr_level",
            "target_language": "target_language"
        }
        fallback_key = top_level_fallbacks.get(param, param)
        if fallback_key in self.data:
            val = self.data[fallback_key]
            if param == "mode" and isinstance(val, bool):
                return "cloze" if val else "generative"
            return val

        return default

    @property   
    def wiki_path(self):
        # wiki_root is now strictly the project_root determined by find_project_root
        return self.project_root

    @property
    def wiki_content_path(self):
        return self.wiki_path / self.get("wiki_dir", "wiki")

def normalize_name(n: str) -> str:
    import re
    n = re.sub(r'\.(md|txt|html|json)$', '', n, flags=re.I)  # drop extension
    return re.sub(r'[^a-z0-9]', '', n.lower())               # drop case/space/underscore

def extract_unit_stem(path_str: str) -> str:
    """Robustly extracts the unit folder name/stem from any path or file string."""
    from pathlib import Path
    parts = Path(path_str).parts
    if "wiki" in parts:
        idx = parts.index("wiki")
        stem = parts[idx + 1] if idx + 1 < len(parts) else parts[-1]
    elif "raw" in parts:
        idx = parts.index("raw")
        stem = parts[idx + 1] if idx + 1 < len(parts) else parts[-1]
    else:
        stem = parts[0] if parts else path_str

    if stem.endswith(".md"):
        stem = stem[:-3]
    elif stem.endswith(".txt"):
        stem = stem[:-4]
    return stem

def is_supplement_unit(unit_name: str, filename_stem: str, current_unit: str = "") -> bool:
    """
    Robustly determines if a media or transcript file should be saved as a supplement/companion 
    (under sources/media/) rather than overwriting/representing the primary source file under sources/.
    """
    from pathlib import Path
    
    wiki_dir = Path(config.project_root) / "wiki"
    sources_dir = wiki_dir / unit_name / "sources"
    
    # 1. Check if the primary source file already exists and is standard text
    primary_exists_and_is_standard_text = False
    if sources_dir.exists():
        for ext in [".md", ".txt"]:
            candidate = sources_dir / f"{unit_name}{ext}"
            if candidate.exists() and candidate.is_file():
                try:
                    with open(candidate, "r", encoding="utf-8") as f_check:
                        head = f_check.read(1000)
                    if 'category: "video_transcript"' not in head and 'video_type:' not in head and "Transcription is currently in progress" not in head:
                        primary_exists_and_is_standard_text = True
                except (OSError, UnicodeDecodeError):
                    pass
                break

    if primary_exists_and_is_standard_text:
        return True
        
    # 2. If we are operating within an active/current unit and the uploaded name doesn't match the unit name, it's a supplement
    if current_unit:
        if normalize_name(unit_name) != normalize_name(filename_stem):
            return True
            
    # 3. Otherwise, check if any other primary source file exists in sources/ that doesn't match this name
    else:
        if sources_dir.exists():
            for f in sources_dir.iterdir():
                if f.is_file() and f.suffix in [".md", ".txt"]:
                    if f.stem != filename_stem:
                        return True
                        
    return False

config = Config()
