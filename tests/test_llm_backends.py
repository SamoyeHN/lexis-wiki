from librarian.llm_core.backends import _sanitize_gbnf_schema
from librarian.llm_core.model_profiles import get_model_profile
from librarian.schemas import VocabularyQuiz, get_json_schema


def test_inkling_profile_uses_low_thinking_and_gbnf():
    profile = get_model_profile("inkling-2-mini:latest")
    assert profile["think"] == "low"
    assert profile["enforce_gbnf"] is True
    assert profile["enforce_json_format"] is True
    assert profile["temperature"] == 0.7
    assert profile["num_ctx"] == 24576
    assert profile["num_predict"] == 12288

    gemma_profile = get_model_profile("gemma4:12b-it-qat")
    assert "num_ctx" not in gemma_profile
    assert "num_predict" not in gemma_profile


def test_sanitize_gbnf_schema_strips_uninterpolated_count_placeholders():
    raw_schema = get_json_schema(VocabularyQuiz, include_descriptions=False)
    assert raw_schema["properties"]["questions"]["maxItems"] == "{count}"
    assert "minItems" not in raw_schema["properties"]["questions"]

    sanitized = _sanitize_gbnf_schema(raw_schema)
    q_props = sanitized["properties"]["questions"]
    assert "minItems" not in q_props
    assert "maxItems" not in q_props

    # Integer constraints on nested items must be preserved
    opt_props = q_props["items"]["properties"]["options"]
    assert opt_props["minItems"] == 4
    assert opt_props["maxItems"] == 4

    # Synthetic string minItems/maxItems placeholders are also stripped
    synthetic = _sanitize_gbnf_schema({"type": "array", "minItems": "{count}", "maxItems": "5"})
    assert "minItems" not in synthetic
    assert synthetic["maxItems"] == 5
