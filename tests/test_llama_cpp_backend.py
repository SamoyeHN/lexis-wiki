import json
from types import SimpleNamespace
from unittest.mock import patch

from librarian.llm import LLMClient


def _make_client(api_url: str = "http://192.168.1.20:8080", model: str = "gemma4-31b") -> LLMClient:
    client = LLMClient.__new__(LLMClient)
    client.api_type = "openai"
    client.api_url = api_url.rstrip("/")
    client.api_key = "ollama"
    client.model = model
    client.timeout = 300
    client._model_override = None
    client._health_cache = None
    client._health_cache_ts = 0.0
    client.last_models_ok = False
    client.last_models_error = None
    client.last_done_reason = None
    client.last_raw_response = ""
    return client


def test_openai_base_url_handles_with_or_without_v1():
    assert LLMClient._openai_base_url("http://192.168.1.20:8080") == "http://192.168.1.20:8080"
    assert LLMClient._openai_base_url("http://192.168.1.20:8080/") == "http://192.168.1.20:8080"
    assert LLMClient._openai_base_url("http://192.168.1.20:8080/v1") == "http://192.168.1.20:8080"
    assert LLMClient._openai_base_url("http://192.168.1.20:8080/v1/") == "http://192.168.1.20:8080"


def test_list_models_llama_server_with_v1_suffix():
    client = _make_client("http://192.168.1.20:8080/v1")
    seen_urls = []

    def fake_get(url, headers=None, timeout=5):
        seen_urls.append(url)
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {"data": [{"id": "gemma4-31b"}, {"id": "qwen3.8-27b"}]},
        )

    with patch.object(client, "_refresh_config", lambda: None):
        with patch("librarian.llm_core.model_lifecycle.requests.get", side_effect=fake_get):
            models = client.list_models(api_type="openai", api_url="http://192.168.1.20:8080/v1")

    assert seen_urls == ["http://192.168.1.20:8080/v1/models"]
    assert models == ["gemma4-31b", "qwen3.8-27b"]


def test_unload_model_calls_llama_server_router_endpoint_and_ignores_404():
    client = _make_client("http://192.168.1.20:8080/v1", model="gemma4-31b")
    posted = []

    def fake_post(url, json=None, headers=None, timeout=5):
        posted.append((url, json))
        return SimpleNamespace(status_code=200, ok=True)

    with patch.object(client, "_refresh_config", lambda: None):
        with patch("librarian.llm_core.model_lifecycle.requests.post", side_effect=fake_post):
            client.unload_model("gemma4-31b")

    assert posted == [("http://192.168.1.20:8080/models/unload", {"model": "gemma4-31b"})]

    # Non-llama.cpp OpenAI server returning 404 must not raise
    with patch.object(client, "_refresh_config", lambda: None):
        with patch(
            "librarian.llm_core.model_lifecycle.requests.post",
            return_value=SimpleNamespace(status_code=404, ok=False),
        ):
            client.unload_model("gemma4-31b")


def test_chat_openai_strips_ollama_kwargs_and_avoids_double_v1():
    client = _make_client("http://192.168.1.20:8080/v1", model="gemma4-31b")
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None, stream=False):
        captured["url"] = url
        captured["payload"] = json
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}]
            },
        )

    with patch("librarian.llm_core.backends.requests.post", side_effect=fake_post):
        out = client._chat_openai(
            [{"role": "user", "content": "hi"}],
            stream=False,
            json_format=True,
            schema=None,
            keep_alive=0,
            num_ctx=16384,
            num_predict=512,
            use_default_params=False,
            think=False,
        )

    assert json.loads(out) == {"ok": True}
    assert captured["url"] == "http://192.168.1.20:8080/v1/chat/completions"
    payload = captured["payload"]
    assert payload["max_tokens"] == 512
    assert payload["response_format"] == {"type": "json_object"}
    for forbidden in ("keep_alive", "num_ctx", "num_predict", "use_default_params", "think"):
        assert forbidden not in payload
