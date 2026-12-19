import json
from types import SimpleNamespace
from unittest.mock import patch

from librarian.llm import LLMClient


def _make_client(
    api_url: str = "http://192.168.1.20:8080",
    model: str = "gemma4-31b",
    api_type: str = "llama_cpp",
) -> LLMClient:
    client = LLMClient.__new__(LLMClient)
    client.api_type = api_type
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


def test_openai_api_root_preserves_custom_versioned_paths():
    assert LLMClient._openai_api_root("http://192.168.1.20:8080") == "http://192.168.1.20:8080/v1"
    assert LLMClient._openai_api_root("https://api.openai.com") == "https://api.openai.com/v1"
    assert LLMClient._openai_api_root("https://api.openai.com/v1/") == "https://api.openai.com/v1"
    assert (
        LLMClient._openai_api_root("https://open.bigmodel.cn/api/paas/v4")
        == "https://open.bigmodel.cn/api/paas/v4"
    )
    assert (
        LLMClient._openai_api_root("https://ark.cn-beijing.volces.com/api/v3")
        == "https://ark.cn-beijing.volces.com/api/v3"
    )
    assert (
        LLMClient._openai_api_root("https://generativelanguage.googleapis.com/v1beta/openai")
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    assert (
        LLMClient._openai_api_root("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
        == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )


def test_list_models_llama_server_with_v1_suffix():
    client = _make_client("http://192.168.1.20:8080/v1", api_type="llama_cpp")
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
            models = client.list_models(api_type="llama_cpp", api_url="http://192.168.1.20:8080/v1")

    assert seen_urls == ["http://192.168.1.20:8080/v1/models"]
    assert models == ["gemma4-31b", "qwen3.8-27b"]


def test_unload_model_calls_llama_cpp_even_via_https_domain_and_skips_cloud_openai():
    client = _make_client("https://llm.example.com/v1", model="gemma4-31b", api_type="llama_cpp")
    posted = []

    def fake_post(url, json=None, headers=None, timeout=5):
        posted.append((url, json))
        return SimpleNamespace(status_code=200, ok=True)

    with patch.object(client, "_refresh_config", lambda: None):
        with patch("librarian.llm_core.model_lifecycle.requests.post", side_effect=fake_post):
            client.unload_model("gemma4-31b")

    assert posted == [("https://llm.example.com/models/unload", {"model": "gemma4-31b"})]

    # Cloud OpenAI mode must skip /models/unload completely
    cloud = _make_client("https://api.openai.com/v1", model="gpt-4o", api_type="openai")
    cloud_posted = []
    with patch.object(cloud, "_refresh_config", lambda: None):
        with patch(
            "librarian.llm_core.model_lifecycle.requests.post",
            side_effect=lambda *a, **kw: cloud_posted.append(a),
        ):
            cloud.unload_model("gpt-4o")
    assert cloud_posted == []


def test_chat_llama_cpp_sends_thinking_kwargs_and_strips_ollama_kwargs():
    client = _make_client("https://llm.example.com/v1", model="gemma4-31b", api_type="llama_cpp")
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
    assert captured["url"] == "https://llm.example.com/v1/chat/completions"
    payload = captured["payload"]
    assert payload["max_tokens"] == 512
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["reasoning_effort"] == "none"
    assert payload["chat_template_kwargs"] == {"thinking": False, "enable_thinking": False}
    for forbidden in ("keep_alive", "num_ctx", "num_predict", "use_default_params", "think"):
        assert forbidden not in payload


def test_chat_cloud_openai_omits_private_fields_preserves_path_and_retries_429():
    client = _make_client("https://open.bigmodel.cn/api/paas/v4", model="glm-4-plus", api_type="openai")
    attempts = []

    def fake_post(url, json=None, headers=None, timeout=None, stream=False):
        attempts.append((url, dict(json)))
        if len(attempts) == 1:
            return SimpleNamespace(status_code=429, headers={"Retry-After": "0"}, text="rate limited")
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}]
            },
        )

    with patch("librarian.llm_core.backends.requests.post", side_effect=fake_post):
        with patch("librarian.llm_core.backends.time.sleep", return_value=None):
            out = client._chat_openai(
                [{"role": "user", "content": "hi"}],
                stream=False,
                json_format=True,
                schema=None,
                think=False,
            )

    assert json.loads(out) == {"ok": True}
    assert len(attempts) == 2
    assert attempts[0][0] == "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    assert "chat_template_kwargs" not in attempts[0][1]
    assert "reasoning_effort" not in attempts[0][1]


def test_chat_llama_cpp_self_heals_400_on_unknown_reasoning_extensions():
    client = _make_client("https://llm.example.com/v1", model="gemma4-31b", api_type="llama_cpp")
    payloads = []

    def fake_post(url, json=None, headers=None, timeout=None, stream=False):
        payloads.append(dict(json))
        if len(payloads) == 1:
            return SimpleNamespace(
                status_code=400,
                text='{"error": "Unrecognized request argument supplied: chat_template_kwargs"}',
            )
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
            think=False,
        )

    assert json.loads(out) == {"ok": True}
    assert len(payloads) == 2
    assert "chat_template_kwargs" in payloads[0]
    assert "chat_template_kwargs" not in payloads[1]
    assert "reasoning_effort" not in payloads[1]
