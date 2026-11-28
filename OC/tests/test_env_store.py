"""Tests for local `.env` token persistence (`env_store.py`) and masking."""

import os
import pytest

from orchest.network import env_store


def test_env_store_saves_masks_and_loads_tokens(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    monkeypatch.setenv("ORCHEST_ENV_FILE", str(env_file))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.delenv("ORCHEST_DASHBOARD_TOKEN", raising=False)

    st = env_store.save_env_tokens(
        hf_token="hf_secret_1234567890abcd",
        dashboard_token="orchest_cluster_secret_2026",
    )
    assert st["hf_token_set"] is True
    assert st["hf_token_masked"] == "hf_s••••abcd"
    assert st["dashboard_token_set"] is True
    assert st["dashboard_token_valid"] is True
    assert env_file.is_file()

    # Short dashboard token must be rejected
    with pytest.raises(ValueError):
        env_store.save_env_tokens(dashboard_token="too_short")

    # Reload into a clean env
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    env_store.load_env_file()
    assert os.environ.get("HF_TOKEN") == "hf_secret_1234567890abcd"
    assert os.environ.get("HUGGING_FACE_HUB_TOKEN") == "hf_secret_1234567890abcd"

    # Clear HF token
    st2 = env_store.save_env_tokens(clear_hf=True)
    assert st2["hf_token_set"] is False
    assert os.environ.get("HF_TOKEN") is None

    # External AI provider keys (Gemini / OpenAI / Claude)
    st3 = env_store.save_env_tokens(
        gemini_key="AIzaSyFakeGeminiKey1234",
        openai_key="sk-proj-FakeOpenAIKey5678",
        claude_key="sk-ant-FakeClaudeKey9012",
    )
    assert st3["gemini_key_set"] is True
    assert st3["openai_key_set"] is True
    assert st3["claude_key_set"] is True
    assert st3["gemini_key_masked"] == "AIza••••1234"

    st4 = env_store.save_env_tokens(clear_gemini=True)
    assert st4["gemini_key_set"] is False
    assert st4["openai_key_set"] is True


def test_cluster_name_and_external_provider_dispatch(tmp_path, monkeypatch):
    from apps.dashboard import server as dash_server

    cfg_path = tmp_path / "cluster.json"
    monkeypatch.setattr(dash_server.host_orchestrator, "config_path", str(cfg_path))
    saved = dash_server.host_orchestrator.set_cluster_name("HCMUT AI Lab Cluster")
    assert saved == "HCMUT AI Lab Cluster"
    assert dash_server.get_cluster_status()["cluster_name"] == "HCMUT AI Lab Cluster"

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey")

    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "Hello from Gemini!"}]}}]}

    monkeypatch.setattr(dash_server.requests, "post", lambda *a, **kw: _FakeResp())
    out = dash_server._call_external_provider("external/gemini-2.5-flash", "Hi")
    assert out == "Hello from Gemini!"

