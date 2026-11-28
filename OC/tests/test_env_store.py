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

