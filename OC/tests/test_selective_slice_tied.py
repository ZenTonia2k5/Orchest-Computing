"""
Selective loading of a sharded checkpoint must give the same logits as the full model, also when
the output head is tied to the token embedding (Qwen2.5 0.5B-3B, Gemma): such checkpoints have
no lm_head tensor, so the last stage has to load the embedding. A missing tensor must raise
instead of silently keeping its random initial value.
"""

import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

import orchest.models.auto_slicer as auto_slicer
from orchest.models.auto_slicer import AutoModelSlicer

N_LAYERS = 4


def _save_sharded(tmp_path, tied: bool, seed: int = 5) -> tuple:
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=96, hidden_size=48, intermediate_size=96, num_hidden_layers=N_LAYERS,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=tied)
    cfg._attn_implementation = "eager"
    model = Qwen2ForCausalLM(cfg).eval()
    out = tmp_path / ("tied" if tied else "untied")
    model.save_pretrained(out, max_shard_size="40KB", safe_serialization=True)
    assert (out / "model.safetensors.index.json").exists(), "test needs a sharded checkpoint"
    return model, str(out)


@pytest.fixture
def local_hub(monkeypatch):
    def fake_download(repo_id, filename, cache_dir=None, **_):
        path = os.path.join(repo_id, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return path

    monkeypatch.setattr(auto_slicer, "hf_hub_download", fake_download)
    monkeypatch.setattr(auto_slicer, "check_model_allowed", lambda name: None)
    monkeypatch.delenv("ORCHEST_FULL_LOGITS", raising=False)


@pytest.mark.parametrize("tied", [True, False])
def test_selective_slices_match_full_model(tmp_path, local_hub, tied):
    model, path = _save_sharded(tmp_path, tied)
    first = AutoModelSlicer.load_selective_slice(path, 0, 1, N_LAYERS, device="cpu", dtype=torch.float32)
    last = AutoModelSlicer.load_selective_slice(path, 2, 3, N_LAYERS, device="cpu", dtype=torch.float32)
    ids = torch.randint(0, 96, (1, 13))
    with torch.no_grad():
        ref = model(ids, use_cache=False).logits[:, -1, :]
        out = last(first(ids))[:, -1, :]
    assert torch.allclose(out, ref, atol=1e-4), float((out - ref).abs().max())


def test_missing_tensor_raises(tmp_path, local_hub):
    _, path = _save_sharded(tmp_path, tied=False)
    with open(os.path.join(path, "model.safetensors.index.json")) as f:
        index = json.load(f)
    victim = next(k for k in index["weight_map"] if "layers.3.mlp" in k)
    shard = os.path.join(path, index["weight_map"][victim])
    tensors = load_file(shard)
    tensors.pop(victim)
    save_file(tensors, shard, metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="required tensor"):
        AutoModelSlicer.load_selective_slice(path, 2, 3, N_LAYERS, device="cpu", dtype=torch.float32)
