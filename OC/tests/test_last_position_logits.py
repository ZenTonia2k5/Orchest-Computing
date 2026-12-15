"""
The last stage returns logits for the last position only (generation reads nothing else), so
a prefill does not ship seq_len x vocab logits back to the host. ORCHEST_FULL_LOGITS=1 restores
the full tensor. Values for the last position must be identical either way.
"""

import socket
import time
from unittest.mock import MagicMock

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from orchest.executor.pipeline import SwarmPipelineExecutor
from orchest.executor.worker import WorkerNode
from orchest.models.auto_slicer import AutoModelSlicer
from orchest.partitioner.dynamic_programming import SliceAssignment

ATOL = 1e-5


def _tiny_qwen(seed: int = 3) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=96, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      torch_dtype="float32")
    cfg._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(cfg).eval()


def test_last_stage_returns_only_last_position_with_identical_values(monkeypatch):
    monkeypatch.delenv("ORCHEST_FULL_LOGITS", raising=False)
    model = _tiny_qwen()
    ids = torch.randint(0, 96, (1, 17))
    with torch.no_grad():
        ref = model(ids, use_cache=False).logits
        first = AutoModelSlicer.create_slice(model, 0, 1, 4, device="cpu")
        last = AutoModelSlicer.create_slice(model, 2, 3, 4, device="cpu")
        out = last(first(ids))
    assert out.shape == (1, 1, 96)
    assert torch.allclose(out[:, -1, :], ref[:, -1, :], atol=ATOL)


def test_full_logits_on_request(monkeypatch):
    monkeypatch.setenv("ORCHEST_FULL_LOGITS", "1")
    model = _tiny_qwen()
    ids = torch.randint(0, 96, (1, 11))
    with torch.no_grad():
        ref = model(ids, use_cache=False).logits
        whole = AutoModelSlicer.create_slice(model, 0, 3, 4, device="cpu")
        out = whole(ids)
    assert out.shape == (1, 11, 96)
    assert torch.allclose(out, ref, atol=ATOL)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_remote_last_stage_ships_one_position(monkeypatch):
    """Over a real TCP worker: the prefill output that crosses the network is 1 x vocab."""
    monkeypatch.delenv("ORCHEST_FULL_LOGITS", raising=False)
    model = _tiny_qwen()
    port = _free_port()
    worker = WorkerNode(node_id="logit_worker", tcp_port=port, enable_discovery_listener=False)
    worker.start()
    time.sleep(0.15)
    try:
        worker.slice_module = AutoModelSlicer.create_slice(model, start_idx=2, end_idx=3, total_layers=4)
        host = MagicMock(node_id="host_master", ip_address="127.0.0.1", tcp_port=5555)
        remote = MagicMock(node_id="logit_worker", ip_address="127.0.0.1", tcp_port=port)
        ex = SwarmPipelineExecutor([
            SliceAssignment(host, 0, 1, 2, 0.0, 0.0),
            SliceAssignment(remote, 2, 3, 2, 0.0, 0.0),
        ])
        ex.stage_modules[0] = AutoModelSlicer.create_slice(model, start_idx=0, end_idx=1, total_layers=4)
        ids = torch.randint(0, 96, (1, 21))
        with torch.no_grad():
            ref = model(ids, use_cache=False).logits
            out = ex.forward_pipeline(ids)
        assert out.shape == (1, 1, 96)
        assert torch.allclose(out[:, -1, :], ref[:, -1, :], atol=ATOL)
        remote_entries = [e for e in ex.last_trace if e.get("location") == "remote"]
        assert remote_entries[-1]["output_bytes"] == 96 * 4  # one position, float32
    finally:
        worker.stop()
