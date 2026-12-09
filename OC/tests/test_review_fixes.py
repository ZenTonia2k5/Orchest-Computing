"""Regression tests for the Dec 2026 code-review fixes."""
import ssl
import time
from types import SimpleNamespace

import pytest
import torch
from cryptography import x509
from fastapi.testclient import TestClient

from orchest.executor.swarm_generator import SwarmAutoregressiveGenerator
from orchest.network.protocol import MessageType, TensorPacket


# --- AES-GCM: a fresh nonce per packet --------------------------------------------------

def test_encrypted_packets_use_a_fresh_nonce_and_round_trip():
    key = bytes(range(32))
    t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    a = TensorPacket.pack(MessageType.FORWARD_TENSOR, {"i": 1}, t, secret_key=key)
    b = TensorPacket.pack(MessageType.FORWARD_TENSOR, {"i": 1}, t, secret_key=key)
    assert a != b  # same plaintext, same key -> different ciphertext (no nonce reuse)
    for packed in (a, b):
        _, meta, out = TensorPacket.unpack(packed, secret_key=key)
        assert meta == {"i": 1}
        assert torch.equal(out, t)


# --- Certificates pass Python 3.13's strict X.509 checks: covered in test_pki.py -------------


# --- The generator never reuses an executor built for an older slice plan -----------------

def test_generator_drops_executor_when_slice_plan_changes():
    old_plan, new_plan = [object()], [object()]
    host = SimpleNamespace(current_slice_plan=new_plan)
    gen = SwarmAutoregressiveGenerator(host_orchestrator=host, pipeline_executor=SimpleNamespace(slice_plan=old_plan))
    gen._drop_stale_executor()
    assert gen.pipeline_executor is None

    same = SimpleNamespace(slice_plan=new_plan)
    gen.pipeline_executor = same
    gen._drop_stale_executor()
    assert gen.pipeline_executor is same


# --- Dashboard endpoints ------------------------------------------------------------------

@pytest.fixture
def server_mod():
    import apps.dashboard.server as server
    return server


def test_node_delete_reports_success_once(server_mod, monkeypatch):
    calls = []

    def fake_delete(node_id):
        calls.append(node_id)
        return len(calls) == 1  # a second delete of the same node finds nothing

    monkeypatch.setattr(server_mod.host_orchestrator, "delete_node", fake_delete)
    monkeypatch.setattr(server_mod.host_orchestrator, "current_slice_plan", [])
    client = TestClient(server_mod.app, client=("127.0.0.1", 50000))
    r = client.post("/api/node/delete", json={"node_id": "w1"})
    assert r.status_code == 200
    assert r.json()["status"] == "SUCCESS"
    assert calls == ["w1"]


def test_stop_during_warmup_wins_and_frees_memory(server_mod, monkeypatch):
    host = server_mod.host_orchestrator
    gen = server_mod.swarm_generator
    monkeypatch.setattr(host, "active_model_name", "m")
    monkeypatch.setattr(host, "current_slice_plan", [object()])
    monkeypatch.setattr(host, "is_current_plan_deployed", lambda: True)

    unloads = []
    monkeypatch.setattr(gen, "unload_model", lambda: unloads.append(time.time()))
    monkeypatch.setattr(gen, "request_stop", lambda: None)

    def slow_warmup(_model):
        time.sleep(0.5)

    monkeypatch.setattr(gen, "warmup_model", slow_warmup)
    monkeypatch.setattr(gen, "pipeline_executor", None)

    client = TestClient(server_mod.app, client=("127.0.0.1", 50000))
    assert client.post("/api/engine/toggle", json={"enabled": True, "model_name": "m"}).json()["status"] == "INITIALIZING"
    # A second Start while the same model loads must not spawn another warmup
    assert client.post("/api/engine/toggle", json={"enabled": True, "model_name": "m"}).json()["status"] == "INITIALIZING"
    assert client.post("/api/engine/toggle", json={"enabled": False}).json()["status"] == "STANDBY"
    time.sleep(1.0)
    st = client.get("/api/engine/status").json()
    assert st["status"] == "STANDBY" and st["enabled"] is False  # late warmup did not flip it to RUNNING
    assert len(unloads) == 2  # once by Stop, once after the stale warmup finished


def test_loopback_request_relayed_by_public_tunnel_needs_token(server_mod, monkeypatch):
    monkeypatch.delenv("ORCHEST_DASHBOARD_TOKEN", raising=False)
    client = TestClient(server_mod.app, client=("127.0.0.1", 50000))
    assert client.get("/api/engine/status").status_code == 200  # local browser
    r = client.get("/api/engine/status", headers={"cf-connecting-ip": "203.0.113.9"})
    assert r.status_code == 403  # same socket peer, but relayed from the Internet by cloudflared
