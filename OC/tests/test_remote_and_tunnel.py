"""
End-to-end tests for Remote VM / GCP registration, authentication, and
Reverse HTTP Binary Tunnel (Google Colab / NAT traversal) with real PyTorch tensors.
"""

import socket
import threading
import time

import pytest
import requests
import torch
import uvicorn

from apps.dashboard import server as dash_server
from orchest.network.dashboard_auth import TOKEN_ENV, TOKEN_HEADER
from orchest.network.protocol import MessageType
from orchest.network.remote_tunnel import GLOBAL_TUNNEL_REGISTRY, ReverseTunnelClient
from orchest.network.transport import TensorTransportClient
from orchest.profiler.node_profiler import GPUMetrics, NodeMetrics


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_dashboard_server(monkeypatch):
    """Starts the real FastAPI dashboard server on an ephemeral port with a shared token."""
    token = "test-remote-orchest-token-2026"
    monkeypatch.setenv(TOKEN_ENV, token)

    port = _free_port()
    config = uvicorn.Config(dash_server.app, host="127.0.0.1", port=port, log_level="error")
    uv_server = uvicorn.Server(config)
    t = threading.Thread(target=uv_server.run, daemon=True)
    t.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            r = requests.get(f"{base_url}/api/cluster", headers={TOKEN_HEADER: token}, timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    else:
        uv_server.should_exit = True
        pytest.fail("Dashboard Uvicorn server did not become ready in time")

    yield base_url, token

    uv_server.should_exit = True
    t.join(timeout=3.0)


def _sample_node_metrics(node_id: str, ip: str) -> NodeMetrics:
    return NodeMetrics(
        node_id=node_id,
        hostname="colab-gpu",
        ip_address=ip,
        os_system="Linux",
        os_release="6.1",
        arch="x86_64",
        cpu_model="Intel Xeon",
        cpu_cores_physical=2,
        cpu_cores_logical=4,
        cpu_frequency_mhz=2200.0,
        cpu_usage_pct=5.0,
        ram_total_mb=13000.0,
        ram_available_mb=11000.0,
        ram_used_pct=15.0,
        gpus=[
            GPUMetrics(
                index=0,
                name="Tesla T4",
                vram_total_mb=15360.0,
                vram_free_mb=15000.0,
                vram_used_mb=360.0,
                utilization_pct=0.0,
                temperature_c=45.0,
                compute_capability="7.5",
                device_type="cuda",
                estimated_tflops=65.0,
            )
        ],
        battery_pct=None,
        power_plugged=True,
        timestamp=time.time(),
        status="READY",
    )


def test_remote_register_heartbeat_and_unregister(live_dashboard_server):
    base_url, token = live_dashboard_server
    headers = {TOKEN_HEADER: token}
    nm = _sample_node_metrics("gcp_vm_test_01", "34.87.10.20")

    r = requests.post(
        f"{base_url}/api/cluster/register",
        json={"node_metrics": nm.to_dict(), "tcp_port": 5555, "connection_mode": "direct"},
        headers=headers,
        timeout=5.0,
    )
    assert r.status_code == 200
    assert r.json()["status"] == "REGISTERED"

    topo = dash_server.host_orchestrator.get_cluster_topology(include_self=False)
    ids = [n.node_id for n in topo]
    assert "gcp_vm_test_01" in ids

    r_hb = requests.post(
        f"{base_url}/api/cluster/heartbeat",
        json={"node_metrics": nm.to_dict(), "tcp_port": 5555},
        headers=headers,
        timeout=5.0,
    )
    assert r_hb.status_code == 200

    r_unreg = requests.post(
        f"{base_url}/api/cluster/unregister",
        json={"node_id": "gcp_vm_test_01"},
        headers=headers,
        timeout=5.0,
    )
    assert r_unreg.status_code == 200
    assert "gcp_vm_test_01" not in [
        n.node_id for n in dash_server.host_orchestrator.get_cluster_topology(include_self=False)
    ]


def test_reverse_tunnel_end_to_end_tensor_and_ping(live_dashboard_server):
    base_url, token = live_dashboard_server
    node_id = "colab_tunnel_e2e"

    # Register worker in Host topology with tunnel:// address
    nm = _sample_node_metrics(node_id, f"tunnel://{node_id}")
    dash_server.host_orchestrator.register_remote_worker(
        nm, tcp_port=5555, connection_mode="reverse_tunnel"
    )

    def _mock_stage_handler(msg_type, meta, tensor):
        if msg_type == MessageType.PING:
            return {"pong": True, "node_id": node_id}, None
        if msg_type == MessageType.STAGE_STATUS:
            return {"worker_status": "READY", "loaded_layers": [0, 11], "node_id": node_id}, None
        if msg_type == MessageType.FORWARD_TENSOR:
            # Exact deterministic transform to verify zero-loss binary round-trip
            return {"stage_compute_ms": 1.23, "device": "cpu"}, tensor * 2.0 + 1.0
        return None

    client = ReverseTunnelClient(
        host_url=base_url,
        node_id=node_id,
        message_handler=_mock_stage_handler,
        auth_token=token,
    )
    client.start()
    try:
        # Wait until tunnel registers on Host
        deadline = time.time() + 5.0
        while time.time() < deadline and not GLOBAL_TUNNEL_REGISTRY.is_connected(node_id):
            time.sleep(0.05)
        assert GLOBAL_TUNNEL_REGISTRY.is_connected(node_id)

        # 1. PING via TensorTransportClient
        ok_ping, ping_meta, _ = TensorTransportClient.send_and_receive_tensor(
            target_ip=f"tunnel://{node_id}",
            target_port=5555,
            msg_type=MessageType.PING,
            meta={"ts": time.time()},
            timeout=5.0,
        )
        assert ok_ping is True
        assert ping_meta.get("pong") is True

        # 2. STAGE_STATUS via TensorTransportClient
        ok_st, st_meta, _ = TensorTransportClient.send_and_receive_tensor(
            target_ip=f"tunnel://{node_id}",
            target_port=5555,
            msg_type=MessageType.STAGE_STATUS,
            meta={"stage_index": 0},
            timeout=5.0,
        )
        assert ok_st is True
        assert st_meta.get("loaded_layers") == [0, 11]

        # 3. Real PyTorch Tensor forward round-trip
        x = torch.randn(2, 8, 16, dtype=torch.float32)
        ok_fwd, fwd_meta, y = TensorTransportClient.send_and_receive_tensor(
            target_ip=f"tunnel://{node_id}",
            target_port=5555,
            msg_type=MessageType.FORWARD_TENSOR,
            meta={"stage_index": 0, "layer_start": 0, "layer_end": 11},
            tensor=x,
            timeout=10.0,
        )
        assert ok_fwd is True
        assert y is not None
        assert torch.allclose(y, x * 2.0 + 1.0, atol=0.0)
        assert fwd_meta.get("stage_compute_ms") == 1.23

        # 4. Dashboard /api/node/ping works over tunnel://
        r_ping = requests.post(
            f"{base_url}/api/node/ping",
            json={"node_id": node_id, "ip": f"tunnel://{node_id}", "port": 5555},
            headers={TOKEN_HEADER: token},
            timeout=5.0,
        )
        assert r_ping.status_code == 200
        assert r_ping.json()["reachable"] is True
        assert r_ping.json()["rtt_ms"] < 500.0
    finally:
        client.stop()
        dash_server.host_orchestrator.unregister_remote_worker(node_id)


def test_manual_add_remote_node_probes_tcp_socket(live_dashboard_server):
    base_url, token = live_dashboard_server
    # Open a real listening TCP socket simulating a GCP VM Worker on port
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]

    try:
        r = requests.post(
            f"{base_url}/api/cluster/add_node",
            json={"ip_address": "127.0.0.1", "tcp_port": port, "alias": "GCP-Test-VM"},
            headers={TOKEN_HEADER: token},
            timeout=5.0,
        )
        assert r.status_code == 200
        data = r.json()
        assert data["reachable"] is True
        nid = data["registration"]["node_id"]
        assert nid in [n.node_id for n in dash_server.host_orchestrator.get_cluster_topology(include_self=False)]
        dash_server.host_orchestrator.unregister_remote_worker(nid)
    finally:
        srv.close()


def test_public_tunnel_manager_parses_url_and_stops(monkeypatch):
    from orchest.network.public_tunnel import PublicTunnelManager
    import io

    mgr = PublicTunnelManager()

    class _FakeProc:
        def __init__(self):
            self.returncode = None
            self.stdout = io.StringIO(
                "2026-11-28T02:10:00Z INF +-----------------------------------+\n"
                "2026-11-28T02:10:00Z INF | https://demo-orchest-99.trycloudflare.com |\n"
            )

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(mgr, "ensure_binary", lambda: "/usr/local/bin/cloudflared")
    monkeypatch.setattr("orchest.network.public_tunnel.subprocess.Popen", lambda *a, **kw: _FakeProc())

    st = mgr.start(local_port=8000, auto_install=True, timeout=3.0)
    assert st["running"] is True
    assert st["public_url"] == "https://demo-orchest-99.trycloudflare.com"

    st_after = mgr.stop()
    assert st_after["running"] is False
    assert st_after["public_url"] is None


def test_public_tunnel_status_endpoint(live_dashboard_server):
    base_url, token = live_dashboard_server
    r = requests.get(f"{base_url}/api/tunnel/public/status", headers={TOKEN_HEADER: token}, timeout=5.0)
    assert r.status_code == 200
    body = r.json()
    assert "running" in body
    assert "installed" in body

