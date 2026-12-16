import os
import sys

# Suppress macOS MallocStackLogging notices
os.environ.pop("MallocStackLogging", None)
os.environ.pop("MallocStackLoggingNoCompact", None)

import json
import logging
import time
import socket
import asyncio
import threading
from typing import Dict, Any, Optional, List
import requests

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi import Request
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse, Response, JSONResponse
from pydantic import BaseModel

# Add root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from orchest.executor.host import HostOrchestrator
from orchest.network.dashboard_auth import (
    TOKEN_ENV, TOKEN_HEADER, auth_headers, came_through_proxy, check_request, configured_token,
)
from orchest.network.env_store import get_token_status, load_env_file, save_env_tokens
from orchest.network import pki
from orchest.network.remote_tunnel import GLOBAL_TUNNEL_REGISTRY
from orchest.network.public_tunnel import GLOBAL_PUBLIC_TUNNEL
from orchest.updater import apply_update, check_for_updates, get_current_version, schedule_process_restart

load_env_file()
from orchest.network.transport import TensorTransportClient
from orchest.network.protocol import MessageType
from orchest.profiler.node_profiler import NodeMetrics
from orchest.executor.worker import WorkerNode
from orchest.executor.swarm_generator import SwarmAutoregressiveGenerator
from orchest.models.cache_cleaner import (
    cleanup_incomplete_downloads,
    purge_all_cached_models,
    setup_app_models_cache,
    list_installed_models,
    delete_installed_model,
    format_size,
    get_app_models_dir,
)
setup_app_models_cache()

logger = logging.getLogger("OrchestDashboard")

app = FastAPI(title="Orchest Computing Universal Swarm MLOps Platform")


@app.middleware("http")
async def _require_token_for_remote_api(request: Request, call_next):
    """Loopback requests pass; other machines need the shared token for /api/* (see dashboard_auth)."""
    client_host = request.client.host if request.client else None
    reason = check_request(
        client_host, request.url.path, request.headers.get(TOKEN_HEADER),
        via_proxy=came_through_proxy(request.headers),
    )
    if reason is not None:
        return JSONResponse(status_code=403, content={"detail": reason})
    return await call_next(request)

# Favicon handler to eliminate browser 404 console notices
@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(content=b"", media_type="image/x-icon")

# Serve static asset files (HTML, CSS, JS)
static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

host_orchestrator = HostOrchestrator()
swarm_generator = SwarmAutoregressiveGenerator(host_orchestrator)
local_worker = WorkerNode(node_id=None, tcp_port=5555, discovery_port=59001, auto_accept=True, enable_discovery_listener=True)

# Shared Swarm Chat Message Log (Authoritative on Host Master)
SWARM_CHAT_MESSAGES: List[Dict[str, Any]] = [
    {
        "id": "welcome_msg",
        "role": "system",
        "sender_name": "Orchest Swarm",
        "sender_role": "system",
        "content": "👋 Welcome to <strong>Orchest Computing</strong>! Type a prompt in the chat box below to perform token-by-token swarm inference across connected LAN edge devices.",
        "timestamp": time.strftime("%H:%M:%S"),
        "streaming": False,
    }
]


def get_remote_host_target(override_ip: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    If this node is operating as a Worker connected to a remote Host Master, returns
    the host connection target {'host_ip': ..., 'port': ...}. Returns None if this node
    is the Host Master.
    """
    if override_ip and override_ip not in ("127.0.0.1", "localhost"):
        return {"host_ip": override_ip, "port": 8000}

    conn = local_worker.get_connected_host()
    if conn.get("is_remote"):
        return {"host_ip": conn["host_ip"], "port": conn.get("dashboard_port", 8000)}
    return None


MODEL_CONFIGS = {
    "Qwen/Qwen2.5-0.5B-Instruct": {"num_layers": 24, "hidden_size": 896, "intermediate_size": 4864, "params": "0.5B", "num_heads": 14, "num_kv_heads": 2},
    "Qwen/Qwen2.5-1.5B-Instruct": {"num_layers": 28, "hidden_size": 1536, "intermediate_size": 8960, "params": "1.5B", "num_heads": 12, "num_kv_heads": 2},
    "Qwen/Qwen2.5-3B-Instruct": {"num_layers": 36, "hidden_size": 2048, "intermediate_size": 11008, "params": "3B", "num_heads": 16, "num_kv_heads": 2},
    "Qwen/Qwen2.5-7B-Instruct": {"num_layers": 28, "hidden_size": 3584, "intermediate_size": 18944, "params": "7B", "num_heads": 28, "num_kv_heads": 4},
    "google/gemma-2-9b-it": {"num_layers": 42, "hidden_size": 3584, "intermediate_size": 14336, "params": "10B", "num_heads": 16, "num_kv_heads": 8},
    "Qwen/Qwen2.5-14B-Instruct": {"num_layers": 48, "hidden_size": 5120, "intermediate_size": 13824, "params": "14B", "num_heads": 40, "num_kv_heads": 8},
    "Qwen/Qwen2.5-20B-Instruct": {"num_layers": 40, "hidden_size": 4096, "intermediate_size": 22016, "params": "20B", "num_heads": 32, "num_kv_heads": 8},
    "google/gemma-2-27b-it": {"num_layers": 46, "hidden_size": 4608, "intermediate_size": 36864, "params": "27B", "num_heads": 32, "num_kv_heads": 16},
    "Qwen/Qwen2.5-32B-Instruct": {"num_layers": 64, "hidden_size": 5120, "intermediate_size": 27648, "params": "32B", "num_heads": 40, "num_kv_heads": 8},
}


class PartitionRequest(BaseModel):
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    num_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    intermediate_size: Optional[int] = None
    num_heads: Optional[int] = None
    num_kv_heads: Optional[int] = None
    partition_mode: str = "auto"
    custom_ratios: Optional[List[float]] = None
    alpha: Optional[float] = None
    dtype_bytes: Optional[float] = None
    # Workload the plan must serve; None -> the host's PlanningConfig
    prompt_len: Optional[int] = None
    max_seq_len: Optional[int] = None
    max_new_tokens: Optional[int] = None
    concurrency: Optional[int] = None
    objective: Optional[str] = None
    num_microbatches: Optional[int] = None


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 1024
    temperature: float = 0.7
    demo_mode: bool = False
    host_ip: Optional[str] = None


class ChatSendRequest(BaseModel):
    prompt: str
    max_tokens: int = 1024
    temperature: float = 0.7
    demo_mode: bool = False
    sender_name: Optional[str] = None
    sender_role: str = "user"  # "host" or "worker"
    host_ip: Optional[str] = None


class SetHostRequest(BaseModel):
    host_ip: str
    port: Optional[int] = 8000


class NodeUpdateRequest(BaseModel):
    node_id: str
    alias: Optional[str] = None
    enabled: Optional[bool] = None


class NodeDeleteRequest(BaseModel):
    node_id: str


class WorkerToggleRequest(BaseModel):
    action: str = "start"  # "start" | "stop"
    auto_accept: Optional[bool] = None


class WorkerRespondRequest(BaseModel):
    request_id: str
    action: str  # "accept" | "reject"


class NodePingRequest(BaseModel):
    node_id: str
    ip: str
    port: int = 5555


class EngineToggleRequest(BaseModel):
    enabled: bool
    model_name: Optional[str] = None


SWARM_ENGINE_STATE = {
    "enabled": False,  # Default to Standby mode
    "status": "STANDBY",  # "STANDBY" | "RUNNING"
    "auto_benchmark_interval_sec": 300,  # 5 minutes (300 seconds)
    "last_benchmark_time": time.time(),
    "next_benchmark_countdown_sec": 300,
}


from orchest.profiler.hardware_benchmark import run_client_hardware_rating, LATEST_BENCHMARK


@app.on_event("startup")
def startup_event():
    # Per-machine credentials: create this machine's cluster CA on first run, rotate away from
    # the CA once published in the repository, renew the node certificate before it expires.
    try:
        st = pki.ensure_local_pki(node_name=local_worker.profiler.node_id)
        print(f"🔐 Cluster CA fingerprint: {st.get('ca_fingerprint_display')} (role: {st.get('role')})")
    except Exception as e:
        print(f"Credential setup notice: {e}")

    # Start Host Discovery Listener
    host_orchestrator.start_discovery()
    
    # Start Local Worker Node
    try:
        local_worker.start()
    except Exception as e:
        print(f"Local worker start notice: {e}")

    # Do not auto-select or pre-download any default model at startup;
    # users explicitly pick a model in the Dashboard before partitioning/loading.

    # Background periodic auto-benchmark runner (runs on startup, and every 5 mins when inference engine is in Standby)
    def _bg_periodic_benchmark_loop():
        time.sleep(1.0)
        try:
            run_client_hardware_rating(duration=2.0, cooldown=0.5)
            SWARM_ENGINE_STATE["last_benchmark_time"] = time.time()
        except Exception as e:
            print(f"Initial hardware rating notice: {e}")

        while True:
            time.sleep(3.0)
            now = time.time()
            elapsed = now - SWARM_ENGINE_STATE["last_benchmark_time"]
            remaining = max(0, int(SWARM_ENGINE_STATE["auto_benchmark_interval_sec"] - elapsed))
            SWARM_ENGINE_STATE["next_benchmark_countdown_sec"] = remaining

            # If inference is NOT running (in STANDBY mode and worker not serving), auto re-run benchmark every 5 minutes (300s)
            inference_active = SWARM_ENGINE_STATE["enabled"] or (local_worker.status == "SERVING")
            if not inference_active and elapsed >= SWARM_ENGINE_STATE["auto_benchmark_interval_sec"]:
                try:
                    print("⏱️ [Auto-Benchmark] Inference Engine in Standby: running periodic hardware rating...")
                    run_client_hardware_rating(duration=2.0, cooldown=0.5)
                    SWARM_ENGINE_STATE["last_benchmark_time"] = time.time()
                    SWARM_ENGINE_STATE["next_benchmark_countdown_sec"] = SWARM_ENGINE_STATE["auto_benchmark_interval_sec"]
                except Exception as e:
                    print(f"Auto-benchmark notice: {e}")

    threading.Thread(target=_bg_periodic_benchmark_loop, daemon=True).start()




@app.on_event("shutdown")
def shutdown_event():
    GLOBAL_PUBLIC_TUNNEL.stop()
    host_orchestrator.stop()
    local_worker.stop()


@app.middleware("http")
async def add_no_cache_header(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.get("/", response_class=FileResponse)
def serve_index():
    return FileResponse(
        os.path.join(static_dir, "index.html"),
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )



# ---------------------------------------------------------
# Cluster & Fleet Management APIs
# ---------------------------------------------------------

@app.get("/api/cluster")
def get_cluster_status():
    from orchest.profiler.node_profiler import NodeProfiler
    nodes = host_orchestrator.get_cluster_topology(include_disabled=True, include_self=True)
    if not nodes:
        host_profiler = NodeProfiler(node_id="host_master")
        local_node = host_profiler.profile()
        setattr(local_node, "tcp_port", 5555)
        setattr(local_node, "alias", "Host Master (Local)")
        setattr(local_node, "enabled", True)
    try:
        from orchest.profiler.profile_manager import sync_online_cluster_nodes
        sync_online_cluster_nodes(nodes)
    except Exception:
        pass

    host_ver = get_current_version()
    nodes_payload = []
    for n in nodes:
        nd = n.to_dict()
        mode = getattr(n, "connection_mode", host_orchestrator.worker_modes.get(n.node_id, "lan"))
        nd["connection_mode"] = mode
        nd["tunnel_active"] = (mode == "reverse_tunnel" and GLOBAL_TUNNEL_REGISTRY.is_connected(n.node_id))
        w_ver = host_ver if n.node_id == host_orchestrator.node_id else host_orchestrator.worker_versions.get(n.node_id)
        nd["app_version"] = w_ver
        nd["version_mismatch"] = bool(w_ver and w_ver != host_ver)
        nodes_payload.append(nd)

    return {
        "host_version": host_ver,
        "cluster_name": host_orchestrator.cluster_name,
        "node_count": len(nodes),
        "active_nodes_count": len([n for n in nodes if getattr(n, "enabled", True)]),
        "active_model": host_orchestrator.active_model_name,
        "model_configs": MODEL_CONFIGS,
        "nodes": nodes_payload,
        "node_configs": host_orchestrator.node_configs,
        "slice_plan": [s.to_dict() for s in host_orchestrator.current_slice_plan],
    }


def _replan_with_last_settings() -> Optional[str]:
    """
    Re-partitions the active model after the set of enabled nodes changed, reusing the
    settings of the last plan (architecture, dtype, planning config, partition mode) instead
    of silently falling back to defaults. Deploys the new plan right away when the engine is
    loading or running, so workers and the host executor never disagree on layer ranges.
    Returns an error message when the model no longer fits, None on success.
    """
    model_name = host_orchestrator.active_model_name
    if not model_name or model_name.startswith("external/"):
        return None
    info = host_orchestrator.current_plan_info or {}
    arch = dict(info.get("architecture") or {})
    if not arch:
        cfg_m = MODEL_CONFIGS.get(model_name, {})
        arch = {k: cfg_m.get(k) for k in ("num_layers", "hidden_size", "intermediate_size", "num_heads", "num_kv_heads")}
    pc = info.get("planning_config") or {}
    mode = info.get("partition_mode") or "auto"
    if mode == "ratio":
        mode = "auto"  # the old ratios were tied to the old node count
    try:
        host_orchestrator.plan_model_slicing(
            model_name=model_name,
            num_layers=arch.get("num_layers"),
            hidden_size=arch.get("hidden_size"),
            intermediate_size=arch.get("intermediate_size"),
            num_heads=arch.get("num_heads"),
            num_kv_heads=arch.get("num_kv_heads"),
            dtype_bytes=arch.get("dtype_bytes"),
            partition_mode=mode,
            alpha=pc.get("alpha"),
            prompt_len=pc.get("prompt_len"),
            max_seq_len=pc.get("max_seq_len"),
            max_new_tokens=pc.get("max_new_tokens"),
            concurrency=pc.get("concurrency"),
            objective=pc.get("objective"),
            num_microbatches=pc.get("num_microbatches"),
        )
    except (ValueError, RuntimeError) as e:
        return str(e)
    if SWARM_ENGINE_STATE.get("enabled") or SWARM_ENGINE_STATE.get("status") in ("RUNNING", "INITIALIZING"):
        host_orchestrator.deploy_slice_plan()
    return None


@app.post("/api/node/update")
def update_node(req: NodeUpdateRequest):
    cfg = host_orchestrator.update_node_config(
        node_id=req.node_id, alias=req.alias, enabled=req.enabled
    )
    # Re-partition model slice if enabled/disabled state changed
    replan_error = None
    if req.enabled is not None and host_orchestrator.active_model_name:
        replan_error = _replan_with_last_settings()
    resp = {"status": "SUCCESS", "node_id": req.node_id, "config": cfg}
    if replan_error:
        resp["replan_error"] = replan_error
    return resp


@app.post("/api/node/delete")
def delete_node(req: NodeDeleteRequest):
    was_in_plan = any(
        getattr(a.node, "node_id", None) == req.node_id for a in (host_orchestrator.current_slice_plan or [])
    )
    ok = host_orchestrator.delete_node(req.node_id)
    resp = {"status": "SUCCESS" if ok else "NOT_FOUND", "node_id": req.node_id}
    if ok and was_in_plan:
        replan_error = _replan_with_last_settings()
        if replan_error:
            resp["replan_error"] = replan_error
    return resp


@app.post("/api/node/ping")
def ping_node(req: NodePingRequest):
    start = time.time()
    reachable = False
    if req.ip and req.ip.startswith("tunnel://"):
        ok, res_meta, _ = TensorTransportClient.send_and_receive_tensor(
            target_ip=req.ip,
            target_port=req.port,
            msg_type=MessageType.PING,
            meta={"ts": start},
            secret_key=host_orchestrator.secret_key,
            timeout=5.0,
        )
        reachable = bool(ok)
    else:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2.0)
            sock.connect((req.ip, req.port))
            sock.close()
            reachable = True
        except Exception:
            reachable = False

    rtt_ms = round((time.time() - start) * 1000, 2)
    if host_orchestrator and req.node_id in host_orchestrator.worker_nodes:
        setattr(host_orchestrator.worker_nodes[req.node_id], "last_rtt_ms", rtt_ms if reachable else 999.0)

    return {
        "node_id": req.node_id,
        "reachable": reachable,
        "rtt_ms": rtt_ms if reachable else 999.0,
    }


# ---------------------------------------------------------
# Remote, Cloud (GCP), VM & Google Colab Tunnel APIs
# ---------------------------------------------------------

class RemoteWorkerRegisterRequest(BaseModel):
    node_metrics: Dict[str, Any]
    tcp_port: int = 5555
    worker_status: str = "IDLE"
    connection_mode: str = "direct"  # "direct" | "reverse_tunnel"
    app_version: Optional[str] = None


class RemoteWorkerHeartbeatRequest(BaseModel):
    node_metrics: Optional[Dict[str, Any]] = None
    node_id: Optional[str] = None
    tcp_port: int = 5555
    worker_status: str = "IDLE"
    connection_mode: str = "direct"
    app_version: Optional[str] = None


class RemoteWorkerUnregisterRequest(BaseModel):
    node_id: str


class ManualRemoteNodeRequest(BaseModel):
    ip_address: str
    tcp_port: int = 5555
    node_id: Optional[str] = None
    alias: Optional[str] = None
    ram_total_mb: float = 16384.0
    vram_total_mb: float = 15360.0
    gpu_name: str = "Remote Cloud/VM GPU"
    device_type: str = "cuda"
    estimated_tflops: float = 20.0


class ClusterSettingsRequest(BaseModel):
    cluster_name: str


@app.post("/api/cluster/settings")
def update_cluster_settings(req: ClusterSettingsRequest):
    name = host_orchestrator.set_cluster_name(req.cluster_name)
    return {"status": "SUCCESS", "cluster_name": name}


@app.post("/api/cluster/register")
def register_remote_worker(req: RemoteWorkerRegisterRequest):
    try:
        nm = NodeMetrics.from_dict(req.node_metrics)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid node_metrics: {e}")

    res = host_orchestrator.register_remote_worker(
        node_metrics=nm,
        tcp_port=req.tcp_port,
        connection_mode=req.connection_mode,
        app_version=req.app_version,
    )
    if res.get("status") == "REJECTED":
        raise HTTPException(status_code=403, detail=res.get("reason", "Rejected"))
    res["cluster_name"] = host_orchestrator.cluster_name
    return res


@app.post("/api/cluster/heartbeat")
def heartbeat_remote_worker(req: RemoteWorkerHeartbeatRequest):
    nm = None
    nid = req.node_id
    if req.node_metrics:
        try:
            nm = NodeMetrics.from_dict(req.node_metrics)
            nid = nm.node_id
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid node_metrics: {e}")
    if not nid:
        raise HTTPException(status_code=400, detail="node_id or node_metrics is required")

    ok = host_orchestrator.heartbeat_remote_worker(nid, node_metrics=nm, app_version=req.app_version)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Worker '{nid}' is not registered")
    return {"status": "OK", "node_id": nid}


@app.post("/api/cluster/unregister")
def unregister_remote_worker(req: RemoteWorkerUnregisterRequest):
    removed = host_orchestrator.unregister_remote_worker(req.node_id)
    GLOBAL_TUNNEL_REGISTRY.unregister_session(req.node_id)
    return {"status": "SUCCESS" if removed else "NOT_FOUND", "node_id": req.node_id}


@app.post("/api/cluster/add_node")
def add_manual_remote_node(req: ManualRemoteNodeRequest):
    """
    Manually registers a reachable remote VM / GCP Compute Engine / Tailscale node
    by IP/hostname and TCP port, probing reachability and RTT first.
    """
    ip = req.ip_address.strip()
    if not ip:
        raise HTTPException(status_code=400, detail="ip_address is required")

    start = time.time()
    reachable = False
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3.0)
        sock.connect((ip, req.tcp_port))
        sock.close()
        reachable = True
    except Exception:
        reachable = False

    rtt_ms = round((time.time() - start) * 1000, 2) if reachable else 999.0
    if not reachable:
        raise HTTPException(
            status_code=502,
            detail=f"Cannot reach {ip}:{req.tcp_port}. Ensure Worker is running and firewall allows TCP {req.tcp_port}, or use --reverse-tunnel for NAT/Colab.",
        )

    from orchest.profiler.node_profiler import GPUMetrics
    nid = req.node_id or f"remote_{ip.replace('.', '_')}_{req.tcp_port}"
    gpu = GPUMetrics(
        index=0,
        name=req.gpu_name,
        vram_total_mb=req.vram_total_mb,
        vram_free_mb=req.vram_total_mb,
        vram_used_mb=0.0,
        utilization_pct=0.0,
        temperature_c=None,
        compute_capability="Remote",
        device_type=req.device_type,
        estimated_tflops=req.estimated_tflops,
    )
    nm = NodeMetrics(
        node_id=nid,
        hostname=req.alias or ip,
        ip_address=ip,
        os_system="Linux",
        os_release="Remote",
        arch="x86_64",
        cpu_model="Remote Cloud/VM CPU",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        cpu_frequency_mhz=2400.0,
        cpu_usage_pct=0.0,
        ram_total_mb=req.ram_total_mb,
        ram_available_mb=req.ram_total_mb,
        ram_used_pct=0.0,
        gpus=[gpu],
        battery_pct=None,
        power_plugged=True,
        timestamp=time.time(),
        status="READY",
    )
    if req.alias:
        host_orchestrator.update_node_config(nid, alias=req.alias, enabled=True)
    res = host_orchestrator.register_remote_worker(
        node_metrics=nm,
        tcp_port=req.tcp_port,
        connection_mode="direct",
        rtt_ms=rtt_ms,
        bw_mbps=100.0,
    )
    return {"status": "SUCCESS", "reachable": True, "rtt_ms": rtt_ms, "registration": res}


class EnrollRequest(BaseModel):
    csr_pem: str
    node_name: Optional[str] = None


class JoinClusterRequest(BaseModel):
    host_url: Optional[str] = None  # default: the host this worker currently follows
    token: Optional[str] = None     # optional ORCHEST_DASHBOARD_TOKEN; saved to .env on success
    ca_fingerprint: Optional[str] = None
    ssl_verify: bool = True


def _safe_pki_status() -> Dict[str, Any]:
    try:
        return pki.pki_status()
    except Exception as e:
        return {"warnings": [str(e)]}


@app.get("/api/cluster/pki")
def get_pki_status():
    """Role, CA fingerprint and expiry dates of this machine's credentials (no secrets)."""
    return _safe_pki_status()


@app.post("/api/cluster/enroll")
def enroll_node(req: EnrollRequest):
    """
    Host side of joining: signs a worker's certificate request with this cluster's CA.
    Remote callers are authenticated by the dashboard token in the auth middleware.
    """
    try:
        return pki.sign_enrollment(req.csr_pem, req.node_name)
    except pki.PKIError as e:
        raise HTTPException(status_code=409 if "not the CA" in str(e) else 400, detail=str(e))


def _normalize_host_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if not url:
        return ""
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    from urllib.parse import urlparse
    parsed = urlparse(url)
    if parsed.scheme == "http" and parsed.port is None and parsed.hostname:
        netloc = f"{parsed.hostname}:8000"
        url = parsed._replace(netloc=netloc).geturl().rstrip("/")
    return url


@app.post("/api/cluster/join")
def join_cluster(req: JoinClusterRequest):
    """Worker side: enroll with a host's CA, then reload the transport with the new certificate."""
    host_url = _normalize_host_url(req.host_url or "")
    if not host_url:
        target = get_remote_host_target()
        if not target:
            raise HTTPException(status_code=400, detail="No host to join: pass host_url or connect to a host first.")
        host_url = f"http://{target['host_ip']}:{target['port']}"
    token = (req.token or "").strip() or None
    try:
        status = pki.enroll_with_host(
            host_url,
            token=token,
            node_name=local_worker.profiler.node_id,
            ssl_verify=req.ssl_verify,
            expected_fingerprint=req.ca_fingerprint,
        )
    except pki.PKIError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if token:
        try:
            save_env_tokens(dashboard_token=token)
        except Exception:
            pass
    try:
        local_worker.reload_credentials()
    except Exception as e:
        status = dict(status)
        status.setdefault("warnings", []).append(f"Joined, but restart Orchest to reload the transport ({e}).")
    return {"status": "SUCCESS", "host_url": host_url, "pki": status}


@app.get("/api/cluster/remote_info")
def get_remote_connection_info(request: Request):
    token = configured_token()
    host_header = request.headers.get("host") or "localhost:8000"
    scheme = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
    local_url = f"{scheme}://{host_header}"
    pub_status = GLOBAL_PUBLIC_TUNNEL.status()
    effective_url = pub_status.get("public_url") or local_url
    return {
        "host_url": effective_url,
        "local_url": local_url,
        "public_tunnel": pub_status,
        "token_configured": token is not None,
        "token_valid": token is not None and len(token) >= 16,
        "dashboard_token": token or "",
        "active_tunnels": GLOBAL_TUNNEL_REGISTRY.connected_node_ids(),
        "ca_fingerprint": _safe_pki_status().get("ca_fingerprint_display"),
        "join_command": (
            f"python scripts/join_cluster.py --host-url http://{local_worker.profiler.get_ip_address()}:8000 "
            f"--token {token or '<SET_ORCHEST_DASHBOARD_TOKEN>'} "
            f"--ca-fingerprint \"{_safe_pki_status().get('ca_fingerprint_display', '')}\""
        ),
        "colab_command": (
            f"python apps/worker_node.py --host-url {effective_url} "
            f"--token {token or '<SET_ORCHEST_DASHBOARD_TOKEN>'} --reverse-tunnel"
        ),
        "gcp_vm_command": (
            f"python apps/worker_node.py --host-url {effective_url} "
            f"--token {token or '<SET_ORCHEST_DASHBOARD_TOKEN>'} --advertise-ip <VM_PUBLIC_IP> --port 5555"
        ),
    }


@app.get("/api/tunnel/public/status")
def public_tunnel_status():
    return GLOBAL_PUBLIC_TUNNEL.status()


@app.post("/api/tunnel/public/start")
def public_tunnel_start(request: Request):
    import secrets
    # Auto-generate a strong session token if none was configured yet so Colab workers can authenticate immediately
    if not configured_token() or len(configured_token() or "") < 16:
        os.environ[TOKEN_ENV] = secrets.token_urlsafe(24)
    try:
        st = GLOBAL_PUBLIC_TUNNEL.start(local_port=8000, auto_install=True, timeout=25.0)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start Cloudflare Tunnel: {e}")

    token = configured_token()
    pub_url = st.get("public_url")
    return {
        **st,
        "token": token,
        "colab_command": f"python apps/worker_node.py --host-url {pub_url} --token {token} --reverse-tunnel",
    }


@app.post("/api/tunnel/public/stop")
def public_tunnel_stop():
    return GLOBAL_PUBLIC_TUNNEL.stop()


@app.get("/api/tunnel/stream/{node_id}")
def tunnel_stream(node_id: str):
    """Persistent binary HTTP stream consumed by a ReverseTunnelClient (Colab / NAT VM)."""
    return StreamingResponse(
        GLOBAL_TUNNEL_REGISTRY.stream_generator(node_id),
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "no-cache, no-store",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/tunnel/reply/{node_id}/{req_id}")
async def tunnel_reply(node_id: str, req_id: str, request: Request):
    """Receives binary TensorPacket responses from a ReverseTunnelClient."""
    body = await request.body()
    ok = GLOBAL_TUNNEL_REGISTRY.submit_reply(node_id, req_id, body)
    if not ok:
        raise HTTPException(status_code=404, detail="Unknown or expired tunnel request")
    return {"status": "OK"}


# ---------------------------------------------------------
# OTA Self-Update & Version Management APIs
# ---------------------------------------------------------

@app.get("/api/system/version")
def system_version():
    return {"version": get_current_version()}


class UpdateApplyRequest(BaseModel):
    channel: str = "stable"


@app.get("/api/system/update/check")
def system_update_check(channel: str = "stable"):
    if channel not in ("stable", "test"):
        raise HTTPException(status_code=400, detail="channel must be 'stable' or 'test'")
    try:
        return check_for_updates(channel=channel)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Update check failed: {e}")


@app.post("/api/system/update/apply")
def system_update_apply(req: Optional[UpdateApplyRequest] = None):
    channel = req.channel if req else "stable"
    if channel not in ("stable", "test"):
        raise HTTPException(status_code=400, detail="channel must be 'stable' or 'test'")
    try:
        result = apply_update(install_deps=True, channel=channel)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Update failed: {e}")
    if result.get("restart_required"):
        schedule_process_restart(delay_sec=0.8)
    return result


class EnvTokensRequest(BaseModel):
    hf_token: Optional[str] = None
    dashboard_token: Optional[str] = None
    gemini_key: Optional[str] = None
    openai_key: Optional[str] = None
    claude_key: Optional[str] = None
    clear_hf: bool = False
    clear_dashboard: bool = False
    clear_gemini: bool = False
    clear_openai: bool = False
    clear_claude: bool = False


@app.get("/api/system/env_tokens")
def system_get_env_tokens():
    return get_token_status()


@app.post("/api/system/env_tokens")
def system_save_env_tokens(req: EnvTokensRequest):
    try:
        return save_env_tokens(
            hf_token=req.hf_token,
            dashboard_token=req.dashboard_token,
            gemini_key=req.gemini_key,
            openai_key=req.openai_key,
            claude_key=req.claude_key,
            clear_hf=req.clear_hf,
            clear_dashboard=req.clear_dashboard,
            clear_gemini=req.clear_gemini,
            clear_openai=req.clear_openai,
            clear_claude=req.clear_claude,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------
# Worker Node APIs (Authorization, Status, Logs)
# ---------------------------------------------------------

@app.get("/api/worker/status")
def get_worker_status():
    metrics = local_worker.profiler.profile()
    data = metrics.to_dict()
    data["tcp_port"] = local_worker.tcp_port
    data["worker_status"] = local_worker.status
    data["is_connected"] = (local_worker.status != "OFFLINE")
    data["auto_accept"] = local_worker.auto_accept
    data["pending_requests"] = local_worker.pending_requests
    data["connection_history"] = local_worker.connection_history
    data["slice_info"] = local_worker.slice_info
    data["connected_host"] = local_worker.get_connected_host()
    data["pki"] = _safe_pki_status()
    data["engine_status"] = SWARM_ENGINE_STATE["status"]
    data["engine_enabled"] = SWARM_ENGINE_STATE["enabled"]
    data["next_benchmark_countdown_sec"] = SWARM_ENGINE_STATE.get("next_benchmark_countdown_sec", 300)
    return data


@app.post("/api/worker/set_host")
def set_worker_host(req: SetHostRequest):
    local_worker.connected_host_ip = req.host_ip
    local_worker.connected_host_port = req.port or 8000
    return {"status": "SUCCESS", "connected_host": local_worker.get_connected_host()}


@app.post("/api/worker/toggle")
def toggle_worker(req: WorkerToggleRequest):
    if req.auto_accept is not None:
        local_worker.auto_accept = req.auto_accept

    if req.action == "start":
        if local_worker.status == "OFFLINE":
            try:
                local_worker.start()
            except Exception as e:
                logger.error(f"Failed to start local worker: {e}")
                return {"status": "ERROR", "message": str(e), "worker_status": local_worker.status, "auto_accept": local_worker.auto_accept}
        return {"status": "SUCCESS", "worker_status": local_worker.status, "auto_accept": local_worker.auto_accept}
    elif req.action == "stop":
        try:
            local_worker.stop()
        except Exception as e:
            logger.error(f"Failed to stop local worker: {e}")
        return {"status": "SUCCESS", "worker_status": "OFFLINE", "auto_accept": local_worker.auto_accept}
    elif req.action == "update":
        return {"status": "SUCCESS", "worker_status": local_worker.status, "auto_accept": local_worker.auto_accept}
    return {"status": "ERROR", "message": "Unknown action"}


@app.post("/api/worker/respond_request")
def respond_worker_request(req: WorkerRespondRequest):
    if req.action == "accept":
        ok = local_worker.accept_request(req.request_id)
        return {"status": "ACCEPTED" if ok else "NOT_FOUND", "request_id": req.request_id}
    elif req.action == "reject":
        ok = local_worker.reject_request(req.request_id)
        return {"status": "REJECTED" if ok else "NOT_FOUND", "request_id": req.request_id}
    return {"status": "ERROR", "message": "Invalid action"}


@app.post("/api/worker/clear_history")
def clear_worker_history():
    local_worker.connection_history = []
    return {"status": "SUCCESS"}


# ---------------------------------------------------------
# Slicing & Swarm Generation APIs
# ---------------------------------------------------------

def _call_external_provider(model_name: str, prompt: str, max_tokens: int = 1024, temperature: float = 0.7) -> str:
    """Calls Gemini, OpenAI (GPT), or Anthropic (Claude) REST APIs when an external/* model is selected."""
    model_id = model_name.split("/", 1)[1] if "/" in model_name else model_name
    low = model_id.lower()

    if "gemini" in low:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured. Add it in Manage Fleet -> External AI Providers.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
        r = requests.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
            },
            timeout=60.0,
        )
        r.raise_for_status()
        data = r.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if "claude" in low:
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured. Add it in Manage Fleet -> External AI Providers.")
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model_id,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60.0,
        )
        r.raise_for_status()
        return r.json()["content"][0]["text"]

    # Default: OpenAI / GPT-compatible
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured. Add it in Manage Fleet -> External AI Providers.")
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model_id,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=60.0,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


@app.post("/api/partition")
def trigger_partition(req: PartitionRequest):
    if not req.model_name or not req.model_name.strip():
        raise HTTPException(status_code=400, detail="Vui lòng chọn mô hình (AI Model Option) trước khi phân mảnh.")
    if req.model_name.startswith("external/"):
        host_orchestrator.active_model_name = req.model_name
        host_orchestrator.current_slice_plan = []
        return {
            "status": "SUCCESS",
            "model_name": req.model_name,
            "num_layers": 0,
            "partition_mode": "external_api",
            "alpha": None,
            "plan_info": {"solver": "external_cloud_api", "model_name": req.model_name},
            "slice_plan": [],
        }
    cfg = MODEL_CONFIGS.get(req.model_name, {"num_layers": 24, "hidden_size": 896, "intermediate_size": 4864, "num_heads": 14, "num_kv_heads": 2})
    num_layers = req.num_layers or cfg["num_layers"]
    hidden_size = req.hidden_size or cfg["hidden_size"]
    intermediate_size = req.intermediate_size or cfg["intermediate_size"]
    num_heads = req.num_heads or cfg.get("num_heads", 16)
    num_kv_heads = req.num_kv_heads or cfg.get("num_kv_heads", None)

    try:
        slice_plan = host_orchestrator.plan_model_slicing(
            model_name=req.model_name,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            partition_mode=req.partition_mode,
            custom_ratios=req.custom_ratios,
            alpha=req.alpha,
            dtype_bytes=req.dtype_bytes,
            prompt_len=req.prompt_len,
            max_seq_len=req.max_seq_len,
            max_new_tokens=req.max_new_tokens,
            concurrency=req.concurrency,
            objective=req.objective,
            num_microbatches=req.num_microbatches,
        )
    except (ValueError, RuntimeError) as e:
        # Infeasible plans (memory) and invalid settings are reported, never deployed
        raise HTTPException(status_code=400, detail=str(e))
    host_orchestrator.deploy_slice_plan()
    info = host_orchestrator.current_plan_info
    return {
        "status": "SUCCESS",
        "model_name": req.model_name,
        "num_layers": num_layers,
        "partition_mode": req.partition_mode,
        "alpha": info.get("planning_config", {}).get("alpha"),
        "plan_info": info,
        "slice_plan": [s.to_dict() for s in slice_plan],
    }


@app.post("/api/generate")
def run_generation(req: GenerateRequest):
    remote_host = get_remote_host_target(req.host_ip)
    if remote_host:
        try:
            url = f"http://{remote_host['host_ip']}:{remote_host['port']}/api/generate"
            proxy_resp = requests.post(url, json=req.model_dump(), stream=True, headers=auth_headers(), timeout=60)
            def _proxy_gen_stream():
                for line in proxy_resp.iter_lines():
                    if line:
                        yield line.decode("utf-8") + "\n\n"
            return StreamingResponse(_proxy_gen_stream(), media_type="text/event-stream")
        except Exception as e:
            err_text = str(e)  # `e` is unbound once the except block ends; the stream runs later

            def _err_stream():
                err = json.dumps({"token": f" (Error connecting to Host Master at {remote_host['host_ip']}: {err_text})"})
                yield f"data: {err}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(_err_stream(), media_type="text/event-stream")

    SWARM_ENGINE_STATE["enabled"] = True
    SWARM_ENGINE_STATE["status"] = "RUNNING"
    if not host_orchestrator.current_slice_plan:
        host_orchestrator.plan_model_slicing("Qwen/Qwen2.5-0.5B-Instruct")
        host_orchestrator.deploy_slice_plan()

    def _event_generator():
        try:
            stream = swarm_generator.generate_stream(
                prompt=req.prompt,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                demo_mode=req.demo_mode,
            )
            for chunk in stream:
                if chunk:
                    payload = json.dumps({"token": chunk})
                    yield f"data: {payload}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            err_payload = json.dumps({"token": f" (Error: {e})"})
            yield f"data: {err_payload}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(_event_generator(), media_type="text/event-stream")


@app.post("/api/generate/stop")
def stop_generation(host_ip: Optional[str] = None):
    remote_host = get_remote_host_target(host_ip)
    if remote_host:
        try:
            requests.post(f"http://{remote_host['host_ip']}:{remote_host['port']}/api/generate/stop", headers=auth_headers(), timeout=2.0)
        except Exception:
            pass
        return {"status": "STOPPED", "message": "Inference generation was aborted on Host Master."}

    swarm_generator.request_stop()
    return {"status": "STOPPED", "message": "Inference generation was forcefully aborted."}


# ---------------------------------------------------------
# Unified Swarm Chat APIs (Shared Across Host & All Workers)
# ---------------------------------------------------------

@app.get("/api/chat/messages")
def get_chat_messages(host_ip: Optional[str] = None):
    remote_host = get_remote_host_target(host_ip)
    if remote_host:
        try:
            url = f"http://{remote_host['host_ip']}:{remote_host['port']}/api/chat/messages"
            r = requests.get(url, headers=auth_headers(), timeout=2.5)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
    return {"status": "SUCCESS", "messages": SWARM_CHAT_MESSAGES}


@app.post("/api/chat/send")
def send_chat_message(req: ChatSendRequest):
    remote_host = get_remote_host_target(req.host_ip)
    if remote_host:
        # Worker computer forwards prompt to Host Master to run Swarm Inference
        try:
            url = f"http://{remote_host['host_ip']}:{remote_host['port']}/api/chat/send"
            forward_payload = req.model_dump()
            if not forward_payload.get("sender_name"):
                metrics = local_worker.profiler.profile()
                forward_payload["sender_name"] = f"Worker ({metrics.hostname or metrics.ip_address})"
                forward_payload["sender_role"] = "worker"

            proxy_resp = requests.post(url, json=forward_payload, stream=True, headers=auth_headers(), timeout=60)
            def _proxy_stream():
                for line in proxy_resp.iter_lines():
                    if line:
                        yield line.decode("utf-8") + "\n\n"
            return StreamingResponse(_proxy_stream(), media_type="text/event-stream")
        except Exception as e:
            err_text = str(e)  # `e` is unbound once the except block ends; the stream runs later

            def _err_stream():
                err_payload = json.dumps({"token": f" (Failed to reach Host Master at {remote_host['host_ip']}: {err_text})", "error": True})
                yield f"data: {err_payload}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(_err_stream(), media_type="text/event-stream")

    # Host Master executes Swarm Inference and updates shared chat
    active_m = host_orchestrator.active_model_name or ""
    SWARM_ENGINE_STATE["enabled"] = True
    SWARM_ENGINE_STATE["status"] = "RUNNING"
    if not active_m.startswith("external/") and not host_orchestrator.current_slice_plan:
        host_orchestrator.plan_model_slicing("Qwen/Qwen2.5-0.5B-Instruct")
        host_orchestrator.deploy_slice_plan()

    # Append User Message to Shared Log
    user_msg_id = f"msg_{int(time.time()*1000)}_u"
    sender_title = req.sender_name or ("Host Master" if req.sender_role == "host" else "Worker Node")
    user_msg = {
        "id": user_msg_id,
        "role": "user",
        "sender_name": sender_title,
        "sender_role": req.sender_role,
        "content": req.prompt,
        "timestamp": time.strftime("%H:%M:%S"),
        "streaming": False,
    }
    SWARM_CHAT_MESSAGES.append(user_msg)

    # Append Assistant Placeholder to Shared Log
    asst_msg_id = f"msg_{int(time.time()*1000)}_a"
    asst_msg = {
        "id": asst_msg_id,
        "role": "assistant",
        "sender_name": "Swarm AI",
        "sender_role": "assistant",
        "content": "",
        "timestamp": time.strftime("%H:%M:%S"),
        "streaming": True,
    }
    SWARM_CHAT_MESSAGES.append(asst_msg)

    # Keep chat history size bounded to last 150 messages
    if len(SWARM_CHAT_MESSAGES) > 150:
        SWARM_CHAT_MESSAGES.pop(1)

    def _chat_stream_generator():
        try:
            if (host_orchestrator.active_model_name or "").startswith("external/"):
                text = _call_external_provider(
                    host_orchestrator.active_model_name,
                    prompt=req.prompt,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                )
                asst_msg["content"] = text
                asst_msg["streaming"] = False
                yield f"data: {json.dumps({'token': text, 'msg_id': asst_msg_id})}\n\n"
                yield "data: [DONE]\n\n"
                return

            stream = swarm_generator.generate_stream(
                prompt=req.prompt,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                demo_mode=req.demo_mode,
            )
            accumulated_text = ""
            for chunk in stream:
                if chunk:
                    accumulated_text += chunk
                    asst_msg["content"] = accumulated_text
                    payload = json.dumps({"token": chunk, "msg_id": asst_msg_id})
                    yield f"data: {payload}\n\n"
            asst_msg["streaming"] = False
            yield "data: [DONE]\n\n"
        except Exception as e:
            asst_msg["streaming"] = False
            asst_msg["content"] += f" (Error: {e})"
            err_payload = json.dumps({"token": f" (Error: {e})", "msg_id": asst_msg_id, "error": True})
            yield f"data: {err_payload}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(_chat_stream_generator(), media_type="text/event-stream")


@app.post("/api/chat/stop")
def stop_chat(host_ip: Optional[str] = None):
    remote_host = get_remote_host_target(host_ip)
    if remote_host:
        try:
            requests.post(f"http://{remote_host['host_ip']}:{remote_host['port']}/api/chat/stop", headers=auth_headers(), timeout=2.0)
        except Exception:
            pass
        return {"status": "STOPPED", "message": "Chat stopped on Host Master."}
    swarm_generator.request_stop()
    return {"status": "STOPPED", "message": "Chat stopped."}


@app.post("/api/chat/clear")
def clear_chat(host_ip: Optional[str] = None):
    remote_host = get_remote_host_target(host_ip)
    if remote_host:
        try:
            requests.post(f"http://{remote_host['host_ip']}:{remote_host['port']}/api/chat/clear", headers=auth_headers(), timeout=2.0)
        except Exception:
            pass
    SWARM_CHAT_MESSAGES.clear()
    SWARM_CHAT_MESSAGES.append({
        "id": "welcome_msg",
        "role": "system",
        "sender_name": "Orchest Swarm",
        "sender_role": "system",
        "content": "👋 Welcome to <strong>Orchest Computing</strong>! Type a prompt in the chat box below to perform token-by-token swarm inference across connected LAN edge devices.",
        "timestamp": time.strftime("%H:%M:%S"),
        "streaming": False,
    })
    return {"status": "SUCCESS"}



# ---------------------------------------------------------
# Client Hardware Inference Rating APIs
# ---------------------------------------------------------

@app.get("/api/benchmark/rating")
def get_benchmark_rating():
    return LATEST_BENCHMARK


@app.post("/api/benchmark/refresh")
def refresh_benchmark_rating():
    def _run_bg():
        try:
            run_client_hardware_rating(duration=2.5, cooldown=0.5)
        except Exception as e:
            print(f"Error during manual benchmark refresh: {e}")

    threading.Thread(target=_run_bg, daemon=True).start()
    return {"status": "STARTED", "message": "Hardware inference benchmark started in background."}


# ---------------------------------------------------------
# Swarm Inference Engine Power & Auto-Benchmark Control APIs
# ---------------------------------------------------------

@app.get("/api/engine/status")
def get_engine_status():
    elapsed = time.time() - SWARM_ENGINE_STATE["last_benchmark_time"]
    remaining = max(0, int(SWARM_ENGINE_STATE["auto_benchmark_interval_sec"] - elapsed))
    SWARM_ENGINE_STATE["next_benchmark_countdown_sec"] = remaining
    return SWARM_ENGINE_STATE


_ENGINE_LOCK = threading.Lock()
_ENGINE_GENERATION = {"id": 0}  # bumped on every toggle; a warmup only publishes its own result


@app.post("/api/engine/toggle")
def toggle_engine(req: EngineToggleRequest):
    target_model = (req.model_name or "").strip() or host_orchestrator.active_model_name
    if req.enabled and not target_model:
        raise HTTPException(
            status_code=400,
            detail="No model selected yet. Please select a model and click Apply Partition before starting Swarm Inference.",
        )
    with _ENGINE_LOCK:
        if (
            req.enabled
            and SWARM_ENGINE_STATE.get("status") == "INITIALIZING"
            and SWARM_ENGINE_STATE.get("loading_model") == target_model
        ):
            return SWARM_ENGINE_STATE  # double click: that model is already being loaded
        _ENGINE_GENERATION["id"] += 1
        generation = _ENGINE_GENERATION["id"]
        SWARM_ENGINE_STATE["enabled"] = req.enabled
        if req.enabled:
            SWARM_ENGINE_STATE["status"] = "INITIALIZING"
            SWARM_ENGINE_STATE["loading_model"] = target_model
            SWARM_ENGINE_STATE.pop("last_error", None)  # bỏ lỗi cũ của lần nạp trước
        else:
            SWARM_ENGINE_STATE["status"] = "STANDBY"
            SWARM_ENGINE_STATE.pop("loading_model", None)

    def _is_current() -> bool:
        return _ENGINE_GENERATION["id"] == generation

    if req.enabled:
        def _warmup_worker():
            try:
                if target_model.startswith("external/"):
                    host_orchestrator.active_model_name = target_model
                    host_orchestrator.current_slice_plan = []
                else:
                    if (
                        not host_orchestrator.current_slice_plan
                        or host_orchestrator.active_model_name != target_model
                    ):
                        cfg_m = MODEL_CONFIGS.get(target_model, {})
                        host_orchestrator.plan_model_slicing(
                            model_name=target_model,
                            num_layers=cfg_m.get("num_layers"),
                            hidden_size=cfg_m.get("hidden_size"),
                            intermediate_size=cfg_m.get("intermediate_size"),
                            num_heads=cfg_m.get("num_heads"),
                            num_kv_heads=cfg_m.get("num_kv_heads"),
                        )
                    if not host_orchestrator.is_current_plan_deployed():
                        # Re-planned in Standby (node toggled/deleted) or never deployed:
                        # without this, wait_until_ready would poll the workers for 15 minutes.
                        host_orchestrator.deploy_slice_plan()
                    if not _is_current():
                        return
                    swarm_generator.warmup_model(target_model)
                    if swarm_generator.pipeline_executor is not None:
                        swarm_generator.pipeline_executor.wait_until_ready(timeout_s=900.0, poll_s=1.5)
                with _ENGINE_LOCK:
                    if not _is_current():
                        return  # stopped (or restarted) while loading: that call owns the state
                    SWARM_ENGINE_STATE["status"] = "RUNNING" if SWARM_ENGINE_STATE["enabled"] else "STANDBY"
                    SWARM_ENGINE_STATE.pop("loading_model", None)
            except Exception as e:
                print(f"Warmup error: {e}")
                with _ENGINE_LOCK:
                    if not _is_current():
                        return
                    SWARM_ENGINE_STATE["enabled"] = False
                    SWARM_ENGINE_STATE["status"] = "STANDBY"
                    SWARM_ENGINE_STATE.pop("loading_model", None)
                    SWARM_ENGINE_STATE["last_error"] = str(e)
            finally:
                # A Stop pressed mid-load already ran unload_model(); free what this warmup
                # loaded after that, unless a newer Start now owns the generator.
                with _ENGINE_LOCK:
                    stale = not _is_current() and not SWARM_ENGINE_STATE.get("enabled")
                if stale:
                    swarm_generator.unload_model()

        threading.Thread(target=_warmup_worker, daemon=True).start()
    else:
        swarm_generator.request_stop()
        swarm_generator.unload_model()
        SWARM_ENGINE_STATE["last_benchmark_time"] = time.time()
        SWARM_ENGINE_STATE["next_benchmark_countdown_sec"] = SWARM_ENGINE_STATE["auto_benchmark_interval_sec"]

    return SWARM_ENGINE_STATE


@app.on_event("shutdown")
def on_app_shutdown():
    print("[Server] 🧹 Running shutdown cache cleanup...")
    cleanup_incomplete_downloads(remove_aborted_models=True)
    try:
        from orchest.profiler.profile_manager import sync_online_cluster_nodes
        sync_online_cluster_nodes([])
    except Exception:
        pass


@app.post("/api/cache/clean")
def clean_cache(full_purge: bool = False):
    if full_purge:
        reclaimed = purge_all_cached_models()
    else:
        reclaimed = cleanup_incomplete_downloads(remove_aborted_models=True)
    return {
        "status": "SUCCESS",
        "action": "FULL_PURGE" if full_purge else "INCOMPLETE_CLEANUP",
        "reclaimed_bytes": reclaimed,
        "reclaimed_mb": round(reclaimed / (1024 * 1024), 2),
    }


@app.get("/api/models/installed")
def get_installed_models(include_system_cache: bool = True):
    """
    Returns list of all models installed/cached with their metadata:
    name, layers, time, version, size, architecture, status, etc.
    """
    models = list_installed_models(include_system_cache=include_system_cache)
    installing_name = None
    if local_worker.status == "LOADING" and isinstance(local_worker.slice_info, dict):
        installing_name = local_worker.slice_info.get("model_name")
    elif SWARM_ENGINE_STATE.get("status") == "INITIALIZING" and host_orchestrator.active_model_name:
        installing_name = host_orchestrator.active_model_name

    seen_installing = False
    for m in models:
        name = m.get("name")
        if installing_name and name == installing_name and m.get("status") != "Ready":
            m["status"] = "Installing"
            seen_installing = True
        if name in MODEL_CONFIGS:
            cfg = MODEL_CONFIGS[name]
            if not m.get("layers"):
                m["layers"] = cfg.get("num_layers")
            if not m.get("params"):
                m["params"] = cfg.get("params")
            if not m.get("hidden_size"):
                m["hidden_size"] = cfg.get("hidden_size")
            if not m.get("intermediate_size"):
                m["intermediate_size"] = cfg.get("intermediate_size")
            if not m.get("num_heads"):
                m["num_heads"] = cfg.get("num_heads")
            if not m.get("num_kv_heads"):
                m["num_kv_heads"] = cfg.get("num_kv_heads")

    if installing_name and not seen_installing and not any(m.get("name") == installing_name and m.get("status") == "Ready" for m in models):
        cfg = MODEL_CONFIGS.get(installing_name, {})
        models.insert(0, {
            "name": installing_name,
            "layers": cfg.get("num_layers"),
            "params": cfg.get("params"),
            "version": "downloading",
            "full_version": "downloading",
            "architecture": "Transformer",
            "dtype": "N/A",
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "size_bytes": 0,
            "size_str": "Downloading...",
            "status": "Installing",
            "location": "App Models (OC/models)",
            "is_app_cache": True,
            "path": get_app_models_dir(),
        })

    total_bytes = sum(m.get("size_bytes", 0) for m in models)
    return {
        "status": "SUCCESS",
        "models_dir": get_app_models_dir(),
        "total_models": len(models),
        "total_size_bytes": total_bytes,
        "total_size_str": format_size(total_bytes),
        "models": models,
    }


@app.get("/api/models/install_progress")
def get_models_install_progress():
    """Returns per-worker model download/loading progress (%, MB, speed, ETA)."""
    workers_progress = []
    plan = host_orchestrator.current_slice_plan or []
    seen_ids = set()

    for idx, sa in enumerate(plan):
        node = sa.node
        nid = node.node_id
        if nid in seen_ids:
            continue
        seen_ids.add(nid)
        alias = getattr(node, "alias", nid)
        is_local = (nid == host_orchestrator.node_id or nid == local_worker.profiler.node_id)

        if is_local:
            dp = dict(local_worker.download_progress)
            w_status = local_worker.status
        else:
            ok, st_meta, _ = TensorTransportClient.send_and_receive_tensor(
                target_ip=node.ip_address,
                target_port=getattr(node, "tcp_port", 5555),
                msg_type=MessageType.STAGE_STATUS,
                meta={"stage_index": idx},
                secret_key=host_orchestrator.secret_key,
                transport_type=host_orchestrator.transport_type,
                timeout=2.0,
            )
            dp = st_meta.get("download_progress", {}) if ok else {}
            w_status = st_meta.get("worker_status", "UNREACHABLE") if ok else "UNREACHABLE"

        dl_b = dp.get("downloaded_bytes", 0) or 0
        tot_b = dp.get("total_bytes", 0) or 0
        spd_b = dp.get("speed_bps", 0.0) or 0.0
        l_tot = dp.get("layers_total") or sa.layers_count
        l_inst = l_tot if w_status == "READY" else (dp.get("layers_installed", 0) or 0)
        workers_progress.append({
            "node_id": nid,
            "alias": alias,
            "ip_address": node.ip_address,
            "stage": idx,
            "layers": [sa.layer_start, sa.layer_end],
            "layers_installed": l_inst,
            "layers_total": l_tot,
            "worker_status": w_status,
            "percent": dp.get("percent", 100.0 if w_status == "READY" else 0.0),
            "downloaded_mb": round(dl_b / (1024 * 1024), 1),
            "total_mb": round(tot_b / (1024 * 1024), 1),
            "speed_mb_s": round(spd_b / (1024 * 1024), 2),
            "eta_seconds": dp.get("eta_seconds"),
            "stage_state": dp.get("stage", "ready" if w_status == "READY" else "idle"),
        })

    if not workers_progress:
        dp = dict(local_worker.download_progress)
        dl_b = dp.get("downloaded_bytes", 0) or 0
        tot_b = dp.get("total_bytes", 0) or 0
        spd_b = dp.get("speed_bps", 0.0) or 0.0
        l_tot = dp.get("layers_total", 0) or 0
        l_inst = l_tot if local_worker.status == "READY" else (dp.get("layers_installed", 0) or 0)
        workers_progress.append({
            "node_id": local_worker.profiler.node_id,
            "alias": "Local Worker",
            "ip_address": "127.0.0.1",
            "stage": 0,
            "layers": [],
            "layers_installed": l_inst,
            "layers_total": l_tot,
            "worker_status": local_worker.status,
            "percent": dp.get("percent", 0.0),
            "downloaded_mb": round(dl_b / (1024 * 1024), 1),
            "total_mb": round(tot_b / (1024 * 1024), 1),
            "speed_mb_s": round(spd_b / (1024 * 1024), 2),
            "eta_seconds": dp.get("eta_seconds"),
            "stage_state": dp.get("stage", "idle"),
        })

    ov_dl = round(sum(w["downloaded_mb"] for w in workers_progress), 1)
    ov_tot = round(sum(w["total_mb"] for w in workers_progress), 1)
    ov_spd = round(sum(w["speed_mb_s"] for w in workers_progress), 2)
    ov_layers_inst = sum(w["layers_installed"] for w in workers_progress)
    ov_layers_tot = sum(w["layers_total"] for w in workers_progress)
    if ov_tot > 0:
        ov_pct = min(100.0, round((ov_dl / ov_tot) * 100.0, 1))
    elif workers_progress:
        ov_pct = round(sum(w["percent"] for w in workers_progress) / len(workers_progress), 1)
    else:
        ov_pct = 0.0
    etas = [w["eta_seconds"] for w in workers_progress if w.get("eta_seconds") is not None]
    ov_eta = max(etas) if etas else None

    return {
        "installing": bool(local_worker.status == "LOADING" or SWARM_ENGINE_STATE.get("status") == "INITIALIZING"),
        "model_name": host_orchestrator.active_model_name or (local_worker.slice_info or {}).get("model_name"),
        "overall": {
            "percent": ov_pct,
            "downloaded_mb": ov_dl,
            "total_mb": ov_tot,
            "speed_mb_s": ov_spd,
            "eta_seconds": ov_eta,
            "layers_installed": ov_layers_inst,
            "layers_total": ov_layers_tot,
        },
        "workers": workers_progress,
    }


class DeleteModelRequest(BaseModel):
    path: str
    model_name: Optional[str] = None


@app.post("/api/models/delete")
def delete_model_endpoint(req: DeleteModelRequest):
    """Safely deletes an installed model from local disk cache (only when inference is stopped)."""
    if (
        SWARM_ENGINE_STATE.get("enabled")
        or SWARM_ENGINE_STATE.get("status") in ("RUNNING", "INITIALIZING")
        or local_worker.status in ("BUSY", "LOADING")
    ):
        raise HTTPException(
            status_code=409,
            detail="Vui lòng tắt Swarm Inference (Stop / Standby Mode) trước khi xóa mô hình.",
        )

    result = delete_installed_model(req.path)
    if result.get("status") == "ERROR":
        raise HTTPException(status_code=400, detail=result.get("message"))

    # Unload any cached weights / slice plan in RAM so deleted model cannot still run
    swarm_generator.unload_model()
    local_worker.slice_module = None
    local_worker.slice_info = None
    local_worker.kv_store.clear()
    if local_worker.status != "OFFLINE":
        local_worker.status = "IDLE"
    if not req.model_name or host_orchestrator.active_model_name == req.model_name:
        host_orchestrator.active_model_name = None
        host_orchestrator.current_slice_plan = []

    return result




