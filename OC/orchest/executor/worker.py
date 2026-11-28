import logging
import threading
import time
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from ..profiler.node_profiler import NodeProfiler, NodeMetrics
from ..network.discovery import UDPDiscoveryService, NodeBeacon
from ..network.transport import TensorTransportServer, TensorTransportClient
from ..network.remote_tunnel import ReverseTunnelClient
from ..network.dashboard_auth import TOKEN_ENV, TOKEN_HEADER
from ..network.protocol import MessageType
from ..models.auto_slicer import AutoModelSlicer, ModelSliceModule
from .kv_cache import KVCacheSessionStore, KVCacheMismatchError, run_stage_with_cache
from . import device_stats
from ..models.cache_cleaner import cleanup_incomplete_downloads
from ..models.model_policy import ModelNotAllowedError, check_model_allowed, is_model_allowed
from ..updater import get_current_version

logger = logging.getLogger("WorkerNode")


class WorkerNode:
    """
    Worker Node Process running on edge device (Windows, Mac, Linux).
    Hosts and computes assigned model layer slice in Swarm Inference.
    Supports live connection authorization (Accept / Reject) and connection history logging.
    """

    def __init__(
        self,
        node_id: Optional[str] = None,
        tcp_port: int = 5555,
        discovery_port: int = 59001,
        secret_key: Optional[bytes] = None,
        auto_accept: bool = True,
        transport_type: str = "raw_tcp",
        enable_discovery_listener: bool = True,
        host_url: Optional[str] = None,
        auth_token: Optional[str] = None,
        advertise_ip: Optional[str] = None,
        reverse_tunnel: bool = False,
        ssl_verify: bool = True,
    ):
        import os
        self.host_url = (host_url or os.environ.get("ORCHEST_HOST_URL", "")).strip().rstrip("/") or None
        self.auth_token = (auth_token or os.environ.get(TOKEN_ENV, "")).strip() or None
        self.reverse_tunnel = bool(reverse_tunnel)
        self.ssl_verify = bool(ssl_verify)
        effective_ip = f"tunnel://{node_id}" if (self.reverse_tunnel and node_id) else advertise_ip
        self.profiler = NodeProfiler(node_id=node_id, advertise_ip=effective_ip)
        if self.reverse_tunnel and not effective_ip:
            self.profiler.advertise_ip = f"tunnel://{self.profiler.node_id}"

        self.tcp_port = tcp_port
        self.discovery_port = discovery_port
        self.secret_key = secret_key
        self.auto_accept = auto_accept
        self.transport_type = transport_type
        self.enable_discovery_listener = enable_discovery_listener

        self.discovery_service = UDPDiscoveryService(port=discovery_port)
        self.transport_server = TensorTransportServer(
            host="0.0.0.0", port=tcp_port, secret_key=secret_key, transport_type=transport_type
        )
        self._tunnel_client: Optional[ReverseTunnelClient] = None
        self._remote_heartbeat_thread: Optional[threading.Thread] = None

        self.loaded_model: Optional[nn.Module] = None
        self.slice_module: Optional[ModelSliceModule] = None
        # Per-generation-session KV caches for this worker's slice
        self.kv_store = KVCacheSessionStore(max_sessions=8)
        # Last slice-load failure (e.g. OOM while loading weights), reported to the host
        self.last_load_error: Optional[str] = None
        self.slice_info: Optional[Dict[str, Any]] = None
        self.next_node_ip: Optional[str] = None
        self.next_node_port: Optional[int] = None
        self.status = "OFFLINE"
        self._is_running = False

        # Connected Host Master tracking
        self.connected_host_ip: Optional[str] = None
        self.connected_host_id: Optional[str] = None
        self.connected_host_port: int = 8000

        # Connection authorization & history logs
        self.pending_requests: List[Dict[str, Any]] = []
        self.connection_history: List[Dict[str, Any]] = []

    def get_connected_host(self) -> Dict[str, Any]:
        """Returns the currently connected host information."""
        h_ip = self.connected_host_ip
        h_id = self.connected_host_id
        h_port = self.connected_host_port or 8000

        if not h_ip:
            for item in self.connection_history:
                if item.get("status") == "ACCEPTED" and item.get("host_ip"):
                    h_ip = item["host_ip"]
                    h_id = item.get("host_id", "host_master")
                    break

        local_ip = self.profiler.profile().ip_address
        is_remote = bool(h_ip and h_ip not in ("127.0.0.1", "localhost", local_ip))
        return {
            "host_id": h_id or "host_master",
            "host_ip": h_ip or "127.0.0.1",
            "dashboard_port": h_port,
            "is_remote": is_remote,
        }

    def start(self):
        if self._is_running and self.status != "OFFLINE":
            logger.info(f"WorkerNode ID={self.profiler.node_id} is already running (status={self.status}).")
            return

        logger.info(f"Starting WorkerNode ID={self.profiler.node_id} on TCP port {self.tcp_port}")
        self.status = "IDLE"
        self._is_running = True
        self.transport_server.on_tensor_received_cb = self._on_message_received
        self.transport_server.start()

        # Start listening for Host Beacons to auto-align transport mode and learn Host IP
        if self.enable_discovery_listener:
            def _on_host_beacon(payload):
                new_transport = payload.get("transport", "raw_tcp")
                self.switch_transport(new_transport)
                h_ip = payload.get("host_ip")
                if h_ip:
                    self.connected_host_ip = h_ip
                    self.connected_host_id = payload.get("host_id", "host_master")
                    self.connected_host_port = payload.get("dashboard_port", 8000)
                
            self.discovery_service.on_host_beacon_received = _on_host_beacon
            self.discovery_service.start_beacon_listener()
            logger.info("UDP Discovery beacon listener active (listening for Host configurations).")

        # Start UDP Auto-Discovery Beacon Sender
        def beacon_provider():
            metrics = self.profiler.profile()
            return NodeBeacon(
                node_metrics=metrics,
                tcp_port=self.tcp_port,
                worker_status=self.status,
                timestamp=time.time(),
            )

        self.discovery_service.start_beacon_sender(beacon_provider, interval_sec=2.0)
        logger.info("UDP Discovery Beacon broadcast started.")

        if self.host_url:
            self._start_remote_uplink()

    def _remote_headers(self) -> Dict[str, str]:
        return {TOKEN_HEADER: self.auth_token} if self.auth_token else {}

    def _start_remote_uplink(self) -> None:
        """Connects to a remote Host over HTTP/HTTPS (GCP, VM, Tailscale, or Colab tunnel)."""
        import requests
        from urllib.parse import urlparse

        parsed = urlparse(self.host_url)
        if parsed.hostname:
            self.connected_host_ip = parsed.hostname
            self.connected_host_port = parsed.port or (443 if parsed.scheme == "https" else 80)

        if self.reverse_tunnel:
            self._tunnel_client = ReverseTunnelClient(
                host_url=self.host_url,
                node_id=self.profiler.node_id,
                message_handler=self._on_message_received,
                auth_token=self.auth_token,
                secret_key=self.secret_key,
                ssl_verify=self.ssl_verify,
            )
            self._tunnel_client.start()

        def _uplink_loop():
            session = requests.Session()
            reg_url = f"{self.host_url}/api/cluster/register"
            hb_url = f"{self.host_url}/api/cluster/heartbeat"
            mode = "reverse_tunnel" if self.reverse_tunnel else "direct"
            registered = False

            while self._is_running:
                try:
                    metrics = self.profiler.profile()
                    payload = {
                        "node_metrics": metrics.to_dict(),
                        "tcp_port": self.tcp_port,
                        "worker_status": self.status,
                        "connection_mode": mode,
                        "app_version": get_current_version(),
                    }
                    url = hb_url if registered else reg_url
                    r = session.post(
                        url,
                        json=payload,
                        headers=self._remote_headers(),
                        timeout=8.0,
                        verify=self.ssl_verify,
                    )
                    if r.status_code == 200:
                        if not registered:
                            logger.info(f"Registered with remote Host at {self.host_url} (mode={mode}).")
                        registered = True
                    elif r.status_code == 404:
                        registered = False
                    else:
                        logger.warning(f"Remote host {url} returned {r.status_code}: {r.text[:150]}")
                except Exception as e:
                    registered = False
                    logger.warning(f"Remote host uplink error ({self.host_url}): {e}")

                for _ in range(30):
                    if not self._is_running:
                        break
                    time.sleep(0.1)

            if registered:
                try:
                    session.post(
                        f"{self.host_url}/api/cluster/unregister",
                        json={"node_id": self.profiler.node_id},
                        headers=self._remote_headers(),
                        timeout=3.0,
                        verify=self.ssl_verify,
                    )
                except Exception:
                    pass
            session.close()

        self._remote_heartbeat_thread = threading.Thread(
            target=_uplink_loop, daemon=True, name="RemoteHostUplink"
        )
        self._remote_heartbeat_thread.start()

    def switch_transport(self, new_transport: str):
        if self.transport_type == new_transport:
            return

        logger.info(f"Host transport protocol change detected: {new_transport}. Re-binding server from {self.transport_type}...")
        try:
            self.transport_server.stop()
            self.transport_type = new_transport
            self.transport_server = TensorTransportServer(
                host="0.0.0.0", port=self.tcp_port, secret_key=self.secret_key, transport_type=new_transport
            )
            self.transport_server.on_tensor_received_cb = self._on_message_received
            if self._is_running:
                self.transport_server.start()
                logger.info(f"Worker transport server successfully re-bound to: {new_transport}")
        except Exception as e:
            logger.error(f"Failed to switch worker transport: {e}")

    def stop(self):
        self._is_running = False
        if self._tunnel_client is not None:
            self._tunnel_client.stop()
            self._tunnel_client = None
        if self._remote_heartbeat_thread and self._remote_heartbeat_thread.is_alive():
            self._remote_heartbeat_thread.join(timeout=1.5)
        self.discovery_service.stop()
        self.transport_server.stop()
        self.kv_store.clear()
        self.status = "OFFLINE"
        try:
            from orchest.models.cache_cleaner import cleanup_incomplete_downloads
            cleanup_incomplete_downloads(remove_aborted_models=True)
        except Exception:
            pass
        logger.info("WorkerNode stopped.")

    def record_history_log(
        self,
        event_type: str,
        host_id: str,
        host_ip: str,
        model_name: str,
        details: str,
        status: str,
    ) -> Dict[str, Any]:
        log_entry = {
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": event_type,
            "host_id": host_id or "host_master",
            "host_ip": host_ip or "127.0.0.1",
            "model_name": model_name or "N/A",
            "details": details,
            "status": status,
        }
        self.connection_history.insert(0, log_entry)
        # Keep recent 100 entries
        if len(self.connection_history) > 100:
            self.connection_history = self.connection_history[:100]
        return log_entry

    def accept_request(self, req_id: str) -> bool:
        target_req = None
        for req in self.pending_requests:
            if req["id"] == req_id:
                target_req = req
                break

        if not target_req:
            return False

        self.pending_requests = [r for r in self.pending_requests if r["id"] != req_id]
        meta = target_req["meta"]

        self.connected_host_id = target_req.get("host_id", "host_master")
        self.connected_host_ip = target_req.get("host_ip", "127.0.0.1")
        self.connected_host_port = meta.get("dashboard_port", 8000)

        self.record_history_log(
            event_type="HOST_CONNECT",
            host_id=self.connected_host_id,
            host_ip=self.connected_host_ip,
            model_name=meta.get("model_name", "LLM"),
            details=f"Accepted Layers [{meta.get('layer_start')}..{meta.get('layer_end')}] of {meta.get('total_layers')}",
            status="ACCEPTED",
        )

        self._execute_slice_load(meta)
        return True

    def reject_request(self, req_id: str) -> bool:
        target_req = None
        for req in self.pending_requests:
            if req["id"] == req_id:
                target_req = req
                break

        if not target_req:
            return False

        self.pending_requests = [r for r in self.pending_requests if r["id"] != req_id]
        meta = target_req["meta"]

        self.record_history_log(
            event_type="HOST_CONNECT",
            host_id=target_req.get("host_id", "host_master"),
            host_ip=target_req.get("host_ip", "127.0.0.1"),
            model_name=meta.get("model_name", "LLM"),
            details=f"Rejected Layers [{meta.get('layer_start')}..{meta.get('layer_end')}]",
            status="REJECTED",
        )
        self.status = "REJECTED"
        return True

    def _on_message_received(
        self, msg_type: MessageType, meta: Dict[str, Any], tensor: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if msg_type == MessageType.DISPATCH_SLICE:
            self._handle_dispatch_slice(meta)
            return None
        elif msg_type == MessageType.FORWARD_TENSOR:
            return self._handle_forward_tensor(meta, tensor)
        elif msg_type == MessageType.STAGE_STATUS:
            loaded = (
                [self.slice_module.start_idx, self.slice_module.end_idx]
                if self.slice_module is not None else None
            )
            return {
                "worker_status": self.status,
                "loaded_layers": loaded,
                "load_error": self.last_load_error,
                "node_id": self.profiler.node_id,
            }, None
        elif msg_type == MessageType.RELEASE_SESSION:
            session_id = meta.get("session_id")
            if session_id:
                self.kv_store.release(session_id)
            return None
        elif msg_type == MessageType.PING:
            return {"pong": True, "node_id": self.profiler.node_id, "timestamp": time.time()}, None
        return None

    def _handle_dispatch_slice(self, meta: Dict[str, Any]):
        model_name = meta.get("model_name", "Qwen/Qwen2.5-0.5B-Instruct")
        start_idx = meta.get("layer_start", 0)
        end_idx = meta.get("layer_end", 23)
        total_layers = meta.get("total_layers", 24)
        host_id = meta.get("host_id", "host_master")
        host_ip = meta.get("host_ip", "127.0.0.1")
        dashboard_port = meta.get("dashboard_port", 8000)

        self.connected_host_id = host_id
        self.connected_host_ip = host_ip
        self.connected_host_port = dashboard_port

        if not is_model_allowed(model_name):
            # Never download or execute a model this node has not allowed; the host sees
            # the reason through STAGE_STATUS / forward errors.
            try:
                check_model_allowed(model_name)
            except ModelNotAllowedError as e:
                self.slice_module = None
                self.last_load_error = f"ModelNotAllowedError: {e}"
            self.status = "IDLE"
            logger.warning(self.last_load_error)
            self.record_history_log(
                event_type="DISPATCH_REJECTED",
                host_id=host_id,
                host_ip=host_ip,
                model_name=model_name,
                details="Model not on this node's allowlist",
                status="REJECTED",
            )
            return

        req_id = str(uuid.uuid4())[:8]
        req_obj = {
            "id": req_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "host_id": host_id,
            "host_ip": host_ip,
            "model_name": model_name,
            "layer_start": start_idx,
            "layer_end": end_idx,
            "total_layers": total_layers,
            "meta": meta,
        }

        if not self.auto_accept:
            self.pending_requests.append(req_obj)
            self.status = "INVITATION_PENDING"
            self.record_history_log(
                event_type="INVITATION_RECEIVED",
                host_id=host_id,
                host_ip=host_ip,
                model_name=model_name,
                details=f"Incoming invitation for Layers [{start_idx}..{end_idx}]",
                status="PENDING",
            )
            logger.info(f"Incoming connection invitation from {host_id} @ {host_ip}. Awaiting Worker Accept/Reject.")
            return

        # Auto-accept flow
        self.record_history_log(
            event_type="HOST_CONNECT",
            host_id=host_id,
            host_ip=host_ip,
            model_name=model_name,
            details=f"Connected & Allocated Layers [{start_idx}..{end_idx}] ({end_idx - start_idx + 1} layers)",
            status="ACCEPTED",
        )
        self._execute_slice_load(meta)

    def _execute_slice_load(self, meta: Dict[str, Any]):
        model_name = meta["model_name"]
        start_idx = meta["layer_start"]
        end_idx = meta["layer_end"]
        total_layers = meta["total_layers"]
        self.next_node_ip = meta.get("next_ip")
        self.next_node_port = meta.get("next_port")

        logger.info(
            f"Loading Slice Assignment: Model={model_name}, Layers [{start_idx}..{end_idx}] of {total_layers}"
        )
        self.status = "LOADING"
        self.slice_info = meta
        # Never keep serving the previous slice while (or after failing at) loading the new one.
        self.slice_module = None
        self.last_load_error = None
        requested_dtype = meta.get("dtype")

        def _bg_load():
            device = "cpu"
            if torch.cuda.is_available():
                device = "cuda:0"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"

            try:
                # Cached keys/values belong to the previous slice; never reuse them.
                self.kv_store.clear()
                self.slice_module = AutoModelSlicer.load_selective_slice(
                    model_name=model_name,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    total_layers=total_layers,
                    device=device,
                    dtype=(
                        getattr(torch, requested_dtype)
                        if isinstance(requested_dtype, str) and hasattr(torch, requested_dtype)
                        else (torch.float16 if device != "cpu" else torch.float32)
                    ),
                )
                self.status = "READY"
                logger.info(f"Model Slice [{start_idx}..{end_idx}] loaded successfully on {device} via selective sharding.")
            except BaseException as e:
                is_interrupted = isinstance(e, (KeyboardInterrupt, SystemExit))
                if is_interrupted:
                    logger.info("Model download/loading interrupted by user (SIGINT/abort).")
                else:
                    logger.warning(f"Background model slice load notice: {e}")
                    self.last_load_error = f"{type(e).__name__}: {e}"
                self.status = "IDLE"
                try:
                    cleanup_incomplete_downloads(remove_aborted_models=True)
                except Exception:
                    pass
                if is_interrupted:
                    return

        threading.Thread(target=_bg_load, daemon=True).start()

    def _handle_forward_tensor(
        self, meta: Dict[str, Any], input_tensor: Optional[torch.Tensor]
    ) -> Any:
        if input_tensor is None:
            return {"error": "Missing input tensor"}, None
        if self.slice_module is None:
            if self.last_load_error:
                return {"error": f"Worker slice load failed: {self.last_load_error}"}, None
            return {"error": "Worker slice module not initialized or still loading"}, None

        expected = (meta.get("layer_start"), meta.get("layer_end"))
        loaded = (self.slice_module.start_idx, self.slice_module.end_idx)
        if expected[0] is not None and expected[1] is not None and tuple(expected) != loaded:
            return {
                "error": f"Worker holds layers [{loaded[0]}..{loaded[1]}] but host requested "
                         f"[{expected[0]}..{expected[1]}]"
            }, None

        self.status = "BUSY"
        device = next(self.slice_module.parameters()).device
        tensor_in = input_tensor.to(device)
        if meta.get("reset_peak_memory"):
            device_stats.reset_peak_memory(device)
        device_stats.synchronize(device)
        t_start = time.perf_counter()

        session_id = meta.get("session_id")
        try:
            if session_id:
                out_tensor = run_stage_with_cache(
                    self.slice_module,
                    tensor_in,
                    self.kv_store,
                    session_id=session_id,
                    past_len=int(meta.get("past_len", 0)),
                    reset_cache=bool(meta.get("reset_cache", False)),
                )
            else:
                with torch.no_grad():
                    out_tensor = self.slice_module(tensor_in)
        except KVCacheMismatchError as e:
            self.status = "READY"
            logger.error(str(e))
            return {"error": str(e)}, None
        except Exception as e:
            self.status = "READY"
            logger.error(f"Stage forward failed: {e}")
            if device_stats.is_oom_error(str(e)) and torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {"error": f"Stage forward failed: {e}"}, None

        device_stats.synchronize(device)
        stage_compute_ms = (time.perf_counter() - t_start) * 1000.0
        self.status = "READY"
        trace_meta = {
            "stage_compute_ms": round(stage_compute_ms, 4),
            "peak_memory_mb": device_stats.peak_memory_mb(device),
            "peak_memory_kind": device_stats.peak_memory_kind(device),
            "device": str(device),
            "layers": [loaded[0], loaded[1]],
            "node_id": self.profiler.node_id,
        }

        # Forward output directly to next peer only if requested
        if meta.get("forward_to_next", False) and self.next_node_ip and self.next_node_port:
            try:
                TensorTransportClient.send_packet(
                    target_ip=self.next_node_ip,
                    target_port=self.next_node_port,
                    msg_type=MessageType.FORWARD_TENSOR,
                    meta=meta,
                    tensor=out_tensor,
                    secret_key=self.secret_key,
                    transport_type=self.transport_type,
                )
            except Exception as e:
                logger.warning(f"Failed to forward packet to next node: {e}")
        else:
            logger.info("Pipeline stage completed on this node.")

        return trace_meta, out_tensor

