"""
Reverse HTTP/HTTPS Binary Tunnel for NAT-traversed Workers (Google Colab, Kaggle,
behind-NAT VMs, corporate firewalls).

Why this exists:
  Cloud notebooks (Colab/Kaggle) and home/office VMs behind NAT cannot open inbound TCP
  ports for the Host to connect to. Instead, the Worker opens an outbound persistent
  HTTP/HTTPS stream (`GET /api/tunnel/stream/{node_id}`) to the Host's FastAPI port (8000)
  and replies via a persistent keep-alive `POST /api/tunnel/reply/{node_id}/{req_id}`.

  Both ends still frame payloads with `TensorPacket` (CRC32 + optional AES-GCM-256),
  and the Host's `TensorTransportClient` routes any `tunnel://<node_id>` address
  transparently through `GLOBAL_TUNNEL_REGISTRY` without changing `SwarmPipelineExecutor`.
"""

import logging
import queue
import struct
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import requests
import torch

from .protocol import MessageType, TensorPacket

logger = logging.getLogger("RemoteTunnel")

# Frame header sent from Host -> Worker over the HTTP stream:
#   [16-byte ASCII req_id][4-byte uint32 payload_len]
TUNNEL_FRAME_STRUCT = "!16sI"
TUNNEL_FRAME_HEADER_SIZE = struct.calcsize(TUNNEL_FRAME_STRUCT)  # 20 bytes
KEEPALIVE_REQ_ID = b"KEEPALIVE_000000"


class _TunnelSession:
    """Active reverse-tunnel state for one connected remote worker."""

    def __init__(self, node_id: str):
        self.node_id = node_id
        self.session_id = uuid.uuid4().hex[:12]
        self.outbound_queue: queue.Queue = queue.Queue()
        self.pending_lock = threading.Lock()
        self.pending_replies: Dict[str, Tuple[threading.Event, list]] = {}
        self.connected_at = time.time()
        self.last_seen = time.time()
        self.closed = False

    def close(self) -> None:
        self.closed = True
        with self.pending_lock:
            for _, (ev, box) in list(self.pending_replies.items()):
                if not box:
                    box.append(None)
                ev.set()
            self.pending_replies.clear()
        try:
            self.outbound_queue.put_nowait(None)
        except Exception:
            pass


class ReverseTunnelRegistry:
    """
    Host-side registry managing active reverse-tunnel streams from NAT'd workers.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: Dict[str, _TunnelSession] = {}

    def register_session(self, node_id: str) -> _TunnelSession:
        session = _TunnelSession(node_id)
        with self._lock:
            old = self._sessions.get(node_id)
            if old is not None:
                old.close()
            self._sessions[node_id] = session
        logger.info(f"Reverse tunnel registered for worker [{node_id}] (session={session.session_id}).")
        return session

    def unregister_session(self, node_id: str, session: Optional[_TunnelSession] = None) -> None:
        with self._lock:
            cur = self._sessions.get(node_id)
            if cur is None:
                return
            if session is not None and cur is not session:
                return
            del self._sessions[node_id]
        cur.close()
        logger.info(f"Reverse tunnel unregistered for worker [{node_id}].")

    def is_connected(self, node_id: str) -> bool:
        with self._lock:
            s = self._sessions.get(node_id)
            return s is not None and not s.closed

    def connected_node_ids(self) -> list:
        with self._lock:
            return [nid for nid, s in self._sessions.items() if not s.closed]

    def get_session(self, node_id: str) -> Optional[_TunnelSession]:
        with self._lock:
            s = self._sessions.get(node_id)
            if s is not None and not s.closed:
                return s
            return None

    def request(self, node_id: str, packet_bytes: bytes, timeout: float = 45.0) -> bytes:
        """
        Sends a framed TensorPacket over the worker's reverse tunnel and blocks until
        the worker posts the matching reply or the timeout expires.
        """
        session = self.get_session(node_id)
        if session is None:
            raise ConnectionError(f"Reverse tunnel for worker '{node_id}' is not connected.")

        req_id = uuid.uuid4().hex[:16]
        ev = threading.Event()
        box: list = []

        with session.pending_lock:
            if session.closed:
                raise ConnectionError(f"Reverse tunnel for worker '{node_id}' was closed.")
            session.pending_replies[req_id] = (ev, box)

        frame = struct.pack(TUNNEL_FRAME_STRUCT, req_id.encode("ascii"), len(packet_bytes)) + packet_bytes
        session.outbound_queue.put(frame)

        signaled = ev.wait(timeout=timeout)
        with session.pending_lock:
            session.pending_replies.pop(req_id, None)

        if not signaled:
            raise TimeoutError(f"Reverse tunnel request {req_id} to '{node_id}' timed out after {timeout}s.")
        if not box or box[0] is None:
            raise ConnectionError(f"Reverse tunnel for worker '{node_id}' closed before reply arrived.")
        return box[0]

    def submit_reply(self, node_id: str, req_id: str, reply_bytes: bytes) -> bool:
        session = self.get_session(node_id)
        if session is None:
            return False
        session.last_seen = time.time()
        with session.pending_lock:
            entry = session.pending_replies.get(req_id)
            if entry is None:
                return False
            ev, box = entry
            box.append(reply_bytes)
            ev.set()
        return True

    def stream_generator(
        self,
        node_id: str,
        keepalive_interval: float = 10.0,
        on_disconnect: Optional[Callable[[str], None]] = None,
    ) -> Iterator[bytes]:
        """
        Yields binary frames for FastAPI StreamingResponse. Sends periodic keepalive
        frames so cloud proxies (ngrok, Cloudflare Tunnel, GCP LB) keep the stream open.
        """
        session = self.register_session(node_id)
        keepalive_frame = struct.pack(TUNNEL_FRAME_STRUCT, KEEPALIVE_REQ_ID, 0)
        # Send immediate initial keepalive so HTTP headers + first chunk flush right away
        yield keepalive_frame

        try:
            while not session.closed:
                try:
                    item = session.outbound_queue.get(timeout=keepalive_interval)
                except queue.Empty:
                    session.last_seen = time.time()
                    yield keepalive_frame
                    continue
                if item is None:
                    break
                session.last_seen = time.time()
                yield item
        finally:
            self.unregister_session(node_id, session=session)
            if on_disconnect:
                try:
                    on_disconnect(node_id)
                except Exception:
                    pass


GLOBAL_TUNNEL_REGISTRY = ReverseTunnelRegistry()


class ReverseTunnelClient:
    """
    Worker-side reverse tunnel client. Maintains an outbound HTTP/HTTPS stream to the Host
    and executes incoming TensorPackets concurrently on a worker thread pool.
    """

    def __init__(
        self,
        host_url: str,
        node_id: str,
        message_handler: Callable[[MessageType, Dict[str, Any], Optional[torch.Tensor]], Any],
        auth_token: Optional[str] = None,
        secret_key: Optional[bytes] = None,
        ssl_verify: bool = True,
        max_workers: int = 4,
    ):
        self.host_url = host_url.rstrip("/")
        self.node_id = node_id
        self.message_handler = message_handler
        self.auth_token = auth_token
        self.secret_key = secret_key
        self.ssl_verify = ssl_verify

        self._running = False
        self._connected = False
        self._thread: Optional[threading.Thread] = None
        self._active_resp: Optional[requests.Response] = None
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tunnel_worker")
        self._reply_session = requests.Session()
        self._reply_lock = threading.Lock()
        self.last_keepalive_ts: float = 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected

    def _headers(self) -> Dict[str, str]:
        h: Dict[str, str] = {}
        if self.auth_token:
            h["X-Orchest-Token"] = self.auth_token
        return h

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="ReverseTunnelClient")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._connected = False
        resp = self._active_resp
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._executor.shutdown(wait=False)
        try:
            self._reply_session.close()
        except Exception:
            pass

    def _run_loop(self) -> None:
        backoff = 1.0
        stream_url = f"{self.host_url}/api/tunnel/stream/{self.node_id}"
        while self._running:
            try:
                with requests.get(
                    stream_url,
                    headers=self._headers(),
                    stream=True,
                    timeout=(10.0, 30.0),
                    verify=self.ssl_verify,
                ) as resp:
                    if resp.status_code != 200:
                        logger.warning(
                            f"Reverse tunnel handshake failed ({resp.status_code}): {resp.text[:200]}"
                        )
                        self._connected = False
                        time.sleep(backoff)
                        backoff = min(backoff * 2.0, 15.0)
                        continue

                    self._active_resp = resp
                    self._connected = True
                    backoff = 1.0
                    logger.info(f"Reverse tunnel connected to Host at {self.host_url} (node={self.node_id}).")
                    self._read_frames(resp)
            except Exception as e:
                if self._running:
                    logger.warning(f"Reverse tunnel disconnected ({e}); reconnecting in {backoff:.1f}s...")
            finally:
                self._connected = False
                self._active_resp = None

            if self._running:
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 15.0)

    def _read_frames(self, resp: requests.Response) -> None:
        buf = bytearray()
        for chunk in resp.iter_content(chunk_size=65536):
            if not self._running:
                break
            if not chunk:
                continue
            buf.extend(chunk)
            while len(buf) >= TUNNEL_FRAME_HEADER_SIZE:
                req_id_bytes, payload_len = struct.unpack(
                    TUNNEL_FRAME_STRUCT, bytes(buf[:TUNNEL_FRAME_HEADER_SIZE])
                )
                total_len = TUNNEL_FRAME_HEADER_SIZE + payload_len
                if len(buf) < total_len:
                    break
                payload = bytes(buf[TUNNEL_FRAME_HEADER_SIZE:total_len])
                del buf[:total_len]

                if req_id_bytes == KEEPALIVE_REQ_ID:
                    self.last_keepalive_ts = time.time()
                    continue

                req_id = req_id_bytes.decode("ascii", errors="replace")
                self._executor.submit(self._handle_frame, req_id, payload)

    def _handle_frame(self, req_id: str, raw_packet: bytes) -> None:
        try:
            msg_type, meta, tensor = TensorPacket.unpack(raw_packet, secret_key=self.secret_key)
        except Exception as e:
            reply_bytes = TensorPacket.pack(MessageType.ACK, {"status": "ERROR", "error": f"Bad packet: {e}"})
            self._post_reply(req_id, reply_bytes)
            return

        resp_tensor = None
        resp_meta: Dict[str, Any] = {"status": "OK"}
        try:
            cb_out = self.message_handler(msg_type, meta, tensor)
            if isinstance(cb_out, torch.Tensor):
                resp_tensor = cb_out
            elif isinstance(cb_out, tuple) and len(cb_out) >= 2:
                if isinstance(cb_out[0], dict):
                    resp_meta.update(cb_out[0])
                resp_tensor = cb_out[1]
        except Exception as e:
            logger.error(f"Tunnel handler failed for {msg_type}: {e}")
            reply_bytes = TensorPacket.pack(MessageType.ACK, {"status": "ERROR", "error": f"Handler failed: {e}"})
            self._post_reply(req_id, reply_bytes)
            return

        if resp_tensor is not None:
            reply_bytes = TensorPacket.pack(
                MessageType.FORWARD_TENSOR, resp_meta, tensor=resp_tensor, secret_key=self.secret_key
            )
        else:
            reply_bytes = TensorPacket.pack(MessageType.ACK, resp_meta)
        self._post_reply(req_id, reply_bytes)

    def _post_reply(self, req_id: str, reply_bytes: bytes) -> None:
        url = f"{self.host_url}/api/tunnel/reply/{self.node_id}/{req_id}"
        headers = self._headers()
        headers["Content-Type"] = "application/octet-stream"
        try:
            with self._reply_lock:
                r = self._reply_session.post(
                    url, data=reply_bytes, headers=headers, timeout=30.0, verify=self.ssl_verify
                )
            if r.status_code != 200:
                logger.warning(f"Tunnel reply {req_id} rejected ({r.status_code}): {r.text[:120]}")
        except Exception as e:
            logger.error(f"Failed to post tunnel reply {req_id}: {e}")

