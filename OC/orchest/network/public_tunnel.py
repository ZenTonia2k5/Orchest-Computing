"""
Manages an optional outbound Cloudflare Quick Tunnel (`cloudflared`) for exposing
the Host Dashboard / Reverse Tunnel port (8000) to Google Colab and remote Cloud VMs
with a single click from the Dashboard UI.
"""

import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import tarfile
import threading
import time
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger("PublicTunnel")

TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def _bin_dir() -> str:
    d = os.path.join(os.path.expanduser("~"), ".orchest", "bin")
    os.makedirs(d, exist_ok=True)
    return d


def _cloudflared_download_url() -> Optional[str]:
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    if sys_name == "darwin":
        if "arm" in arch or "aarch64" in arch:
            return "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-arm64.tgz"
        return "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-amd64.tgz"
    if sys_name == "linux":
        if "aarch64" in arch or "arm64" in arch:
            return "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64"
        return "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    if sys_name == "windows":
        return "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    return None


class PublicTunnelManager:
    """Starts/stops a local `cloudflared tunnel --url` subprocess and tracks its public URL."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._public_url: Optional[str] = None
        self._last_error: Optional[str] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._url_event = threading.Event()

    def find_binary(self) -> Optional[str]:
        found = shutil.which("cloudflared")
        if found:
            return found
        exe_name = "cloudflared.exe" if platform.system().lower() == "windows" else "cloudflared"
        for candidate in (
            os.path.join(_bin_dir(), exe_name),
            f"/opt/homebrew/bin/{exe_name}",
            f"/usr/local/bin/{exe_name}",
        ):
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return None

    def ensure_binary(self) -> str:
        existing = self.find_binary()
        if existing:
            return existing

        url = _cloudflared_download_url()
        if not url:
            raise RuntimeError(f"Unsupported platform for auto-installing cloudflared: {platform.system()} {platform.machine()}")

        logger.info(f"Downloading cloudflared from {url} ...")
        bdir = _bin_dir()
        exe_name = "cloudflared.exe" if platform.system().lower() == "windows" else "cloudflared"
        target_path = os.path.join(bdir, exe_name)

        resp = requests.get(url, stream=True, timeout=60.0)
        resp.raise_for_status()

        if url.endswith(".tgz"):
            tgz_path = os.path.join(bdir, "cloudflared.tgz")
            with open(tgz_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            with tarfile.open(tgz_path, "r:gz") as tar:
                tar.extractall(bdir)
            try:
                os.remove(tgz_path)
            except Exception:
                pass
        else:
            with open(target_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)

        if not os.path.isfile(target_path):
            raise RuntimeError("cloudflared binary was not found after extraction")

        if platform.system().lower() != "windows":
            st = os.stat(target_path)
            os.chmod(target_path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        logger.info(f"Installed cloudflared to {target_path}")
        return target_path

    def status(self) -> Dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            if not running and self._proc is not None:
                self._public_url = None
            return {
                "running": running,
                "public_url": self._public_url if running else None,
                "installed": self.find_binary() is not None,
                "error": self._last_error,
            }

    def start(self, local_port: int = 8000, auto_install: bool = True, timeout: float = 20.0) -> Dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {
                    "running": True,
                    "public_url": self._public_url,
                    "installed": True,
                    "error": None,
                }
            self._public_url = None
            self._last_error = None
            self._url_event.clear()

        try:
            binary = self.ensure_binary() if auto_install else self.find_binary()
            if not binary:
                raise RuntimeError("cloudflared is not installed.")
        except Exception as e:
            with self._lock:
                self._last_error = str(e)
            raise

        proc = subprocess.Popen(
            [binary, "tunnel", "--url", f"http://127.0.0.1:{local_port}", "--no-autoupdate"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def _read_output():
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    match = TRYCLOUDFLARE_RE.search(line)
                    if match:
                        with self._lock:
                            self._public_url = match.group(0)
                        self._url_event.set()
                        logger.info(f"Public Cloudflare Tunnel ready: {self._public_url}")
            except Exception:
                pass
            finally:
                if proc.poll() is not None and not self._url_event.is_set():
                    with self._lock:
                        self._last_error = f"cloudflared exited with code {proc.returncode}"
                    self._url_event.set()

        with self._lock:
            self._proc = proc
            self._reader_thread = threading.Thread(target=_read_output, daemon=True, name="CloudflaredReader")
            self._reader_thread.start()

        self._url_event.wait(timeout=timeout)
        st = self.status()
        if not st["running"] or not st["public_url"]:
            if not st["error"]:
                st["error"] = "Timed out waiting for trycloudflare.com URL"
            self.stop()
            raise RuntimeError(st["error"])
        return st

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._public_url = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        return self.status()


GLOBAL_PUBLIC_TUNNEL = PublicTunnelManager()

