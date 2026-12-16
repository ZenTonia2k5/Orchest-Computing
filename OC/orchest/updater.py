"""
OTA Auto-Updater for Orchest Computing.

Checks GitHub Releases (or a custom update manifest URL) for newer versions,
verifies the SHA256 checksum of the downloaded code archive, extracts updates
into the app directory while preserving user models (`models/`), certificates
(`certs/`), and fleet configuration (`cluster_nodes_config.json`), only runs
`uv pip install` when `requirements.txt` changes, and restarts the process.
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Dict, Optional, Tuple

import requests

logger = logging.getLogger("OrchestUpdater")

OC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERSION_FILE = os.path.join(OC_ROOT, "VERSION")
UPDATE_URL_ENV = "ORCHEST_UPDATE_URL"
GITHUB_TOKEN_ENV = "ORCHEST_GITHUB_TOKEN"
DEFAULT_MANIFEST_URL = (
    "https://github.com/ZenTonia2k5/Orchest-Computing/releases/latest/download/version.json"
)
GITHUB_RELEASES_API = (
    "https://api.github.com/repos/ZenTonia2k5/Orchest-Computing/releases?per_page=10"
)

# Paths relative to OC/ that must NEVER be overwritten during an OTA update
PRESERVED_REL_PATHS = (
    "models",
    "certs",
    "cluster_nodes_config.json",
    ".env",
)


def get_current_version(version_file: str = VERSION_FILE) -> str:
    try:
        with open(version_file, "r", encoding="utf-8") as f:
            v = f.read().strip()
            return v.lstrip("v") or "0.0.0"
    except FileNotFoundError:
        return "0.0.0"


VERSION_NUMERIC_PARTS = 4  # releases use up to four numbers, e.g. 1.0.4.2


def parse_semver(version_str: str) -> Tuple[int, int, int, int, int, str]:
    """
    Parses versions of up to four numbers (1.0.4 and 1.0.4.2 alike) so that 1.0.4.2 sorts after
    1.0.4.1 and 1.0.4; a missing number counts as 0, so 1.0.4 == 1.0.4.0. Pre-releases
    (e.g. 1.0.1-test.1) sort before final 1.0.1, and 1.0.1-test.2 sorts after 1.0.1-test.1.
    """
    raw = version_str.strip().lstrip("v").split("+", 1)[0]
    if "-" in raw:
        core, pre = raw.split("-", 1)
        is_final = 0
    else:
        core, pre = raw, ""
        is_final = 1
    parts = core.split(".")
    nums = []
    for i in range(VERSION_NUMERIC_PARTS):
        try:
            nums.append(int(parts[i]) if i < len(parts) else 0)
        except ValueError:
            nums.append(0)
    return (nums[0], nums[1], nums[2], nums[3], is_final, pre)


def is_newer_version(remote_version: str, local_version: str) -> bool:
    return parse_semver(remote_version) > parse_semver(local_version)


def is_prerelease(version_str: str) -> bool:
    return "-" in version_str.strip().lstrip("v")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _auth_headers() -> Dict[str, str]:
    tok = os.environ.get(GITHUB_TOKEN_ENV, "").strip()
    if tok:
        return {"Authorization": f"Bearer {tok}"}
    return {}


def get_manifest_url(override_url: Optional[str] = None, channel: str = "stable", timeout: float = 10.0) -> str:
    if override_url:
        return override_url.strip()
    env_url = os.environ.get(UPDATE_URL_ENV, "").strip()
    if env_url:
        return env_url
    if channel == "test":
        r = requests.get(GITHUB_RELEASES_API, headers=_auth_headers(), timeout=timeout)
        r.raise_for_status()
        releases = r.json()
        for rel in releases:
            if rel.get("draft") or not rel.get("prerelease"):
                continue
            for asset in rel.get("assets", []):
                if asset.get("name") == "version.json" and asset.get("browser_download_url"):
                    return asset["browser_download_url"]
        raise RuntimeError("No test/pre-release build with version.json found on GitHub Releases.")
    return DEFAULT_MANIFEST_URL


def check_for_updates(
    manifest_url: Optional[str] = None,
    timeout: float = 10.0,
    version_file: str = VERSION_FILE,
    channel: str = "stable",
) -> Dict[str, Any]:
    url = get_manifest_url(manifest_url, channel=channel, timeout=timeout)
    current = get_current_version(version_file)
    resp = requests.get(url, headers=_auth_headers(), timeout=timeout)
    resp.raise_for_status()
    manifest = resp.json()

    latest = str(manifest.get("version", "0.0.0")).lstrip("v")
    local_is_test = is_prerelease(current)
    target_is_test = (channel == "test")
    channel_switch = (local_is_test != target_is_test) and (latest != current)
    update_avail = is_newer_version(latest, current) or channel_switch
    return {
        "channel": channel,
        "current_version": current,
        "latest_version": latest,
        "update_available": update_avail,
        "channel_switch": channel_switch,
        "download_url": manifest.get("download_url"),
        "sha256": manifest.get("sha256"),
        "requirements_sha256": manifest.get("requirements_sha256"),
        "release_notes": manifest.get("release_notes", ""),
        "published_at": manifest.get("published_at"),
        "manifest_url": url,
    }


def _is_preserved(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    for p in PRESERVED_REL_PATHS:
        if norm == p or norm.startswith(p + "/"):
            return True
    return False


def _safe_extract_tar_gz(tar_path: str, dest_dir: str) -> None:
    dest_real = os.path.realpath(dest_dir)
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = os.path.realpath(os.path.join(dest_real, member.name))
            if member_path != dest_real and not member_path.startswith(dest_real + os.sep):
                raise ValueError(f"Unsafe path in update archive: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Symlinks/hardlinks are not permitted in update archive: {member.name}")
        tar.extractall(dest_real)


def _install_requirements(req_path: str) -> None:
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", sys.executable, "-r", req_path]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-r", req_path]
    logger.info(f"Installing updated dependencies: {' '.join(cmd)}")
    subprocess.check_call(cmd)


def apply_update(
    manifest_url: Optional[str] = None,
    app_dir: str = OC_ROOT,
    install_deps: bool = True,
    timeout: float = 60.0,
    channel: str = "stable",
) -> Dict[str, Any]:
    """
    Downloads and verifies the latest release archive, overlays updated files onto
    `app_dir` while preserving user data (`models/`, `certs/`, `cluster_nodes_config.json`),
    and updates Python dependencies only if `requirements.txt` changed.
    """
    info = check_for_updates(
        manifest_url=manifest_url,
        timeout=timeout,
        version_file=os.path.join(app_dir, "VERSION"),
        channel=channel,
    )
    if not info["update_available"]:
        return {
            "updated": False,
            "current_version": info["current_version"],
            "latest_version": info["latest_version"],
            "deps_updated": False,
            "restart_required": False,
        }

    dl_url = info.get("download_url")
    expected_sha = info.get("sha256")
    if not dl_url or not expected_sha:
        raise ValueError("Update manifest is missing download_url or sha256")

    req_file = os.path.join(app_dir, "requirements.txt")
    old_req_sha = sha256_file(req_file) if os.path.isfile(req_file) else None

    with tempfile.TemporaryDirectory(prefix="orchest_update_") as tmpdir:
        archive_path = os.path.join(tmpdir, "update.tar.gz")
        with requests.get(dl_url, headers=_auth_headers(), stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(archive_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)

        actual_sha = sha256_file(archive_path)
        if actual_sha.lower() != str(expected_sha).lower():
            raise ValueError(
                f"SHA256 checksum mismatch! Expected {expected_sha}, got {actual_sha}. Update aborted."
            )

        extract_dir = os.path.join(tmpdir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        _safe_extract_tar_gz(archive_path, extract_dir)

        # Support archives whose root is either OC/ directly or contains a top-level OC/ folder
        source_root = extract_dir
        entries = os.listdir(extract_dir)
        if entries == ["OC"] and os.path.isdir(os.path.join(extract_dir, "OC")):
            source_root = os.path.join(extract_dir, "OC")

        for root, dirs, files in os.walk(source_root):
            rel_root = os.path.relpath(root, source_root)
            if rel_root == ".":
                rel_root = ""
            # Prune preserved directories before descending
            dirs[:] = [
                d for d in dirs
                if not _is_preserved(os.path.join(rel_root, d) if rel_root else d)
            ]
            for fname in files:
                rel_file = os.path.join(rel_root, fname) if rel_root else fname
                if _is_preserved(rel_file):
                    continue
                src_file = os.path.join(root, fname)
                dst_file = os.path.join(app_dir, rel_file)
                os.makedirs(os.path.dirname(dst_file), exist_ok=True)
                shutil.copy2(src_file, dst_file)

    new_req_sha = sha256_file(req_file) if os.path.isfile(req_file) else None
    deps_updated = False
    if install_deps and new_req_sha and new_req_sha != old_req_sha:
        _install_requirements(req_file)
        deps_updated = True

    return {
        "updated": True,
        "from_version": info["current_version"],
        "to_version": info["latest_version"],
        "deps_updated": deps_updated,
        "restart_required": True,
    }


def schedule_process_restart(delay_sec: float = 0.8) -> None:
    """Restarts the current Python process in-place after `delay_sec`."""
    def _do_restart():
        time.sleep(delay_sec)
        logger.info("Restarting Orchest process to apply OTA update...")
        os.execv(sys.executable, [sys.executable] + sys.argv)

    threading.Thread(target=_do_restart, daemon=True, name="OrchestRestart").start()

