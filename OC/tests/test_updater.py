"""
Tests for OTA Auto-Updater (`orchest/updater.py`), release builder (`scripts/build_release.py`),
and version mismatch detection in Host Dashboard APIs.
"""

import functools
import http.server
import json
import os
import shutil
import socketserver
import threading

import pytest

from apps.dashboard import server as dash_server
from orchest import updater
from orchest.profiler.node_profiler import GPUMetrics, NodeMetrics
from scripts.build_release import build_release


@pytest.fixture
def release_http_server(tmp_path):
    """Creates a local mock release server serving version.json and .tar.gz."""
    serve_dir = tmp_path / "release_host"
    serve_dir.mkdir()

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    yield serve_dir, f"http://127.0.0.1:{port}"

    httpd.shutdown()
    httpd.server_close()


def _create_fake_app(app_dir):
    (app_dir / "orchest").mkdir(parents=True)
    (app_dir / "orchest" / "hello.py").write_text("VALUE = 1\n", encoding="utf-8")
    (app_dir / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    (app_dir / "requirements.txt").write_text("torch>=2.0.0\n", encoding="utf-8")
    # User-owned data that MUST survive an OTA update
    (app_dir / "models").mkdir()
    (app_dir / "models" / "my_qwen.safetensors").write_bytes(b"USER_WEIGHTS")
    (app_dir / "certs").mkdir()
    (app_dir / "certs" / "ca.crt").write_text("USER_CERT", encoding="utf-8")
    (app_dir / "cluster_nodes_config.json").write_text('{"nodes": {"pc1": {"alias": "LabPC"}}}', encoding="utf-8")


def test_build_release_excludes_user_data_and_creates_manifest(tmp_path):
    out_dir = tmp_path / "dist"
    res = build_release(
        version="v1.0.0",
        output_dir=str(out_dir),
        download_base_url="https://example.com/releases/v1.0.0",
        release_notes="Initial release",
    )
    assert os.path.isfile(res["archive_path"])
    assert os.path.isfile(res["manifest_path"])
    m = res["manifest"]
    assert m["version"] == "1.0.0"
    assert len(m["sha256"]) == 64
    assert m["download_url"] == "https://example.com/releases/v1.0.0/orchest-v1.0.0.tar.gz"


def test_ota_update_preserves_user_data_and_checks_requirements(tmp_path, release_http_server, monkeypatch):
    serve_dir, base_url = release_http_server
    app_dir = tmp_path / "user_app"
    _create_fake_app(app_dir)

    # Build a v1.2.0 release archive from a staging dir
    staging = tmp_path / "staging"
    (staging / "orchest").mkdir(parents=True)
    (staging / "orchest" / "hello.py").write_text("VALUE = 2\n", encoding="utf-8")
    (staging / "VERSION").write_text("1.2.0\n", encoding="utf-8")
    # Keep requirements.txt identical first -> should NOT invoke pip/uv install
    (staging / "requirements.txt").write_text("torch>=2.0.0\n", encoding="utf-8")
    # Even if archive accidentally had a models/ or config file, updater must preserve user's
    (staging / "models").mkdir()
    (staging / "models" / "my_qwen.safetensors").write_bytes(b"OVERWRITE_ATTEMPT")
    (staging / "cluster_nodes_config.json").write_text('{"nodes": {}}', encoding="utf-8")

    import tarfile
    archive_path = serve_dir / "orchest-v1.2.0.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        for p in staging.iterdir():
            tar.add(p, arcname=p.name)

    manifest = {
        "version": "1.2.0",
        "download_url": f"{base_url}/orchest-v1.2.0.tar.gz",
        "sha256": updater.sha256_file(str(archive_path)),
        "release_notes": "Bug fixes",
    }
    (serve_dir / "version.json").write_text(json.dumps(manifest), encoding="utf-8")

    installed_calls = []
    monkeypatch.setattr(updater, "_install_requirements", lambda req: installed_calls.append(req))

    info = updater.check_for_updates(manifest_url=f"{base_url}/version.json", version_file=str(app_dir / "VERSION"))
    assert info["update_available"] is True
    assert info["latest_version"] == "1.2.0"

    res = updater.apply_update(manifest_url=f"{base_url}/version.json", app_dir=str(app_dir), install_deps=True)
    assert res["updated"] is True
    assert res["to_version"] == "1.2.0"
    assert res["deps_updated"] is False
    assert len(installed_calls) == 0

    # Verify code updated AND user data preserved
    assert (app_dir / "VERSION").read_text(encoding="utf-8").strip() == "1.2.0"
    assert "VALUE = 2" in (app_dir / "orchest" / "hello.py").read_text(encoding="utf-8")
    assert (app_dir / "models" / "my_qwen.safetensors").read_bytes() == b"USER_WEIGHTS"
    assert json.loads((app_dir / "cluster_nodes_config.json").read_text(encoding="utf-8"))["nodes"]["pc1"]["alias"] == "LabPC"


def test_ota_update_rejects_bad_sha256_before_modifying_files(tmp_path, release_http_server):
    serve_dir, base_url = release_http_server
    app_dir = tmp_path / "user_app"
    _create_fake_app(app_dir)

    archive_path = serve_dir / "orchest-v1.5.0.tar.gz"
    archive_path.write_bytes(b"corrupted-or-tampered-bytes")
    manifest = {
        "version": "1.5.0",
        "download_url": f"{base_url}/orchest-v1.5.0.tar.gz",
        "sha256": "0" * 64,
    }
    (serve_dir / "version.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256 checksum mismatch"):
        updater.apply_update(manifest_url=f"{base_url}/version.json", app_dir=str(app_dir))

    # Original version untouched
    assert (app_dir / "VERSION").read_text(encoding="utf-8").strip() == "1.0.0"


def test_ota_update_installs_deps_when_requirements_change(tmp_path, release_http_server, monkeypatch):
    serve_dir, base_url = release_http_server
    app_dir = tmp_path / "user_app"
    _create_fake_app(app_dir)

    staging = tmp_path / "staging2"
    staging.mkdir()
    (staging / "VERSION").write_text("1.3.0\n", encoding="utf-8")
    (staging / "requirements.txt").write_text("torch>=2.0.0\nnew-pkg>=1.0\n", encoding="utf-8")

    import tarfile
    archive_path = serve_dir / "orchest-v1.3.0.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        for p in staging.iterdir():
            tar.add(p, arcname=p.name)

    manifest = {
        "version": "1.3.0",
        "download_url": f"{base_url}/orchest-v1.3.0.tar.gz",
        "sha256": updater.sha256_file(str(archive_path)),
    }
    (serve_dir / "version.json").write_text(json.dumps(manifest), encoding="utf-8")

    installed_calls = []
    monkeypatch.setattr(updater, "_install_requirements", lambda req: installed_calls.append(req))

    res = updater.apply_update(manifest_url=f"{base_url}/version.json", app_dir=str(app_dir), install_deps=True)
    assert res["updated"] is True
    assert res["deps_updated"] is True
    assert len(installed_calls) == 1


def test_cluster_status_flags_worker_version_mismatch():
    nm = NodeMetrics(
        node_id="old_worker_v0",
        hostname="old-vm",
        ip_address="34.1.2.3",
        os_system="Linux",
        os_release="6.0",
        arch="x86_64",
        cpu_model="Xeon",
        cpu_cores_physical=2,
        cpu_cores_logical=4,
        cpu_frequency_mhz=2200.0,
        cpu_usage_pct=1.0,
        ram_total_mb=8192.0,
        ram_available_mb=7000.0,
        ram_used_pct=10.0,
        gpus=[GPUMetrics(0, "T4", 15360.0, 15000.0, 360.0, 0.0, None, "7.5", "cuda", 65.0)],
        battery_pct=None,
        power_plugged=True,
        timestamp=1.0,
    )
    dash_server.host_orchestrator.register_remote_worker(
        nm, tcp_port=5555, connection_mode="direct", app_version="0.9.0"
    )
    try:
        status = dash_server.get_cluster_status()
        matched = [n for n in status["nodes"] if n["node_id"] == "old_worker_v0"][0]
        assert matched["app_version"] == "0.9.0"
        assert matched["version_mismatch"] is True
    finally:
        dash_server.host_orchestrator.unregister_remote_worker("old_worker_v0")


def test_prerelease_semver_ordering():
    assert updater.is_newer_version("1.0.1-test.1", "1.0.0") is True
    assert updater.is_newer_version("1.0.1-test.2", "1.0.1-test.1") is True
    assert updater.is_newer_version("1.0.1", "1.0.1-test.2") is True
    assert updater.is_newer_version("1.0.1-test.2", "1.0.1") is False


def test_test_channel_discovers_prerelease_manifest(monkeypatch, release_http_server, tmp_path):
    serve_dir, base_url = release_http_server
    vfile = tmp_path / "VERSION"
    vfile.write_text("1.0.0\n", encoding="utf-8")
    manifest = {
        "version": "1.0.1-test.1",
        "download_url": f"{base_url}/orchest-v1.0.1-test.1.tar.gz",
        "sha256": "a" * 64,
        "release_notes": "Test channel build",
    }
    (serve_dir / "version.json").write_text(json.dumps(manifest), encoding="utf-8")

    class _FakeGitHubResp:
        def raise_for_status(self):
            pass

        def json(self):
            return [
                {
                    "tag_name": "v1.0.1-test.1",
                    "prerelease": True,
                    "draft": False,
                    "assets": [
                        {"name": "version.json", "browser_download_url": f"{base_url}/version.json"}
                    ],
                }
            ]

    real_get = updater.requests.get

    def _mock_get(url, *args, **kwargs):
        if "api.github.com" in url:
            return _FakeGitHubResp()
        return real_get(url, *args, **kwargs)

    monkeypatch.setattr(updater.requests, "get", _mock_get)
    info = updater.check_for_updates(channel="test", version_file=str(vfile))
    assert info["channel"] == "test"
    assert info["latest_version"] == "1.0.1-test.1"
    assert info["update_available"] is True


def test_cross_channel_switch_test_to_stable_allowed(tmp_path, release_http_server):
    serve_dir, base_url = release_http_server
    app_dir = tmp_path / "test_app"
    _create_fake_app(app_dir)
    (app_dir / "VERSION").write_text("1.0.3-test.1\n", encoding="utf-8")

    # Stable release 1.0.2 (lower semver than 1.0.3-test.1, but different channel!)
    staging = tmp_path / "stable_staging"
    staging.mkdir()
    (staging / "VERSION").write_text("1.0.2\n", encoding="utf-8")
    (staging / "requirements.txt").write_text("torch>=2.0.0\n", encoding="utf-8")

    import tarfile
    archive_path = serve_dir / "orchest-v1.0.2.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        for p in staging.iterdir():
            tar.add(p, arcname=p.name)

    manifest = {
        "version": "1.0.2",
        "download_url": f"{base_url}/orchest-v1.0.2.tar.gz",
        "sha256": updater.sha256_file(str(archive_path)),
    }
    (serve_dir / "version.json").write_text(json.dumps(manifest), encoding="utf-8")

    info = updater.check_for_updates(
        manifest_url=f"{base_url}/version.json",
        version_file=str(app_dir / "VERSION"),
        channel="stable",
    )
    assert info["update_available"] is True
    assert info["channel_switch"] is True

    res = updater.apply_update(
        manifest_url=f"{base_url}/version.json",
        app_dir=str(app_dir),
        install_deps=False,
        channel="stable",
    )
    assert res["updated"] is True
    assert (app_dir / "VERSION").read_text(encoding="utf-8").strip() == "1.0.2"

def test_four_part_versions_are_ordered():
    # Releases use four numbers (1.0.4.1, 1.0.4.2): the fourth must count, or OTA never offers them.
    assert updater.is_newer_version("1.0.4.2", "1.0.4.1") is True
    assert updater.is_newer_version("1.0.4.1", "1.0.4") is True
    assert updater.is_newer_version("1.0.5", "1.0.4.9") is True
    assert updater.is_newer_version("1.0.4.1", "1.0.4.2") is False
    assert updater.is_newer_version("1.0.4", "1.0.4.0") is False
    assert updater.is_newer_version("1.0.4.2", "1.0.4.2-test.1") is True
