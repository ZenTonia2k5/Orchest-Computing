"""Per-cluster CA, token-based enrollment, rotation of the published CA, renewal."""
import datetime
import os
import socket
import time

import pytest
from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID
from fastapi.testclient import TestClient

from orchest.network import pki, transport
from orchest.network.protocol import MessageType

TOKEN = "test-token-0123456789abcdef"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _HttpAdapter:
    """Lets enroll_with_host() talk to the dashboard app in-process (requests-like post())."""

    def __init__(self, client: TestClient):
        self.client = client

    def post(self, url, json=None, headers=None, timeout=None, verify=True):
        path = url.split("://", 1)[-1].split("/", 1)[-1]
        return self.client.post("/" + path, json=json, headers=headers or {})


@pytest.fixture
def host_dir():
    """The test session's cluster (see conftest.py) acts as the host."""
    return transport.CERTS_DIR


@pytest.fixture
def server_mod():
    import apps.dashboard.server as server
    return server


@pytest.fixture
def remote_client(server_mod, monkeypatch):
    monkeypatch.setenv("ORCHEST_DASHBOARD_TOKEN", TOKEN)
    monkeypatch.delenv(pki.FINGERPRINT_ENV, raising=False)
    return TestClient(server_mod.app, client=("192.168.1.50", 40000))


def _enroll(worker_dir, client, **kw):
    return pki.enroll_with_host(
        "http://testserver", token=kw.pop("token", TOKEN), node_name="mac-m1",
        certs_dir=str(worker_dir), session=_HttpAdapter(client), **kw,
    )


# --- local cluster ------------------------------------------------------------------------

def test_new_cluster_has_ca_node_cert_and_no_shared_role_files(tmp_path):
    st = pki.create_cluster(str(tmp_path), node_name="host-a")
    assert st["ready"] and st["is_ca"] and st["role"] == "ca"
    for name in (pki.CA_CERT, pki.CA_KEY, pki.NODE_CERT, pki.NODE_KEY, pki.STATE_FILE):
        assert (tmp_path / name).exists()
    assert not any((tmp_path / n).exists() for n in pki.LEGACY_ROLE_FILES)

    ca = pki.load_cert(str(tmp_path / pki.CA_CERT))
    node = pki.load_cert(str(tmp_path / pki.NODE_CERT))
    node.verify_directly_issued_by(ca)
    eku = node.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    assert ExtendedKeyUsageOID.SERVER_AUTH in eku and ExtendedKeyUsageOID.CLIENT_AUTH in eku
    for cert in (ca, node):  # required by Python 3.13+ strict X.509 verification
        cert.extensions.get_extension_for_class(x509.AuthorityKeyIdentifier)
        cert.extensions.get_extension_for_class(x509.SubjectKeyIdentifier)


def test_two_installations_get_different_cas(tmp_path):
    a = pki.create_cluster(str(tmp_path / "a"))
    b = pki.create_cluster(str(tmp_path / "b"))
    assert a["ca_fingerprint"] != b["ca_fingerprint"]


def test_ensure_creates_once_then_keeps_the_cluster(tmp_path):
    first = pki.ensure_local_pki(str(tmp_path))
    second = pki.ensure_local_pki(str(tmp_path))
    assert first["ca_fingerprint"] == second["ca_fingerprint"]


def test_create_cluster_refuses_to_overwrite_without_force(tmp_path):
    pki.create_cluster(str(tmp_path))
    with pytest.raises(pki.PKIError):
        pki.create_cluster(str(tmp_path))


def test_published_ca_is_rotated_and_archived(tmp_path, monkeypatch):
    old = pki.create_cluster(str(tmp_path))
    monkeypatch.setattr(pki, "LEGACY_PUBLIC_CA_FINGERPRINTS", frozenset({old["ca_fingerprint"]}))
    new = pki.ensure_local_pki(str(tmp_path))
    assert new["ca_fingerprint"] != old["ca_fingerprint"]
    archived = list((tmp_path / pki.ARCHIVE_DIR).glob("*legacy-public-ca*/ca.key"))
    assert archived, "old CA must be moved aside, not deleted"


def test_repository_ca_fingerprint_is_listed():
    # The CA committed before December 2026; its key is public.
    assert "81b33092a15cfaf73910d7f9e78ffef9aad5867b4f852d6211fb931707755e3d" in pki.LEGACY_PUBLIC_CA_FINGERPRINTS


def test_old_generate_certs_layout_is_adopted_and_gets_a_node_cert(tmp_path):
    st = pki.create_cluster(str(tmp_path))
    for n in (pki.NODE_CERT, pki.NODE_KEY, pki.STATE_FILE):
        os.remove(tmp_path / n)
    again = pki.ensure_local_pki(str(tmp_path))
    assert again["ready"] and again["ca_fingerprint"] == st["ca_fingerprint"]


def test_expiring_node_certificate_is_renewed_by_its_ca(tmp_path, monkeypatch):
    pki.create_cluster(str(tmp_path))
    before = pki.load_cert(str(tmp_path / pki.NODE_CERT)).serial_number
    monkeypatch.setattr(pki, "RENEW_BEFORE_DAYS", pki.NODE_VALID_DAYS + 1)
    pki.ensure_local_pki(str(tmp_path))
    assert pki.load_cert(str(tmp_path / pki.NODE_CERT)).serial_number != before


def test_ca_expiry_is_reported(tmp_path, monkeypatch):
    pki.create_cluster(str(tmp_path))
    monkeypatch.setattr(pki, "CA_WARN_BEFORE_DAYS", pki.CA_VALID_DAYS + 1)
    assert any("CA expires" in w for w in pki.pki_status(str(tmp_path))["warnings"])


# --- enrollment ---------------------------------------------------------------------------

def test_enrollment_installs_host_ca_and_keeps_private_key_local(tmp_path, host_dir, remote_client):
    worker = tmp_path / "worker"
    own = pki.create_cluster(str(worker), node_name="mac-m1")
    key_before = (worker / pki.NODE_KEY).read_bytes()

    st = _enroll(worker, remote_client)

    host = pki.pki_status(host_dir)
    assert st["role"] == "member" and st["ready"]
    assert st["ca_fingerprint"] == host["ca_fingerprint"] != own["ca_fingerprint"]
    assert (worker / pki.NODE_KEY).read_bytes() == key_before  # key never left the worker
    assert not (worker / pki.CA_KEY).exists()  # no longer a CA; its own CA went to archive/
    assert list((worker / pki.ARCHIVE_DIR).glob("*before-join*/ca.key"))
    node = pki.load_cert(str(worker / pki.NODE_CERT))
    node.verify_directly_issued_by(pki.load_cert(os.path.join(host_dir, pki.CA_CERT)))
    assert (worker / pki.ZMQ_SERVER_PUB).read_bytes() == open(os.path.join(host_dir, pki.ZMQ_SERVER_PUB), "rb").read()
    assert not pki.needs_enrollment("http://testserver", str(worker))
    assert pki.needs_enrollment("http://another-host:8000", str(worker))


def test_enrollment_without_token_is_refused(tmp_path, remote_client):
    with pytest.raises(pki.PKIError, match="403"):
        _enroll(tmp_path / "w", remote_client, token="wrong-token-0000000000")
    assert pki.load_state(str(tmp_path / "w")).get("role") != "member"


def test_pinned_fingerprint_mismatch_changes_nothing(tmp_path, remote_client):
    worker = tmp_path / "worker"
    own = pki.create_cluster(str(worker))
    with pytest.raises(pki.PKIError, match="man-in-the-middle"):
        _enroll(worker, remote_client, expected_fingerprint="00" * 32)
    assert pki.pki_status(str(worker))["ca_fingerprint"] == own["ca_fingerprint"]
    assert (worker / pki.CA_KEY).exists()


def test_pinned_fingerprint_match_is_accepted(tmp_path, host_dir, remote_client):
    fp = pki.pki_status(host_dir)["ca_fingerprint_display"]  # spaces/case as shown on screen
    st = _enroll(tmp_path / "worker", remote_client, expected_fingerprint=fp.lower())
    assert st["role"] == "member"


def test_member_cannot_sign_enrollments(tmp_path, remote_client):
    worker = tmp_path / "worker"
    _enroll(worker, remote_client)
    with pytest.raises(pki.PKIError, match="not the CA"):
        pki.sign_enrollment("irrelevant", "x", certs_dir=str(worker))


def test_bad_csr_is_rejected(remote_client):
    r = remote_client.post("/api/cluster/enroll", json={"csr_pem": "not a csr"}, headers={"X-Orchest-Token": TOKEN})
    assert r.status_code == 400


def test_joining_yourself_is_refused(host_dir, remote_client):
    with pytest.raises(pki.PKIError, match="this machine itself"):
        pki.enroll_with_host("http://testserver", token=TOKEN, certs_dir=host_dir, session=_HttpAdapter(remote_client))


def test_pki_status_endpoint_exposes_no_secrets(server_mod):
    client = TestClient(server_mod.app, client=("127.0.0.1", 50000))
    body = client.get("/api/cluster/pki").text
    assert "PRIVATE KEY" not in body and "ca_fingerprint" in body


# --- the point of it all: mTLS only between members of the same cluster --------------------

def test_mtls_works_only_after_joining(tmp_path, host_dir, remote_client, monkeypatch):
    worker = tmp_path / "worker"
    pki.create_cluster(str(worker), node_name="mac-m1")
    monkeypatch.delenv(transport.ALLOW_INSECURE_ENV, raising=False)

    def worker_accepts_host_connection() -> bool:
        received = []
        port = _free_port()
        monkeypatch.setattr(transport, "CERTS_DIR", str(worker))  # worker side: TLS server
        server = transport.RawTCPTransportServer(host="127.0.0.1", port=port)
        server.on_tensor_received_cb = lambda t, m, x: received.append(m)
        server.start()
        time.sleep(0.2)
        try:
            monkeypatch.setattr(transport, "CERTS_DIR", host_dir)  # host side: TLS client
            transport.RawTCPTransportClient.close_all_connections()
            transport.RawTCPTransportClient.send_packet(
                "127.0.0.1", port, MessageType.HEARTBEAT, {"ping": 1}, None, None, 3.0
            )
            time.sleep(0.2)
            return bool(received)
        finally:
            server.stop()
            transport.RawTCPTransportClient.close_all_connections()

    assert not worker_accepts_host_connection()  # different clusters: handshake fails
    _enroll(worker, remote_client)
    assert worker_accepts_host_connection()


def test_join_endpoint_uses_connected_host_and_reloads_transport(server_mod, monkeypatch):
    calls = {}

    def fake_enroll(host_url, **kw):
        calls["url"] = host_url
        return {"role": "member", "ca_fingerprint_display": "AAAA"}

    monkeypatch.setattr(server_mod.pki, "enroll_with_host", fake_enroll)
    monkeypatch.setattr(server_mod, "get_remote_host_target", lambda *a: {"host_ip": "192.168.1.10", "port": 8000})
    reloaded = []
    monkeypatch.setattr(server_mod.local_worker, "reload_credentials", lambda: reloaded.append(1))
    client = TestClient(server_mod.app, client=("127.0.0.1", 50000))
    r = client.post("/api/cluster/join", json={})
    assert r.status_code == 200, r.text
    assert calls["url"] == "http://192.168.1.10:8000" and reloaded == [1]


def test_join_endpoint_without_host_is_a_clear_error(server_mod, monkeypatch):
    monkeypatch.setattr(server_mod, "get_remote_host_target", lambda *a: None)
    client = TestClient(server_mod.app, client=("127.0.0.1", 50000))
    r = client.post("/api/cluster/join", json={})
    assert r.status_code == 400 and "No host" in r.json()["detail"]


def test_join_endpoint_normalizes_url_and_saves_token(server_mod, monkeypatch):
    calls = {}
    saved = {}

    def fake_enroll(host_url, **kw):
        calls["url"] = host_url
        calls["token"] = kw.get("token")
        return {"role": "member", "ca_fingerprint_display": "BBBB"}

    monkeypatch.setattr(server_mod.pki, "enroll_with_host", fake_enroll)
    monkeypatch.setattr(server_mod.local_worker, "reload_credentials", lambda: None)
    monkeypatch.setattr(server_mod, "save_env_tokens", lambda **kw: saved.update(kw))

    client = TestClient(server_mod.app, client=("127.0.0.1", 50000))
    r = client.post("/api/cluster/join", json={"host_url": "192.168.2.165", "token": "my_secret_cluster_token_123"})
    assert r.status_code == 200, r.text
    assert calls["url"] == "http://192.168.2.165:8000"
    assert calls["token"] == "my_secret_cluster_token_123"
    assert saved.get("dashboard_token") == "my_secret_cluster_token_123"


def test_remote_info_includes_token_for_ui_copy(server_mod, monkeypatch):
    monkeypatch.setenv("ORCHEST_DASHBOARD_TOKEN", "host_token_1234567890")
    client = TestClient(server_mod.app, client=("127.0.0.1", 50000))
    r = client.get("/api/cluster/remote_info")
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["token_valid"] is True
    assert data["dashboard_token"] == "host_token_1234567890"
    assert "host_token_1234567890" in data["join_command"]
