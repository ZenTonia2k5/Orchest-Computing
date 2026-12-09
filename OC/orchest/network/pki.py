"""
Per-cluster public-key infrastructure for the mTLS / CurveZMQ transports.

Every installation starts as its own cluster: on first start it creates a private Certificate
Authority (CA) and a certificate for itself. A machine joins another machine's cluster by
*enrolling*: it keeps its private key, sends a certificate signing request (CSR) to the host's
dashboard together with the shared dashboard token, and receives a certificate signed by the
host's CA. No private key is ever copied between machines, and nothing secret lives in git.

Files in the certs directory (OC/certs by default, ORCHEST_CERTS_DIR to override):

  ca.crt                  CA certificate of the cluster this machine belongs to (trust anchor)
  ca.key                  CA private key; only on the machine that owns the cluster (the host)
  node.crt / node.key     this machine's certificate and key, used for both TLS roles
                          (server when receiving tensors, client when sending them)
  host_zmq.pub/.key       cluster-wide CurveZMQ server keypair (ZMQ transport only)
  worker_zmq.pub/.key     this machine's CurveZMQ client keypair
  cluster.json            role ("ca" or "member"), CA fingerprint, host URL, issued certificates
  archive/                previous credentials, moved aside instead of deleted

Trust model (state it as such in a write-up): the dashboard token is the root of trust for
enrollment. Anyone holding it can obtain a certificate. Enrollment over plain HTTP is trust on
first use; pin the host CA with ORCHEST_CA_FINGERPRINT (or --ca-fingerprint) to detect a
man-in-the-middle. The CurveZMQ server keypair is shared by the cluster and travels in the
enrollment response, so it is exactly as protected as the token; the default Raw TCP + mTLS
transport has no such shared secret.
"""

import datetime
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import time
from typing import Any, Dict, List, Optional

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

logger = logging.getLogger("OrchestPKI")

CA_CERT = "ca.crt"
CA_KEY = "ca.key"
NODE_CERT = "node.crt"
NODE_KEY = "node.key"
ZMQ_SERVER_PUB = "host_zmq.pub"
ZMQ_SERVER_KEY = "host_zmq.key"
ZMQ_CLIENT_PUB = "worker_zmq.pub"
ZMQ_CLIENT_KEY = "worker_zmq.key"
STATE_FILE = "cluster.json"
ARCHIVE_DIR = "archive"
LEGACY_ROLE_FILES = ("host.crt", "host.key", "worker.crt", "worker.key")

CA_VALID_DAYS = 3650
NODE_VALID_DAYS = 730
RENEW_BEFORE_DAYS = 30
CA_WARN_BEFORE_DAYS = 90
MAX_CSR_BYTES = 16 * 1024
MAX_ISSUED_RECORDS = 200

FINGERPRINT_ENV = "ORCHEST_CA_FINGERPRINT"

# CA that was committed to the public repository before per-cluster PKI existed. Its private
# key is public, so a machine still trusting it is rotated to a fresh cluster automatically.
LEGACY_PUBLIC_CA_FINGERPRINTS = frozenset({
    "81b33092a15cfaf73910d7f9e78ffef9aad5867b4f852d6211fb931707755e3d",
})

_NODE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class PKIError(RuntimeError):
    """Credentials are missing, invalid, or an enrollment was refused."""


# ------------------------------------------------------------------------------------------
# Paths, small helpers
# ------------------------------------------------------------------------------------------

def default_certs_dir() -> str:
    from . import transport  # resolved at call time so tests can point it elsewhere

    return transport.CERTS_DIR


def _dir(certs_dir: Optional[str]) -> str:
    return certs_dir or default_certs_dir()


def _p(certs_dir: str, name: str) -> str:
    return os.path.join(certs_dir, name)


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _not_after(cert: x509.Certificate) -> datetime.datetime:
    value = getattr(cert, "not_valid_after_utc", None)
    if value is None:  # cryptography < 42
        value = cert.not_valid_after.replace(tzinfo=datetime.timezone.utc)
    return value


def _atomic_write(path: str, data: bytes, private: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    if private:
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass  # Windows: ACLs of the user's folder apply
    os.replace(tmp, path)


def _read(path: str) -> Optional[bytes]:
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def sanitize_node_name(name: Optional[str]) -> str:
    cleaned = _NODE_NAME_RE.sub("-", (name or "").strip())[:64].strip("-.")
    return cleaned or "orchest-node"


def fingerprint(cert: x509.Certificate) -> str:
    """SHA-256 of the DER certificate, lowercase hex without separators."""
    return hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()


def normalize_fingerprint(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    cleaned = re.sub(r"[^0-9a-fA-F]", "", value).lower()
    return cleaned or None


def format_fingerprint(fp: Optional[str], short: bool = False) -> str:
    """'81B3 3092 A15C FAF7 ...' for showing on screen and comparing by eye."""
    if not fp:
        return ""
    fp = fp.upper()
    if short:
        fp = fp[:16]
    return " ".join(fp[i:i + 4] for i in range(0, len(fp), 4))


def load_cert(path: str) -> Optional[x509.Certificate]:
    data = _read(path)
    if data is None:
        return None
    return x509.load_pem_x509_certificate(data)


def _load_key(path: str):
    data = _read(path)
    if data is None:
        return None
    return serialization.load_pem_private_key(data, password=None)


def _key_pem(key) -> bytes:
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _cert_pem(cert: x509.Certificate) -> bytes:
    return cert.public_bytes(serialization.Encoding.PEM)


def _new_key():
    # P-256 like the original certificates, so TLS cost in earlier measurements is unchanged
    return ec.generate_private_key(ec.SECP256R1())


def _same_public_key(a, b) -> bool:
    fmt = (serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return a.public_bytes(*fmt) == b.public_bytes(*fmt)


def load_state(certs_dir: Optional[str] = None) -> Dict[str, Any]:
    data = _read(_p(_dir(certs_dir), STATE_FILE))
    if not data:
        return {}
    try:
        return json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {}


def _save_state(certs_dir: str, state: Dict[str, Any]) -> None:
    _atomic_write(_p(certs_dir, STATE_FILE), json.dumps(state, indent=2).encode("utf-8"))


def _archive(certs_dir: str, names: List[str], reason: str) -> Optional[str]:
    """Moves the named files into archive/<timestamp>-<reason>/ (never deletes them)."""
    present = [n for n in names if os.path.exists(_p(certs_dir, n))]
    if not present:
        return None
    dest = os.path.join(certs_dir, ARCHIVE_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}-{reason}")
    suffix = 1
    base = dest
    while os.path.exists(dest):
        suffix += 1
        dest = f"{base}-{suffix}"
    os.makedirs(dest, exist_ok=True)
    for n in present:
        shutil.move(_p(certs_dir, n), os.path.join(dest, n))
    return dest


# ------------------------------------------------------------------------------------------
# Certificate construction
# ------------------------------------------------------------------------------------------

def _name(cn: str) -> x509.Name:
    return x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Orchest Computing"),
        x509.NameAttribute(NameOID.COMMON_NAME, cn),
    ])


def _build_ca(key, label: str) -> x509.Certificate:
    now = _now()
    subject = _name(f"Orchest Cluster CA {label}")
    return (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=CA_VALID_DAYS))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, key_cert_sign=True, crl_sign=True,
                content_commitment=False, key_encipherment=False, data_encipherment=False,
                key_agreement=False, encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        # Python 3.13+ (VERIFY_X509_STRICT) rejects certificates without an AKI
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )


def _issue_node_cert(ca_key, ca_cert: x509.Certificate, public_key, node_name: str) -> x509.Certificate:
    now = _now()
    not_after = min(now + datetime.timedelta(days=NODE_VALID_DAYS), _not_after(ca_cert))
    is_rsa = isinstance(public_key, rsa.RSAPublicKey)
    return (
        x509.CertificateBuilder()
        .subject_name(_name(node_name))
        .issuer_name(ca_cert.subject)
        .public_key(public_key)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, key_encipherment=is_rsa, key_cert_sign=False, crl_sign=False,
                content_commitment=False, data_encipherment=False,
                key_agreement=False, encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        # Every node is a TLS server (receives tensors) and a TLS client (sends them)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]),
            critical=False,
        )
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(node_name), x509.DNSName("localhost")]),
            critical=False,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(public_key), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )


def _write_zmq_keypair(certs_dir: str, pub_name: str, key_name: str) -> bool:
    try:
        import zmq
    except ImportError:
        return False
    public, secret = zmq.curve_keypair()
    _atomic_write(_p(certs_dir, key_name), secret, private=True)
    _atomic_write(_p(certs_dir, pub_name), public)
    return True


def _ensure_zmq_client_keypair(certs_dir: str) -> None:
    if not (os.path.exists(_p(certs_dir, ZMQ_CLIENT_KEY)) and os.path.exists(_p(certs_dir, ZMQ_CLIENT_PUB))):
        _write_zmq_keypair(certs_dir, ZMQ_CLIENT_PUB, ZMQ_CLIENT_KEY)


# ------------------------------------------------------------------------------------------
# Local cluster lifecycle
# ------------------------------------------------------------------------------------------

def create_cluster(certs_dir: Optional[str] = None, node_name: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
    """
    Makes this machine the CA of a brand-new cluster: CA, own node certificate, CurveZMQ keys.
    Existing credentials are moved to archive/ (refuses without force=True).
    """
    certs_dir = _dir(certs_dir)
    os.makedirs(certs_dir, exist_ok=True)
    if os.path.exists(_p(certs_dir, CA_CERT)) and not force:
        raise PKIError(f"{certs_dir} already holds a cluster CA; pass force=True to start a new cluster.")

    managed = [
        CA_CERT, CA_KEY, NODE_CERT, NODE_KEY, ZMQ_SERVER_PUB, ZMQ_SERVER_KEY,
        ZMQ_CLIENT_PUB, ZMQ_CLIENT_KEY, STATE_FILE, *LEGACY_ROLE_FILES,
    ]
    archived = _archive(certs_dir, managed, "replaced")

    node_name = sanitize_node_name(node_name or socket.gethostname())
    ca_key = _new_key()
    ca_cert = _build_ca(ca_key, label=f"{node_name}-{time.strftime('%Y%m%d')}")
    node_key = _new_key()
    node_cert = _issue_node_cert(ca_key, ca_cert, node_key.public_key(), node_name)

    _atomic_write(_p(certs_dir, CA_KEY), _key_pem(ca_key), private=True)
    _atomic_write(_p(certs_dir, CA_CERT), _cert_pem(ca_cert))
    _atomic_write(_p(certs_dir, NODE_KEY), _key_pem(node_key), private=True)
    _atomic_write(_p(certs_dir, NODE_CERT), _cert_pem(node_cert))
    _write_zmq_keypair(certs_dir, ZMQ_SERVER_PUB, ZMQ_SERVER_KEY)
    _write_zmq_keypair(certs_dir, ZMQ_CLIENT_PUB, ZMQ_CLIENT_KEY)

    fp = fingerprint(ca_cert)
    _save_state(certs_dir, {
        "role": "ca",
        "ca_fingerprint": fp,
        "node_name": node_name,
        "created_at": _now().isoformat(),
        "issued": [],
    })
    logger.info(
        f"Created a new Orchest cluster CA ({format_fingerprint(fp, short=True)}) in {certs_dir}"
        + (f"; previous credentials moved to {archived}" if archived else "")
    )
    return pki_status(certs_dir)


def ensure_local_pki(certs_dir: Optional[str] = None, node_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Called at every start. Creates a cluster on first run, rotates away from the CA that was
    once published in the repository, renews this node's certificate before it expires (when
    this machine owns the CA) and fills in missing CurveZMQ client keys. Returns pki_status().
    """
    certs_dir = _dir(certs_dir)
    os.makedirs(certs_dir, exist_ok=True)

    ca_cert = None
    try:
        ca_cert = load_cert(_p(certs_dir, CA_CERT))
    except ValueError:
        logger.warning(f"{CA_CERT} in {certs_dir} is unreadable; starting a new cluster.")
        _archive(certs_dir, [CA_CERT], "unreadable")

    if ca_cert is not None and fingerprint(ca_cert) in LEGACY_PUBLIC_CA_FINGERPRINTS:
        dest = _archive(
            certs_dir,
            [CA_CERT, CA_KEY, NODE_CERT, NODE_KEY, ZMQ_SERVER_PUB, ZMQ_SERVER_KEY,
             ZMQ_CLIENT_PUB, ZMQ_CLIENT_KEY, STATE_FILE, *LEGACY_ROLE_FILES],
            "legacy-public-ca",
        )
        logger.warning(
            "This machine trusted the CA whose private key was published in the Orchest repository. "
            f"It was moved to {dest}; a private CA is created now. Re-join workers to this host."
        )
        ca_cert = None

    if ca_cert is None:
        return create_cluster(certs_dir, node_name=node_name, force=True)

    state = load_state(certs_dir)
    has_ca_key = os.path.exists(_p(certs_dir, CA_KEY))
    if not state:
        # Credentials made by the old generate_certs.py: adopt them.
        state = {"role": "ca" if has_ca_key else "member", "ca_fingerprint": fingerprint(ca_cert), "issued": []}
        _save_state(certs_dir, state)

    if has_ca_key:
        _renew_own_node_cert_if_needed(certs_dir, ca_cert, node_name or state.get("node_name"))
        if not (os.path.exists(_p(certs_dir, ZMQ_SERVER_KEY)) and os.path.exists(_p(certs_dir, ZMQ_SERVER_PUB))):
            _write_zmq_keypair(certs_dir, ZMQ_SERVER_PUB, ZMQ_SERVER_KEY)
    _ensure_zmq_client_keypair(certs_dir)

    status = pki_status(certs_dir)
    for w in status["warnings"]:
        logger.warning(w)
    return status


def _renew_own_node_cert_if_needed(certs_dir: str, ca_cert: x509.Certificate, node_name: Optional[str]) -> None:
    ca_key = _load_key(_p(certs_dir, CA_KEY))
    node_key = _load_key(_p(certs_dir, NODE_KEY))
    try:
        node_cert = load_cert(_p(certs_dir, NODE_CERT))
    except ValueError:
        node_cert = None

    reason = None
    if node_key is None or node_cert is None:
        reason = "missing"
    elif not _same_public_key(node_cert.public_key(), node_key.public_key()):
        reason = "key mismatch"
    elif node_cert.issuer != ca_cert.subject:
        reason = "issued by another CA"
    elif _not_after(node_cert) - _now() < datetime.timedelta(days=RENEW_BEFORE_DAYS):
        reason = "expiring"
    if reason is None:
        return

    if node_key is None:
        node_key = _new_key()
        _atomic_write(_p(certs_dir, NODE_KEY), _key_pem(node_key), private=True)
    name = sanitize_node_name(node_name or socket.gethostname())
    cert = _issue_node_cert(ca_key, ca_cert, node_key.public_key(), name)
    _atomic_write(_p(certs_dir, NODE_CERT), _cert_pem(cert))
    logger.info(f"Issued this node's certificate ({reason}); valid until {_not_after(cert).date()}.")


def pki_status(certs_dir: Optional[str] = None) -> Dict[str, Any]:
    """What this machine trusts and holds; safe to show in the dashboard (no secrets)."""
    certs_dir = _dir(certs_dir)
    state = load_state(certs_dir)
    warnings: List[str] = []
    out: Dict[str, Any] = {
        "certs_dir": certs_dir,
        "role": state.get("role"),
        "host_url": state.get("host_url"),
        "is_ca": os.path.exists(_p(certs_dir, CA_KEY)),
        "ca_fingerprint": None,
        "ca_fingerprint_display": "",
        "ca_not_after": None,
        "node_name": None,
        "node_not_after": None,
        "ready": False,
        "warnings": warnings,
    }
    try:
        ca_cert = load_cert(_p(certs_dir, CA_CERT))
        node_cert = load_cert(_p(certs_dir, NODE_CERT))
    except ValueError as e:
        warnings.append(f"Unreadable certificate in {certs_dir}: {e}")
        return out
    now = _now()
    if ca_cert is not None:
        fp = fingerprint(ca_cert)
        out["ca_fingerprint"] = fp
        out["ca_fingerprint_display"] = format_fingerprint(fp)
        out["ca_not_after"] = _not_after(ca_cert).isoformat()
        if fp in LEGACY_PUBLIC_CA_FINGERPRINTS:
            warnings.append("Still trusting the CA that was published in the repository; restart to rotate it.")
        if _not_after(ca_cert) - now < datetime.timedelta(days=CA_WARN_BEFORE_DAYS):
            warnings.append(f"Cluster CA expires on {_not_after(ca_cert).date()}; start a new cluster before then.")
    if node_cert is not None:
        cn = node_cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
        out["node_name"] = cn[0].value if cn else None
        out["node_not_after"] = _not_after(node_cert).isoformat()
        if _not_after(node_cert) < now:
            warnings.append("This node's certificate has expired.")
        elif _not_after(node_cert) - now < datetime.timedelta(days=RENEW_BEFORE_DAYS) and not out["is_ca"]:
            warnings.append(
                f"This node's certificate expires on {_not_after(node_cert).date()}; join the host again to renew it."
            )
    out["ready"] = bool(
        ca_cert is not None
        and node_cert is not None
        and os.path.exists(_p(certs_dir, NODE_KEY))
        and _not_after(node_cert) > now
        and node_cert.issuer == ca_cert.subject
    )
    if ca_cert is not None and node_cert is not None and node_cert.issuer != ca_cert.subject:
        warnings.append("This node's certificate was not issued by the trusted CA; join the host again.")
    return out


# ------------------------------------------------------------------------------------------
# Enrollment: host side
# ------------------------------------------------------------------------------------------

def sign_enrollment(csr_pem: str, node_name: Optional[str], certs_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Host side of enrollment: checks the CSR and signs it with this cluster's CA. The caller must
    already have authenticated the request (dashboard token). Raises PKIError when this
    machine is not a CA or the CSR is unacceptable.
    """
    certs_dir = _dir(certs_dir)
    ca_key = _load_key(_p(certs_dir, CA_KEY))
    ca_cert = load_cert(_p(certs_dir, CA_CERT))
    if ca_key is None or ca_cert is None:
        state = load_state(certs_dir)
        raise PKIError(
            "This machine is not the CA of its cluster"
            + (f" (it is a member of {state.get('host_url')})" if state.get("host_url") else "")
            + "; enroll with the host that owns the cluster."
        )
    if not csr_pem or len(csr_pem.encode("utf-8")) > MAX_CSR_BYTES:
        raise PKIError("Missing or oversized certificate signing request.")
    try:
        csr = x509.load_pem_x509_csr(csr_pem.encode("utf-8"))
    except ValueError as e:
        raise PKIError(f"Malformed certificate signing request: {e}")
    if not csr.is_signature_valid:
        raise PKIError("The CSR signature does not match its public key.")
    public_key = csr.public_key()
    if isinstance(public_key, ec.EllipticCurvePublicKey):
        if public_key.curve.key_size < 256:
            raise PKIError("EC keys must be at least 256 bits.")
    elif isinstance(public_key, rsa.RSAPublicKey):
        if public_key.key_size < 2048:
            raise PKIError("RSA keys must be at least 2048 bits.")
    else:
        raise PKIError("Only EC (P-256 or larger) and RSA (2048+) keys are accepted.")

    if not node_name:
        cn = csr.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
        node_name = cn[0].value if cn else None
    name = sanitize_node_name(node_name)
    cert = _issue_node_cert(ca_key, ca_cert, public_key, name)

    state = load_state(certs_dir) or {"role": "ca", "ca_fingerprint": fingerprint(ca_cert)}
    issued = list(state.get("issued") or [])
    issued.append({
        "node_name": name,
        "serial": format(cert.serial_number, "x"),
        "not_after": _not_after(cert).isoformat(),
        "issued_at": _now().isoformat(),
    })
    state["issued"] = issued[-MAX_ISSUED_RECORDS:]
    _save_state(certs_dir, state)

    zmq_pub = _read(_p(certs_dir, ZMQ_SERVER_PUB))
    zmq_key = _read(_p(certs_dir, ZMQ_SERVER_KEY))
    logger.info(f"Enrolled node '{name}' (certificate serial {format(cert.serial_number, 'x')[:12]}...).")
    return {
        "ca_cert_pem": _cert_pem(ca_cert).decode("ascii"),
        "node_cert_pem": _cert_pem(cert).decode("ascii"),
        "ca_fingerprint": fingerprint(ca_cert),
        "node_name": name,
        "node_not_after": _not_after(cert).isoformat(),
        "zmq_server_public": zmq_pub.decode("ascii").strip() if zmq_pub else None,
        "zmq_server_secret": zmq_key.decode("ascii").strip() if zmq_key else None,
    }


# ------------------------------------------------------------------------------------------
# Enrollment: worker side
# ------------------------------------------------------------------------------------------

def _normalize_url(url: str) -> str:
    return (url or "").strip().rstrip("/")


def needs_enrollment(host_url: str, certs_dir: Optional[str] = None) -> bool:
    """True unless this machine is already a member of host_url's cluster with a usable cert."""
    certs_dir = _dir(certs_dir)
    state = load_state(certs_dir)
    if state.get("role") != "member" or _normalize_url(state.get("host_url") or "") != _normalize_url(host_url):
        return True
    status = pki_status(certs_dir)
    if not status["ready"]:
        return True
    remaining = datetime.datetime.fromisoformat(status["node_not_after"]) - _now()
    return remaining < datetime.timedelta(days=RENEW_BEFORE_DAYS)


def build_csr(node_key, node_name: str) -> str:
    csr = (
        x509.CertificateSigningRequestBuilder()
        .subject_name(_name(node_name))
        .sign(node_key, hashes.SHA256())
    )
    return csr.public_bytes(serialization.Encoding.PEM).decode("ascii")


def install_enrollment(
    response: Dict[str, Any],
    host_url: str,
    certs_dir: Optional[str] = None,
    expected_fingerprint: Optional[str] = None,
) -> Dict[str, Any]:
    """Checks the host's answer against our own key and the pinned fingerprint, then installs it."""
    certs_dir = _dir(certs_dir)
    node_key = _load_key(_p(certs_dir, NODE_KEY))
    if node_key is None:
        raise PKIError("No node key; build the CSR with enroll_with_host().")
    try:
        ca_cert = x509.load_pem_x509_certificate(response["ca_cert_pem"].encode("ascii"))
        node_cert = x509.load_pem_x509_certificate(response["node_cert_pem"].encode("ascii"))
    except (KeyError, ValueError, AttributeError) as e:
        raise PKIError(f"The host returned an invalid enrollment response: {e}")

    fp = fingerprint(ca_cert)
    pinned = normalize_fingerprint(expected_fingerprint or os.environ.get(FINGERPRINT_ENV))
    if pinned and fp != pinned:
        raise PKIError(
            f"Host CA fingerprint {format_fingerprint(fp)} does not match the pinned "
            f"{format_fingerprint(pinned)}; refusing to join (possible man-in-the-middle)."
        )
    if fp in LEGACY_PUBLIC_CA_FINGERPRINTS:
        raise PKIError("The host still uses the CA published in the repository; update and restart the host first.")
    try:
        bc = ca_cert.extensions.get_extension_for_class(x509.BasicConstraints).value
    except x509.ExtensionNotFound:
        bc = None
    if not bc or not bc.ca:
        raise PKIError("The host's CA certificate is not a CA.")
    if not _same_public_key(node_cert.public_key(), node_key.public_key()):
        raise PKIError("The returned certificate is not for this node's key.")
    try:
        node_cert.verify_directly_issued_by(ca_cert)
    except Exception as e:
        raise PKIError(f"The returned certificate is not signed by the host's CA: {e}")

    local_ca = load_cert(_p(certs_dir, CA_CERT))
    if os.path.exists(_p(certs_dir, CA_KEY)) and local_ca is not None and fingerprint(local_ca) == fp:
        raise PKIError("That host URL points to this machine itself; it already owns this cluster.")

    previous = load_state(certs_dir)
    moved = []
    if previous.get("ca_fingerprint") != fp:
        # Leaving the previous cluster (usually this machine's own): keep its CA aside
        moved = [CA_CERT, CA_KEY, ZMQ_SERVER_PUB, ZMQ_SERVER_KEY, *LEGACY_ROLE_FILES]
    elif os.path.exists(_p(certs_dir, CA_KEY)):
        moved = [CA_KEY]
    archived = _archive(certs_dir, moved, "before-join") if moved else None

    _atomic_write(_p(certs_dir, CA_CERT), _cert_pem(ca_cert))
    _atomic_write(_p(certs_dir, NODE_CERT), _cert_pem(node_cert))
    if response.get("zmq_server_public") and response.get("zmq_server_secret"):
        _atomic_write(_p(certs_dir, ZMQ_SERVER_PUB), response["zmq_server_public"].encode("ascii"))
        _atomic_write(_p(certs_dir, ZMQ_SERVER_KEY), response["zmq_server_secret"].encode("ascii"), private=True)
    _ensure_zmq_client_keypair(certs_dir)
    _save_state(certs_dir, {
        "role": "member",
        "ca_fingerprint": fp,
        "host_url": _normalize_url(host_url),
        "node_name": response.get("node_name"),
        "joined_at": _now().isoformat(),
        "previous_credentials": archived,
    })
    logger.info(
        f"Joined the cluster of {host_url}. Host CA fingerprint: {format_fingerprint(fp)} "
        "(compare it with the host's dashboard or startup log)."
    )
    return pki_status(certs_dir)


def enroll_with_host(
    host_url: str,
    token: Optional[str] = None,
    node_name: Optional[str] = None,
    certs_dir: Optional[str] = None,
    ssl_verify: bool = True,
    expected_fingerprint: Optional[str] = None,
    timeout: float = 15.0,
    session=None,
) -> Dict[str, Any]:
    """
    Worker side: keeps (or creates) this node's private key, sends a CSR to
    <host_url>/api/cluster/enroll with the dashboard token, verifies and installs the answer.
    """
    import requests

    from .dashboard_auth import TOKEN_ENV, TOKEN_HEADER

    certs_dir = _dir(certs_dir)
    os.makedirs(certs_dir, exist_ok=True)
    token = (token or os.environ.get(TOKEN_ENV, "")).strip() or None
    node_name = sanitize_node_name(node_name or socket.gethostname())

    node_key = _load_key(_p(certs_dir, NODE_KEY))
    if node_key is None:
        node_key = _new_key()
        _atomic_write(_p(certs_dir, NODE_KEY), _key_pem(node_key), private=True)

    url = f"{_normalize_url(host_url)}/api/cluster/enroll"
    headers = {TOKEN_HEADER: token} if token else {}
    http = session or requests
    try:
        r = http.post(
            url,
            json={"csr_pem": build_csr(node_key, node_name), "node_name": node_name},
            headers=headers,
            timeout=timeout,
            verify=ssl_verify,
        )
    except Exception as e:
        raise PKIError(f"Could not reach {url}: {e}")
    if r.status_code != 200:
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = r.text[:200]
        hint = f" Set {TOKEN_ENV} to the host's value." if r.status_code == 403 else ""
        raise PKIError(f"Host refused enrollment ({r.status_code}): {detail}.{hint}")
    return install_enrollment(r.json(), host_url, certs_dir=certs_dir, expected_fingerprint=expected_fingerprint)
