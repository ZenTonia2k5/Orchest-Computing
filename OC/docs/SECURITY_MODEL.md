# Transport Security Model

This page describes how Orchest authenticates machines and protects tensors in transit, in a
form that can be cited in a write-up. The implementation is `orchest/network/pki.py`
(credentials), `orchest/network/transport.py` (mTLS / CurveZMQ / gRPC transports) and
`orchest/network/dashboard_auth.py` (dashboard API access).

## Components

| Channel | Protection | Credential |
| --- | --- | --- |
| Tensor transport, Raw TCP (default) and gRPC | Mutual TLS, certificate required on both sides | Per-cluster CA, one certificate per machine |
| Tensor transport, ZeroMQ (optional) | CurveZMQ encryption + server authentication | Cluster-wide server keypair, per-machine client keypair |
| Reverse tunnel (Colab / NAT workers) | HTTPS of the public tunnel + dashboard token | `ORCHEST_DASHBOARD_TOKEN` |
| Dashboard API (`/api/*`) from other machines | Shared token in the `X-Orchest-Token` header | `ORCHEST_DASHBOARD_TOKEN` (16+ characters) |

Insecure transport is refused unless `ORCHEST_ALLOW_INSECURE_TRANSPORT=1` is set explicitly.

## Per-cluster PKI

* **No credentials in the repository.** `OC/certs/` is ignored by git and excluded from release
  archives and OTA updates. Every installation creates its own credentials on first start.
* **Cluster CA.** The host owns an EC P-256 CA (valid 10 years). `ca.key` exists only on the host.
* **Node certificates.** Each machine holds one certificate (`node.crt`, EC P-256, valid 2 years,
  extended key usage *serverAuth + clientAuth*) because every node is a TLS server when
  receiving activations and a TLS client when forwarding them. Certificates carry Subject and
  Authority Key Identifiers as required by Python 3.13+ strict X.509 verification.
* **Rotation and renewal.** At start-up the host renews its own node certificate 30 days before
  expiry and warns 90 days before the CA expires; members are told to re-join. A machine that
  still trusts the CA once published in the repository (SHA-256 fingerprint
  `81B3 3092 A15C FAF7 ...`) is moved to a fresh CA automatically; old files go to
  `certs/archive/`, never deleted.

## Joining a cluster (enrollment)

```
Worker                                             Host dashboard
  | keep or create node.key (never leaves the worker) |
  | CSR(node public key, node name)                   |
  |-- POST /api/cluster/enroll  X-Orchest-Token ----->| token check (middleware)
  |                                                   | CSR signature + key-size check
  |                                                   | sign with ca.key, log serial
  |<-- ca.crt, node.crt, CA fingerprint, ZMQ server --|
  | check: node.crt matches node.key, issued by ca.crt,|
  |        CA fingerprint equals the pinned value      |
  | install atomically; previous CA -> archive/        |
```

Entry points: `python scripts/join_cluster.py --host-url http://<host>:8000`,
`python apps/worker_node.py --host-url ...` (direct mode joins automatically), or
`POST /api/cluster/join` on the worker's own dashboard.

## Threat model

**Protected against**

* Machines on the same network without the token: cannot obtain a certificate, cannot open an
  mTLS connection to any node, cannot call the dashboard API.
* Passive eavesdropping on tensor traffic (TLS 1.2+/1.3, CurveZMQ).
* Machines of *another* Orchest cluster: their certificates are issued by a different CA.
* Reuse of the formerly published CA key.

**Assumptions / out of scope**

* The dashboard token is the root of trust for enrollment: whoever holds it can join.
* Enrollment over plain HTTP on a LAN is trust-on-first-use. An active man-in-the-middle during
  the first join could substitute its own CA unless the CA fingerprint is pinned
  (`--ca-fingerprint` or `ORCHEST_CA_FINGERPRINT`) or compared by eye with the host's screen.
  The token itself also travels in clear text on a LAN over HTTP.
* The CurveZMQ server keypair is shared by the cluster and delivered with enrollment, so the
  ZeroMQ transport is only as strong as the token; it performs no client authentication.
  Raw TCP + mTLS (default) has no shared secret.
* A compromised host or member machine (its keys and the token are exposed).
* No certificate revocation list: removing a member means starting a new cluster
  (`python scripts/generate_certs.py --new`) and re-joining the remaining workers.

## Effect on measurements

Key type (EC P-256) and the TLS stack are the same as in the earlier shared-certificate setup,
so latency and throughput numbers measured before this change remain comparable.
