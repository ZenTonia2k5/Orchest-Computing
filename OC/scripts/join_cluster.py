"""
Joins this machine to a host's cluster: keeps the private key here, sends a certificate
signing request to the host's dashboard with the shared token, installs the signed result.

    python scripts/join_cluster.py --host-url http://192.168.1.10:8000
    python scripts/join_cluster.py --host-url http://192.168.1.10:8000 --ca-fingerprint "81B3 3092 ..."

The token is read from --token, ORCHEST_DASHBOARD_TOKEN or OC/.env. Compare the printed CA
fingerprint with the one the host shows (dashboard, or `python scripts/generate_certs.py
--status` on the host), or pass it with --ca-fingerprint to have the join refused on mismatch.
Restart the dashboard / worker afterwards so the transport loads the new certificate.
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchest.network import pki  # noqa: E402
from orchest.network.env_store import load_env_file  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host-url", required=True, help="Host dashboard URL, e.g. http://192.168.1.10:8000")
    parser.add_argument("--token", default=None, help="Shared ORCHEST_DASHBOARD_TOKEN (default: environment / .env)")
    parser.add_argument("--ca-fingerprint", default=None, help="Expected host CA fingerprint (refuse on mismatch)")
    parser.add_argument("--node-name", default=None, help="Name written into this node's certificate")
    parser.add_argument("--certs-dir", default=None, help="Credentials folder (default: OC/certs or ORCHEST_CERTS_DIR)")
    parser.add_argument("--insecure-ssl", action="store_true", help="Do not verify the host's HTTPS certificate")
    args = parser.parse_args()

    load_env_file()
    try:
        status = pki.enroll_with_host(
            args.host_url,
            token=args.token,
            node_name=args.node_name,
            certs_dir=args.certs_dir,
            ssl_verify=not args.insecure_ssl,
            expected_fingerprint=args.ca_fingerprint,
        )
    except pki.PKIError as e:
        print(f"[FAILED] {e}", file=sys.stderr)
        return 1

    print(f"[OK] Joined the cluster of {args.host_url}")
    print(f"     Host CA fingerprint: {status['ca_fingerprint_display']}")
    print(f"     Certificate valid until: {status['node_not_after']}")
    print("     Restart Orchest on this machine so the transport uses the new certificate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
