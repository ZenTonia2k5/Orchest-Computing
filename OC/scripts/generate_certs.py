"""
Creates or inspects this machine's Orchest credentials (see orchest/network/pki.py).

    python scripts/generate_certs.py            # create a cluster CA if none exists, else show status
    python scripts/generate_certs.py --new      # start a NEW cluster (old files go to certs/archive/)
    python scripts/generate_certs.py --status   # show role, CA fingerprint and expiry dates

The dashboard and the host/worker launchers run the same check at start-up, so this script is
only needed to start over or to read the fingerprint. Workers join a host with
scripts/join_cluster.py; certificates are never copied between machines or committed to git.
"""

import argparse
import logging
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchest.network import pki  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", action="store_true", help="Start a new cluster CA (archives the current one)")
    parser.add_argument("--status", action="store_true", help="Only print the current status")
    parser.add_argument("--node-name", default=None, help="Name written into this node's certificate")
    parser.add_argument("--certs-dir", default=None, help="Credentials folder (default: OC/certs or ORCHEST_CERTS_DIR)")
    args = parser.parse_args()

    if args.status:
        status = pki.pki_status(args.certs_dir)
    elif args.new:
        status = pki.create_cluster(args.certs_dir, node_name=args.node_name, force=True)
    else:
        status = pki.ensure_local_pki(args.certs_dir, node_name=args.node_name)

    print(json.dumps(status, indent=2))
    if status.get("ca_fingerprint"):
        print(f"\nCluster CA fingerprint: {status['ca_fingerprint_display']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
