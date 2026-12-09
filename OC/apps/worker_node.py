import argparse
import logging
import time
import sys
import os

# Add root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchest.models.cache_cleaner import setup_app_models_cache
setup_app_models_cache()

from orchest.executor.worker import WorkerNode
from orchest.network import pki

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main():
    parser = argparse.ArgumentParser(description="Orchest Computing Worker Node")
    parser.add_argument("--node-id", type=str, default=None, help="Custom Node ID")
    parser.add_argument("--port", type=int, default=5555, help="TCP Port for tensor streaming")
    parser.add_argument("--discovery-port", type=int, default=59001, help="UDP Discovery Port")
    parser.add_argument("--transport", type=str, choices=["raw_tcp", "zmq", "grpc"], default="raw_tcp", help="Transport protocol backend")
    parser.add_argument("--host-url", type=str, default=None, help="Remote Host Dashboard URL (e.g. http://34.x.x.x:8000 or https://xxx.trycloudflare.com)")
    parser.add_argument("--token", type=str, default=None, help="Shared ORCHEST_DASHBOARD_TOKEN for remote Host API authentication")
    parser.add_argument("--advertise-ip", type=str, default=None, help="Public/VPN IP to advertise to Host (for GCP/Cloud VMs)")
    parser.add_argument("--reverse-tunnel", action="store_true", help="Use outbound HTTP/HTTPS reverse tunnel (required for Google Colab / NAT / Firewalls)")
    parser.add_argument("--insecure-ssl", action="store_true", help="Disable TLS certificate verification when connecting to self-signed Host HTTPS")
    parser.add_argument("--ca-fingerprint", type=str, default=None, help="Expected host CA fingerprint; joining is refused on mismatch")
    parser.add_argument("--rejoin", action="store_true", help="Request a new certificate from the host even if already a member")
    args = parser.parse_args()

    # Credentials: own cluster on first run; with --host-url (direct mode) join the host's
    # cluster so the host's mTLS connections to this worker are accepted. The reverse tunnel
    # (Colab) carries tensors over the host's HTTPS/token channel and needs no certificate.
    pki.ensure_local_pki(node_name=args.node_id)
    if args.host_url and not args.reverse_tunnel:
        if args.rejoin or pki.needs_enrollment(args.host_url):
            try:
                st = pki.enroll_with_host(
                    args.host_url,
                    token=args.token,
                    node_name=args.node_id,
                    ssl_verify=not args.insecure_ssl,
                    expected_fingerprint=args.ca_fingerprint,
                )
                print(f"Joined the cluster of {args.host_url}; host CA fingerprint: {st['ca_fingerprint_display']}")
            except pki.PKIError as e:
                print(f"[ERROR] Could not join the host's cluster: {e}")
                sys.exit(1)

    worker = WorkerNode(
        node_id=args.node_id,
        tcp_port=args.port,
        discovery_port=args.discovery_port,
        transport_type=args.transport,
        host_url=args.host_url,
        auth_token=args.token,
        advertise_ip=args.advertise_ip,
        reverse_tunnel=args.reverse_tunnel,
        ssl_verify=not args.insecure_ssl,
    )
    worker.start()

    mode_label = "REVERSE TUNNEL (NAT/Colab)" if args.reverse_tunnel else ("DIRECT REMOTE" if args.host_url else "LAN AUTO-DISCOVERY")
    print(f"\n========================================================")
    print(f"  Orchest Worker Node Active: {worker.profiler.node_id}")
    print(f"  Mode: {mode_label}")
    print(f"  Address: {worker.profiler.get_ip_address()} | TCP Port: {args.port}")
    if args.host_url:
        print(f"  Host Uplink: {args.host_url}")
    print(f"========================================================\n")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down worker node...")
        worker.stop()


if __name__ == "__main__":
    main()
