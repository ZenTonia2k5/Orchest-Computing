# Connecting Virtual Machines, Google Cloud (GCP), and Google Colab

Orchest Computing supports three connection modes so heterogeneous GPUs across LAN, Virtual Machines, Google Cloud, and Google Colab can run distributed inference together.

---

## Security Prerequisite (Required for Remote Connections)

All remote `/api/*` and reverse-tunnel calls require a shared secret token (minimum 16 characters).
Set the **exact same token** on the Host and every remote Worker:

```bash
export ORCHEST_DASHBOARD_TOKEN="my-super-secret-orchest-token-2026"
```

Tensor traffic between machines uses mutual TLS with a CA that belongs to **your** cluster. The host creates it on first start (`OC/certs/`, never committed). A LAN or VM worker joins once, with the same token:

```bash
python scripts/join_cluster.py --host-url http://<HOST_IP>:8000 --ca-fingerprint "<fingerprint shown by the host>"
```

`apps/worker_node.py --host-url ...` (direct mode) does this automatically; Colab workers with `--reverse-tunnel` need no certificate. Details and threat model: [SECURITY_MODEL.md](SECURITY_MODEL.md). For a quick local demo without mTLS only, `ORCHEST_ALLOW_INSECURE_TRANSPORT=1`.

---

## 1. Google Colab (Behind-NAT GPU Worker -> Local Host or GCP Host)

Google Colab containers cannot open inbound TCP ports. Use `--reverse-tunnel` so Colab connects **outbound** to your Host over HTTP/HTTPS.

### Step A: Start Host & Expose Port `8000`
On your Mac/PC (Host):
```bash
export ORCHEST_DASHBOARD_TOKEN="my-super-secret-orchest-token-2026"
cd OC && python apps/orchest.py
```
In another terminal, expose port `8000` using Cloudflare Tunnel (free, no account needed):
```bash
cloudflared tunnel --url http://localhost:8000
```
Copy the `https://xxxx.trycloudflare.com` URL. *(If your Host is on a GCP VM with Public IP, you can skip `cloudflared` and use `http://<GCP_PUBLIC_IP>:8000` directly.)*

### Step B: Run Worker on Google Colab
Open `OC/scripts/colab_worker.ipynb` on Google Colab (with GPU T4/L4/A100), or run in a Colab cell:
```bash
export ORCHEST_DASHBOARD_TOKEN="my-super-secret-orchest-token-2026"
python apps/worker_node.py \
  --node-id colab_gpu_1 \
  --host-url https://xxxx.trycloudflare.com \
  --token "$ORCHEST_DASHBOARD_TOKEN" \
  --reverse-tunnel
```
The Colab GPU will immediately appear in your Host Dashboard under **Manage Fleet** with link mode `Reverse Tunnel (NAT/Colab)` and can participate in DP slicing, KV-cached pipeline inference, and ping diagnostics.

---

## 2. Google Cloud Platform (GCP Compute Engine)

### Option A: GCP VM as a Direct GPU Worker
1. Open firewall rules on the GCP VPC for TCP port `5555` (Tensor Transport).
2. On your Mac/PC Host (if behind NAT, expose port `8000` via `cloudflared`, or use Tailscale):
   ```bash
   export ORCHEST_DASHBOARD_TOKEN="my-super-secret-orchest-token-2026"
   python apps/orchest.py
   ```
3. On the GCP VM:
   ```bash
   export ORCHEST_DASHBOARD_TOKEN="my-super-secret-orchest-token-2026"
   python apps/worker_node.py \
     --node-id gcp_l4_worker \
     --host-url https://xxxx.trycloudflare.com \
     --token "$ORCHEST_DASHBOARD_TOKEN" \
     --advertise-ip <GCP_VM_EXTERNAL_IP> \
     --port 5555
   ```
   Alternatively, if you don't want to expose Host port `8000`, click **Connect Cloud / VM / Colab** in the Host Dashboard UI and enter `<GCP_VM_EXTERNAL_IP>` and port `5555` directly.

### Option B: GCP VM as the Host Master
1. Open firewall TCP ports `8000` (Dashboard/Tunnel) and `5555` (Tensor Transport) on the GCP VM.
2. Start the Host on GCP:
   ```bash
   export ORCHEST_DASHBOARD_TOKEN="my-super-secret-orchest-token-2026"
   python apps/orchest.py
   ```
3. Connect any local Mac/PC or Colab worker using `--host-url http://<GCP_PUBLIC_IP>:8000 --reverse-tunnel`.

---

## 3. Virtual Machines (VirtualBox, VMware, UTM, WSL2)

- **Bridged Adapter (VM gets a LAN IP like `192.168.1.50`):**
  Works automatically via LAN Auto-Discovery, or use `--host-url http://<HOST_LAN_IP>:8000 --port 5555`.
- **NAT Mode / WSL2 (VM is behind host NAT):**
  Use `--reverse-tunnel` pointing to the host machine:
  ```bash
  export ORCHEST_DASHBOARD_TOKEN="my-super-secret-orchest-token-2026"
  python apps/worker_node.py \
    --host-url http://<HOST_IP_OR_GATEWAY>:8000 \
    --token "$ORCHEST_DASHBOARD_TOKEN" \
    --reverse-tunnel
  ```

