#!/usr/bin/env python3
"""Chạy một WorkerNode Orchest chỉ dùng CPU (mô phỏng một máy biên không có GPU trong LAN).

    python BaiTap2_QueueingTheory/run_cpu_worker.py --port 5555
"""
import argparse
import os
import sys
import time

import torch

torch.cuda.is_available = lambda: False  # ép worker chọn CPU (fp32) như một máy biên không GPU
torch.set_num_threads(int(os.environ.get("WORKER_THREADS", "8")))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "OC")))
from orchest.executor.worker import WorkerNode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=5555)
ap.add_argument("--discovery-port", type=int, default=59077)
a = ap.parse_args()
w = WorkerNode(node_id="worker_cpu", tcp_port=a.port, discovery_port=a.discovery_port, auto_accept=True)
w.start()
print(f"worker_cpu READY on port {a.port} (threads={torch.get_num_threads()})", flush=True)
while True:
    time.sleep(1)
