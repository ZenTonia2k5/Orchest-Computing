#!/usr/bin/env python3
"""
Đo đạc có kiểm soát trên hệ thống Orchest Computing thật (Bài tập 2 - Lý thuyết hàng đợi).

Cấu hình đo (testbed):
  - Model Qwen2.5-0.5B-Instruct (24 layer), pipeline 2 stage của Orchest:
      Stage 0  : layer [0..SPLIT-1]  chạy in-process trên Host, GPU (cuda:0, fp32)
      Stage 1  : layer [SPLIT..23]   chạy trên WorkerNode Orchest (tiến trình riêng, CPU, fp32),
                 nhận activation qua RawTCP + TLS (transport thật của Orchest, 127.0.0.1:5555)
  - Mỗi "khách hàng" = 1 yêu cầu chat (prompt từ bộ fidelity_prompts_100 của dự án), sinh tối đa
    MAX_NEW token bằng greedy decoding có KV-cache (đúng đường thực thi của SwarmAutoregressiveGenerator).

Hai pha:
  profile : chạy tuần tự (không có hàng đợi) từng prompt -> đo thời gian phục vụ S của từng yêu cầu
            và thời gian của từng stage cho từng token (prefill + decode).
  load    : đặt một hàng đợi FCFS thật trước Orchest (1 server = 1 generator, đúng như dashboard xử lý
            từng phiên một), sinh luồng đến Poisson với tốc độ lambda cho trước, ghi lại
            t_arrival / t_start / t_end của từng yêu cầu -> Wq, W, L đo thực tế.

Yêu cầu chạy trước một worker CPU:
    set CUDA_VISIBLE_DEVICES= && python OC/apps/worker_node.py --port 5555 --node-id worker_cpu
"""

import argparse
import csv
import json
import os
import queue
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OC_DIR = os.path.abspath(os.path.join(HERE, "..", "OC"))
sys.path.insert(0, OC_DIR)

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from orchest.evaluation import hardware_bench as hb  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TOTAL_LAYERS = 24
PROMPTS = os.path.join(OC_DIR, "scripts", "data", "fidelity_prompts_100.json")


def build(split: int, worker_port: int):
    plan = hb.PlanSpec.from_dict({
        "name": f"gpu0-{split - 1}_cpu{split}-23",
        "stages": [
            {"layers": [0, split - 1], "location": "local", "device": "cuda:0"},
            {"layers": [split, TOTAL_LAYERS - 1], "location": "remote", "host": "127.0.0.1",
             "port": worker_port, "node_id": "worker_cpu"},
        ],
    })
    return hb.build_executor(plan, TOTAL_LAYERS, model_name=MODEL, dtype=torch.float32)  # fp32 ở cả 2 stage (CPU worker không chạy fp16)


def load_prompts(tok):
    with open(PROMPTS, encoding="utf-8") as f:
        items = json.load(f)["prompts"]
    out = []
    for p in items:
        text = tok.apply_chat_template([{"role": "user", "content": p["text"]}], tokenize=False,
                                       add_generation_prompt=True)
        out.append((p["id"], p["lang"], tok(text, return_tensors="pt")["input_ids"]))
    return out


def serve(executor, input_ids, max_new, eos_ids, step_rows=None, req_id=None):
    """Một lần phục vụ = sinh token greedy qua pipeline Orchest (KV-cache). Trả về thống kê."""
    import uuid
    session = uuid.uuid4().hex
    dev = next(executor.stage_modules[0].parameters()).device
    nxt, past = input_ids.to(dev), 0
    n_tok = 0
    t0 = time.perf_counter()
    ttft = None
    try:
        for step in range(max_new):
            ts = time.perf_counter()
            logits = executor.forward_pipeline(nxt, session_id=session, past_len=past,
                                               reset_cache=(step == 0))
            tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            dt = (time.perf_counter() - ts) * 1000
            if step == 0:
                ttft = dt
            if step_rows is not None:
                tr = executor.last_trace
                step_rows.append({
                    "req_id": req_id, "step": step, "phase": "prefill" if step == 0 else "decode",
                    "n_input_tokens": int(nxt.shape[1]), "step_ms": round(dt, 4),
                    "stage0_compute_ms": tr[0]["stage_compute_ms"],
                    "stage1_wall_ms": tr[1]["wall_ms"],
                    "stage1_compute_ms": tr[1]["stage_compute_ms"],
                    "stage1_transfer_ms": tr[1]["transfer_overhead_ms"],
                })
            past += nxt.shape[1]
            n_tok += 1
            if tok in eos_ids:
                break
            nxt = torch.tensor([[tok]], dtype=input_ids.dtype, device=dev)
    finally:
        executor.release_session(session)
    return {"service_ms": (time.perf_counter() - t0) * 1000, "ttft_ms": ttft, "n_tokens": n_tok}


def cmd_profile(args, executor, tok, prompts, eos):
    # warm-up (CUDA kernels, TLS session, CPU caches) - không ghi lại
    for _, _, ids in prompts[:3]:
        serve(executor, ids, 8, eos)
    req_rows, step_rows = [], []
    order = list(range(args.limit or len(prompts))) * args.passes
    for k, idx in enumerate(order):
        pid, lang, ids = prompts[idx]
        r = serve(executor, ids, args.max_new, eos, step_rows, req_id=k)
        req_rows.append({"req_id": k, "prompt_id": pid, "lang": lang, "prompt_tokens": int(ids.shape[1]),
                         "gen_tokens": r["n_tokens"], "ttft_ms": round(r["ttft_ms"], 3),
                         "service_ms": round(r["service_ms"], 3)})
        if k % 10 == 0:
            print(f"[profile] {k}/{len(order)} S={r['service_ms']:.0f}ms tok={r['n_tokens']}", flush=True)
    write_csv(os.path.join(args.out, "service_requests.csv"), req_rows)
    write_csv(os.path.join(args.out, "service_steps.csv"), step_rows)


def cmd_load(args, executor, tok, prompts, eos):
    for _, _, ids in prompts[:3]:
        serve(executor, ids, 8, eos)
    rows = []
    for lam in args.lambdas:
        rng = random.Random(args.seed + int(lam * 1000))
        q: "queue.Queue" = queue.Queue()
        n = args.n_requests
        recs = [None] * n
        t_base = time.perf_counter()

        def arrivals():
            t = 0.0
            for i in range(n):
                t += rng.expovariate(lam)
                delay = t_base + t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                q.put((i, rng.randrange(len(prompts)), time.perf_counter()))

        th = threading.Thread(target=arrivals, daemon=True)
        th.start()
        for _ in range(n):   # server FCFS duy nhất
            i, pidx, t_arr = q.get()
            t_start = time.perf_counter()
            r = serve(executor, prompts[pidx][2], args.max_new, eos)
            t_end = time.perf_counter()
            recs[i] = {"lambda_per_s": lam, "req_id": i, "prompt_id": prompts[pidx][0],
                       "gen_tokens": r["n_tokens"],
                       "t_arrival_s": round(t_arr - t_base, 5), "t_start_s": round(t_start - t_base, 5),
                       "t_end_s": round(t_end - t_base, 5)}
        th.join()
        rows.extend(recs)
        wq = [r["t_start_s"] - r["t_arrival_s"] for r in recs]
        w = [r["t_end_s"] - r["t_arrival_s"] for r in recs]
        print(f"[load] lambda={lam}/s  Wq={sum(wq)/n:.3f}s  W={sum(w)/n:.3f}s", flush=True)
        write_csv(os.path.join(args.out, "loadtest_requests.csv"), rows)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "load"])
    ap.add_argument("--split", type=int, default=16)
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N prompt đầu (0 = tất cả)")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.3])
    ap.add_argument("--n-requests", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=os.environ.get("ORCHEST_MODELS_DIR"))
    prompts = load_prompts(tok)
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    executor = build(args.split, args.port)
    (cmd_profile if args.cmd == "profile" else cmd_load)(args, executor, tok, prompts, eos)


if __name__ == "__main__":
    main()
