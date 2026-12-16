#!/usr/bin/env python3
"""
Fill predicted_ms / predicted_feasible into a hardware plans file with the calibrated cost
model, so scripts/measure_hardware.py can report prediction error and the false-feasible
rate. Run it on the host before measuring.

Node specs come from a small JSON file you write from the dashboard's Fleet page (free
accelerator memory, measured TFLOPs) and the link RTT / bandwidth you observe:

  {
    "nodes": {
      "host_4060": {"device_type": "cuda", "free_mb": 7400, "tflops": 21.0, "ram_mb": 32768},
      "worker_m1": {"device_type": "mps",  "free_mb": 5000, "tflops": 2.6,  "ram_mb": 8192}
    },
    "links": {"default": {"rtt_ms": 3.0, "bw_mbps": 300.0}},
    "prompt_len": 512, "max_seq_len": 1024, "concurrency": 1, "alpha": 0.90
  }

Every stage of every plan must name its node: "node_id" for remote stages, and "node_id"
(added by you) for the local stage, matching a key of "nodes". When a node in the nodes file has
"host"/"port", every remote stage on that node takes them, so worker addresses are edited in
one place only. The plans file is written
to --output (default: <plans>.predicted.json); the input file is never overwritten.

Generating the plans for N machines
  With --generate the plans file is built from the nodes file instead of written by hand. Add
  to each node how it is reached: the host (this machine) gets "local": true and "device"
  (e.g. "cuda:0", "mps", "cpu"); every worker gets "host" (its IP) and "port" (default 5555).
  The candidates are Orchest's plan (sum objective), Orchest's bottleneck plan, the fixed-order
  DP in the order the nodes are listed, the best single node, and the equal-layer and
  compute-aware heuristics (as is, so some may be predicted not to fit: that tests the memory
  verdict). Identical plans are kept once; at most --max-plans are written.

  python OC/scripts/predict_hardware_plans.py --generate --model Qwen/Qwen2.5-3B-Instruct \
      --nodes my_nodes.json --output bench/plans.predicted.json

Usage
  python OC/scripts/predict_hardware_plans.py --plans my_plans.json --nodes my_nodes.json
  python OC/scripts/predict_hardware_plans.py --plans my_plans.json --nodes my_nodes.json --suggest
      (--suggest also prints the plan Orchest's subset DP would choose for these nodes)
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchest.partitioner.baselines import PartitionBaselines  # noqa: E402
from orchest.partitioner.cost_matrix import PartitionCostCalculator  # noqa: E402
from orchest.partitioner.dynamic_programming import DynamicPartitioner  # noqa: E402
from orchest.partitioner.planning_config import DEFAULT_CALIBRATION_DATASET, load_calibration  # noqa: E402
from orchest.profiler.model_profiler import ModelProfiler  # noqa: E402
from orchest.profiler.node_profiler import GPUMetrics, NodeMetrics  # noqa: E402


def make_node(node_id, spec):
    dev = spec.get("device_type", "cuda")
    free = float(spec["free_mb"])
    ram = float(spec.get("ram_mb", 16384))
    gpus = []
    if dev in ("cuda", "mps"):
        gpus = [GPUMetrics(
            index=0, name=node_id, vram_total_mb=free + 1000.0, vram_free_mb=free, vram_used_mb=1000.0,
            utilization_pct=0.0, temperature_c=50.0, compute_capability="user-supplied",
            device_type=dev, estimated_tflops=float(spec["tflops"]),
        )]
    return NodeMetrics(
        node_id=node_id, hostname=node_id, ip_address="0.0.0.0", os_system="user-supplied", os_release="0",
        arch="unknown", cpu_model="unknown", cpu_cores_physical=8, cpu_cores_logical=16,
        cpu_frequency_mhz=3000.0, cpu_usage_pct=10.0, ram_total_mb=ram, ram_available_mb=ram * 0.6,
        ram_used_pct=40.0, gpus=gpus, battery_pct=None, power_plugged=True, timestamp=0.0,
    )


CANDIDATES = (
    ("orchest", "orchest_subset_dp"),
    ("orchest_bottleneck", "orchest_bottleneck_dp"),
    ("fixed_order", "fixed_order"),
    ("best_single_node", "best_single_node"),
    ("equal_layers", "equal_layers"),
    ("compute_aware", "compute_aware"),
)


def _stage_entry(node_id, spec, a, b):
    st = {"layers": [a, b], "node_id": node_id}
    if spec.get("local"):
        st.update(location="local", device=spec.get("device", "cuda:0"))
    else:
        if not spec.get("host"):
            raise SystemExit(f"node {node_id!r} needs \"host\" (worker IP) or \"local\": true")
        st.update(location="remote", host=spec["host"], port=int(spec.get("port", 5555)))
    return st


def generate_plans(ev, layers, nodes, ncfg, max_plans):
    """Candidate plans for the measured cluster, from the shared evaluator's suite."""
    specs = ncfg["nodes"]
    if sum(bool(s.get("local")) for s in specs.values()) != 1:
        raise SystemExit("exactly one node must have \"local\": true (the machine running the measurement)")
    order = list(nodes.values())  # discovery order = order of the nodes file
    suite = ev.run_suite(layers, order)
    try:
        bn = DynamicPartitioner(calibration_params=ev.cost_kwargs["calibration_params"]).solve_subset_dp(
            layers, order, ev.rtt_matrix, ev.bw_matrix, objective="bottleneck", **ev.cost_kwargs)[0]
        suite["orchest_bottleneck_dp"] = ev.evaluate_plan(
            "orchest_bottleneck_dp", layers, [(a.layer_start, a.layer_end, a.node) for a in bn])
    except RuntimeError:
        pass
    out, seen = [], set()
    for name, key in CANDIDATES:
        r = suite.get(key)
        if r is None or not r.assignments:
            continue
        sig = tuple((a.layer_start, a.layer_end, a.node.node_id) for a in r.assignments)
        if sig in seen:
            continue
        seen.add(sig)
        plan = {"name": name, "stages": [_stage_entry(a.node.node_id, specs[a.node.node_id], a.layer_start, a.layer_end)
                                          for a in r.assignments]}
        if name == "orchest":
            plan["is_orchest_choice"] = True
        out.append(plan)
        if len(out) >= max_plans:
            break
    if not out or out[0]["name"] != "orchest":
        raise SystemExit("the subset DP found no feasible plan for these nodes and this model")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", help="plans file to annotate (not needed with --generate)")
    ap.add_argument("--generate", action="store_true", help="build the candidate plans from the nodes file")
    ap.add_argument("--model", help="model id for --generate (e.g. Qwen/Qwen2.5-3B-Instruct)")
    ap.add_argument("--max-plans", type=int, default=6)
    ap.add_argument("--nodes", required=True)
    ap.add_argument("--output")
    ap.add_argument("--dtype-bytes", type=float, default=2.0)
    ap.add_argument("--suggest", action="store_true")
    args = ap.parse_args()

    with open(args.nodes, "r", encoding="utf-8") as f:
        ncfg = json.load(f)
    if args.generate:
        if not args.model:
            raise SystemExit("--generate needs --model")
        plans = {"model": args.model, "dtype": "float16", "plans": []}
    else:
        if not args.plans:
            raise SystemExit("give --plans, or --generate with --model")
        with open(args.plans, "r", encoding="utf-8") as f:
            plans = json.load(f)

    nodes = {nid: make_node(nid, s) for nid, s in ncfg["nodes"].items()}
    default_link = ncfg.get("links", {}).get("default", {"rtt_ms": 1.0, "bw_mbps": 1000.0})
    rtt, bw = {}, {}
    for a in nodes:
        for b in nodes:
            if a != b:
                link = ncfg.get("links", {}).get(f"{a}->{b}", default_link)
                rtt[(a, b)], bw[(a, b)] = float(link["rtt_ms"]), float(link["bw_mbps"])

    spec = PartitionCostCalculator.extract_model_config(plans["model"])
    layers = ModelProfiler.profile_transformer_layers(
        layers=[None] * spec.num_layers, hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size, num_heads=spec.num_attention_heads,
        num_kv_heads=spec.num_kv_heads, dtype_bytes=args.dtype_bytes,
    )
    calib = load_calibration(DEFAULT_CALIBRATION_DATASET)
    kw = dict(prompt_len=int(ncfg.get("prompt_len", 512)), max_seq_len=int(ncfg.get("max_seq_len", 1024)),
              concurrency=int(ncfg.get("concurrency", 1)), alpha=float(ncfg.get("alpha", 0.90)))
    ev = PartitionBaselines(DynamicPartitioner(calibration_params=calib), rtt, bw, calibration_params=calib, **kw)

    if args.generate:
        plans["total_layers"] = len(layers)
        plans["plans"] = generate_plans(ev, layers, nodes, ncfg, args.max_plans)

    for p in plans["plans"]:
        stages = []
        for st in p["stages"]:
            nid = st.get("node_id")
            if nid not in nodes:
                raise SystemExit(f"plan '{p['name']}': stage {st['layers']} has node_id {nid!r}, "
                                 f"not one of {sorted(nodes)}")
            # The nodes file is the single place where worker addresses are edited.
            spec = ncfg["nodes"][nid]
            if st.get("location") == "remote" and spec.get("host"):
                st["host"], st["port"] = spec["host"], int(spec.get("port", 5555))
            stages.append((int(st["layers"][0]), int(st["layers"][1]), nodes[nid]))
        r = ev.evaluate_plan(p["name"], layers, stages)
        p["predicted_feasible"] = bool(r.is_feasible)
        p["predicted_ms"] = round(r.total_estimated_latency_ms, 3) if r.is_feasible else None
        p["predicted_stage_ms"] = [round(a.estimated_compute_ms + a.estimated_comm_ms, 3)
                                   if a.estimated_compute_ms != float("inf") else None for a in r.assignments]
        print(f"{p['name']:20s} feasible={p['predicted_feasible']!s:5s} predicted TTFT "
              f"{p['predicted_ms'] if p['predicted_ms'] is not None else '-':>10} ms  {r.notes or ''}")

    if args.suggest:
        best = ev.orchest_subset_dp(layers, list(nodes.values()))
        if best.is_feasible:
            print("Orchest's subset DP would choose: " + ", ".join(
                f"{a.node.node_id}[{a.layer_start}..{a.layer_end}]" for a in best.assignments)
                + f" ({best.total_estimated_latency_ms:.1f} ms)")
        else:
            print("No feasible plan for these nodes.")

    plans["prediction_inputs"] = {"nodes": ncfg["nodes"], "links": ncfg.get("links"), **kw,
                                  "calibration": DEFAULT_CALIBRATION_DATASET}
    out = args.output or (os.path.splitext(args.plans)[0] + ".predicted.json" if args.plans
                          else "plans.predicted.json")
    if args.plans and os.path.abspath(out) == os.path.abspath(args.plans):
        raise SystemExit("refusing to overwrite the input plans file")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(plans, f, indent=2)
    print(f"[+] wrote {out}")


if __name__ == "__main__":
    main()
