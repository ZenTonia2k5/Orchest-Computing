"""Extra model-based experiments for the report (run from the repository root: python extra_experiments.py <OC dir> <out.json>)."""
import json, sys, time, statistics
sys.path.insert(0, sys.argv[1])
from orchest.partitioner.dynamic_programming import DynamicPartitioner
from orchest.partitioner.cost_matrix import PartitionCostCalculator as PCC
from orchest.partitioner.eval_scenarios import default_scenarios, qwen25_layers, edge_node, network, EDGE_NODES
from orchest.partitioner.planning_config import load_calibration, DEFAULT_CALIBRATION_DATASET
from orchest.profiler.node_profiler import NodeMetrics, GPUMetrics

calib = load_calibration(DEFAULT_CALIBRATION_DATASET)
out = {}

# 1. Solver wall-clock scaling (synthetic fleets cloned from the 4 scenario nodes)
def fleet(K):
    ids = list(EDGE_NODES)
    nodes = []
    for i in range(K):
        n = edge_node(ids[i % 4]); n.node_id = f"{ids[i % 4]}_{i}"; nodes.append(n)
    return nodes
def layers_n(N):
    base = qwen25_layers("Qwen2.5-1.5B")
    ls = [base[i % len(base)] for i in range(N)]
    return ls
rows = []
for N in (28, 48, 64):
    for K in (2, 4, 6, 8, 10):
        nodes = fleet(K); ls = layers_n(N)
        rtt = {(a.node_id, b.node_id): 1.0 for a in nodes for b in nodes if a is not b}
        bw = {k: 1000.0 for k in rtt}
        dp = DynamicPartitioner(calibration_params=calib)
        kw = dict(prompt_len=512, max_seq_len=1024, calibration_params=calib)
        reps = 3 if K <= 8 else 1
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); dp.solve_subset_dp(ls, nodes, rtt, bw, **kw); ts.append(time.perf_counter() - t0)
        tf = []
        for _ in range(3):
            t0 = time.perf_counter(); dp.partition(ls, nodes, rtt, bw, **kw); tf.append(time.perf_counter() - t0)
        rows.append({"N": N, "K": K, "subset_dp_s": min(ts), "fixed_order_s": min(tf), "states": (1 << K) * K * N})
        print(rows[-1], flush=True)
out["solver_scaling"] = rows

# 2. Stage memory breakdown: Qwen2.5-7B, all 28 layers vs chosen stages, short & long context
ls = qwen25_layers("Qwen2.5-7B")
mem = []
for ctx, (p, m, c) in {"short": (512, 1024, 1), "long": (4096, 8192, 4)}.items():
    for nid, (a, b) in {"rtx3060_12g": (0, 16), "rtx2060_6g": (21, 27), "gtx1650_4g": (0, 6)}.items():
        fp = PCC.calculate_stage_memory_footprint(ls, a, b, edge_node(nid), total_layers=28, prompt_len=p, max_seq_len=m, concurrency=c)
        d = fp.to_dict(); d.update(context=ctx, node=nid, layers=[a, b]); mem.append(d)
out["memory_breakdown"] = mem

# 3. Micro-batch objective: plans chosen for G = 1, 2, 4, 8, 32 on Qwen2.5-7B|lan|short
sc = [s for s in default_scenarios() if s.name == "Qwen2.5-7B|lan|short"][0]
mb = []
for G in (1, 2, 4, 8, 32):
    dp = DynamicPartitioner(calibration_params=calib)
    a, val = dp.solve_subset_dp(sc.layers, sc.nodes, sc.rtt_matrix, sc.bw_matrix, objective="microbatch", num_microbatches=G, calibration_params=calib, **sc.cost_kwargs())
    st = [x.estimated_compute_ms + x.estimated_comm_ms for x in a]
    mb.append({"G": G, "T_G_ms": val, "stages": [f"{x.node.node_id}[{x.layer_start}..{x.layer_end}]" for x in a], "stage_times_ms": st, "sum_ms": sum(st), "max_ms": max(st)})
a, val = DynamicPartitioner(calibration_params=calib).solve_subset_dp(sc.layers, sc.nodes, sc.rtt_matrix, sc.bw_matrix, objective="bottleneck", calibration_params=calib, **sc.cost_kwargs())
out["microbatch"] = mb
out["bottleneck_plan"] = {"value_ms": val, "stages": [f"{x.node.node_id}[{x.layer_start}..{x.layer_end}]" for x in a]}

# 4. Alpha sensitivity on Qwen2.5-7B|lan|long
sc = [s for s in default_scenarios() if s.name == "Qwen2.5-7B|lan|long"][0]
al = []
for alpha in (0.70, 0.80, 0.85, 0.90, 0.95, 1.0):
    kw = sc.cost_kwargs(); kw["alpha"] = alpha
    try:
        a, val = DynamicPartitioner(calibration_params=calib).solve_subset_dp(sc.layers, sc.nodes, sc.rtt_matrix, sc.bw_matrix, calibration_params=calib, **kw)
        al.append({"alpha": alpha, "feasible": True, "latency_ms": val, "stages": [f"{x.node.node_id}[{x.layer_start}..{x.layer_end}]" for x in a]})
    except RuntimeError as e:
        al.append({"alpha": alpha, "feasible": False})
out["alpha_sensitivity"] = al

# 5. Payload sizes and KV cache numbers used in the text
out["kv"] = {m: PCC.get_kv_cache_breakdown_from_config(m, max_seq_len=8192, concurrency=4) for m in ("qwen/qwen2.5-7b", "qwen/qwen2.5-1.5b-instruct", "qwen/qwen2.5-0.5b-instruct")}
json.dump(out, open(sys.argv[2], "w"), indent=1)
