#!/usr/bin/env python3
"""
Discrete-event load simulation of an Orchest pipeline (SimPy).

What it answers
  How a partition plan behaves when many chat requests share the swarm: time to first
  token (TTFT), end-to-end latency (E2E), token throughput, per-node utilisation, the
  saturation rate, and how many sessions are in flight at once (each one holds a KV cache
  on every stage, so this is compared with the concurrency the plan was sized for).

What it is NOT
  A measurement. Service times come either from the calibrated cost model ("model" mode)
  or from a hardware_measurements.json written by scripts/measure_hardware.py ("trace"
  mode). Results inherit the error of whichever source is used.

Queueing model (matches the runtime, see orchest/executor/pipeline.py)
  * One FIFO server per node: a node runs one forward pass at a time.
  * Every request is an independent session (own KV cache, no batching across sessions).
    It visits the stages in order for the prefill, then once more per generated token.
    Between two steps it rejoins the queue of the next node, so concurrent sessions
    interleave at token granularity (round robin per node).
  * The activation transfer into a stage is a pure delay (no link contention); the hop
    back to the host after the last stage and token sampling are not modelled, as in the
    planner's own objective.
  * Arrivals are Poisson with rate lambda (requests per second). Service times may get
    mean-preserving log-normal noise with coefficient of variation --cv.

Built-in checks (written to the "validation" block of the output)
  V1  one request, no noise: simulated TTFT equals the planner's predicted latency and
      E2E equals TTFT + (N-1) * decode step.
  V2  utilisation law: busy fraction of node k equals lambda * work_k.
  V3  Little's law: mean sessions in flight equals lambda * mean E2E.
  V4  single-node plan vs the M/G/1 processor-sharing formula E[T] = E[S] / (1 - rho).

Requires SimPy (not a runtime dependency of Orchest): pip install simpy. tqdm is optional.

Usage (from the repository root)
  python OC/scripts/simulate_load.py --scenario "Qwen2.5-7B|lan|short" --output OC/load_simulation.json
  python OC/scripts/simulate_load.py --trace OC/hardware_measurements.json --plans my_plans.json
"""

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import simpy  # noqa: E402


# ----------------------------------------------------------------------------------------
# Plan description used by the simulator
# ----------------------------------------------------------------------------------------

@dataclass
class SimStage:
    node: str
    layers: List[int]
    prefill_comm_ms: float
    prefill_compute_ms: float
    decode_comm_ms: float
    decode_compute_ms: float


@dataclass
class SimPlan:
    name: str
    stages: List[SimStage]
    predicted_ttft_ms: Optional[float] = None   # planner objective for this plan (model mode)
    max_safe_concurrency: Optional[int] = None  # sessions the stage memory model admits
    planned_concurrency: int = 1
    source: str = "model"
    notes: List[str] = field(default_factory=list)

    def work_ms(self, output_tokens: int) -> Dict[str, float]:
        """Busy time one request puts on each node."""
        w: Dict[str, float] = {}
        for s in self.stages:
            w[s.node] = w.get(s.node, 0.0) + s.prefill_compute_ms + (output_tokens - 1) * s.decode_compute_ms
        return w

    def unloaded_e2e_ms(self, output_tokens: int) -> float:
        p = sum(s.prefill_comm_ms + s.prefill_compute_ms for s in self.stages)
        d = sum(s.decode_comm_ms + s.decode_compute_ms for s in self.stages)
        return p + (output_tokens - 1) * d

    def saturation_rps(self, output_tokens: int) -> float:
        return 1000.0 / max(self.work_ms(output_tokens).values())


# ----------------------------------------------------------------------------------------
# Plans from the cost model
# ----------------------------------------------------------------------------------------

KEEP = ("orchest_subset_dp", "orchest_bottleneck_dp", "fixed_order", "equal_layers_feasible", "compute_aware_feasible",
        "best_single_node")


def _max_safe_concurrency(cost_calc, layers, stages, kw, calib, limit=64) -> int:
    gamma = 1.0
    if calib is not None:
        gamma = max(float(getattr(calib, "memory_scaling_factor", 1.0) or 1.0), 1.0)
    best = 0
    for c in range(1, limit + 1):
        ok = True
        for start, end, node in stages:
            fp = cost_calc.calculate_stage_memory_footprint(
                layers, start, end, node, total_layers=len(layers),
                prompt_len=kw["prompt_len"], max_seq_len=kw["max_seq_len"],
                batch_size=1, concurrency=c, alpha=kw["alpha"],
            )
            if fp.total_stage_memory_mb * gamma > fp.safety_ceiling_mb:
                ok = False
                break
        if not ok:
            break
        best = c
    return best


def plans_from_model(scenario_name: str) -> List[SimPlan]:
    from orchest.partitioner.baselines import PartitionBaselines
    from orchest.partitioner.dynamic_programming import DynamicPartitioner
    from orchest.partitioner.eval_scenarios import default_scenarios
    from orchest.partitioner.planning_config import DEFAULT_CALIBRATION_DATASET, load_calibration

    calib = load_calibration(DEFAULT_CALIBRATION_DATASET)
    found = [s for s in default_scenarios() if s.name == scenario_name]
    if not found:
        raise SystemExit(f"unknown scenario {scenario_name!r}; known: "
                         + ", ".join(s.name for s in default_scenarios()))
    sc = found[0]
    kw = sc.cost_kwargs()
    pre = PartitionBaselines(DynamicPartitioner(calibration_params=calib), sc.rtt_matrix, sc.bw_matrix,
                             calibration_params=calib, **kw)
    dkw = dict(kw)
    dkw["phase"] = "decode"
    dec = PartitionBaselines(DynamicPartitioner(calibration_params=calib), sc.rtt_matrix, sc.bw_matrix,
                             calibration_params=calib, **dkw)

    suite = pre.run_suite(sc.layers, sc.nodes)
    # The planner's bottleneck objective (minimise the slowest stage), evaluated by the same
    # shared evaluator so its stage times are comparable with the other plans.
    try:
        bn, _ = DynamicPartitioner(calibration_params=calib).solve_subset_dp(
            sc.layers, sc.nodes, sc.rtt_matrix, sc.bw_matrix, objective="bottleneck",
            calibration_params=calib, **kw)
        suite["orchest_bottleneck_dp"] = pre.evaluate_plan(
            "orchest_bottleneck_dp", sc.layers, [(a.layer_start, a.layer_end, a.node) for a in bn])
    except RuntimeError:
        pass
    plans, seen = [], set()
    for name in KEEP:
        r = suite.get(name)
        if r is None or not r.is_feasible:
            continue
        stages = [(a.layer_start, a.layer_end, a.node) for a in r.assignments]
        sig = tuple((a, b, n.node_id) for a, b, n in stages)
        if sig in seen:
            continue
        seen.add(sig)
        d = dec.evaluate_plan(name, sc.layers, stages)
        sim_stages = []
        for ap, ad in zip(r.assignments, d.assignments):
            sim_stages.append(SimStage(
                node=ap.node.node_id, layers=[ap.layer_start, ap.layer_end],
                prefill_comm_ms=ap.estimated_comm_ms, prefill_compute_ms=ap.estimated_compute_ms,
                decode_comm_ms=ad.estimated_comm_ms, decode_compute_ms=ad.estimated_compute_ms,
            ))
        plans.append(SimPlan(
            name=name, stages=sim_stages, predicted_ttft_ms=r.total_estimated_latency_ms,
            max_safe_concurrency=_max_safe_concurrency(pre.cost_calc, sc.layers, stages, kw, calib),
            planned_concurrency=kw["concurrency"], source=f"model:{scenario_name}",
        ))
    return plans


# ----------------------------------------------------------------------------------------
# Plans from hardware measurements (trace-driven)
# ----------------------------------------------------------------------------------------

def plans_from_trace(measurements_path: str, plans_path: str) -> List[SimPlan]:
    """
    Per stage: prefill compute = measured stage_compute_ms of the example prefill trace;
    prefill transfer = (measured mean TTFT - sum of stage compute) shared equally by the
    hops; decode step = measured mean TPOT shared by the stages in proportion to their layer
    counts (the runtime reports TPOT per step, not per stage), counted as compute.
    """
    from orchest.evaluation import hardware_bench as hb

    with open(measurements_path, "r", encoding="utf-8") as f:
        meas = json.load(f)
    cfg = hb.load_plans_file(plans_path)
    per_plan = meas.get("latency", {}).get("per_plan", {})
    out = []
    for spec in cfg["plans"]:
        m = per_plan.get(spec.name)
        if not m or not m.get("ttft_ms", {}).get("n"):
            continue
        trace = m.get("example_prefill_trace") or []
        comp = [float(e.get("stage_compute_ms") or 0.0) for e in trace]
        if len(comp) != len(spec.stages):
            comp = [None] * len(spec.stages)
        ttft = float(m["ttft_ms"]["mean"])
        tpot = float(m["tpot_ms"]["mean"]) if m.get("tpot_ms", {}).get("n") else 0.0
        notes = []
        if None in comp:
            n_layers = [st.layer_end - st.layer_start + 1 for st in spec.stages]
            comp = [ttft * n / sum(n_layers) for n in n_layers]
            notes.append("no per-stage prefill trace: TTFT split by layer count, no transfer term")
        hops = max(len(spec.stages) - 1, 0)
        comm_total = max(ttft - sum(comp), 0.0)
        n_layers = [st.layer_end - st.layer_start + 1 for st in spec.stages]
        stages = []
        for i, st in enumerate(spec.stages):
            stages.append(SimStage(
                node=st.resolved_node_id(), layers=[st.layer_start, st.layer_end],
                prefill_comm_ms=(comm_total / hops) if (hops and i > 0) else 0.0,
                prefill_compute_ms=comp[i],
                decode_comm_ms=0.0,
                decode_compute_ms=tpot * n_layers[i] / sum(n_layers),
            ))
        out.append(SimPlan(name=spec.name, stages=stages, predicted_ttft_ms=spec.predicted_ms,
                           source=f"trace:{os.path.basename(measurements_path)}", notes=notes))
    if not out:
        raise SystemExit("no plan in the measurements file has TTFT samples")
    return out


# ----------------------------------------------------------------------------------------
# Simulator
# ----------------------------------------------------------------------------------------

def _pct(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = min(int(p * (len(sorted_vals) - 1) + 0.5), len(sorted_vals) - 1)
    return sorted_vals[k]


def _dist_pct(dist: Dict[int, float], p: float) -> int:
    """Percentile of a time-weighted distribution {level: fraction of time}."""
    acc = 0.0
    for k, v in sorted(dist.items()):
        acc += v
        if acc >= p - 1e-12:
            return k
    return max(dist) if dist else 0


def simulate(plan: SimPlan, lam_rps: float, output_tokens: int, n_requests: int, warmup: int,
             cv: float, seed: int) -> Dict:
    rng = random.Random(seed)
    sigma = math.sqrt(math.log(1.0 + cv * cv)) if cv > 0 else 0.0
    mu = -0.5 * sigma * sigma

    def jitter(x: float) -> float:
        if x <= 0.0 or sigma == 0.0:
            return x
        return x * math.exp(rng.gauss(mu, sigma))

    # Arrival times are drawn up front so the measurement window is known.
    arrivals, t = [], 0.0
    for _ in range(n_requests):
        t += rng.expovariate(lam_rps / 1000.0)  # ms
        arrivals.append(t)
    w0 = arrivals[min(warmup, n_requests - 1)]
    w1 = arrivals[-1]
    win = max(w1 - w0, 1e-9)

    env = simpy.Environment()
    servers = {s.node: simpy.Resource(env, capacity=1) for s in plan.stages}
    busy = {n: 0.0 for n in servers}
    inflight = {"n": 0, "last": 0.0}
    occ: Dict[int, float] = {}
    tokens_in_window = {"n": 0}
    ttft, e2e = {}, {}

    def clip(a: float, b: float) -> float:
        return max(0.0, min(b, w1) - max(a, w0))

    def change(delta: int):
        now = env.now
        dt = clip(inflight["last"], now)
        if dt > 0:
            occ[inflight["n"]] = occ.get(inflight["n"], 0.0) + dt
        inflight["n"] += delta
        inflight["last"] = now

    def visit(stage: SimStage, comm: float, comp: float):
        if comm > 0.0:
            yield env.timeout(jitter(comm))
        with servers[stage.node].request() as req:
            yield req
            start = env.now
            yield env.timeout(jitter(comp))
            busy[stage.node] += clip(start, env.now)

    def request(i: int):
        yield env.timeout(arrivals[i])
        t0 = env.now
        change(+1)
        for s in plan.stages:
            yield from visit(s, s.prefill_comm_ms, s.prefill_compute_ms)
        ttft[i] = env.now - t0
        if w0 <= env.now <= w1:
            tokens_in_window["n"] += 1
        for _ in range(output_tokens - 1):
            for s in plan.stages:
                yield from visit(s, s.decode_comm_ms, s.decode_compute_ms)
            if w0 <= env.now <= w1:
                tokens_in_window["n"] += 1
        e2e[i] = env.now - t0
        change(-1)

    for i in range(n_requests):
        env.process(request(i))
    env.run()

    keep = range(warmup, n_requests)
    tt = sorted(ttft[i] for i in keep)
    ee = sorted(e2e[i] for i in keep)
    tpot = sorted((e2e[i] - ttft[i]) / max(output_tokens - 1, 1) for i in keep)
    total_occ = sum(occ.values()) or 1.0
    mean_inflight = sum(k * v for k, v in occ.items()) / total_occ
    dist = {k: v / total_occ for k, v in sorted(occ.items())}
    cap = plan.max_safe_concurrency
    p_over_cap = sum(v for k, v in dist.items() if cap is not None and k > cap)
    p_over_plan = sum(v for k, v in dist.items() if k > plan.planned_concurrency)
    return {
        "lambda_rps": lam_rps, "seed": seed, "cv": cv,
        "ttft_ms": {"mean": statistics.fmean(tt), "p50": _pct(tt, 0.5), "p95": _pct(tt, 0.95), "p99": _pct(tt, 0.99)},
        "e2e_ms": {"mean": statistics.fmean(ee), "p50": _pct(ee, 0.5), "p95": _pct(ee, 0.95), "p99": _pct(ee, 0.99)},
        "tpot_ms": {"mean": statistics.fmean(tpot), "p95": _pct(tpot, 0.95)},
        "throughput_tok_s": tokens_in_window["n"] / (win / 1000.0),
        "utilisation": {n: busy[n] / win for n in busy},
        "inflight_mean": mean_inflight,
        "inflight_p99": _dist_pct(dist, 0.99),
        "inflight_max": max(dist) if dist else 0,
        "p_inflight_over_planned": p_over_plan,
        "p_inflight_over_safe_cap": p_over_cap,
        "window_ms": win,
        # arrivals actually observed in the window (the Poisson draw, not lambda)
        "arrival_rate_rps": (n_requests - 1 - min(warmup, n_requests - 1)) / (win / 1000.0),
    }


def _run(args):
    plan_dict, lam, n_tok, n_req, warm, cv, seed = args
    plan = SimPlan(**{**plan_dict, "stages": [SimStage(**s) for s in plan_dict["stages"]]})
    return plan.name, simulate(plan, lam, n_tok, n_req, warm, cv, seed)


def _mean_runs(runs: List[Dict]) -> Dict:
    def avg(path):
        vals = []
        for r in runs:
            v = r
            for p in path:
                v = v[p]
            vals.append(v)
        return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)

    out = {"lambda_rps": runs[0]["lambda_rps"], "seeds": len(runs)}
    for key in ("ttft_ms", "e2e_ms"):
        out[key] = {}
        for q in ("mean", "p50", "p95", "p99"):
            m, sd = avg((key, q))
            out[key][q] = m
            out[key][q + "_sd"] = sd
    out["tpot_ms"] = {"mean": avg(("tpot_ms", "mean"))[0], "p95": avg(("tpot_ms", "p95"))[0]}
    out["throughput_tok_s"] = avg(("throughput_tok_s",))[0]
    out["arrival_rate_rps"] = avg(("arrival_rate_rps",))[0]
    out["utilisation"] = {n: statistics.fmean(r["utilisation"][n] for r in runs) for n in runs[0]["utilisation"]}
    for k in ("inflight_mean", "inflight_p99", "p_inflight_over_planned", "p_inflight_over_safe_cap"):
        out[k] = avg((k,))[0]
    out["inflight_max"] = max(r["inflight_max"] for r in runs)
    return out


# ----------------------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------------------

def validate(plans: List[SimPlan], output_tokens: int, n_req: int, warm: int, seed: int) -> Dict:
    v: Dict[str, Dict] = {"V1_single_request": {}, "V2_utilisation_law": {}, "V3_littles_law": {},
                          "V4_mg1_processor_sharing": {}}
    for p in plans:
        r = simulate(p, 1e-6, output_tokens, 1, 0, 0.0, seed)
        pred_ttft = sum(s.prefill_comm_ms + s.prefill_compute_ms for s in p.stages)
        v["V1_single_request"][p.name] = {
            "sim_ttft_ms": r["ttft_ms"]["mean"], "planner_ttft_ms": p.predicted_ttft_ms,
            "stage_sum_ttft_ms": pred_ttft,
            "sim_e2e_ms": r["e2e_ms"]["mean"], "analytic_e2e_ms": p.unloaded_e2e_ms(output_tokens),
        }
        lam = 0.6 * p.saturation_rps(output_tokens)
        r = simulate(p, lam, output_tokens, n_req, warm, 0.0, seed)
        work = p.work_ms(output_tokens)
        lh = r["arrival_rate_rps"]
        v["V2_utilisation_law"][p.name] = {
            "lambda_rps": lam, "observed_arrival_rate_rps": lh,
            "nodes": {n: {"sim": r["utilisation"][n], "rate_x_work": lh * work[n] / 1000.0} for n in work},
        }
        v["V3_littles_law"][p.name] = {
            "lambda_rps": lam, "observed_arrival_rate_rps": lh, "sim_mean_inflight": r["inflight_mean"],
            "rate_x_mean_e2e": lh * r["e2e_ms"]["mean"] / 1000.0,
        }
        if len(p.stages) == 1:
            es = p.unloaded_e2e_ms(output_tokens)
            rows = []
            for rho in (0.3, 0.5, 0.7, 0.8):
                lam_r = rho * p.saturation_rps(output_tokens)
                rr = simulate(p, lam_r, output_tokens, n_req, warm, 0.0, seed)
                rho_hat = rr["arrival_rate_rps"] * es / 1000.0
                rows.append({"rho": rho, "rho_observed": rho_hat, "sim_mean_e2e_ms": rr["e2e_ms"]["mean"],
                             "ps_formula_ms": es / (1.0 - rho_hat) if rho_hat < 1 else None})
            v["V4_mg1_processor_sharing"][p.name] = rows
    return v


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="Qwen2.5-7B|lan|short", help="model-mode scenario name")
    ap.add_argument("--trace", help="hardware_measurements.json from measure_hardware.py (trace mode)")
    ap.add_argument("--plans", help="plans file used for the measurements (trace mode)")
    ap.add_argument("--output-tokens", type=int, default=128)
    ap.add_argument("--requests", type=int, default=1500)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cv", type=float, default=0.2, help="coefficient of variation of service times")
    ap.add_argument("--load-points", type=str, default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,1.2,1.5,1.8,2.1",
                    help="offered loads as fractions of the Orchest plan's saturation rate")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--output", default="OC/load_simulation.json")
    args = ap.parse_args()

    if args.trace:
        if not args.plans:
            raise SystemExit("--trace needs --plans")
        plans = plans_from_trace(args.trace, args.plans)
    else:
        plans = plans_from_model(args.scenario)

    ref = next((p for p in plans if p.name in ("orchest_subset_dp", "orchest")), plans[0])
    lam_ref = ref.saturation_rps(args.output_tokens)
    loads = [float(x) for x in args.load_points.split(",")]
    lambdas = [round(f * lam_ref, 6) for f in loads]

    print(f"plans: {', '.join(p.name for p in plans)}")
    for p in plans:
        print(f"  {p.name:24s} stages {[f'{s.node}{s.layers}' for s in p.stages]} "
              f"unloaded E2E {p.unloaded_e2e_ms(args.output_tokens):.0f} ms, "
              f"saturation {p.saturation_rps(args.output_tokens):.4f} req/s, safe sessions {p.max_safe_concurrency}")

    t0 = time.time()
    jobs = []
    for p in plans:
        sat = p.saturation_rps(args.output_tokens)
        for lam in lambdas:
            if lam >= sat:  # unstable: the queue grows without bound
                continue
            for s in range(args.seeds):
                jobs.append((asdict(p), lam, args.output_tokens, args.requests, args.warmup, args.cv, 1000 + s))
    results: Dict[str, Dict[float, List[Dict]]] = {p.name: {} for p in plans}
    try:
        from tqdm import tqdm
    except ImportError:  # optional
        def tqdm(x, **_):
            return x
    with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as ex:
        for name, r in tqdm(ex.map(_run, jobs), total=len(jobs), desc="simulating"):
            results[name].setdefault(r["lambda_rps"], []).append(r)

    print("validating...")
    validation = validate(plans, args.output_tokens, args.requests, args.warmup, 7)

    out = {
        "title": "Orchest load simulation (discrete-event, SimPy)",
        "kind": "simulation - not a hardware measurement",
        "source": plans[0].source,
        "config": {
            "output_tokens": args.output_tokens, "requests": args.requests, "warmup": args.warmup,
            "seeds": args.seeds, "cv": args.cv, "load_points": loads, "lambdas_rps": lambdas,
            "reference_plan": ref.name, "reference_saturation_rps": lam_ref,
            "simpy": simpy.__version__ if hasattr(simpy, "__version__") else "unknown",
        },
        "plans": [
            {**asdict(p), "unloaded_e2e_ms": p.unloaded_e2e_ms(args.output_tokens),
             "saturation_rps": p.saturation_rps(args.output_tokens),
             "work_ms_per_request": p.work_ms(args.output_tokens)}
            for p in plans
        ],
        "results": {name: [_mean_runs(v[l]) for l in sorted(v)] for name, v in results.items()},
        "validation": validation,
        "runtime_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp = args.output + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, args.output)
    print(f"[+] wrote {args.output} in {out['runtime_s']} s")


if __name__ == "__main__":
    main()
