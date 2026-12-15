"""
Regenerates the charts of the report from data files (no numbers are typed in by hand).

    python gen_figures.py            # reads data/evaluation_report.json and data/extra_experiments.json

data/evaluation_report.json     copy of OC/evaluation_report.json (python OC/scripts/reproduce_evaluation.py)
data/extra_experiments.json     output of data/extra_experiments.py <path to OC> <out.json>
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ev = json.load(open(os.path.join(HERE, "data", "evaluation_report.json")))
ex = json.load(open(os.path.join(HERE, "data", "extra_experiments.json")))

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})

def save(fig, name):
    fig.savefig(os.path.join(HERE, name), bbox_inches="tight")
    plt.close(fig)

# 1. Baselines: mean latency ratio vs Orchest (model-based, 12 scenarios)
LABELS = {
    "equal_layers": "Equal layers", "equal_layers_feasible": "Equal layers (memory-repaired)",
    "memory_proportional": "Memory-proportional", "memory_proportional_feasible": "Memory-proportional (repaired)",
    "compute_aware": "Compute-aware", "compute_aware_feasible": "Compute-aware (repaired)",
    "best_single_node": "Best single node", "fixed_order": "Fixed-order DP (discovery order)",
    "best_fixed_order": "Best fixed order (K! orderings)", "orchest_subset_dp": "Orchest subset DP",
}
summ = ev["partition_baselines"]["summary"]
order = ["equal_layers", "equal_layers_feasible", "memory_proportional_feasible", "memory_proportional",
         "compute_aware", "fixed_order", "best_single_node", "best_fixed_order", "orchest_subset_dp"]
fig, ax = plt.subplots(figsize=(6.3, 3.0))
ys = list(range(len(order)))[::-1]
vals = [summ[m]["mean_latency_ratio_vs_orchest"] for m in order]
cols = [BLUE if m != "orchest_subset_dp" else ORANGE for m in order]
ax.barh(ys, vals, color=cols, height=0.62)
for y, m, v in zip(ys, order, vals):
    ax.text(v + 0.08, y, f"{v:.2f}x  ({summ[m]['feasible']}/{summ[m]['scenarios']} feasible)", va="center", fontsize=8, color=INK)
ax.set_yticks(ys); ax.set_yticklabels([LABELS[m] for m in order], color=INK)
ax.set_xlabel("Mean predicted latency relative to the Orchest plan (feasible scenarios only)")
ax.set_xlim(0, 9.6); ax.grid(axis="y", visible=False)
save(fig, "fig_baseline_ratios.pdf")

# 2. Per-scenario latency for Qwen2.5-7B (log scale)
scs = [s for s in ev["partition_baselines"]["scenarios"] if s["scenario"].startswith("Qwen2.5-7B")]
meths = [("compute_aware", "Compute-aware", AQUA), ("fixed_order", "Fixed-order DP", BLUE), ("orchest_subset_dp", "Orchest subset DP", ORANGE)]
fig, ax = plt.subplots(figsize=(6.3, 2.9))
w = 0.26
for j, (m, lab, c) in enumerate(meths):
    xs, hs = [], []
    for i, s in enumerate(scs):
        r = next(r for r in s["results"] if r["method"] == m)
        xs.append(i + (j - 1) * (w + 0.02)); hs.append(r["latency_ms"] / 1000.0)
    ax.bar(xs, hs, width=w, color=c, label=lab)
ax.set_yscale("log"); ax.set_ylabel("Predicted prefill latency (s, log scale)")
ax.set_xticks(range(len(scs))); ax.set_xticklabels([s["scenario"].split("|", 1)[1].replace("|", "\n") for s in scs], color=INK)
ax.grid(axis="x", visible=False); ax.legend(ncol=3, loc="upper left", fontsize=8, bbox_to_anchor=(0, 1.16))
save(fig, "fig_scenarios_7b.pdf")

# 3. Held-out prediction error
recs = ev["held_out_prediction_error"]["global_calibration"]["records"]
fig, ax = plt.subplots(figsize=(4.6, 2.6))
series = [("uncalibrated_error_pct", "Uncalibrated", BLUE), ("global_error_pct", "Global factor", ORANGE), ("model_error_pct", "Per-model factor", AQUA)]
for j, (k, lab, c) in enumerate(series):
    xs = [i + (j - 1) * 0.28 for i in range(len(recs))]
    hs = [r[k] for r in recs]
    ax.bar(xs, hs, width=0.26, color=c, label=lab)
    for x, h in zip(xs, hs):
        ax.text(x, h + 1.5, f"{h:.1f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(range(len(recs))); ax.set_xticklabels([f"{r['model']}\n(prompt {r['prompt_len']})" for r in recs], color=INK)
ax.set_ylabel("Absolute percentage error (%)"); ax.set_ylim(0, 110); ax.grid(axis="x", visible=False)
ax.legend(fontsize=8, loc="upper left")
save(fig, "fig_heldout_error.pdf")

# 4. Solver scaling
rows = ex["solver_scaling"]
fig, ax = plt.subplots(figsize=(4.8, 2.8))
for N, c, mk in ((28, BLUE, "o"), (48, ORANGE, "s"), (64, AQUA, "^")):
    rr = [r for r in rows if r["N"] == N]
    ax.plot([r["K"] for r in rr], [r["subset_dp_s"] for r in rr], color=c, marker=mk, lw=1.6, ms=5, label=f"Subset DP, L = {N}")
    ax.plot([r["K"] for r in rr], [r["fixed_order_s"] for r in rr], color=c, marker=mk, lw=1.0, ms=3.5, ls="--", alpha=0.8)
ax.plot([], [], color=INK2, ls="--", lw=1.0, label="Fixed-order DP (same colours)")
ax.set_yscale("log"); ax.set_xlabel("Fleet size K (nodes)"); ax.set_ylabel("Planning time (s, log scale)")
ax.set_xticks([2, 4, 6, 8, 10]); ax.legend(fontsize=7.5, loc="upper left")
save(fig, "fig_solver_scaling.pdf")

# 5. Stage memory breakdown (Qwen2.5-7B)
mem = ex["memory_breakdown"]
parts = [("weights_mb", "Weights", BLUE), ("kv_cache_mb", "KV cache", ORANGE), ("transient_activation_mb", "Transient activations", AQUA),
         ("framework_runtime_mb", "Framework runtime", YELLOW), ("allocator_overhead_mb", "Allocator overhead", MAGENTA),
         ("other", "Workspace + transport buffers", VIOLET)]
fig, ax = plt.subplots(figsize=(6.3, 2.9))
labels = []
for i, m in enumerate(mem):
    m = dict(m); m["other"] = m["backend_workspace_mb"] + m["transport_buffer_mb"]
    left = 0.0
    for k, lab, c in parts:
        ax.barh(i, m[k] / 1024.0, left=left, color=c, height=0.6, edgecolor="white", linewidth=0.8, label=lab if i == 0 else None)
        left += m[k] / 1024.0
    ceil = m["safety_ceiling_mb"] / 1024.0
    ax.plot([ceil, ceil], [i - 0.42, i + 0.42], color=INK, lw=1.6)
    ax.text(max(left, ceil) + 0.12, i, f"{m['total_stage_memory_mb'] / 1024:.2f} GB  " + ("fits" if m["is_feasible"] else "exceeds ceiling"), va="center", fontsize=7.5)
    labels.append(f"{m['node']} [{m['layers'][0]}..{m['layers'][1]}], {m['context']}")
ax.set_yticks(range(len(mem))); ax.set_yticklabels(labels, color=INK, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("Stage memory (GB); black tick = ceiling alpha x usable memory"); ax.set_xlim(0, 13.2); ax.grid(axis="y", visible=False)
ax.legend(ncol=3, fontsize=7.2, loc="upper left", bbox_to_anchor=(-0.02, 1.24))
save(fig, "fig_memory_breakdown.pdf")
print("figures written to", HERE)
