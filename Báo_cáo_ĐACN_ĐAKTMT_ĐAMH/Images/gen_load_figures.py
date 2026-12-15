"""
Charts of the load simulation (Section "Load simulation"). Numbers are read from the JSON
written by OC/scripts/simulate_load.py; nothing is typed in by hand.

    python gen_load_figures.py      # reads data/load_7b.json and data/load_1p5b.json
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

HERE = os.path.dirname(os.path.abspath(__file__))
D7 = json.load(open(os.path.join(HERE, "data", "load_7b.json")))
D15 = json.load(open(os.path.join(HERE, "data", "load_1p5b.json")))

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})

# Fixed order (validated with the dataviz palette validator, adjacent pairs pass CVD and
# normal-vision checks); markers are the secondary encoding.
PLANS = [
    ("orchest_subset_dp", "Orchest (sum objective, default)", ORANGE, "o"),
    ("fixed_order", "Fixed-order DP (dashed)", BLUE, "s"),
    ("compute_aware_feasible", "Compute-aware (repaired)", YELLOW, "^"),
    ("orchest_bottleneck_dp", "Orchest (bottleneck objective)", VIOLET, "D"),
    ("equal_layers_feasible", "Equal layers (repaired)", AQUA, "v"),
]


# Orchest's default plan and the fixed-order plan share their bottleneck node, so their curves
# coincide under load: fixed order is drawn dashed and underneath, Orchest on top.
STYLE = {"fixed_order": dict(ls="--", zorder=2), "orchest_subset_dp": dict(zorder=5)}
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), bbox_inches="tight")
    plt.close(fig)


RHO_MAX = 0.9  # above this the finite runs are dominated by the transient (large seed-to-seed spread)


def stable(d, plan):
    p = plan_info(d, plan)
    return [r for r in d["results"].get(plan, []) if p and r["lambda_rps"] <= RHO_MAX * p["saturation_rps"] + 1e-9]


def series(d, plan, key, q):
    rs = stable(d, plan)
    return [r["lambda_rps"] for r in rs], [r[key][q] / 1000.0 for r in rs]


def plan_info(d, plan):
    return next((p for p in d["plans"] if p["name"] == plan), None)


# 1. Qwen2.5-7B: TTFT p50 and E2E p95 against offered load
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
for ax, (key, q, title) in zip(axes, [("ttft_ms", "p50", "Median time to first token (s)"),
                                      ("e2e_ms", "p95", "95th-percentile end-to-end latency (s)")]):
    for plan, lab, col, mk in PLANS:
        xs, ys = series(D7, plan, key, q)
        if xs:
            ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=4, label=lab, **STYLE.get(plan, dict(zorder=3)))
    if key == "e2e_ms":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(PLAIN)
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlabel("Offered load (requests/s)")
    ax.set_title(title, fontsize=9, color=INK)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig_load_latency_7b.pdf")

# 2. Trade-off: single-request TTFT vs saturation rate, both models
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
for ax, d, title in zip(axes, (D7, D15), ("Qwen2.5-7B, LAN, short context", "Qwen2.5-1.5B, LAN, short context")):
    for plan, lab, col, mk in PLANS:
        p = plan_info(d, plan)
        if p is None:
            continue
        ax.scatter(p["predicted_ttft_ms"], p["saturation_rps"], color=col, marker=mk, s=42, label=lab,
                   edgecolors="white", linewidths=1.2, zorder=3)
    ax.set_xlabel("Predicted TTFT of one request (ms)")
    ax.set_ylabel("Saturation rate (req/s)")
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_ylim(0, 1.15 * max(p["saturation_rps"] for p in d["plans"]))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "fig_load_tradeoff.pdf")

# 3. KV-cache risk: probability that more sessions are in flight than the stage memory admits (7B)
fig, ax = plt.subplots(figsize=(6.3, 2.5))
for plan, lab, col, mk in PLANS:
    rs = stable(D7, plan)
    p = plan_info(D7, plan)
    if not rs or p is None:
        continue
    ax.plot([r["lambda_rps"] for r in rs], [100 * r["p_inflight_over_safe_cap"] for r in rs], color=col, lw=2,
            marker=mk, ms=4, label=f"{lab}: admits {p['max_safe_concurrency']} sessions",
            **STYLE.get(plan, dict(zorder=3)))
ax.set_xlabel("Offered load (requests/s)")
ax.set_ylabel("Time above safe sessions (%)")
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
save(fig, "fig_load_kv_risk_7b.pdf")
print("figures written")
