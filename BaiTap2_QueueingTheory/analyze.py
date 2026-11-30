#!/usr/bin/env python3
"""
Phân tích Bài tập 2: ước lượng tham số từ số liệu đo Orchest, kiểm chứng baseline (giải tích vs
SimPy vs đo thực tế) và chạy các kịch bản cải tiến.

    python BaiTap2_QueueingTheory/analyze.py            # đọc data/*.csv, ghi results/ và figures/
"""
import json
import math
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import queue_models as qm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, RES, FIG = (os.path.join(HERE, d) for d in ("data", "results", "figures"))
for d in (RES, FIG):
    os.makedirs(d, exist_ok=True)
SEED = 2026
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
OUT = {}


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name))
    plt.close()


# =========================================================================================
# 1. Dữ liệu & ước lượng tham số
# =========================================================================================
req = pd.read_csv(os.path.join(DATA, "service_requests.csv"))
steps = pd.read_csv(os.path.join(DATA, "service_steps.csv"))
S = req["service_ms"].to_numpy() / 1000.0          # giây
ES, ES2, sdS = S.mean(), (S ** 2).mean(), S.std(ddof=1)
scvS = sdS ** 2 / ES ** 2
boot = np.random.default_rng(SEED)
ci = np.percentile([boot.choice(S, len(S)).mean() for _ in range(4000)], [2.5, 97.5])

fits = {}
for name, dist in (("exponential", stats.expon), ("gamma", stats.gamma), ("lognormal", stats.lognorm),
                   ("normal", stats.norm)):
    params = dist.fit(S, floc=0) if name in ("exponential", "gamma", "lognormal") else dist.fit(S)
    ks = stats.kstest(S, dist.cdf, args=params)
    fits[name] = dict(params=[float(p) for p in params], ks_D=float(ks.statistic), ks_p=float(ks.pvalue))

dec = steps[steps.phase == "decode"]
pre = steps[steps.phase == "prefill"]
stage = {}
for ph, df in (("prefill", pre), ("decode", dec)):
    stage[ph] = {c: dict(mean_ms=float(df[c].mean()), sd_ms=float(df[c].std()), p95_ms=float(df[c].quantile(.95)))
                 for c in ("step_ms", "stage0_compute_ms", "stage1_compute_ms", "stage1_transfer_ms", "stage1_wall_ms")}
    # Phần còn lại của một bước (argmax, .item(), chuẩn bị tensor) do host thực hiện
    stage[ph]["host_other_ms"] = dict(mean_ms=float((df.step_ms - df.stage0_compute_ms - df.stage1_wall_ms).mean()))

cap = int(req.gen_tokens.max())
OUT["parameters"] = dict(
    n_requests=int(len(req)), n_steps=int(len(steps)),
    service_s=dict(mean=ES, sd=sdS, scv=scvS, E_S2=ES2, ci95_mean=ci.tolist(),
                   p50=float(np.median(S)), p90=float(np.percentile(S, 90)), p95=float(np.percentile(S, 95)),
                   min=float(S.min()), max=float(S.max())),
    mu_per_s=1 / ES,
    gen_tokens=dict(mean=float(req.gen_tokens.mean()), sd=float(req.gen_tokens.std()), cap=cap,
                    frac_hit_cap=float((req.gen_tokens >= cap).mean())),
    prompt_tokens=dict(mean=float(req.prompt_tokens.mean()), min=int(req.prompt_tokens.min()),
                       max=int(req.prompt_tokens.max())),
    ttft_ms=dict(mean=float(req.ttft_ms.mean()), p95=float(req.ttft_ms.quantile(.95))),
    stage_times=stage, distribution_fits=fits,
)
# Mô hình tuyến tính S = a + b * số token (giải thích biến thiên của S)
slope, inter, r, *_ = stats.linregress(req.gen_tokens, S)
OUT["parameters"]["service_vs_tokens"] = dict(intercept_s=inter, slope_s_per_token=slope, r2=r ** 2)

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].hist(S, bins=25, density=True, color="#4C72B0", alpha=.75, label="đo thực tế")
xs = np.linspace(0, S.max() * 1.1, 300)
ax[0].plot(xs, stats.expon.pdf(xs, *fits["exponential"]["params"]), "r--", label="mũ (M/M/1)")
ax[0].plot(xs, stats.gamma.pdf(xs, *fits["gamma"]["params"]), "g-", label="gamma")
ax[0].set(title="Phân phối thời gian phục vụ S", xlabel="S (s)")
ax[0].legend()
ax[1].scatter(req.gen_tokens, S, s=8, alpha=.6)
tt = np.linspace(0, cap, 10)
ax[1].plot(tt, inter + slope * tt, "r-", label=f"S≈{inter:.2f}+{slope * 1000:.1f}ms·n (R²={r ** 2:.2f})")
ax[1].set(title="S theo số token sinh ra", xlabel="số token sinh", ylabel="S (s)")
ax[1].legend()
comp = [stage["decode"][k]["mean_ms"] for k in ("stage0_compute_ms", "stage1_compute_ms", "stage1_transfer_ms")]
comp.append(stage["decode"]["host_other_ms"]["mean_ms"])
ax[2].bar(["Stage0\nGPU", "Stage1\nCPU worker", "Truyền\nTCP+TLS", "Host\nkhác"], comp,
          color=["#55A868", "#C44E52", "#8172B2", "#999999"])
ax[2].set(title="Phân rã 1 bước decode (ms, trung bình)", ylabel="ms")
save("fig1_service_distribution.png")


def emp_sampler(rng):
    return S[rng.randrange(len(S))]


# =========================================================================================
# 2. Kiểm chứng baseline: đo tải thực (load test) vs P-K (M/G/1) vs SimPy vs M/M/1
# =========================================================================================
lt_path = os.path.join(DATA, "loadtest_requests.csv")
validation = []
if os.path.exists(lt_path):
    lt = pd.read_csv(lt_path)
    for lam, g in lt.groupby("lambda_per_s"):
        g = g.sort_values("t_arrival_s")
        wq = (g.t_start_s - g.t_arrival_s).to_numpy()
        w = (g.t_end_s - g.t_arrival_s).to_numpy()
        T = g.t_end_s.max() - g.t_arrival_s.min()
        busy = (g.t_end_s - g.t_start_s).sum()
        lam_hat = (len(g) - 1) / (g.t_arrival_s.max() - g.t_arrival_s.min())
        S_lt = (g.t_end_s - g.t_start_s).to_numpy()
        # L theo thời gian (tích phân số khách trong hệ thống)
        ev = sorted([(t, 1) for t in g.t_arrival_s] + [(t, -1) for t in g.t_end_s])
        aL, n, tprev = 0.0, 0, ev[0][0]
        for t, d in ev:
            aL += n * (t - tprev)
            n, tprev = n + d, t
        meas = dict(lambda_set=float(lam), lambda_hat=lam_hat, n=int(len(g)), rho_busy=busy / T,
                    ES_loadtest=float(S_lt.mean()), Wq=float(wq.mean()), W=float(w.mean()),
                    W_p95=float(np.percentile(w, 95)), L_time_avg=aL / T, Lq_little=lam_hat * wq.mean(),
                    Wq_ci95=[float(x) for x in np.percentile(
                        [boot.choice(wq, len(wq)).mean() for _ in range(2000)], [2.5, 97.5])])
        an = qm.mg1(lam, ES, ES2)
        mm = qm.mm1(lam, 1 / ES)
        sims = [qm.sim_queue(lam, emp_sampler, n_jobs=20000, warmup=2000, seed=SEED + k) for k in range(5)]
        sim = {k: float(np.mean([s[k] for s in sims])) for k in ("Wq", "W", "L", "Lq", "rho", "W_p95")}
        # SimPy "cùng cỡ mẫu" với load test để thấy độ dao động do cỡ mẫu nhỏ
        small = [qm.sim_queue(lam, emp_sampler, n_jobs=len(g), warmup=0, seed=SEED + 100 + k)["Wq"]
                 for k in range(300)]
        validation.append(dict(measured=meas, mg1_PK=an, mm1=mm, simpy=sim,
                               simpy_same_n_Wq_p5_p95=[float(np.percentile(small, 5)),
                                                       float(np.percentile(small, 95))]))
OUT["baseline_validation"] = validation

# =========================================================================================
# 3. Kịch bản A: tăng tải (độ nhạy quanh bão hòa)
# =========================================================================================
lam_max = 1 / ES
rhos = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .95])
sweep = []
for rho in rhos:
    lam = rho * lam_max
    sim = qm.sim_queue(lam, emp_sampler, n_jobs=40000, warmup=4000, seed=SEED)
    sweep.append(dict(rho=float(rho), lam=lam, mg1=qm.mg1(lam, ES, ES2), mm1=qm.mm1(lam, 1 / ES),
                      md1=qm.md1(lam, ES), sim=sim))
OUT["scenario_A_load_sweep"] = sweep

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
r_dense = np.linspace(.05, .95, 100)
ax[0].plot(r_dense, [qm.mg1(r * lam_max, ES, ES2)["W"] for r in r_dense], "b-", label="M/G/1 (P-K)")
ax[0].plot(r_dense, [qm.mm1(r * lam_max, 1 / ES)["W"] for r in r_dense], "r--", label="M/M/1")
ax[0].plot(r_dense, [qm.md1(r * lam_max, ES)["W"] for r in r_dense], "g:", label="M/D/1")
ax[0].plot(rhos, [s["sim"]["W"] for s in sweep], "ko", ms=4, label="SimPy (S thực nghiệm)")
for v in validation:
    m = v["measured"]
    ax[0].errorbar(m["rho_busy"], m["W"], fmt="s", color="orange", ms=7, mec="k")
ax[0].plot([], [], "s", color="orange", mec="k", label="Đo trên Orchest thật")
ax[0].set(title="Thời gian lưu W theo mức tận dụng ρ", xlabel="ρ = λ·E[S]", ylabel="W (s)", ylim=(0, None))
ax[0].set_yscale("log")
ax[0].legend()
ax[1].plot(r_dense, [qm.mg1(r * lam_max, ES, ES2)["Lq"] for r in r_dense], "b-", label="Lq M/G/1")
ax[1].plot(rhos, [s["sim"]["Lq"] for s in sweep], "ko", ms=4, label="Lq SimPy")
for v in validation:
    ax[1].plot(v["measured"]["rho_busy"], v["measured"]["Lq_little"], "s", color="orange", mec="k")
ax[1].set(title="Số yêu cầu trung bình trong hàng Lq", xlabel="ρ", ylabel="Lq", ylim=(0, 12))
ax[1].legend()
save("fig2_load_sweep_validation.png")

# =========================================================================================
# 4. Kịch bản B: nhân bản pipeline (c cụm Orchest song song) - M/G/c
# =========================================================================================
lams_B = np.array([.5, .8, 1.2, 1.6, 2.0, 2.4]) * lam_max
scen_B = []
for c in (1, 2, 3):
    for lam in lams_B:
        if lam / (c * lam_max) >= .97:
            continue
        sim = qm.sim_queue(lam, emp_sampler, c=c, n_jobs=30000, warmup=3000, seed=SEED)
        scen_B.append(dict(c=c, lam=float(lam), rho=float(lam / (c * lam_max)),
                           allen_cunneen=qm.mgc_allen_cunneen(lam, ES, scvS, c), mmc=qm.mmc(lam, 1 / ES, c), sim=sim))
OUT["scenario_B_replicas"] = scen_B

# =========================================================================================
# 5. Kịch bản C: mạng hàng cấp token - pipelining nhiều phiên (cải tiến kiến trúc)
# =========================================================================================
by_req = {k: g.sort_values("step") for k, g in steps.groupby("req_id")}
specs = []
for k, g in by_req.items():
    s0 = (g.stage0_compute_ms + g.step_ms - g.stage0_compute_ms - g.stage1_wall_ms).clip(lower=0) / 1000
    specs.append(dict(s0=s0.tolist(),  # GPU stage + công việc host (argmax, chuẩn bị bước sau)
                      link=(g.stage1_transfer_ms / 1000).tolist(),
                      s1=(g.stage1_compute_ms / 1000).tolist()))


def job_sampler(rng):
    return specs[rng.randrange(len(specs))]


work0 = float(np.mean([sum(s["s0"]) for s in specs]))
work1 = float(np.mean([sum(s["s1"]) for s in specs]))
link = float(np.mean([sum(s["link"]) for s in specs]))
OUT["token_network_params"] = dict(work_stage0_s=work0, work_stage1_s=work1, link_delay_s=link,
                                   ES_sum=work0 + work1 + link,
                                   lam_max_serial=1 / (work0 + work1 + link),
                                   lam_max_pipelined=1 / max(work0, work1),
                                   bottleneck="stage1_cpu" if work1 > work0 else "stage0_gpu")
lam_C = np.array([.3, .5, .7, .85, .95, 1.2, 1.5, 1.8]) * (1 / (work0 + work1 + link))
scen_C = []
for lam in lam_C:
    row = dict(lam=float(lam))
    for mode, kw in (("serial", dict(pipelined=False)), ("pipelined_K8", dict(pipelined=True, max_sessions=8)),
                     ("pipelined_inf", dict(pipelined=True))):
        lam_lim = OUT["token_network_params"]["lam_max_serial" if mode == "serial" else "lam_max_pipelined"]
        if lam / lam_lim >= .96:
            row[mode] = None
            continue
        row[mode] = qm.sim_token_network(lam, job_sampler, n_jobs=6000, warmup=600, seed=SEED, **kw)
    # Xấp xỉ giải tích: mạng Jackson/BCMP với nút FCFS ρ_k = λ·E[công việc tại nút k]
    r0, r1 = lam * work0, lam * work1
    row["jackson_approx_W"] = (work0 / (1 - r0) + work1 / (1 - r1) + link) if max(r0, r1) < 1 else None
    scen_C.append(row)
OUT["scenario_C_pipelining"] = scen_C

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for mode, sty, lab in (("serial", "o-", "Hiện tại: 1 phiên/lần (M/G/1)"),
                       ("pipelined_K8", "s-", "Pipelining, ≤8 phiên (KV cache)"),
                       ("pipelined_inf", "^--", "Pipelining, không giới hạn")):
    pts = [(r["lam"], r[mode]["W"]) for r in scen_C if r[mode]]
    ax[0].plot(*zip(*pts), sty, label=lab, ms=4)
pts = [(r["lam"], r["jackson_approx_W"]) for r in scen_C if r["jackson_approx_W"]]
ax[0].plot(*zip(*pts), "k:", label="Xấp xỉ Jackson (giải tích)")
ax[0].axvline(OUT["token_network_params"]["lam_max_serial"], color="r", lw=.8, ls="--")
ax[0].axvline(OUT["token_network_params"]["lam_max_pipelined"], color="g", lw=.8, ls="--")
ax[0].set(title="W theo λ: phục vụ tuần tự vs pipelining", xlabel="λ (yêu cầu/s)", ylabel="W (s)")
ax[0].set_yscale("log")
ax[0].legend(fontsize=7)
for mode, sty in (("pipelined_K8", "s-"),):
    pts0 = [(r["lam"], r[mode]["rho0"]) for r in scen_C if r[mode]]
    pts1 = [(r["lam"], r[mode]["rho1"]) for r in scen_C if r[mode]]
    ax[1].plot(*zip(*pts0), "g" + sty, label="ρ stage0 (GPU host)")
    ax[1].plot(*zip(*pts1), "r" + sty, label="ρ stage1 (CPU worker)")
ax[1].set(title="Mức tận dụng từng stage (pipelining ≤8 phiên)", xlabel="λ (yêu cầu/s)", ylabel="ρ_k", ylim=(0, 1))
ax[1].legend()
save("fig3_pipelining_network.png")

# =========================================================================================
# 6. Kịch bản D: cân bằng lại phân hoạch layer (dời layer khỏi stage nghẽn)
# =========================================================================================
L0, L1 = 16, 8   # phân hoạch đã đo
per_layer0 = stage["decode"]["stage0_compute_ms"]["mean_ms"] / L0
per_layer1 = stage["decode"]["stage1_compute_ms"]["mean_ms"] / L1
pf_layer0 = stage["prefill"]["stage0_compute_ms"]["mean_ms"] / L0
pf_layer1 = stage["prefill"]["stage1_compute_ms"]["mean_ms"] / L1
fixed0 = stage["decode"]["host_other_ms"]["mean_ms"]
xfer_dec = stage["decode"]["stage1_transfer_ms"]["mean_ms"]
xfer_pre = stage["prefill"]["stage1_transfer_ms"]["mean_ms"]
ntok = OUT["parameters"]["gen_tokens"]["mean"]
split_rows = []
for split in range(8, 25):
    l0, l1 = split, 24 - split
    d0 = l0 * per_layer0 + fixed0
    d1 = l1 * per_layer1
    xd = xfer_dec if l1 else 0.0
    xp = xfer_pre if l1 else 0.0
    w0 = (l0 * pf_layer0 + fixed0 + (ntok - 1) * d0) / 1000
    w1 = (l1 * pf_layer1 + (ntok - 1) * d1) / 1000
    lk = (xp + (ntok - 1) * xd) / 1000
    split_rows.append(dict(split=split, layers_gpu=l0, layers_cpu=l1, ES_serial=w0 + w1 + lk,
                           lam_max_serial=1 / (w0 + w1 + lk), lam_max_pipelined=1 / max(w0, w1),
                           bottleneck="cpu" if w1 > w0 else "gpu"))
OUT["scenario_D_partition"] = dict(per_layer_decode_ms=dict(gpu=per_layer0, cpu=per_layer1),
                                   per_layer_prefill_ms=dict(gpu=pf_layer0, cpu=pf_layer1), rows=split_rows)
fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.plot([r["split"] for r in split_rows], [r["lam_max_serial"] for r in split_rows], "o-", ms=3,
        label="λ_max phục vụ tuần tự = 1/E[S]")
ax.plot([r["split"] for r in split_rows], [r["lam_max_pipelined"] for r in split_rows], "s-", ms=3,
        label="λ_max pipelining = 1/max_k E[công việc_k]")
ax.axvline(16, color="k", ls=":", lw=.8)
ax.text(16.2, ax.get_ylim()[1] * .9, "phân hoạch đã đo", fontsize=7)
ax.set(title="Năng lực xử lý theo điểm cắt layer", xlabel="số layer trên GPU host (phần còn lại ở CPU worker)",
       ylabel="λ_max (yêu cầu/s)")
ax.legend(fontsize=7)
save("fig4_partition_capacity.png")

# =========================================================================================
# 7. Kịch bản E: kiểm soát nạp (sức chứa K) khi quá tải
# =========================================================================================
scen_E = []
for rho in (.8, .95, 1.1):
    lam = rho * lam_max
    for K in (2, 3, 5, 8, 12, None):
        sim = qm.sim_queue(lam, emp_sampler, K=K, n_jobs=40000, warmup=4000, seed=SEED)
        scen_E.append(dict(rho_offered=rho, K=K, sim=sim))
OUT["scenario_E_admission"] = scen_E
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for rho, col in ((.8, "b"), (.95, "orange"), (1.1, "r")):
    pts = [(r["sim"]["Pblock"], r["sim"]["W"], r["K"]) for r in scen_E if r["rho_offered"] == rho and r["K"]]
    ax.plot([p[0] * 100 for p in pts], [p[1] for p in pts], "o-", color=col, label=f"ρ tải đưa vào = {rho}")
    for p in pts:
        ax.annotate(f"K={p[2]}", (p[0] * 100, p[1]), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax.set(title="Đánh đổi: tỉ lệ từ chối vs W (M/G/1/K, SimPy)", xlabel="Tỉ lệ yêu cầu bị từ chối (%)", ylabel="W (s)")
ax.legend(fontsize=7)
save("fig5_admission_control.png")

# =========================================================================================
# 8. Kịch bản F: giới hạn max_new_tokens (cắt đuôi phân phối S)
# =========================================================================================
tok_counts = req.gen_tokens.to_numpy()
scen_F = []
for cap_new in (16, 32, 48, cap):
    S_cap = np.where(tok_counts > cap_new, inter + slope * cap_new, S)
    E1, E2 = S_cap.mean(), (S_cap ** 2).mean()
    lam = 0.7 * lam_max
    scen_F.append(dict(max_new_tokens=int(cap_new), ES=float(E1), scv=float(E2 / E1 ** 2 - 1),
                       frac_truncated=float((tok_counts > cap_new).mean()), at_lambda=lam, mg1=qm.mg1(lam, E1, E2)))
OUT["scenario_F_token_cap"] = scen_F

with open(os.path.join(RES, "analysis_results.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=2, ensure_ascii=False, default=float)
print(json.dumps({k: OUT[k] for k in ("parameters", "token_network_params")}, indent=1, default=float)[:4000])
for v in validation:
    m = v["measured"]
    print(f"λ={m['lambda_set']:.3f} ρ={m['rho_busy']:.2f}  Wq đo={m['Wq']:.2f} PK={v['mg1_PK']['Wq']:.2f} "
          f"SimPy={v['simpy']['Wq']:.2f} MM1={v['mm1']['Wq']:.2f}  W đo={m['W']:.2f} PK={v['mg1_PK']['W']:.2f}")
