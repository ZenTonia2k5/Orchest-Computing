"""
Công thức giải tích và mô hình SimPy dùng cho Bài tập 2.

Ký hiệu: lam = tốc độ đến (yêu cầu/s), S = thời gian phục vụ (s), c = số server.
"""
import math
import random
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import simpy


# ---------------------------------------------------------------------------------------
# Giải tích
# ---------------------------------------------------------------------------------------

def mm1(lam: float, mu: float) -> Dict[str, float]:
    rho = lam / mu
    if rho >= 1:
        return dict(rho=rho, Lq=math.inf, L=math.inf, Wq=math.inf, W=math.inf)
    Lq = rho ** 2 / (1 - rho)
    Wq = Lq / lam
    return dict(rho=rho, Lq=Lq, L=Lq + rho, Wq=Wq, W=Wq + 1 / mu)


def mg1(lam: float, ES: float, ES2: float) -> Dict[str, float]:
    """Pollaczek-Khinchine: Wq = lam*E[S^2] / (2(1-rho))."""
    rho = lam * ES
    if rho >= 1:
        return dict(rho=rho, Lq=math.inf, L=math.inf, Wq=math.inf, W=math.inf)
    Wq = lam * ES2 / (2 * (1 - rho))
    return dict(rho=rho, Lq=lam * Wq, L=lam * (Wq + ES), Wq=Wq, W=Wq + ES)


def md1(lam: float, ES: float) -> Dict[str, float]:
    return mg1(lam, ES, ES ** 2)


def erlang_c(c: int, a: float) -> float:
    """Xác suất phải chờ của M/M/c, a = lam/mu (tải tính bằng Erlang)."""
    rho = a / c
    if rho >= 1:
        return 1.0
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / (math.factorial(c) * (1 - rho))
    return top / (s + top)


def mmc(lam: float, mu: float, c: int) -> Dict[str, float]:
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return dict(rho=rho, Pwait=1.0, Lq=math.inf, L=math.inf, Wq=math.inf, W=math.inf)
    pw = erlang_c(c, a)
    Wq = pw / (c * mu - lam)
    return dict(rho=rho, Pwait=pw, Lq=lam * Wq, L=lam * (Wq + 1 / mu), Wq=Wq, W=Wq + 1 / mu)


def mgc_allen_cunneen(lam: float, ES: float, scv_s: float, c: int, scv_a: float = 1.0) -> Dict[str, float]:
    """Xấp xỉ Allen-Cunneen cho G/G/c: Wq ≈ Wq(M/M/c) * (Ca^2 + Cs^2)/2."""
    base = mmc(lam, 1 / ES, c)
    if math.isinf(base["Wq"]):
        return base
    Wq = base["Wq"] * (scv_a + scv_s) / 2
    return dict(rho=base["rho"], Pwait=base["Pwait"], Lq=lam * Wq, L=lam * (Wq + ES), Wq=Wq, W=Wq + ES)


def mm1k(lam: float, mu: float, K: int) -> Dict[str, float]:
    rho = lam / mu
    if abs(rho - 1) < 1e-12:
        p = [1 / (K + 1)] * (K + 1)
    else:
        p0 = (1 - rho) / (1 - rho ** (K + 1))
        p = [p0 * rho ** n for n in range(K + 1)]
    L = sum(n * pn for n, pn in enumerate(p))
    lam_eff = lam * (1 - p[K])
    W = L / lam_eff
    Lq = L - (1 - p[0])
    return dict(rho=rho, Pblock=p[K], L=L, Lq=Lq, W=W, Wq=Lq / lam_eff, lam_eff=lam_eff)


# ---------------------------------------------------------------------------------------
# SimPy: hàng đơn G/G/c(/K) cấp yêu cầu
# ---------------------------------------------------------------------------------------

def sim_queue(lam: float, service_sampler: Callable[[random.Random], float], c: int = 1,
              K: Optional[int] = None, n_jobs: int = 20000, warmup: int = 2000, seed: int = 1,
              interarrival_sampler: Optional[Callable[[random.Random], float]] = None) -> Dict[str, float]:
    """Một trạm FCFS với c server, sức chứa hệ thống K (None = vô hạn).
    Trả về Wq, W, Lq, L (trung bình theo thời gian), rho, xác suất bị từ chối."""
    rng = random.Random(seed)
    env = simpy.Environment()
    server = simpy.Resource(env, capacity=c)
    stats = dict(wq=[], w=[], blocked=0, arrived=0)
    area = dict(t=0.0, n=0, nq=0, aL=0.0, aLq=0.0, busy=0.0, t0=None)
    state = dict(in_sys=0)

    def account():
        now = env.now
        if area["t0"] is not None:
            dt = now - area["t"]
            area["aL"] += dt * state["in_sys"]
            area["aLq"] += dt * max(0, state["in_sys"] - c)
            area["busy"] += dt * min(state["in_sys"], c)
        area["t"] = now

    def job(idx):
        t_arr = env.now
        with server.request() as req:
            yield req
            t_start = env.now
            yield env.timeout(service_sampler(rng))
        account()
        state["in_sys"] -= 1
        if idx >= warmup:
            stats["wq"].append(t_start - t_arr)
            stats["w"].append(env.now - t_arr)

    def source():
        for i in range(n_jobs):
            ia = interarrival_sampler(rng) if interarrival_sampler else rng.expovariate(lam)
            yield env.timeout(ia)
            if i == warmup:
                account()
                area["t0"] = env.now
                area["aL"] = area["aLq"] = area["busy"] = 0.0
            if i >= warmup:
                stats["arrived"] += 1
            if K is not None and state["in_sys"] >= K:
                if i >= warmup:
                    stats["blocked"] += 1
                continue
            account()
            state["in_sys"] += 1
            env.process(job(i))

    env.process(source())
    env.run()
    account()
    T = env.now - area["t0"]
    wq, w = np.array(stats["wq"]), np.array(stats["w"])
    return dict(rho=area["busy"] / (T * c), Wq=wq.mean(), W=w.mean(), Lq=area["aLq"] / T, L=area["aL"] / T,
                W_p95=float(np.percentile(w, 95)), Pblock=stats["blocked"] / max(stats["arrived"], 1),
                n=len(w))


# ---------------------------------------------------------------------------------------
# SimPy: mạng hàng cấp token (pipeline Orchest có vòng phản hồi autoregressive)
# ---------------------------------------------------------------------------------------

def sim_token_network(lam: float, job_sampler: Callable[[random.Random], dict], n_jobs: int = 4000,
                      warmup: int = 400, seed: int = 1, pipelined: bool = True,
                      max_sessions: Optional[int] = None) -> Dict[str, float]:
    """
    Mạng 3 nút nối tiếp có phản hồi:
        [Admission queue] -> GPU stage0 (1 server, FCFS) -> Link (delay, ∞ server) ->
        CPU stage1 (1 server, FCFS) -> (còn token? quay lại stage0 : rời hệ thống)
    Mỗi job (yêu cầu) mang danh sách thời gian theo từng lượt: job["s0"][k], job["link"][k], job["s1"][k]
    với k = 0 là prefill, k >= 1 là decode.

    pipelined=False : đúng hành vi hiện tại của Orchest - generator phục vụ từng yêu cầu một
                      (một "token" của hệ thống, tương đương 1 server cấp yêu cầu).
    pipelined=True  : cho phép nhiều phiên cùng lúc (tối đa max_sessions, ví dụ = dung lượng KV cache),
                      các phiên xen kẽ nhau ở các stage -> stage0 và stage1 làm việc song song.
    """
    rng = random.Random(seed)
    env = simpy.Environment()
    st0 = simpy.Resource(env, capacity=1)
    st1 = simpy.Resource(env, capacity=1)
    cap = 1 if not pipelined else (max_sessions or 10 ** 9)
    admission = simpy.Resource(env, capacity=cap)
    out = dict(w=[], wq=[], busy0=0.0, busy1=0.0)
    mark = dict(t0=None)

    def job(idx, spec):
        t_arr = env.now
        with admission.request() as adm:
            yield adm
            t_adm = env.now
            for k in range(len(spec["s0"])):
                with st0.request() as r:
                    yield r
                    yield env.timeout(spec["s0"][k])
                    if mark["t0"] is not None:
                        out["busy0"] += spec["s0"][k]
                yield env.timeout(spec["link"][k])
                with st1.request() as r:
                    yield r
                    yield env.timeout(spec["s1"][k])
                    if mark["t0"] is not None:
                        out["busy1"] += spec["s1"][k]
        if idx >= warmup:
            out["w"].append(env.now - t_arr)
            out["wq"].append(t_adm - t_arr)

    def source():
        for i in range(n_jobs):
            yield env.timeout(rng.expovariate(lam))
            if i == warmup:
                mark["t0"] = env.now
            env.process(job(i, job_sampler(rng)))

    env.process(source())
    env.run()
    T = env.now - mark["t0"]
    w = np.array(out["w"])
    return dict(W=w.mean(), W_p95=float(np.percentile(w, 95)), Wq_admission=float(np.mean(out["wq"])),
                rho0=out["busy0"] / T, rho1=out["busy1"] / T, L=lam * w.mean(), n=len(w))
