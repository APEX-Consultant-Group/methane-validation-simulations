"""Extra checks: (a) how much the headline numbers depend on the one basin drawn;
(b) coverage of a 95% interval using a conservative sum-of-squares variance that also
covers on/off and rate variability, not just detection luck."""
import json, os, numpy as np
rng = np.random.default_rng(20261215)
N = 2000
pod = lambda q, q50, k=1.2: 1 / (1 + np.exp(-k * (np.log(q) - np.log(q50))))
def one(mean_rate, ns, q50=10.0, f_on=0.5, floor=0.02):
    T = mean_rate.sum(); y = np.zeros(N); d = 0.0
    for _ in range(ns):
        on = rng.random(N) < f_on
        snap = np.where(on, mean_rate / f_on * rng.exponential(1.0, N), 0.0)
        p = pod(np.maximum(snap, 1e-6), q50)
        det = (rng.random(N) < p) & (snap > 0)
        d += np.where(det, snap, 0).sum()
        y += np.where(det, snap / np.maximum(p, floor), 0.0)
    y /= ns
    # per-site average over surveys; conservative variance of the total
    v = np.sum(y**2) if ns == 1 else None
    if ns > 1:
        pass
    return d / ns / T, y.sum() / T, v, T
res = {}
# (a) basin-to-basin
top5, miss, wt = [], [], []
for _ in range(500):
    b = rng.lognormal(0, 1.6, N)
    top5.append(np.sort(b)[-100:].sum() / b.sum())
    dd, aa, _, _ = one(b, 12)  # 12 surveys to isolate basin effect
    miss.append(1 - dd); wt.append(aa)
q = lambda v: [round(float(np.percentile(v, p)), 3) for p in (5, 50, 95)]
res["across_basins_top5_share_p5_p50_p95"] = q(top5)
res["across_basins_detect_only_missed_share_12_surveys"] = q(miss)
res["across_basins_weighted_12_surveys"] = q(wt)
# (b) coverage with conservative variance, 1 survey, sigma 1.6 and 2.0
for sg in [1.6, 2.0]:
    b = rng.lognormal(0, sg, N); c = 0; w = []
    for _ in range(1000):
        _, aa, v, T = one(b, 1)
        se = np.sqrt(v) / T
        c += abs(aa - 1) <= 1.96 * se; w.append(1.96 * se)
    res[f"coverage_sumsq_var_sigma{sg}"] = {"coverage": c / 1000, "median_halfwidth": round(float(np.median(w)), 3)}
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stress_extra_results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
