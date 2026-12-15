"""Stress tests for Sim 1 (validation sample size) in simulations.py."""
import json, os, numpy as np
from scipy.stats import binom, t as tdist
rng = np.random.default_rng(20261216)
res = {}
# 1a: does the Wilson interval actually cover 95% at p=0.8?
def wilson(k, n, z=1.96):
    ph = k / n; d = 1 + z**2 / n
    c = (ph + z**2 / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h
cov = {}
for n in [25, 50, 100, 200, 400, 800]:
    k = np.arange(n + 1); lo, hi = wilson(k, n)
    cov[n] = round(float(binom.pmf(k, n, 0.8)[(lo <= 0.8) & (0.8 <= hi)].sum()), 3)
res["1a_wilson_exact_coverage"] = cov
# 1b: actual type I error of the exact test (discreteness), and power at other truths
sizes, pw = {}, {}
for n in [25, 50, 100, 200, 400]:
    k = int(binom.ppf(0.05, n, 0.85))
    while k >= 0 and binom.cdf(k, n, 0.85) > 0.05: k -= 1
    sizes[n] = round(float(binom.cdf(k, n, 0.85)), 4)
    pw[n] = {str(tr): round(float(binom.cdf(k, n, tr)), 3) for tr in [0.80, 0.78, 0.75]}
res["1b_actual_alpha"] = sizes; res["1b_power_by_truth"] = pw
# 1c: clustering sensitivity
def clus(n_ops=15, total=300, sd_op=0.8, unequal=False, reps=2000, mu=np.log(4)):
    big = rng.normal(mu, sd_op, 400000); p_pop = float(np.mean(1 / (1 + np.exp(-big))))
    cn = cc = 0
    for _ in range(reps):
        if unequal:
            w = rng.pareto(1.2, n_ops) + 1; m = np.maximum(1, np.round(w / w.sum() * total)).astype(int)
        else:
            m = np.full(n_ops, total // n_ops)
        p = 1 / (1 + np.exp(-rng.normal(mu, sd_op, n_ops)))
        y = rng.binomial(m, p); n = m.sum(); ph = y.sum() / n
        se_n = np.sqrt(ph * (1 - ph) / n)
        # cluster-robust (ratio estimator) SE, works for unequal sizes
        r = y - ph * m
        se_c = np.sqrt(n_ops / (n_ops - 1) * np.sum(r**2)) / n
        tq = tdist.ppf(0.975, n_ops - 1)
        # target: well-weighted truth for this sample's operators' population -> use p_pop (operator-avg) for equal,
        # and for unequal use expected well-weighted rate = p_pop as well (sizes independent of p)
        cn += abs(ph - p_pop) <= 1.96 * se_n; cc += abs(ph - p_pop) <= tq * se_c
    return {"naive": round(cn / reps, 3), "cluster": round(cc / reps, 3)}
res["1c_baseline"] = clus()
res["1c_sd_op"] = {str(s): clus(sd_op=s) for s in [0.2, 0.5, 1.2]}
res["1c_n_ops_total300"] = {str(k): clus(n_ops=k) for k in [5, 10, 30, 60]}
res["1c_unequal_sizes_15ops"] = clus(unequal=True)
res["1c_unequal_sizes_60ops"] = clus(n_ops=60, unequal=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stress_samplesize_results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
