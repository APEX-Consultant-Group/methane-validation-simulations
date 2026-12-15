"""Stress tests for the methane simulation (Sim 2 in simulations.py).
Baseline matches the original: 2,000 sites, lognormal(0, 1.6) mean rates, intermittent emission
(on with prob f_on, rate = mean/f_on * Exp(1)), logistic POD in log rate with slope k=1.2.
Each test changes one thing and reports estimate / true total (median and 5th-95th pct).
"""
import json, os, numpy as np
rng = np.random.default_rng(20261214)
N = 2000

def pod(q, q50, k=1.2):
    return 1 / (1 + np.exp(-k * (np.log(q) - np.log(q50))))

def make_basin(sigma=1.6):
    return rng.lognormal(0.0, sigma, N)

def run(mean_rate, n_surveys=1, reps=600, f_on=0.5,
        q50_true=10.0, k_true=1.2,        # real detection curve
        q50_assumed=None, k_assumed=None,  # curve the analyst uses to weight
        quant_sd=0.0,                      # lognormal sd of rate measurement error (mean-one)
        cond_sd=0.0,                       # survey-day condition shift in log q50 (wind etc.)
        floor=0.02):
    q50_assumed = q50_true if q50_assumed is None else q50_assumed
    k_assumed = k_true if k_assumed is None else k_assumed
    T = mean_rate.sum()
    d_out, a_out, cover = [], [], 0
    for _ in range(reps):
        td = ta = var = 0.0
        for _ in range(n_surveys):
            on = rng.random(N) < f_on
            snap = np.where(on, mean_rate / f_on * rng.exponential(1.0, N), 0.0)
            q50_day = q50_true * np.exp(rng.normal(0, cond_sd)) if cond_sd else q50_true
            p_real = pod(np.maximum(snap, 1e-6), q50_day, k_true)
            det = (rng.random(N) < p_real) & (snap > 0)
            meas = snap * np.exp(rng.normal(-quant_sd**2 / 2, quant_sd, N)) if quant_sd else snap
            p_used = np.maximum(pod(np.maximum(meas, 1e-6), q50_assumed, k_assumed), floor)
            x = np.where(det, meas, 0.0)
            td += x.sum()
            ta += (x / p_used).sum()
            var += np.sum(np.where(det, (1 - p_used) / p_used**2 * meas**2, 0.0))  # HT detection-only variance
        est = ta / n_surveys
        se = np.sqrt(var) / n_surveys
        cover += abs(est - T) <= 1.96 * se
        d_out.append(td / n_surveys / T); a_out.append(est / T)
    s = lambda v: [round(float(np.median(v)), 3), round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]
    return {"detect_only": s(d_out), "weighted": s(a_out), "ci95_coverage_detection_only_var": round(cover / reps, 3)}

res = {}
base = make_basin()
res["top5_share"] = round(float(np.sort(base)[-N // 20:].sum() / base.sum()), 3)
res["baseline_1"] = run(base, 1)
res["baseline_4"] = run(base, 4)
# 1. wrong detection curve (analyst's q50)
res["q50_assumed"] = {str(q): run(base, 1, q50_assumed=q) for q in [5, 7, 14, 20]}
# 2. wrong slope
res["k_assumed"] = {str(k): run(base, 1, k_assumed=k) for k in [0.8, 1.0, 1.5, 2.0]}
# 3. survey-day conditions shift the real curve, analyst uses the average curve
res["cond_sd"] = {str(c): run(base, 1, cond_sd=c) for c in [0.25, 0.5, 1.0]}
# 4. measurement error on detected rates
res["quant_sd"] = {str(q): run(base, 1, quant_sd=q) for q in [0.3, 0.6, 1.0]}
# 5. weighting floor
res["floor"] = {str(f): run(base, 1, floor=f) for f in [0.001, 0.02, 0.05, 0.1]}
# 6. how often sites emit
res["f_on"] = {str(f): run(base, 1, f_on=f) for f in [0.1, 0.25, 0.9]}
# 7. heavier / lighter tail (new basin each)
tails = {}
for sg in [1.2, 2.0, 2.5]:
    b = make_basin(sg)
    r = run(b, 1); r["top5_share"] = round(float(np.sort(b)[-N // 20:].sum() / b.sum()), 3)
    tails[str(sg)] = r
res["sigma"] = tails
# 8. basin-to-basin: new basins, one rep each survey count
for ns in [1, 4]:
    w = [run(make_basin(), ns, reps=1)["weighted"][0] for _ in range(300)]
    res[f"new_basin_each_rep_{ns}"] = [round(float(np.median(w)), 3), round(float(np.percentile(w, 5)), 3), round(float(np.percentile(w, 95)), 3)]
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stress_results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
