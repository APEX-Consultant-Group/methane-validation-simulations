"""Simulations for APEX Consultant Group's validation and methane measurement studies.

Sim 1a: How precise is a measured hit rate at different validation sample sizes?
Sim 1b: How likely is a validation test to catch an overstated accuracy claim?
Sim 1c: What happens to a standard interval when wells cluster by operator?
Sim 1d: Same, when a few operators own most of the wells.
Sim 2:  How detection limits and survey frequency bias a measurement-informed methane estimate,
        and how weighting by probability of detection (with a 95% range) corrects it.
Sim 2b: What if the detection curve used for weighting is wrong?
Sim 2c: How much do the methane headline numbers depend on the random draw of sites?

All parameters are illustrative, not calibrated to any operator or survey vendor.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator

rng = np.random.default_rng(20261210)
import os
try:
    HERE = os.path.dirname(os.path.abspath(__file__))   # running as a script
except NameError:
    HERE = os.getcwd()                                  # running inside a notebook (Databricks, Jupyter)
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
res = {}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#6b7280"

# ---------------- Sim 1a: CI width vs sample size (independent wells) ----------------
p_true = 0.80          # true share of forecasts within +/-20% of actual
ns = [25, 50, 100, 200, 400, 800]
R = 4000
half_widths = []
for n in ns:
    hits = rng.binomial(n, p_true, R) / n
    # Wilson interval half-width, averaged
    z = 1.96
    denom = 1 + z**2 / n
    hw = z * np.sqrt(hits * (1 - hits) / n + z**2 / (4 * n**2)) / denom
    half_widths.append(float(hw.mean()))
res["sim1a"] = {"p_true": p_true, "n": ns, "ci_half_width": half_widths}

# ---------------- Sim 1b: power to catch an overstated claim ----------------
# Vendor claims 85% hit rate; truth is 78%. One-sided exact binomial test at alpha=0.05.
from scipy.stats import binom
claim, truth = 0.85, 0.78
power = []
for n in ns:
    crit = binom.ppf(0.05, n, claim)  # reject if hits <= crit-1 approx; use exact
    # find largest k with P(X<=k | claim) <= 0.05
    k = int(crit)
    while k >= 0 and binom.cdf(k, n, claim) > 0.05:
        k -= 1
    power.append(float(binom.cdf(k, n, truth)) if k >= 0 else 0.0)
res["sim1b"] = {"claim": claim, "truth": truth, "n": ns, "power": power}

# ---------------- Sim 1c: clustering by operator (design effect) ----------------
# 300 wells from 15 operators (20 each). Operator-level variation in hit rate on logit scale.
def sim_cluster(n_ops=15, per_op=20, mu=np.log(0.8 / 0.2), sd_op=0.8, reps=3000):
    cover_naive, cover_clust, w_naive, w_clust = 0, 0, [], []
    # true population hit rate: average over operator distribution (approx by big draw)
    big = rng.normal(mu, sd_op, 200000)
    p_pop = float(np.mean(1 / (1 + np.exp(-big))))
    for _ in range(reps):
        a = rng.normal(mu, sd_op, n_ops)
        p_op = 1 / (1 + np.exp(-a))
        y = rng.binomial(per_op, p_op)  # hits per operator
        n = n_ops * per_op
        phat = y.sum() / n
        se_naive = np.sqrt(phat * (1 - phat) / n)
        # cluster-robust SE (ratio estimator, equal cluster sizes)
        props = y / per_op
        se_clust = np.std(props, ddof=1) / np.sqrt(n_ops)
        lo, hi = phat - 1.96 * se_naive, phat + 1.96 * se_naive
        cover_naive += lo <= p_pop <= hi
        lo2, hi2 = phat - 2.145 * se_clust, phat + 2.145 * se_clust  # t, df=14
        cover_clust += lo2 <= p_pop <= hi2
        w_naive.append(1.96 * se_naive); w_clust.append(2.145 * se_clust)
    return {"p_pop": p_pop, "coverage_naive": cover_naive / reps, "coverage_cluster": cover_clust / reps,
            "halfwidth_naive": float(np.mean(w_naive)), "halfwidth_cluster": float(np.mean(w_clust))}
res["sim1c"] = sim_cluster()

# ---------------- Sim 1d: clustering when operator sizes are uneven ----------------
# Sim 1c gives every operator 20 wells. In real data a few operators often own most wells.
# Here operator sizes follow a heavy-tailed (Pareto) split of 300 wells. We compare three 95% intervals:
# naive, cluster-adjusted (unequal-size formula), and a bootstrap that resamples whole operators.
# Uses its own random stream so the results above are unchanged.
rng4 = np.random.default_rng(20261213)
from scipy.stats import t as tdist

def sim_cluster_uneven(n_ops, total=300, mu=np.log(0.8 / 0.2), sd_op=0.8, reps=1000, B=399):
    big = rng4.normal(mu, sd_op, 200000)
    p_pop = float(np.mean(1 / (1 + np.exp(-big))))
    hits = {"naive": 0, "cluster": 0, "operator_bootstrap": 0}
    eff_ops = []
    for _ in range(reps):
        w = rng4.pareto(1.2, n_ops) + 1
        m = np.maximum(1, np.round(w / w.sum() * total)).astype(int)   # wells per operator
        p_op = 1 / (1 + np.exp(-rng4.normal(mu, sd_op, n_ops)))
        y = rng4.binomial(m, p_op)
        n = m.sum(); phat = y.sum() / n
        se_naive = np.sqrt(phat * (1 - phat) / n)
        resid = y - phat * m
        se_clust = np.sqrt(n_ops / (n_ops - 1) * np.sum(resid**2)) / n
        tq = tdist.ppf(0.975, n_ops - 1)
        idx = rng4.integers(0, n_ops, (B, n_ops))
        boot = y[idx].sum(axis=1) / m[idx].sum(axis=1)
        lo_b, hi_b = np.percentile(boot, [2.5, 97.5])
        hits["naive"] += abs(phat - p_pop) <= 1.96 * se_naive
        hits["cluster"] += abs(phat - p_pop) <= tq * se_clust
        hits["operator_bootstrap"] += lo_b <= p_pop <= hi_b
        eff_ops.append(n**2 / np.sum(m**2))   # effective number of equal-sized operators
    out = {f"coverage_{k}": v / reps for k, v in hits.items()}
    out["median_effective_operators"] = float(np.median(eff_ops))
    return out

res["sim1d_uneven_operators"] = {"15_operators": sim_cluster_uneven(15), "60_operators": sim_cluster_uneven(60)}

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot(ns, [100 * h for h in half_widths], "o-", color=BLUE)
ax[0].set_xscale("log"); ax[0].set_xticks(ns); ax[0].set_xticklabels(ns); ax[0].xaxis.set_minor_locator(NullLocator())
ax[0].set_xlabel("Wells in the validation sample"); ax[0].set_ylabel("± percentage points (95% CI)")
ax[0].set_title("Precision of a measured 80% hit rate", fontsize=10, loc="left")
ax[1].plot(ns, [100 * p for p in power], "o-", color=ORANGE)
ax[1].axhline(80, color=GREY, ls="--", lw=1); ax[1].text(26, 82, "80% power", color=GREY, fontsize=8)
ax[1].set_xscale("log"); ax[1].set_xticks(ns); ax[1].set_xticklabels(ns); ax[1].xaxis.set_minor_locator(NullLocator())
ax[1].set_ylim(0, 100); ax[1].set_xlabel("Wells in the validation sample"); ax[1].set_ylabel("Chance of catching it (%)")
ax[1].set_title("Catching a claimed 85% that is really 78%", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/sim1_sample_size.png", dpi=200); plt.close(fig)

# ---------------- Sim 2: methane detection limits and survey frequency ----------------
# 2,000 sites. Each site's mean emission rate is heavy-tailed (lognormal); most small, few large.
# Emissions are intermittent: on any snapshot a site emits at rate r*X where X~Exponential(1) w.p. f, else ~0.
n_sites = 2000
mean_rate = rng.lognormal(mean=0.0, sigma=1.6, size=n_sites)  # kg/h, illustrative
true_total = mean_rate.sum()  # long-run average total (kg/h)

def pod(q, q50=5.0, k=1.2):
    """Probability of detection for an aerial survey: logistic in log rate, 50% at q50 kg/h."""
    return 1 / (1 + np.exp(-k * (np.log(q) - np.log(q50))))

def survey(n_surveys, q50, reps=800, f_on=0.5):
    est_detect_only, est_pod_adj, covered = [], [], []
    for _ in range(reps):
        tot_d, tot_a = np.zeros(n_sites), np.zeros(n_sites)
        sq_a = np.zeros(n_sites)  # per-site sum of squared weighted values (for the uncertainty range)
        for _ in range(n_surveys):
            on = rng.random(n_sites) < f_on
            snap = np.where(on, mean_rate / f_on * rng.exponential(1.0, n_sites), 0.0)
            p = pod(np.maximum(snap, 1e-6), q50=q50)
            det = (rng.random(n_sites) < p) & (snap > 0)
            y = np.where(det, snap / np.maximum(p, 0.02), 0.0)  # inverse-POD weighting, floored
            tot_d += np.where(det, snap, 0.0)
            tot_a += y
            sq_a += y**2
        # 95% range for the weighted total. Sites are independent, so the variance of the total is the
        # sum of each site's variance. With one survey, each site's squared weighted value is a
        # conservative stand-in for its variance. With 2+ surveys, use each site's spread across surveys.
        est = tot_a.sum() / n_surveys
        if n_surveys == 1:
            var_total = sq_a.sum()
        else:
            ybar = tot_a / n_surveys
            s2 = (sq_a - n_surveys * ybar**2) / (n_surveys - 1)
            var_total = s2.sum() / n_surveys
        half = 1.96 * np.sqrt(var_total)
        covered.append(abs(est - true_total) <= half)
        est_detect_only.append(tot_d.sum() / n_surveys / true_total)
        est_pod_adj.append(est / true_total)
    return np.array(est_detect_only), np.array(est_pod_adj), float(np.mean(covered))

sim2 = {}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for j, q50 in enumerate([2.0, 10.0]):
    rows = []
    for ns_ in [1, 2, 4, 12]:
        d, a, cov = survey(ns_, q50)
        rows.append({"surveys_per_year": ns_, "pod_adjusted_95range_coverage": cov,
                     "detect_only_median": float(np.median(d)),
                     "detect_only_p05": float(np.percentile(d, 5)), "detect_only_p95": float(np.percentile(d, 95)),
                     "pod_adjusted_median": float(np.median(a)),
                     "pod_adjusted_p05": float(np.percentile(a, 5)), "pod_adjusted_p95": float(np.percentile(a, 95))})
    sim2[f"q50_{q50}"] = rows
    xs = [r["surveys_per_year"] for r in rows]
    for key, col, lab in [("detect_only", GREY, "Count only what was detected"), ("pod_adjusted", BLUE, "Adjust for detection probability")]:
        med = [r[f"{key}_median"] for r in rows]
        lo = [r[f"{key}_median"] - r[f"{key}_p05"] for r in rows]
        hi = [r[f"{key}_p95"] - r[f"{key}_median"] for r in rows]
        ax[j].errorbar(xs, med, yerr=[lo, hi], fmt="o-", color=col, capsize=3, label=lab)
    ax[j].axhline(1.0, color="black", lw=0.8)
    ax[j].set_xscale("log"); ax[j].set_xticks(xs); ax[j].set_xticklabels(xs); ax[j].xaxis.set_minor_locator(NullLocator())
    ax[j].set_xlabel("Surveys per year"); ax[j].set_ylabel("Estimate ÷ true emissions")
    ax[j].set_title(f"Detection 50% at {q50:g} kg/h", fontsize=10, loc="left")
ax[0].legend(fontsize=8, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/sim2_methane.png", dpi=200); plt.close(fig)
res["sim2"] = sim2
res["sim2_share_from_top5pct_sites"] = float(np.sort(mean_rate)[-n_sites // 20:].sum() / true_total)

# ---------------- Sim 2b: what if the detection curve used for weighting is wrong? ----------------
# The real survey detects 50% of leaks at 10 kg/h (slope 1.2). The analyst weights detections using a
# curve that may be off: a different 50% point (q50) or a different steepness (slope).
# Uses its own random stream so the results above are unchanged.
rng2 = np.random.default_rng(20261211)

def survey_wrong_curve(q50_assumed, k_assumed, n_surveys=1, q50_true=10.0, k_true=1.2, reps=800, f_on=0.5):
    est = []
    for _ in range(reps):
        tot = 0.0
        for _ in range(n_surveys):
            on = rng2.random(n_sites) < f_on
            snap = np.where(on, mean_rate / f_on * rng2.exponential(1.0, n_sites), 0.0)
            q = np.maximum(snap, 1e-6)
            det = (rng2.random(n_sites) < pod(q, q50=q50_true, k=k_true)) & (snap > 0)
            p_used = np.maximum(pod(q, q50=q50_assumed, k=k_assumed), 0.02)
            tot += np.where(det, snap / p_used, 0.0).sum()
        est.append(tot / n_surveys / true_total)
    est = np.array(est)
    return {"median": float(np.median(est)), "p05": float(np.percentile(est, 5)), "p95": float(np.percentile(est, 95))}

q50_grid = [5.0, 7.0, 10.0, 14.0, 20.0]
k_grid = [0.8, 1.2, 2.0]
sim2b = {"q50_true": 10.0, "k_true": 1.2, "surveys_per_year": 4,
         "wrong_q50": [dict(q50_assumed=q, **survey_wrong_curve(q, 1.2, n_surveys=4)) for q in q50_grid],
         "wrong_slope": [dict(k_assumed=k, **survey_wrong_curve(10.0, k, n_surveys=4)) for k in k_grid]}
res["sim2b_wrong_curve"] = sim2b

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for j, (key, xkey, xlab, truth) in enumerate([("wrong_q50", "q50_assumed", "Assumed 50% detection point (kg/h)", 10.0),
                                              ("wrong_slope", "k_assumed", "Assumed curve steepness", 1.2)]):
    rows = sim2b[key]
    xs = [r[xkey] for r in rows]; med = [r["median"] for r in rows]
    ax[j].errorbar(xs, med, yerr=[[m - r["p05"] for m, r in zip(med, rows)], [r["p95"] - m for m, r in zip(med, rows)]],
                   fmt="o-", color=BLUE, capsize=3)
    ax[j].axhline(1.0, color="black", lw=0.8)
    ax[j].axvline(truth, color=GREY, ls="--", lw=1); ax[j].text(truth, ax[j].get_ylim()[1], " true", color=GREY, fontsize=8, va="top")
    ax[j].set_xticks(xs); ax[j].set_xlabel(xlab); ax[j].set_ylabel("Estimate ÷ true emissions")
ax[0].set_xscale("log"); ax[0].set_xticks(q50_grid); ax[0].set_xticklabels([f"{q:g}" for q in q50_grid]); ax[0].xaxis.set_minor_locator(NullLocator())
ax[0].set_title("Weighted estimate when the 50% point is wrong", fontsize=10, loc="left")
ax[1].set_title("Weighted estimate when the steepness is wrong", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/sim2b_wrong_curve.png", dpi=200); plt.close(fig)

# ---------------- Sim 2c: how much do the headline numbers depend on the random draw? ----------------
# The 2,000 site emission rates above come from one random draw. Here we re-draw them many times with
# exactly the same settings (same distribution, same survey) to see how much the "about 26% missed"
# figure moves by chance alone. These are NOT different real basins; real basins differ in their
# distributions and conditions, which this simulation does not model.
rng3 = np.random.default_rng(20261212)
n_draws, reps_per_draw = 300, 50
top5_share, missed, weighted = [], [], []
for _ in range(n_draws):
    rates = rng3.lognormal(mean=0.0, sigma=1.6, size=n_sites)
    total = rates.sum()
    top5_share.append(np.sort(rates)[-n_sites // 20:].sum() / total)
    d_list, a_list = [], []
    for _ in range(reps_per_draw):  # one survey per year, 50% detection at 10 kg/h
        on = rng3.random(n_sites) < 0.5
        snap = np.where(on, rates / 0.5 * rng3.exponential(1.0, n_sites), 0.0)
        p = pod(np.maximum(snap, 1e-6), q50=10.0)
        det = (rng3.random(n_sites) < p) & (snap > 0)
        d_list.append(np.where(det, snap, 0.0).sum() / total)
        a_list.append(np.where(det, snap / np.maximum(p, 0.02), 0.0).sum() / total)
    missed.append(1 - np.median(d_list)); weighted.append(np.median(a_list))
pct = lambda v: {"p05": float(np.percentile(v, 5)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
res["sim2c_random_draws"] = {"n_draws": n_draws, "top5_share": pct(top5_share),
                             "detect_only_share_missed": pct(missed), "pod_adjusted_median": pct(weighted)}

json.dump(res, open(f"{OUT}/sim_results.json", "w"), indent=2)
print(json.dumps(res, indent=2))
