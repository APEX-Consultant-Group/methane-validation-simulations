# Detection Limits and Sample Size: Simulation Studies for Methane Measurement and Model Validation

**Two simulation studies from APEX Consultant Group**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25217958.svg)](https://doi.org/10.5281/zenodo.25217958)

Two questions sit under any number someone has to stand behind:

1. **Methane.** Colorado requires oil and gas operators to base greenhouse gas reporting on direct measurement, and operator-specific programs must be verified by a certified third-party auditor (Regulation 7, Part B, Section VIII). If an aerial survey can't see small leaks, do the survey results add up to the true total?
2. **Validation.** How big does a test of a forecast or AI model need to be, and what happens to the confidence interval when the test cases cluster (for example, wells run by the same operator)?

Both are answered by simulation, where the true answer is known and each method can be checked against it. All settings are illustrative, not calibrated to any operator or survey vendor.

## Key findings

### Methane surveys

Simulated basin: 2,000 sites, with emissions heavy-tailed so the top 5% of sites produce half of all emissions. Sites leak intermittently. Each aerial survey detects a leak with a probability that rises with its size.

| Question | Result |
|---|---|
| If you simply add up what a survey detects, how much is missed? | With a survey that detects half of leaks at 10 kg/h: **26%** missed (median). With a more sensitive survey (half at 2 kg/h): about 10%. |
| Do more surveys fix it? | **No.** From 1 to 12 surveys a year, the miss stays at about 25%. More surveys narrow the spread, not the bias. |
| Does weighting each detection by its chance of being detected fix it? | **Yes, if the detection curve is known.** Median recovery 99–100% at every survey frequency. |
| How uncertain is one year's weighted estimate? | One survey a year: 81% to 124% of the truth (5th–95th percentile). Four a year: 90% to 110%. |
| Is there an uncertainty range an auditor can check? | Yes. The 95% range computed by the code contained the true total 91–94% of the time across all 8 settings. |
| What if the detection curve used for weighting is wrong? | True 50% point is 10 kg/h. Assume 5: recovers **86%**. Assume 14: **111%**. Assume 20: **130%**. A curve assumed too steep (2.0 vs 1.2) gives **112%**. |
| Is 26% a fluke of the random draw? | Re-drawing the 2,000 sites 300 times with the same settings: **25% to 33% missed**, typical 29%. The published draw is on the low end; "a quarter to a third" is the fair summary. |

**Take-home:** counting only what instruments detect builds in an undercount that more surveys won't remove. Weighting by probability of detection removes it, but only as well as the detection curve is known. That curve should be validated (for example, with controlled releases) under the conditions flown.

### Validation sample size

| Question | Result |
|---|---|
| How precise is a measured 80% hit rate? | ±15 points at 25 cases, **±11 at 50**, ±8 at 100, **±5.5 at 200**, ±3 at 800 (95% Wilson interval). |
| A vendor claims 85% accuracy; the truth is 78%. How often does a test catch it? | **30%** with 50 cases, 54% with 100, **83% with 200**. |
| What if cases cluster by operator (15 operators × 20 wells)? | A standard interval covered the truth **77%** of the time instead of 95%. A cluster-adjusted interval covered **94%**. |
| What if a few operators own most of the wells? | With 15 uneven operators (worth about 7 equal ones), coverage was 57% standard, 81% cluster-adjusted, **89%** resampling whole operators. With 60 operators: 70%, 85%, **92%**. |

**Take-home:** size the test before running it, and treat the operator, not the well, as the unit of evidence. When a few operators dominate, no standard method fully recovers 95% coverage; report the effective number of operators alongside the interval.

## Figures

| | |
|---|---|
| ![Methane: count-only vs weighted](output/sim2_methane.png) | ![Methane: wrong detection curve](output/sim2b_wrong_curve.png) |
| ![Validation sample size](output/sim1_sample_size.png) | |

## Methods at a glance

- **Basin:** 2,000 sites; long-run emission rates lognormal (μ = 0, σ = 1.6, kg/h). Each survey, a site is emitting with probability 0.5, at a rate of (mean ÷ 0.5) × Exponential(1), so each site's average equals its long-run rate.
- **Detection:** probability of detection is logistic in log rate, with slope 1.2 and a 50% point of 2 or 10 kg/h.
- **Estimators:** count-only (sum of detected rates) and inverse-probability-of-detection weighting (Horvitz–Thompson), with detection probability floored at 0.02. 800 simulated years per setting.
- **Uncertainty range:** sites are independent, so the variance of the total is the sum of site variances. With one survey, each site's squared weighted value is a conservative stand-in; with two or more, each site's spread across surveys is used.
- **Validation:** Wilson intervals (4,000 replications); exact one-sided binomial test at α = 0.05; operator hit rates drawn on the logit scale (SD 0.8); cluster-robust standard errors with t critical values; operator bootstrap (399 resamples) for uneven sizes.
- **Seeds:** fixed. Sims 1d, 2b and 2c each use their own random stream, so adding them did not change any earlier result.

## Limits and sensitivity

Extra stress tests are in `stress_tests/`. They use their own simulated basin, so their numbers differ slightly from the main results.

- **Detection curve.** The biggest risk, shown in Sim 2b above. Day-to-day changes in wind and conditions that shift the curve leave the weighted estimate right on average but widen one survey's range (to about 67%–137% when the 50% point varies by a factor of about 1.6).
- **Measurement error in rates.** Unbiased error in aerial rate estimates widens the range but does not bias the result. *Biased* quantification passes straight through: if rates read 20% high, the estimate reads 20% high. Weighting does not fix measurement bias.
- **Rare, episodic emitters.** If sites emit only 10% of the time, one survey's weighted range widens to about 65%–147%.
- **Heavier tails.** If the top 5% of sites produce two-thirds of emissions, one survey's weighted range is about 67%–155%. Count-only looks better here because the biggest leaks are easy to see.
- **Floor.** Flooring detection probability at 0.02 pulls the weighted estimate down by 1–3%.
- **Not modeled.** Real basins differ from each other in emission distributions, equipment and conditions. Spatial or temporal correlation between sites, survey coverage gaps, and the requirements of any specific verification protocol are outside this simulation.

## Repository layout

```
simulations.py        all simulations; writes everything to output/
requirements.txt      Python packages needed
output/
  sim_results.json    every number reported above
  sim1_sample_size.png
  sim2_methane.png
  sim2b_wrong_curve.png
stress_tests/         extra sensitivity checks and their results
```

## How to run

Requires Python 3.10+ with `numpy`, `scipy` and `matplotlib`.

```bash
pip install -r requirements.txt
python simulations.py
```

It runs in about 30 seconds. Seeds are fixed, so a run reproduces `output/sim_results.json` exactly. It also runs as notebook cells (tested in Databricks), in file order.

## Citation

Barnett, J. (2026). *Detection limits and sample size: Simulation studies for methane measurement and model validation*. APEX Consultant Group. Zenodo. https://doi.org/10.5281/zenodo.25217958

## AI use

I used Claude (Anthropic) as a thought partner. The research questions and design decisions are mine. Claude wrote the Python code and the stress tests, which I ran and checked step by step; the code reproduces every number in this README.

## License

Code: MIT. README, figures and written content: CC BY-NC 4.0.

© 2026 Nobilis Rogue Inc., doing business as APEX Consultant Group.
