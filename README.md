# Bayesian Insurance Pricing Lab

Frequency-severity insurance pricing with a Bayesian credibility layer, built
end to end on real historical portfolio data fetched live at run time.
Zero spend by design: public data only, no cloud account, nothing deployed.

## Data source and retrieval

- Pricing data: OpenML `freMTPL2freq` (dataset 41214) and `freMTPL2sev`
  (dataset 41215), the French motor third-party liability portfolio from
  CASdatasets. This is **historical** data, labelled historical everywhere.
  It is not live UK pricing data, and public UK policy-level pricing data
  does not exist.
- Live context: Environment Agency flood monitoring API (current UK flood
  warnings), fetched live as context only. French pricing rows are never
  joined to UK flood geography.
- Every run records its retrieval timestamp in `outputs/summary.json`.
  Retrieval time is not observation time; the portfolio period is not stated
  in OpenML.
- No synthetic project data and no fallback data. Tiny test fixtures are
  labelled test-only and never presented as project data.

## Verified live run - 2026-12-19T23:31:25Z

- 678,011 usable policies (542,489 train, 135,522 test, deterministic
  hash split), 358,495.4 exposure years, 36,056 claims capped at 4 per
  policy (9 cap hits), 2 policies dropped for bad exposure.
- 26,639 claims with amounts; 195 severity rows have no matching policy and
  are counted, not silently dropped. Mean claim amount 2,265.51, median
  1,172.00 - heavy tailed, so severity is capped at the 99.5th percentile
  (34,376.96, 133 claims above cap) for the Gamma fit.
- Live UK flood warnings at retrieval: 48.
- Frequency Poisson GLM (log link, exposure offset, IRLS implemented from
  scratch): test deviance improvement 3.64 percent over intercept only,
  observed test rate 0.09942 vs predicted 0.10079.
- Severity Gamma GLM: test deviance improvement 0.52 percent. Severity is
  intrinsically hard to predict from rating factors; reported as found.
- Pure premium (frequency x severity): Gini 0.3718, top decile lift 4.225,
  mean predicted 170.65 vs mean actual 163.83 per exposure year.
- Bayesian region credibility: Poisson-Gamma empirical Bayes prior
  alpha 56.429, beta 561.06, prior mean rate 0.10058. Small regions shrink
  toward the prior (shrinkage weight up to about 0.32); large regions barely
  move. Prior strength sensitivity: halving or doubling prior strength shifts
  any region posterior mean by at most about 4-6 percent relative.
- Bayesian frequency relativities use a Laplace posterior under a Normal
  prior: bonus-malus relativity 3.055 per 50 points (95 percent credible
  interval 2.947 to 3.167), young-driver spline 3.797 (3.231 to 4.463).

## Method

- Poisson frequency GLM and Gamma severity GLM, both log link, fitted by
  IRLS implemented directly (no statsmodels), with rating factors for vehicle
  power and age, driver age (linear, quadratic, young-driver spline),
  bonus-malus, log density, area, fuel, brand and region.
- Pure premium ranking evaluated with exposure-weighted Gini, decile lift
  and calibration deciles on a held-out test split.
- Bayesian layer: empirical Bayes Poisson-Gamma partial pooling of region
  claim rates with 95 percent credible intervals, prior sensitivity and an
  analytic posterior predictive check (no simulated data), plus Laplace
  posterior relativities for the frequency GLM.
- Fairness and calibration audit by driver-age band and area.

## Error handling

- Host allowlist (OpenML and Environment Agency only), bounded retries with
  backoff on transient HTTP failures, immediate loud failure otherwise.
- Named errors with stable codes: `host_not_allowed`, `source_unavailable`,
  `schema_drift`, `invalid_value`, `model_failure`. Exit code 2 on failure.
- Schema validation on every column, finite-value checks, duplicate policy
  detection, exposure range checks, claim cap counting, orphan severity
  counting. A hand-written ARFF parser is used because scipy rejects the
  string attributes in this dataset; field-count mismatches fail loudly.

## Error analysis

- Frequency Pearson dispersion is well above 1: real overdispersion and
  unobserved heterogeneity beyond Poisson. The credibility layer models part
  of it; a negative binomial frequency model is the natural next step.
- Driver-age calibration is the weakest slice. A linear age term underpriced
  18-25 drivers by 2.8x actual over predicted in the first live run, so a
  young-driver spline and quadratic term were added. The slice still runs
  hot because actual loss is uncapped while predicted severity is capped,
  and a few large young-driver claims dominate the slice mean.
- Severity deviance improvement is small (0.52 percent): claim size is only
  weakly explained by these rating factors. Frequency carries the pricing
  signal, which matches actuarial practice.
- Historical French portfolio: bonus-malus, region and rating structure do
  not transfer directly to UK pricing.

## Limitations

- Historical data fetched live at run time; not a live UK pricing model.
- No premium, price, conversion or demand data, so no price optimisation.
- Bayesian layer is empirical Bayes plus Laplace approximation, not full
  MCMC. Priors and sensitivity are stated plainly.
- No Radar, Emblem or UK insurer pricing experience is claimed.

## Run

```bash
pip install -r requirements.txt
python pricing_lab.py --output-dir outputs
python -m pytest tests -q
```

Outputs: `outputs/summary.json`, `outputs/report.md`, `outputs/deciles.csv`,
`outputs/region_posteriors.csv`.

## Licence

MIT. Dataset via OpenML (CC0 as listed there; CASdatasets origin noted).
