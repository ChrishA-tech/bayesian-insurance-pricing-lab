# Bayesian insurance pricing lab - run report

Retrieved at (UTC): 2026-12-19T23:31:25.047782+00:00

Historical French motor data fetched live from OpenML at run time. Not live UK pricing data. Zero spend, nothing deployed.

- Policies: 678011 (train 542489, test 135522)
- Exposure years: 358495.4
- Claims (capped at 4 per policy): 36056
- Claims with amount: 26639; orphan claims: 195
- Mean claim amount: 2265.51; median: 1172.0
- Live UK flood warnings at retrieval: 48

## Models

- Frequency Poisson GLM test deviance improvement: 3.64 percent
- Severity Gamma GLM test deviance improvement: 0.52 percent
- Pure premium Gini: 0.3718; top decile lift: 4.225
- Mean predicted pure premium: 170.65; mean actual: 163.83

## Error analysis

- Claim counts capped at 4 per policy following standard freMTPL2 practice; cap hits are counted in frequency_qc, not hidden.
- Severity is heavy tailed: mean far above median, so amounts are capped at the 99.5th percentile for the Gamma fit and the cap count is reported; uncapped pure premium would be dominated by a handful of large losses.
- Some severity rows have no matching policy and some policies report claims with no amount row; both counts are reported, nothing is silently joined or dropped.
- Frequency dispersion above 1 would signal overdispersion beyond Poisson; the region credibility layer models that heterogeneity explicitly with partial pooling.
- Historical French portfolio: rating factors, bonus-malus and region do not transfer directly to UK pricing. No Radar, Emblem or UK insurer experience is claimed.

## Limitations

- Historical data fetched live at run time; retrieval time is not observation time and the portfolio period is not stated in OpenML.
- No premium, price, conversion or demand data, so no price optimisation is attempted.
- Bayesian layer is empirical Bayes credibility plus Laplace approximation, not full MCMC; priors and sensitivity are stated.
- Zero spend by design: public data only, nothing deployed.
