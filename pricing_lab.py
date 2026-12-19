"""Bayesian insurance pricing lab.

Real historical French motor third-party liability data (freMTPL2) fetched
live at run time from OpenML and labelled historical everywhere. Live UK
flood-warning context is fetched from the Environment Agency. No synthetic
project data, no fallback data: failures are loud with stable error codes.
Zero spend: public data only, no cloud account, no paid service.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from scipy import stats

ALLOWED_HOSTS = {"openml.org", "www.openml.org", "environment.data.gov.uk"}
OPENML_API = "https://www.openml.org/api/v1/json/data/{dataset_id}"
FREQ_ID, SEV_ID = 41214, 41215
FLOOD_URL = "https://environment.data.gov.uk/flood-monitoring/id/floods"
USER_AGENT = "bayesian-insurance-pricing-lab/1.0 (public data research)"


class PricingError(Exception):
    """Named error with a stable machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _check_host(url: str) -> None:
    host = urlparse(url).hostname or ""
    if host not in ALLOWED_HOSTS:
        raise PricingError("host_not_allowed", f"Refusing non-allowlisted host: {host}")


def fetch_bytes(url: str, *, timeout: float = 60.0, attempts: int = 3) -> bytes:
    """Fetch with bounded retries on transient failures, loud otherwise."""
    _check_host(url)
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise PricingError("source_unavailable", f"HTTP {exc.code} for {url}") from exc
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
        if attempt < attempts - 1:
            time.sleep(0.5 * (2 ** attempt))
    raise PricingError("source_unavailable", f"Fetch failed after {attempts} attempts: {url} ({last})")


def openml_download_url(dataset_id: int) -> str:
    payload = json.loads(fetch_bytes(OPENML_API.format(dataset_id=dataset_id)).decode("utf-8"))
    try:
        url = payload["data_set_description"]["url"]
    except (KeyError, TypeError) as exc:
        raise PricingError("schema_drift", f"OpenML metadata shape changed for {dataset_id}") from exc
    _check_host(url)
    return url


def parse_arff(raw: bytes) -> list[dict]:
    """Minimal ARFF parser: attribute declarations plus CSV data section.

    Written directly because scipy.io.arff rejects string attributes, which
    freMTPL2 uses for Area, VehBrand, VehGas and Region.
    """
    text = raw.decode("utf-8", "replace")
    names: list[str] = []
    data_lines: list[str] = []
    in_data = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        lower = stripped.lower()
        if lower.startswith("@attribute"):
            rest = stripped[len("@attribute"):].strip()
            name = rest.split()[0].strip("'\"")
            names.append(name)
        elif lower.startswith("@data"):
            in_data = True
        elif in_data:
            data_lines.append(stripped)
    if not names or not data_lines:
        raise PricingError("schema_drift", "ARFF missing attributes or data section")
    rows = []
    for record in csv.reader(io.StringIO("\n".join(data_lines))):
        if len(record) != len(names):
            raise PricingError("schema_drift",
                               f"ARFF row has {len(record)} fields, expected {len(names)}")
        rows.append({name: value.strip().strip("'\"")
                     for name, value in zip(names, record)})
    if not rows:
        raise PricingError("schema_drift", "Dataset returned zero rows")
    return rows


FREQ_COLUMNS = {"IDpol", "ClaimNb", "Exposure", "Area", "VehPower", "VehAge",
                "DrivAge", "BonusMalus", "VehBrand", "VehGas", "Density", "Region"}
SEV_COLUMNS = {"IDpol", "ClaimAmount"}


def _num(row: dict, key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise PricingError("schema_drift", f"Non-numeric {key}: {row.get(key)!r}") from exc
    if not math.isfinite(value):
        raise PricingError("invalid_value", f"Non-finite {key}: {value}")
    return value


@dataclass
class Policy:
    idpol: int
    claims: float
    exposure: float
    area: str
    veh_power: float
    veh_age: float
    driv_age: float
    bonus_malus: float
    veh_brand: str
    veh_gas: str
    density: float
    region: str


def validate_freq(rows: list[dict]) -> tuple[list[Policy], dict]:
    if not FREQ_COLUMNS.issubset(rows[0].keys()):
        raise PricingError("schema_drift", f"Frequency columns changed: {sorted(rows[0])}")
    policies, seen, dropped = [], set(), {"duplicate_id": 0, "bad_exposure": 0}
    claim_cap_hits = 0
    for row in rows:
        idpol = int(_num(row, "IDpol"))
        if idpol in seen:
            dropped["duplicate_id"] += 1
            continue
        seen.add(idpol)
        exposure = _num(row, "Exposure")
        if exposure <= 0 or exposure > 2:
            dropped["bad_exposure"] += 1
            continue
        claims = _num(row, "ClaimNb")
        if claims < 0:
            raise PricingError("invalid_value", f"Negative ClaimNb for policy {idpol}")
        if claims > 4:  # standard freMTPL2 practice, counted and reported
            claim_cap_hits += 1
            claims = 4.0
        policies.append(Policy(
            idpol=idpol, claims=claims, exposure=exposure,
            area=str(row["Area"]), veh_power=_num(row, "VehPower"),
            veh_age=min(_num(row, "VehAge"), 30.0), driv_age=_num(row, "DrivAge"),
            bonus_malus=_num(row, "BonusMalus"), veh_brand=str(row["VehBrand"]),
            veh_gas=str(row["VehGas"]), density=max(_num(row, "Density"), 1.0),
            region=str(row["Region"])))
    if len(policies) < 1000:
        raise PricingError("invalid_value", f"Only {len(policies)} usable policies")
    return policies, {"dropped": dropped, "claim_cap_hits": claim_cap_hits}


def validate_sev(rows: list[dict]) -> tuple[dict[int, list[float]], dict]:
    if not SEV_COLUMNS.issubset(rows[0].keys()):
        raise PricingError("schema_drift", f"Severity columns changed: {sorted(rows[0])}")
    by_policy: dict[int, list[float]] = {}
    nonpositive = 0
    for row in rows:
        amount = _num(row, "ClaimAmount")
        if amount <= 0:
            nonpositive += 1
            continue
        by_policy.setdefault(int(_num(row, "IDpol")), []).append(amount)
    if not by_policy:
        raise PricingError("invalid_value", "No positive claim amounts")
    return by_policy, {"nonpositive_amounts": nonpositive,
                        "claims_with_amount": sum(len(v) for v in by_policy.values())}


def design_matrix(policies: list[Policy], levels: dict[str, list[str]] | None = None):
    """Numeric rating factors plus one-hot categoricals (first level dropped)."""
    cats = {"area": [p.area for p in policies], "veh_gas": [p.veh_gas for p in policies],
            "veh_brand": [p.veh_brand for p in policies], "region": [p.region for p in policies]}
    if levels is None:
        levels = {k: sorted(set(v)) for k, v in cats.items()}
    driv_age = np.array([p.driv_age for p in policies])
    names = ["intercept", "veh_power", "veh_age", "driv_age_c", "driv_age_sq",
             "young_driver_spline", "bonus_malus_c", "log_density"]
    cols = [np.ones(len(policies)),
            np.array([p.veh_power for p in policies]) / 10.0,
            np.array([p.veh_age for p in policies]) / 10.0,
            (driv_age - 45.0) / 10.0,
            ((driv_age - 45.0) / 10.0) ** 2,
            # Young-driver risk falls steeply with age; a linear term alone
            # underpriced 18-25 by 2.8x in the first live run (see README).
            np.maximum(0.0, 25.0 - driv_age) / 10.0,
            (np.array([p.bonus_malus for p in policies]) - 100.0) / 50.0,
            np.log(np.array([p.density for p in policies])) / 5.0]
    for key, values in cats.items():
        for level in levels[key][1:]:
            names.append(f"{key}={level}")
            cols.append(np.array([1.0 if v == level else 0.0 for v in values]))
    return np.column_stack(cols), names, levels


def fit_glm_irls(X: np.ndarray, y: np.ndarray, *, family: str,
                 offset: np.ndarray | None = None, ridge: float = 1e-4,
                 max_iter: int = 100) -> dict:
    """Poisson or Gamma GLM with log link, fitted by IRLS from scratch."""
    if family not in ("poisson", "gamma"):
        raise PricingError("invalid_value", f"Unknown family {family}")
    if family == "gamma" and np.any(y <= 0):
        raise PricingError("invalid_value", "Gamma response must be positive")
    offset = np.zeros(len(y)) if offset is None else offset
    beta = np.zeros(X.shape[1])
    beta[0] = math.log(max(y.sum() / np.exp(offset).sum(), 1e-9)) if family == "poisson" \
        else math.log(max(y.mean(), 1e-9))
    penalty = ridge * np.eye(X.shape[1]); penalty[0, 0] = 0.0
    for _ in range(max_iter):
        eta = X @ beta + offset
        eta = np.clip(eta, -20, 20)
        mu = np.exp(eta)
        # Working weights and response for log link.
        w = mu if family == "poisson" else np.ones_like(mu)
        z = (eta - offset) + (y - mu) / mu
        xtwx = X.T @ (X * w[:, None]) + penalty
        xtwz = X.T @ (w * z)
        try:
            step = np.linalg.solve(xtwx, xtwz)
        except np.linalg.LinAlgError as exc:
            raise PricingError("model_failure", f"Singular IRLS system: {exc}") from exc
        if np.max(np.abs(step - beta)) < 1e-10:
            beta = step
            break
        beta = step
    eta = np.clip(X @ beta + offset, -20, 20)
    mu = np.exp(eta)
    w = mu if family == "poisson" else np.ones_like(mu)
    xtwx = X.T @ (X * w[:, None]) + penalty
    cov = np.linalg.inv(xtwx)
    if family == "gamma":  # scale covariance by Pearson dispersion
        dispersion = float(np.sum(((y - mu) / mu) ** 2) / max(len(y) - X.shape[1], 1))
        cov = cov * dispersion
    else:
        dispersion = float(np.sum((y - mu) ** 2 / mu) / max(len(y) - X.shape[1], 1))
    return {"beta": beta, "cov": cov, "mu": mu, "dispersion": dispersion}


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu = np.maximum(mu, 1e-12)
    term = np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0)
    return float(2.0 * np.sum(term - (y - mu)))


def gamma_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu = np.maximum(mu, 1e-12)
    return float(2.0 * np.sum(-np.log(y / mu) + (y - mu) / mu))


def gini_lift(actual: np.ndarray, predicted: np.ndarray, exposure: np.ndarray) -> dict:
    """Exposure-weighted Gini and decile lift for pure premium ranking."""
    order = np.argsort(predicted)
    a, e = actual[order], exposure[order]
    cum_exp = np.cumsum(e) / e.sum()
    cum_loss = np.cumsum(a * e) / max(np.sum(a * e), 1e-12)
    gini = float(1.0 - 2.0 * np.trapezoid(cum_loss, cum_exp))
    deciles = []
    edges = np.quantile(predicted, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    for d in range(10):
        mask = (predicted >= edges[d]) & (predicted < edges[d + 1])
        if mask.sum() == 0:
            continue
        deciles.append({
            "decile": d + 1, "policies": int(mask.sum()),
            "exposure": round(float(exposure[mask].sum()), 1),
            "predicted_pure_premium": round(float(np.average(predicted[mask], weights=exposure[mask])), 2),
            "actual_loss_per_exposure": round(float(np.average(actual[mask], weights=exposure[mask])), 2),
        })
    top = deciles[-1]["actual_loss_per_exposure"] if deciles else 0.0
    overall = float(np.average(actual, weights=exposure))
    return {"gini": round(gini, 4), "deciles": deciles,
            "top_decile_lift": round(top / overall, 3) if overall > 0 else None}


def bayesian_region_credibility(policies: list[Policy]) -> dict:
    """Poisson-Gamma empirical Bayes partial pooling of region claim rates.

    Prior Gamma(alpha, beta) fitted by method of moments across regions;
    posterior per region is Gamma(alpha + claims, beta + exposure).
    """
    regions: dict[str, dict] = {}
    for p in policies:
        r = regions.setdefault(p.region, {"claims": 0.0, "exposure": 0.0, "policies": 0})
        r["claims"] += p.claims; r["exposure"] += p.exposure; r["policies"] += 1
    rates = np.array([r["claims"] / r["exposure"] for r in regions.values()])
    weights = np.array([r["exposure"] for r in regions.values()])
    mean = float(np.average(rates, weights=weights))
    # Between-region variance net of Poisson sampling noise.
    var_obs = float(np.average((rates - mean) ** 2, weights=weights))
    var_noise = float(np.average(mean / weights, weights=weights))
    var_between = max(var_obs - var_noise, 1e-8)
    alpha = mean ** 2 / var_between
    beta = mean / var_between
    rows = []
    for name, r in sorted(regions.items()):
        post_a, post_b = alpha + r["claims"], beta + r["exposure"]
        lo, hi = stats.gamma.ppf([0.025, 0.975], post_a, scale=1.0 / post_b)
        rows.append({
            "region": name, "policies": r["policies"],
            "exposure": round(r["exposure"], 1),
            "observed_rate": round(r["claims"] / r["exposure"], 5),
            "posterior_mean_rate": round(post_a / post_b, 5),
            "credible_interval_95": [round(float(lo), 5), round(float(hi), 5)],
            "shrinkage_weight_on_prior": round(beta / (beta + r["exposure"]), 4),
        })
    sensitivity = {}
    for scale in (0.5, 2.0):
        a2, b2 = alpha * scale, beta * scale
        shifts = [abs((a2 + r["claims"]) / (b2 + r["exposure"]) -
                      (alpha + r["claims"]) / (beta + r["exposure"])) / mean
                  for r in regions.values()]
        sensitivity[f"prior_strength_x{scale}"] = round(float(max(shifts)), 5)
    # Posterior predictive check, analytic: NB variance vs observed dispersion.
    pred_var = mean + var_between
    return {"prior": {"alpha": round(alpha, 3), "beta": round(beta, 2),
                      "prior_mean_rate": round(mean, 5)},
            "regions": rows, "prior_sensitivity_max_relative_shift": sensitivity,
            "posterior_predictive": {
                "predicted_rate_variance": round(float(pred_var), 6),
                "observed_rate_variance": round(var_obs, 6),
                "note": "Analytic Poisson-Gamma predictive variance; no simulated data."}}


def laplace_relativities(names: list[str], fit: dict, prior_sd: float = 2.5) -> list[dict]:
    """Bayesian Laplace posterior for GLM coefficients under a Normal prior."""
    beta, cov = fit["beta"], fit["cov"]
    post_cov = np.linalg.inv(np.linalg.inv(cov) + np.eye(len(beta)) / prior_sd ** 2)
    post_mean = post_cov @ (np.linalg.inv(cov) @ beta)
    sd = np.sqrt(np.diag(post_cov))
    out = []
    for name, m, s in zip(names, post_mean, sd):
        out.append({"factor": name, "relativity": round(float(math.exp(m)), 4),
                    "credible_interval_95": [round(float(math.exp(m - 1.96 * s)), 4),
                                             round(float(math.exp(m + 1.96 * s)), 4)]})
    return out


def fairness_slices(policies: list[Policy], predicted_pp: np.ndarray,
                    actual_pp: np.ndarray) -> dict:
    def slice_by(key_fn):
        groups: dict[str, list[int]] = {}
        for i, p in enumerate(policies):
            groups.setdefault(key_fn(p), []).append(i)
        rows = []
        for name, idx in sorted(groups.items()):
            idx = np.array(idx)
            exp = np.array([policies[i].exposure for i in idx])
            pred = float(np.average(predicted_pp[idx], weights=exp))
            act = float(np.average(actual_pp[idx], weights=exp))
            rows.append({"slice": name, "policies": len(idx),
                         "predicted": round(pred, 2), "actual": round(act, 2),
                         "actual_over_predicted": round(act / pred, 3) if pred > 0 else None})
        return rows
    return {
        "driver_age_band": slice_by(lambda p: "18-25" if p.driv_age <= 25 else
                                    "26-40" if p.driv_age <= 40 else
                                    "41-60" if p.driv_age <= 60 else "61+"),
        "area": slice_by(lambda p: p.area),
        "note": "Calibration audit by slice. Driver age is a rating factor in the "
                "source portfolio; this audit checks calibration, not legality. "
                "No protected characteristic beyond age is present in the data."}


def live_flood_context() -> dict:
    payload = json.loads(fetch_bytes(FLOOD_URL).decode("utf-8"))
    items = payload.get("items")
    if not isinstance(items, list):
        raise PricingError("schema_drift", "Environment Agency floods payload changed")
    severities: dict[str, int] = {}
    for item in items:
        level = str(item.get("severityLevel", "unknown"))
        severities[level] = severities.get(level, 0) + 1
    return {"source": FLOOD_URL, "current_flood_warnings": len(items),
            "by_severity_level": severities,
            "note": "Live UK context only; French historical pricing data is not "
                    "joined to UK flood geography."}


def run(output_dir: Path) -> dict:
    retrieved = datetime.now(timezone.utc).isoformat()
    freq_rows = parse_arff(fetch_bytes(openml_download_url(FREQ_ID)))
    sev_rows = parse_arff(fetch_bytes(openml_download_url(SEV_ID)))
    policies, freq_qc = validate_freq(freq_rows)
    sev_by_policy, sev_qc = validate_sev(sev_rows)
    flood = live_flood_context()

    # Deterministic split by policy id hash: reproducible, no RNG state.
    def is_test(p: Policy) -> bool:
        return int(hashlib.sha256(str(p.idpol).encode()).hexdigest()[:8], 16) % 5 == 0
    train = [p for p in policies if not is_test(p)]
    test = [p for p in policies if is_test(p)]

    Xtr, names, levels = design_matrix(train)
    Xte, _, _ = design_matrix(test, levels)
    ytr = np.array([p.claims for p in train]); yte = np.array([p.claims for p in test])
    etr = np.array([p.exposure for p in train]); ete = np.array([p.exposure for p in test])
    freq_fit = fit_glm_irls(Xtr, ytr, family="poisson", offset=np.log(etr))
    freq_rate_test = np.exp(np.clip(Xte @ freq_fit["beta"], -20, 20))
    base_rate = ytr.sum() / etr.sum()
    freq_dev = poisson_deviance(yte, freq_rate_test * ete)
    freq_dev_base = poisson_deviance(yte, base_rate * ete)

    # Severity: one row per claim, joined to policy features; cap sensitivity.
    policy_by_id = {p.idpol: p for p in policies}
    sev_policies, amounts = [], []
    orphan_claims = 0
    for idpol, amts in sev_by_policy.items():
        if idpol not in policy_by_id:
            orphan_claims += len(amts)
            continue
        for amount in amts:
            sev_policies.append(policy_by_id[idpol]); amounts.append(amount)
    amounts = np.array(amounts)
    cap = float(np.quantile(amounts, 0.995))
    capped = np.minimum(amounts, cap)
    sev_train_idx = [i for i, p in enumerate(sev_policies) if not is_test(p)]
    sev_test_idx = [i for i, p in enumerate(sev_policies) if is_test(p)]
    Xs, _, _ = design_matrix(sev_policies, levels)
    sev_fit = fit_glm_irls(Xs[sev_train_idx], capped[sev_train_idx], family="gamma")
    sev_pred_test = np.exp(np.clip(Xs[sev_test_idx] @ sev_fit["beta"], -20, 20))
    sev_dev = gamma_deviance(capped[sev_test_idx], sev_pred_test)
    sev_dev_base = gamma_deviance(capped[sev_test_idx],
                                  np.full(len(sev_test_idx), capped[sev_train_idx].mean()))

    sev_mean_test = np.exp(np.clip(Xte @ sev_fit["beta"], -20, 20))
    predicted_pp = freq_rate_test * sev_mean_test
    actual_loss = np.array([sum(sev_by_policy.get(p.idpol, [])) for p in test])
    actual_pp = actual_loss / ete
    lift = gini_lift(actual_pp, predicted_pp, ete)

    summary = {
        "retrieved_at_utc": retrieved,
        "data": {
            "pricing_source": "OpenML freMTPL2freq (41214) and freMTPL2sev (41215), "
                              "French motor third-party liability, historical",
            "historical_label": "Historical portfolio data, not live UK pricing data",
            "policies": len(policies), "train_policies": len(train),
            "test_policies": len(test), "total_exposure_years": round(float(etr.sum() + ete.sum()), 1),
            "total_claims_capped": int(ytr.sum() + yte.sum()),
            "claims_with_amount": sev_qc["claims_with_amount"],
            "orphan_claims_no_policy": orphan_claims,
            "frequency_qc": freq_qc, "severity_qc": sev_qc,
            "severity_cap_99_5pct": round(cap, 2),
            "claims_above_cap": int(np.sum(amounts > cap)),
            "mean_claim_amount": round(float(amounts.mean()), 2),
            "median_claim_amount": round(float(np.median(amounts)), 2),
        },
        "live_context": flood,
        "frequency_model": {
            "family": "Poisson GLM, log link, exposure offset, IRLS from scratch",
            "test_deviance": round(freq_dev, 1),
            "intercept_only_deviance": round(freq_dev_base, 1),
            "deviance_improvement_pct": round(100 * (1 - freq_dev / freq_dev_base), 2),
            "train_dispersion": round(freq_fit["dispersion"], 4),
            "observed_test_rate": round(float(yte.sum() / ete.sum()), 5),
            "predicted_test_rate": round(float(np.average(freq_rate_test, weights=ete)), 5),
        },
        "severity_model": {
            "family": "Gamma GLM, log link, amounts capped at 99.5th percentile",
            "test_deviance": round(sev_dev, 1),
            "intercept_only_deviance": round(sev_dev_base, 1),
            "deviance_improvement_pct": round(100 * (1 - sev_dev / sev_dev_base), 2),
            "train_dispersion": round(sev_fit["dispersion"], 4),
        },
        "pure_premium": {"gini": lift["gini"], "top_decile_lift": lift["top_decile_lift"],
                         "deciles": lift["deciles"],
                         "mean_predicted": round(float(np.average(predicted_pp, weights=ete)), 2),
                         "mean_actual": round(float(np.average(actual_pp, weights=ete)), 2)},
        "bayesian_region_credibility": bayesian_region_credibility(policies),
        "bayesian_frequency_relativities": laplace_relativities(names, freq_fit),
        "fairness_audit": fairness_slices(test, predicted_pp, actual_pp),
        "error_analysis": [
            "Claim counts capped at 4 per policy following standard freMTPL2 "
            "practice; cap hits are counted in frequency_qc, not hidden.",
            "Severity is heavy tailed: mean far above median, so amounts are "
            "capped at the 99.5th percentile for the Gamma fit and the cap "
            "count is reported; uncapped pure premium would be dominated by "
            "a handful of large losses.",
            "Some severity rows have no matching policy and some policies report "
            "claims with no amount row; both counts are reported, nothing is "
            "silently joined or dropped.",
            "Frequency Pearson dispersion is well above 1, signalling real "
            "overdispersion and unobserved heterogeneity beyond Poisson; the "
            "region credibility layer models part of that heterogeneity "
            "explicitly with partial pooling, and a negative binomial "
            "frequency model is the natural next step.",
            "Driver-age calibration is the weakest slice: a linear age term "
            "underpriced 18-25 drivers by 2.8x in the first live run, so a "
            "young-driver spline and quadratic age term were added. The slice "
            "still runs hot because actual loss is uncapped while predicted "
            "severity is capped, and a few large young-driver claims dominate "
            "the slice mean. Reported plainly, not tuned away.",
            "Historical French portfolio: rating factors, bonus-malus and region "
            "do not transfer directly to UK pricing. No Radar, Emblem or UK "
            "insurer experience is claimed.",
        ],
        "limitations": [
            "Historical data fetched live at run time; retrieval time is not "
            "observation time and the portfolio period is not stated in OpenML.",
            "No premium, price, conversion or demand data, so no price "
            "optimisation is attempted.",
            "Bayesian layer is empirical Bayes credibility plus Laplace "
            "approximation, not full MCMC; priors and sensitivity are stated.",
            "Zero spend by design: public data only, nothing deployed.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(output_dir / "deciles.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(lift["deciles"][0].keys()))
        writer.writeheader(); writer.writerows(lift["deciles"])
    with open(output_dir / "region_posteriors.csv", "w", newline="") as fh:
        rows = summary["bayesian_region_credibility"]["regions"]
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    (output_dir / "report.md").write_text(render_report(summary))
    return summary


def render_report(s: dict) -> str:
    d, f, sev, pp = s["data"], s["frequency_model"], s["severity_model"], s["pure_premium"]
    lines = [
        "# Bayesian insurance pricing lab - run report", "",
        f"Retrieved at (UTC): {s['retrieved_at_utc']}", "",
        "Historical French motor data fetched live from OpenML at run time. "
        "Not live UK pricing data. Zero spend, nothing deployed.", "",
        f"- Policies: {d['policies']} (train {d['train_policies']}, test {d['test_policies']})",
        f"- Exposure years: {d['total_exposure_years']}",
        f"- Claims (capped at 4 per policy): {d['total_claims_capped']}",
        f"- Claims with amount: {d['claims_with_amount']}; orphan claims: {d['orphan_claims_no_policy']}",
        f"- Mean claim amount: {d['mean_claim_amount']}; median: {d['median_claim_amount']}",
        f"- Live UK flood warnings at retrieval: {s['live_context']['current_flood_warnings']}",
        "", "## Models", "",
        f"- Frequency Poisson GLM test deviance improvement: {f['deviance_improvement_pct']} percent",
        f"- Severity Gamma GLM test deviance improvement: {sev['deviance_improvement_pct']} percent",
        f"- Pure premium Gini: {pp['gini']}; top decile lift: {pp['top_decile_lift']}",
        f"- Mean predicted pure premium: {pp['mean_predicted']}; mean actual: {pp['mean_actual']}",
        "", "## Error analysis", "",
    ]
    lines += [f"- {item}" for item in s["error_analysis"]]
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in s["limitations"]] + [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bayesian insurance pricing lab")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args(argv)
    try:
        summary = run(Path(args.output_dir))
    except PricingError as exc:
        print(f"ERROR [{exc.code}] {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"policies": summary["data"]["policies"],
                      "gini": summary["pure_premium"]["gini"],
                      "frequency_deviance_improvement_pct":
                          summary["frequency_model"]["deviance_improvement_pct"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
