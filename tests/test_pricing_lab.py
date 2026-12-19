"""Unit tests. Tiny fixtures only, labelled test-only, never project data."""
import numpy as np
import pytest

import pricing_lab as lab


def fixture_policies(n=60):
    # Test-only fixture rows, not real portfolio data.
    return [lab.Policy(idpol=i, claims=float(i % 3 == 0), exposure=0.5 + (i % 5) / 10,
                       area="A" if i % 2 else "B", veh_power=5 + i % 6,
                       veh_age=i % 15, driv_age=20 + i % 50,
                       bonus_malus=50 + i % 80, veh_brand="B1" if i % 3 else "B2",
                       veh_gas="Diesel" if i % 2 else "Regular",
                       density=100 + i * 10, region="R1" if i % 4 else "R2")
            for i in range(n)]


def test_host_allowlist():
    with pytest.raises(lab.PricingError) as exc:
        lab._check_host("https://example.com/data")
    assert exc.value.code == "host_not_allowed"


def test_validate_freq_schema_drift():
    with pytest.raises(lab.PricingError) as exc:
        lab.validate_freq([{"IDpol": 1}])
    assert exc.value.code == "schema_drift"


def test_validate_freq_caps_and_drops():
    base = {"IDpol": 1, "ClaimNb": 9, "Exposure": 1, "Area": "A", "VehPower": 5,
            "VehAge": 3, "DrivAge": 40, "BonusMalus": 100, "VehBrand": "B1",
            "VehGas": "Diesel", "Density": 100, "Region": "R1"}
    rows = [dict(base, IDpol=i) for i in range(1001)]
    rows.append(dict(base, IDpol=1))  # duplicate
    policies, qc = lab.validate_freq(rows)
    assert len(policies) == 1001
    assert qc["dropped"]["duplicate_id"] == 1
    assert qc["claim_cap_hits"] == 1001
    assert all(p.claims == 4 for p in policies)


def test_validate_sev_nonpositive():
    rows = [{"IDpol": 1, "ClaimAmount": 100.0}, {"IDpol": 1, "ClaimAmount": -5.0}]
    by_policy, qc = lab.validate_sev(rows)
    assert by_policy == {1: [100.0]}
    assert qc["nonpositive_amounts"] == 1


def test_poisson_glm_recovers_rate():
    rng = np.random.default_rng(7)  # test-only fixture generation
    x = rng.normal(size=4000)
    X = np.column_stack([np.ones(4000), x])
    mu = np.exp(-2.0 + 0.5 * x)
    y = rng.poisson(mu).astype(float)
    fit = lab.fit_glm_irls(X, y, family="poisson")
    assert abs(fit["beta"][0] + 2.0) < 0.15
    assert abs(fit["beta"][1] - 0.5) < 0.15


def test_gamma_rejects_nonpositive():
    with pytest.raises(lab.PricingError):
        lab.fit_glm_irls(np.ones((3, 1)), np.array([1.0, 0.0, 2.0]), family="gamma")


def test_deviance_perfect_fit():
    y = np.array([0.0, 1.0, 3.0])
    assert lab.poisson_deviance(y, np.maximum(y, 1e-9)) < 1e-6


def test_gini_perfect_ranking():
    actual = np.array([0.0, 0.0, 10.0, 10.0] * 10)
    result = lab.gini_lift(actual, actual.copy(), np.ones(40))
    assert result["gini"] > 0.4
    assert result["top_decile_lift"] >= 1.0


def test_bayesian_credibility_shrinks():
    policies = fixture_policies(200)
    result = lab.bayesian_region_credibility(policies)
    assert result["prior"]["alpha"] > 0
    for row in result["regions"]:
        lo, hi = row["credible_interval_95"]
        assert lo <= row["posterior_mean_rate"] <= hi
        assert 0 <= row["shrinkage_weight_on_prior"] <= 1


def test_laplace_relativities_positive():
    policies = fixture_policies()
    X, names, _ = lab.design_matrix(policies)
    y = np.array([p.claims for p in policies])
    offset = np.log(np.array([p.exposure for p in policies]))
    fit = lab.fit_glm_irls(X, y, family="poisson", offset=offset)
    rel = lab.laplace_relativities(names, fit)
    assert len(rel) == len(names)
    assert all(r["relativity"] > 0 for r in rel)


def test_design_matrix_levels_reused():
    policies = fixture_policies()
    _, names, levels = lab.design_matrix(policies)
    X2, names2, _ = lab.design_matrix(policies[:5], levels)
    assert names == names2 and X2.shape[0] == 5
