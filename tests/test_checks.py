"""Count-based test of the prediction (shesim.prereg_checks) and the paper numbers taken from the stored checks."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from conftest import PAPER, REPO
from test_prediction import _run

CAL = REPO / "results" / "calib" / "pcnprior_v2"


def macros():
    tex = (PAPER / "values.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", tex))


def test_count_test_single_draw_is_poisson():
    from shesim.prereg_checks import count_test
    mu, w = np.full(50, 2.5), np.full(50, 1 / 50)
    for n in (0, 1, 4, 9):
        p_le, p_ge, lp, se_le, se_ge = count_test(mu, w, n)
        assert p_le == pytest.approx(poisson.cdf(n, 2.5))
        assert p_ge == pytest.approx(poisson.sf(n - 1, 2.5) if n else 1.0)
        assert lp == pytest.approx(poisson.logpmf(n, 2.5))
        assert se_le == pytest.approx(0, abs=1e-12) and se_ge == pytest.approx(0, abs=1e-12)


def test_count_test_mixture_identities():
    from shesim.prereg_checks import count_pmf, count_test
    rng = np.random.default_rng(0)
    mu = rng.lognormal(0.0, 1.2, 2000)
    w = rng.uniform(0.5, 1.5, 2000)
    w /= w.sum()
    k, pmf = count_pmf(mu, w, 300)
    assert pmf.sum() == pytest.approx(1.0, abs=1e-9)
    for n in (0, 2, 5):
        p_le, p_ge, lp, se_le, se_ge = count_test(mu, w, n)
        assert p_le + p_ge == pytest.approx(1.0 + pmf[n])          # P(N ≤ n) + P(N ≥ n) = 1 + P(N = n)
        assert np.exp(lp) == pytest.approx(pmf[n])
        assert 0 < se_le < 0.05 and 0 <= se_ge < 0.05


def test_stored_counts_consistent(results_unpacked):
    R = pd.read_csv(CAL / "prereg_checks_counts.csv")
    assert np.allclose(R.P0 + R.P_ge1, 1.0)
    assert (R.P_ge_nhi < 0.025).all() and (R.P_ge_nhi_minus1 >= 0.025).all()
    assert (R.null_rejects == (R.P0 < 0.025)).all()
    fresh = R[~R.bk_decay].sort_values("days")
    assert (np.diff(fresh.fb_per_event) < 0).all() and (np.diff(fresh.mu_mean) > 0).all()
    assert (R[R.bk_decay].bk_frac <= 1).all() and (R[~R.bk_decay].bk_frac == 1).all()


def test_paper_macros_from_stored_checks(results_unpacked):
    from shesim.prereg import check_values, spin_fit_values
    m = macros()
    V = {**check_values(CAL), **spin_fit_values(REPO / "results" / "spin")}
    assert len(V) > 60
    for k, v in V.items():
        assert m.get(k) == v, f"\\{k}: values.tex {m.get(k)!r}, stored results {v!r}"


@pytest.mark.slow
def test_score_reproduces_rejection_threshold(results_unpacked):
    """The DGFRS-2 example of Sec. VI: 100 beam-days at E* ≈ 41 MeV; n_hi events reject, n_hi − 1 do not."""
    n_hi = int(macros()["TestNhi"])
    out = _run("prereg_checks", "score", "--events", str(n_hi), "--pmua", "2", "--days", "100").stdout
    assert "verdict at the 95 % level: REJECTED" in out
    p_ge = float(re.search(r"P\(N ≥ n\) = ([\d.]+)", out).group(1))
    assert p_ge == pytest.approx(float(macros()["TestPgeNhi"]), abs=0.0011)
    out = _run("prereg_checks", "score", "--events", "0", "--pmua", "2", "--days", "100").stdout
    assert "verdict at the 95 % level: compatible" in out
