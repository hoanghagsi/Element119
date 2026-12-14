"""Energy placement of the calibration data (combine_xs.data_ecm, auth_dq): the production rule and the sensitivity
variant that places the E*-path data with the authors' Q (calibrate --eplace auth)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import REPO
from shesim import combine_xs as cx

XS = REPO / "data" / "exp_xs" / "she_xs.csv"


@pytest.fixture(scope="module")
def inputs(results_unpacked):
    scr = pd.read_csv(results_unpacked / "screen" / "reaction_screen.csv").set_index("reaction")
    fit = pd.read_csv(results_unpacked / "calib" / "pcnprior_v2" / "fit_points.csv")
    return pd.read_csv(XS), scr, fit


def _points(mode, xs, scr, rxs):
    saved = cx.EPLACE["mode"]
    try:
        cx.EPLACE["mode"] = mode
        return cx.measured_points(xs, scr, rxs)
    finally:
        cx.EPLACE["mode"] = saved


def test_default_is_production():
    assert cx.EPLACE["mode"] == "v1"
    assert cx.data_ecm(250.0, 40.0, 0.8, -160.0) == cx.data_ecm(250.0, 40.0, 0.8, -160.0, 0.0)


def test_production_placement_reproduces_stored_fit(inputs):
    xs, scr, fit = inputs
    one = fit[(fit.trend == fit.trend.iloc[0]) & (fit["var"] == fit["var"].iloc[0]) & (fit.set == fit.set.iloc[0])
              & (fit.evap == fit.evap.iloc[0])]
    a = _points("v1", xs, scr, sorted(set(fit.reaction)))
    key = lambda d: sorted(zip(d.reaction, d.xn.astype(int), np.round(d.Ecm.astype(float), 1)))   # noqa: E731
    assert len(a) == len(one) == 51
    assert key(a) == key(one)


def test_authors_q_offsets(inputs):
    xs, scr, _ = inputs
    dq = cx.auth_dq(xs, scr)
    assert dq[(116, 292)] == pytest.approx(2.44, abs=0.05)          # ²⁹²Lv: ⁵⁴Cr + ²³⁸U rows (MS96)
    assert all(1.0 <= v <= 3.3 for v in dq.values())


def test_authors_q_moves_only_the_estar_path(inputs):
    xs, scr, fit = inputs
    rxs = sorted(set(fit.reaction))
    a, b = _points("v1", xs, scr, rxs), _points("auth", xs, scr, rxs)
    d = a.Ecm.to_numpy() - b.Ecm.to_numpy()
    moved = np.abs(d) > 1e-6
    assert moved.sum() == 9
    assert (d[moved] > 1.5).all() and (d[moved] < 3.4).all()
    ti = (a.reaction == "50Ti+242Pu").to_numpy()
    assert np.allclose(d[ti], cx.auth_dq(xs, scr)[(116, 292)])
    assert cx.EPLACE["mode"] == "v1"
