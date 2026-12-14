"""Unit tests of the physics helpers: beam energy loss in the target and the Woods-Saxon J^π calculation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import PAPER, REPO

ws = pytest.importorskip("shesim.spin_ws")


# ----------------------------------------------------------------------------- target energy loss (CATIMA)
def test_energy_loss_matches_frozen_prediction():
    """Mean beam energy in the Bk layer for the stored entrance energies (prediction file, 50Ti+249Bk)."""
    te = pytest.importorskip("shesim.target_eloss")
    d = pd.read_csv(PAPER / "prediction_50Ti249Bk_target.csv", comment="#").drop_duplicates("E_entry")
    for r in d.iloc[:: max(1, len(d) // 4)].itertuples():
        _, sl = te.slice_energies(50, 22, 249, 97, r.E_entry)
        assert sl.E_mid.mean() == pytest.approx(r.E_lab_mid, abs=0.12)   # E_entry is rounded to 0.1 MeV
        assert (np.diff(sl.E_mid) < 0).all()


# ----------------------------------------------------------------------------- spherical limit: 208Pb
EXP_208PB_N = {"3p1/2": -7.37, "2f5/2": -7.94, "1i13/2": -9.00, "2g9/2": -3.94, "1i11/2": -3.16, "1j15/2": -2.51}


def _labels(levels):
    return {f"{n}{ws.LETTER[l]}{tj}/2": e for e, n, l, tj in levels}


def test_pb208_neutron_levels_near_fermi_surface():
    lv = _labels(ws.spherical_levels(82, 126, "n"))
    for k, e in EXP_208PB_N.items():
        assert lv[k] == pytest.approx(e, abs=0.7), k
    occupied = sorted(ws.spherical_levels(82, 126, "n"))
    filled, last = 0, None
    for e, n, l, tj in occupied:
        filled += tj + 1
        if filled == 126:
            last = (e, f"{n}{ws.LETTER[l]}{tj}/2")
            break
    assert last and last[1] == "3p1/2"
    assert lv["2g9/2"] - lv["3p1/2"] > 2.5, "N = 126 shell gap"


def test_pb208_proton_gap_and_spin_orbit_sign():
    lv = _labels(ws.spherical_levels(82, 126, "p"))
    assert lv["1h9/2"] - lv["3s1/2"] > 2.5, "Z = 82 shell gap"
    assert lv["1h11/2"] < lv["1h9/2"], "j = l + 1/2 below j = l - 1/2"


def test_basis_and_radial_solver_agree():
    """The deformed-basis diagonalisation at β = 0 reproduces the radial finite-difference spectrum."""
    rad = sorted(e for e, *_ in ws.spherical_levels(82, 126, "n") if e > -12)
    ho = sorted({round(l.e, 3) for l in ws.spectrum(82, 126, ws.Shape(), "n", nmax=14, emax=0.0) if l.e > -12})
    assert len(rad) == len(ho)
    np.testing.assert_allclose(ho, rad, atol=0.15)


# ----------------------------------------------------------------------------- deformed spectra
def test_deformed_levels_kramers_and_labels():
    lv = ws.spectrum(98, 155, ws.Shape(0.25, 0.02, 0.0), "n", nmax=12, emax=0.0)
    assert all(l.two_omega % 2 == 1 and l.parity in (1, -1) for l in lv)
    assert all(l.label.startswith(f"{l.two_omega}/2") for l in lv)
    assert np.all(np.diff([l.e for l in lv]) >= -1e-9)


def test_basis_convergence():
    """Levels within 4 MeV of the N = 155 Fermi surface move by less than 0.15 MeV from Nmax = 14 to 16."""
    s = ws.Shape(0.24, 0.02, 0.0)
    a = [l.e for l in ws.spectrum(98, 155, s, "n", nmax=14, emax=0.0)]
    b = [l.e for l in ws.spectrum(98, 155, s, "n", nmax=16, emax=0.0)]
    lam = sorted(b)[155 // 2]                                  # roughly the last occupied level
    win = [e for e in b if abs(e - lam) < 4.0]
    assert len(win) > 15
    assert max(min(abs(np.array(a) - e)) for e in win) < 0.15


def test_gallagher_moszkowski_rule():
    L = ws.Level
    p = L(0.0, 7, 1, "7/2+[633]", 3, 1.0)            # Σ = +1/2
    n_par = L(0.0, 5, 1, "5/2+[622]", 2, 1.0)        # Σ = +1/2 -> K = Ωp + Ωn
    n_anti = L(0.0, 3, -1, "3/2-[521]", 2, 1.0)      # Σ = -1/2 -> K = |Ωp - Ωn|
    assert ws.gm_coupling(p, n_par) == (6, 1)
    assert ws.gm_coupling(p, n_anti) == (2, -1)


def test_jpi_strings():
    assert ws.jpi_str(7, 1) == "7/2+" and ws.jpi_str(4, -1) == "2-"
    assert ws.parse_jpi("(7/2+)") == ({"7/2+"}, True)


# ----------------------------------------------------------------------------- stored J^π results
def test_stored_validation_summary():
    v = pd.read_csv(REPO / "results" / "spin" / "validation_summary.csv").set_index(["cls", "source"])
    assert v.loc[("odd-A", "WS+FRDM2012"), "n"] >= 60
    assert v.loc[("odd-A", "WS+FRDM2012"), "frac_match"] >= 0.5
    assert v.loc[("odd-A", "WS+FRDM2012"), "frac_within_0p3MeV"] >= 0.95


def test_stored_chain_heads():
    ch = pd.read_csv(REPO / "results" / "spin" / "chain_spins.csv")
    head = ch[(ch.Z == 119) & (ch.A == 295)]
    assert set(head.source) == {"WS4", "FRDM2012"} and (head.jpi == "1/2-").all()
    assert ch[(ch.Z == 119) & (ch.A == 296)].jpi.str.endswith("-").all()


@pytest.mark.external
def test_known_ground_states_recomputed():
    """253Es (7/2+[633]) and 249Cf (9/2-[734]) with the FRDM2012 shapes."""
    shapes = ws.deformations()["FRDM2012"]
    for Z, A, jpi in ((99, 253, "7/2+"), (98, 249, "9/2-")):
        assert ws.predict(Z, A, shapes[(Z, A)])["jpi"] == jpi, (Z, A)
