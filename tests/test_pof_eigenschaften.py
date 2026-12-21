"""Eigenschaften der Planung mit Abzug auf kleinen Welten."""

import numpy as np
import pytest

import pof_rechnung as R
import rw_logdaten as L

WELTEN = [(908, "experte", 500), (200, "schlecht", 500), (201, "zufall", 2000), (205, "mix", 1000), (230, "experte", 2000)]


def _fall(welt, lage, N):
    inst = R.instanz(welt)
    D = R.datensatz(inst, lage, N, 7 * welt + 5)
    return inst, L.zaehlmodell(inst, D), L.prioritaet(inst, 7 * welt + 5)


@pytest.mark.parametrize("welt, lage, N", WELTEN)
def test_q_faellt_mit_c_nirgends_steigt_es(welt, lage, N):
    inst, M, prio = _fall(welt, lage, N)
    vorher = None
    for c in (0.0, 0.3, 1.0, 3.0, 10.0, 30.0):
        Q = L.plane(inst, M, prio, 1, c, "falle")[2]
        if vorher is not None:
            assert (Q <= vorher + 1e-8).all()
        vorher = Q


@pytest.mark.parametrize("welt, lage, N", WELTEN)
def test_ausschluss_ist_die_beste_politik_auf_dem_belegten(welt, lage, N):
    """c = 0: Wertiteration im Zählmodell, in der nur belegte Paare wählbar sind (nie belegte zählen -100), gibt dieselben Werte."""
    inst, M, prio = _fall(welt, lage, N)
    n, P, Rw = M["n"], M["P"], M["R"]
    V = np.zeros(inst.S)
    for _ in range(4000):
        Q = np.where(n >= 1, Rw + inst.gamma * (P @ V), inst.vmin)
        Q[inst.welt.endzustand] = 0.0
        Vn = Q.max(axis=1)
        if np.abs(Vn - V).max() < 1e-12:
            V = Vn
            break
        V = Vn
    _, V2, _ = L.plane(inst, M, prio, 1, 0.0, "falle")
    assert np.abs(V - V2)[inst.nz].max() < 1e-7


@pytest.mark.parametrize("welt", [908, 200, 214])
def test_mit_sehr_vielen_exakten_belegen_wird_die_politik_optimal(welt):
    inst = R.instanz(welt)
    M = dict(n=np.full((inst.S, 4), 1e12), P=inst.welt.P.copy(), R=inst.bel.erwartet(inst.welt).copy())
    pi = L.plane(inst, M, L.prioritaet(inst, 1), 1, 1.0, "falle")[0]
    assert inst.gap(pi) == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("welt, lage, N", WELTEN)
def test_planung_im_zaehlmodell_gleich_fitted_q(welt, lage, N):
    inst, M, prio = _fall(welt, lage, N)
    for c in (0.0, 1.0, 30.0):
        Q = L.plane(inst, M, prio, 1, c, "falle")[2]
        Qf = L.fitted_q(inst, M, q0=inst.vmin, tau=1, c=c)["Q"]
        assert np.abs(Q - Qf)[inst.nz].max() < 1e-8


def test_referenz_ist_optimal_wenn_der_weg_ganz_belegt_ist():
    geprueft = 0
    for welt in range(200, 212):
        inst = R.instanz(welt)
        for lage in ("experte", "mix"):
            D = R.datensatz(inst, lage, 10000, 7 * welt + 5)
            M = L.zaehlmodell(inst, D)
            if np.isnan(L.weg_budget(inst, M["n"])):
                continue
            geprueft += 1
            assert R.referenz_gap(inst, M, L.prioritaet(inst, 7 * welt + 5)) == pytest.approx(0.0, abs=1e-8)
    assert geprueft >= 3


@pytest.mark.parametrize("welt, lage, N", WELTEN)
def test_gap_ist_nie_negativ_und_null_fuer_die_optimale_politik(welt, lage, N):
    inst, M, prio = _fall(welt, lage, N)
    assert inst.gap(inst.pistar) == pytest.approx(0.0, abs=1e-9)
    assert inst.gap(inst.zufall) == pytest.approx(1.0, abs=1e-9)
    for c in (0.0, 1.0, 100.0):
        assert inst.gap(R.politik(inst, M, prio, c)) > -1e-9


@pytest.mark.parametrize("welt, lage, N", WELTEN)
def test_belohnung_b_mit_c_durch_10_9_gibt_dieselbe_politik(welt, lage, N):
    """Schritt 0 statt -1: V_A + 100 = 10,9 * V_B; mit c_B = c_A / 10,9 entsteht dieselbe Politik."""
    inst, M, prio = _fall(welt, lage, N)
    instB = inst.mit_belohnung(L.BELOHNUNG_B)
    MB = dict(M, R=M["R"] + (M["n"] > 0))
    for c in (0.0, 1.0, 10.0, 100.0):
        piA, VA, _ = L.plane(inst, M, prio, 1, c, "falle")
        piB, VB, _ = L.plane(instB, MB, prio, 1, c / 10.9, "falle")
        assert np.abs(VA + 100.0 - 10.9 * VB)[inst.nz].max() < 1e-7
        assert np.array_equal(piA[inst.nz], piB[inst.nz])


def test_batch_q_bei_belohnung_b_ist_der_ausschluss():
    inst, M, prio = _fall(908, "experte", 500)
    instB = inst.mit_belohnung(L.BELOHNUNG_B)
    MB = dict(M, R=M["R"] + (M["n"] > 0))
    a = L.plane(instB, MB, prio, 1, 0.0, "opt0")[0]
    b = L.plane(instB, MB, prio, 1, 0.0, "falle")[0]
    assert np.array_equal(a[inst.nz], b[inst.nz])
