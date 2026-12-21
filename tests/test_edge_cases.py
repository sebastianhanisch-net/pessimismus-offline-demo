"""Randfälle: c = 0, sehr großes c, ein Datensatz aus nur einem Übergang, Gleichstände, unbelegter Start."""

import numpy as np
import pytest

import pof_constants as C
import pof_rechnung as R
import rw_logdaten as L


def test_c_null_ist_der_ausschluss(inst908):
    D = R.datensatz(inst908, "experte", 500, 3001)
    M = L.zaehlmodell(inst908, D)
    prio = L.prioritaet(inst908, 3001)
    assert np.array_equal(R.politik(inst908, M, prio, 0), L.plane(inst908, M, prio, 1, 0.0, "falle")[0])


def test_riesiges_c_gibt_werte_unter_der_falle_und_laeuft(inst908):
    D = R.datensatz(inst908, "experte", 500, 3001)
    M = L.zaehlmodell(inst908, D)
    g = inst908.gap(R.politik(inst908, M, L.prioritaet(inst908, 3001), 1e6))
    assert np.isfinite(g) and g > 0.99


def test_ein_uebergang_reicht_fuer_ein_ergebnis(inst908):
    w = inst908.welt
    D = L.daten_aus_liste([(w.start, 0, -1.0, w.start)])
    M = L.zaehlmodell(inst908, D)
    k = R.weg_kennzahlen(inst908, M["n"])
    assert np.isnan(k["B"]) and 0.0 < k["anteil_fehlt"] <= 1.0
    assert k["B_teil"] >= 0.0
    assert np.isfinite(inst908.gap(R.politik(inst908, M, L.prioritaet(inst908, 1), 1)))


def test_abzug_je_zelle_nur_fuer_belegte():
    a = R.abzug_je_zelle(np.array([0.0, 1.0, 100.0]), 3)
    assert np.isnan(a[0]) and a[1] == 3.0 and a[2] == pytest.approx(0.3)


def test_bester_weg_endet_im_ziel_und_wiederholt_nichts(inst908):
    weg = R.bester_weg(inst908)
    assert weg[0] == inst908.welt.start and weg[-1] == inst908.welt.ziel
    assert len(set(weg)) == len(weg)


def test_gleichstand_entscheidet_der_zufallsschluessel_nicht_die_reihenfolge():
    Q = np.array([[1.0, 1.0, 0.0, 0.0]])
    assert L.politik_aus_q(Q, np.array([[0.1, 0.9, 0.0, 0.0]]))[0] == 1
    assert L.politik_aus_q(Q, np.array([[0.9, 0.1, 0.0, 0.0]]))[0] == 0
    assert L.politik_aus_q(np.array([[1.0, 1.0 - 5e-10, 0.0, 0.0]]), np.array([[0.1, 0.9, 0.0, 0.0]]))[0] == 1       # innerhalb der Toleranz 1e-9


def test_nie_belegte_richtung_wird_bei_grossem_abzug_gewaehlt():
    """Nie Belegtes zählt -100; fällt das einzige belegte Paar durch den Abzug darunter, wird das nie Gesehene gewählt."""
    import pof_hand as H

    inst, M, prio = H.mini_instanz()
    klein = L.plane(inst, M, prio, 1, 1.0, "falle")[0]
    assert not R.nie_belegt_gewaehlt(inst, M["n"], klein)[1].any()
    gross = L.plane(inst, M, prio, 1, 200.0, "falle")[0]                 # alle belegten Paare unter -10
    alle, mit_belegen = R.nie_belegt_gewaehlt(inst, M["n"], gross)
    assert alle[:2].all() and mit_belegen[:2].all() and not alle[2]


@pytest.mark.parametrize("seed", [C.SEED_MIN, C.SEED_MAX])
def test_live_bei_den_grenzen_des_seeds(inst908, seed):
    e = R.live(inst908, "schlecht", 500, seed, 300)
    assert set(C.C_WERTE) <= set(e["gaps"])
    assert all(np.isfinite(v) for v in e["gaps"].values())
    assert e["daten_n"] >= 500
