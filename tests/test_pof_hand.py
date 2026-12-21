"""Die Mini-Aufgabe zum Rechnen von Hand: Brüche gegen den Planer des Datenkerns und gegen Fitted Q direkt auf den Übergängen."""

from fractions import Fraction as F

import numpy as np
import pytest

import pof_hand as H
import rw_logdaten as L


def _plane(c, unseen="falle"):
    inst, M, prio = H.mini_instanz()
    return L.plane(inst, M, prio, 1, float(c), unseen)


def test_batch_q_null_von_hand():
    pi, V, Q = _plane(0, "opt0")
    assert V[1] == 0
    assert Q[0].tolist() == pytest.approx([-1.0, -0.5, 0.0, 0.0], abs=1e-12)
    assert pi[0] in (2, 3)                                             # wählt ein nie belegtes Paar


def test_ausschluss_von_hand():
    pi, V, Q = _plane(0)
    assert V[1] == pytest.approx(-1.0, abs=1e-12)
    assert Q[0].tolist() == pytest.approx([-1.5, -1.0, -10.0, -10.0], abs=1e-12)
    assert pi[0] == 1                                                  # „riskant“ mit nur einem Beleg


@pytest.mark.parametrize("c", [F(0), F(1, 2), F(5, 9), F(1), F(2)])
def test_abzug_gegen_die_brueche(c):
    _, V, Q = _plane(c)
    assert V[1] == pytest.approx(float(F(-1) - c / 10), abs=1e-12)
    assert Q[0, 0] == pytest.approx(float(H.q_sicher(c)), abs=1e-12)
    assert Q[0, 1] == pytest.approx(float(H.q_riskant(c)), abs=1e-12)


def test_brueche_fuer_c_eins():
    assert H.q_sicher(1) == F(-33, 20)
    assert H.q_riskant(1) == F(-41, 20)


def test_umschlag_bei_fuenf_neuntel():
    assert H.q_sicher(H.UMSCHLAG) == H.q_riskant(H.UMSCHLAG)
    assert H.UMSCHLAG == F(5, 9)
    assert _plane(0.55)[0][0] == 1 and _plane(0.56)[0][0] == 0


def test_q_faellt_monoton_in_c():
    werte = np.array([_plane(c)[2][0, :2] for c in np.linspace(0, 4, 40)])
    assert (np.diff(werte, axis=0) < 0).all()


@pytest.mark.parametrize("c, unseen", [(0.0, "opt0"), (0.0, "falle"), (1.0, "falle")])
def test_fitted_q_auf_den_uebergaengen_gleich_planung(c, unseen):
    """Fitted Q Iteration direkt auf den 201 Übergängen (Mittel über die Belege, Abzug), ohne Zählmodell."""
    _, M, _ = H.mini_instanz()
    n = M["n"]
    uebergaenge = [(0, 0, -1.0, 1)] * 100 + [(0, 1, -0.5, 1)] + [(1, 0, -1.0, 2)] * 100
    Q = np.zeros((3, 4)) if unseen == "opt0" else np.where(n >= 1, 0.0, H.FALLE)
    for _ in range(200):
        V = Q.max(axis=1)
        V[2] = 0.0
        Qn = Q.copy()
        for s in range(2):
            for a in range(4):
                belege = [(r, s2) for (ss, aa, r, s2) in uebergaenge if ss == s and aa == a]
                if belege:
                    Qn[s, a] = np.mean([r + 0.5 * V[s2] for r, s2 in belege]) - c / np.sqrt(len(belege))
        Q = Qn
    assert np.abs(Q[:2] - _plane(c, unseen)[2][:2]).max() < 1e-12
