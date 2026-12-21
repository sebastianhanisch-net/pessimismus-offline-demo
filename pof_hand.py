"""Die Mini-Aufgabe zum Rechnen von Hand: 3 Zustände (Zustand 2 = Ende), Abzinsung 1/2, ein nie belegtes Paar zählt mit -10.

Zustand 0: Aktion „sicher“ 100 Belege (Belohnung -1, weiter nach Zustand 1), Aktion „riskant“ 1 Beleg (Belohnung -1/2, weiter nach 1), zwei Aktionen nie belegt.
Zustand 1: eine Aktion „weiter“, 100 Belege (Belohnung -1, Ende).

Mit Abzug c (je Paar c / sqrt(Belege)): V(1) = -1 - c/10; Q(0, sicher) = -3/2 - 3c/20; Q(0, riskant) = -1 - 21c/20; beide sind gleich bei c* = 5/9."""

from fractions import Fraction as F
from types import SimpleNamespace

import numpy as np

UMSCHLAG = F(5, 9)
FALLE = -10.0


def q_sicher(c):
    return F(-3, 2) - 3 * F(c) / 20


def q_riskant(c):
    return F(-1) - 21 * F(c) / 20


def mini_instanz():
    """Aufgabe und Zählmodell in der Form, die der Datenkern erwartet: (inst, M, prio)."""
    S = 3
    n = np.zeros((S, 4))
    n[0, 0], n[0, 1], n[1, 0] = 100, 1, 100
    P = np.zeros((S, 4, S))
    P[0, 0, 1] = P[0, 1, 1] = P[1, 0, 2] = 1.0
    R = np.zeros((S, 4))
    R[0, 0], R[0, 1], R[1, 0] = -1.0, -0.5, -1.0
    inst = SimpleNamespace(S=S, gamma=0.5, vmin=FALLE, bel=SimpleNamespace(schritt=-1.0), welt=SimpleNamespace(endzustand=np.array([False, False, True])))
    prio = np.tile(np.array([0.4, 0.3, 0.2, 0.1]), (S, 1))
    return inst, dict(n=n, P=P, R=R), prio
