"""Orakel: unabhängiger Rechenweg. Eigene Dynamik aus der Wandmatrix, Fitted Q direkt auf den rohen Übergängen (reine Schleifen),
eigene Politikbewertung durch Iteration. Nichts davon benutzt das Zählmodell oder die Löser der Demo."""

import numpy as np
import pytest

import pof_rechnung as R
import rw_logdaten as L

GAMMA, V_MIN = 0.99, -100.0
SCHRITTE = ((-1, 0), (0, 1), (1, 0), (0, -1))


def dynamik(welt):
    """[(Zustand, Aktion) -> Liste (Wahrscheinlichkeit, Folgezustand, Belohnung)] allein aus Wandmatrix und Rutschregel."""
    index = {z: i for i, z in enumerate(welt.zellen)}
    ziel = index[(0, welt.spalten - 1)]
    T = {}
    for s, (r, c) in enumerate(welt.zellen):
        for a in range(4):
            liste = []
            for w, d in ((1.0 - welt.p, a), (welt.p / 2, (a + 1) % 4), (welt.p / 2, (a - 1) % 4)):
                if s == ziel:
                    liste.append((w, s, 0.0))
                    continue
                z = (r + SCHRITTE[d][0], c + SCHRITTE[d][1])
                s2 = index.get(z, s)
                liste.append((w, s2, -1.0 + (10.0 if (s2 != s and s2 == ziel) else 0.0)))
            T[(s, a)] = liste
    return T, ziel


def wert_iterativ(welt, pi, iterationen=3000):
    T, ziel = dynamik(welt)
    V = [0.0] * welt.n
    for _ in range(iterationen):
        neu = [0.0 if s == ziel else sum(w * (r + GAMMA * V[s2]) for w, s2, r in T[(s, int(pi[s]))]) for s in range(welt.n)]
        if max(abs(a - b) for a, b in zip(neu, V)) < 1e-13:
            V = neu
            break
        V = neu
    return V[welt.start]


def fitted_q_direkt(inst, D, c, ausschluss=True):
    """Q aus den rohen Übergängen: Q(s,a) = Mittel über die Belege von (r + gamma max Q(s')) - c / sqrt(Belege); unbelegt = -100 bzw. 0."""
    s, a, r, s2 = L.flach(D)
    belege = {}
    for x, y, z, q in zip(s.tolist(), a.tolist(), r.tolist(), s2.tolist()):
        belege.setdefault((x, y), []).append((z, q))
    ziel = inst.welt.ziel
    fuell = V_MIN if ausschluss else 0.0
    Q = [[fuell] * 4 for _ in range(inst.S)]
    anzahlen = {k: {} for k in belege}
    for k, liste in belege.items():
        for eintrag in liste:
            anzahlen[k][eintrag] = anzahlen[k].get(eintrag, 0) + 1
    for _ in range(4000):
        V = [0.0 if i == ziel else max(Q[i]) for i in range(inst.S)]
        neu = [zeile[:] for zeile in Q]
        groesste = 0.0
        for (i, j), tab in anzahlen.items():
            if i == ziel:
                continue
            m = len(belege[(i, j)])
            wert = sum(k * (rr + GAMMA * V[q]) for (rr, q), k in tab.items()) / m - (c / m ** 0.5 if c else 0.0)
            groesste = max(groesste, abs(wert - neu[i][j]))
            neu[i][j] = wert
        Q = neu
        if groesste < 1e-12:
            break
    return np.array(Q)


@pytest.mark.parametrize("welt, lage, N, c", [(908, "experte", 500, 0.0), (908, "experte", 500, 1.0), (908, "schlecht", 2000, 3.0), (211, "mix", 500, 1.0), (233, "zufall", 2000, 10.0)])
def test_planung_und_gap_gegen_fitted_q_auf_den_rohdaten(welt, lage, N, c):
    inst = R.instanz(welt)
    D = R.datensatz(inst, lage, N, 7 * welt + 5)
    prio = L.prioritaet(inst, 7 * welt + 5)
    M = L.zaehlmodell(inst, D)
    pi, _, Q = L.plane(inst, M, prio, 1, c, "falle")
    Qf = fitted_q_direkt(inst, D, c)
    nz = inst.nz
    assert np.abs(Qf[nz] - Q[nz]).max() < 1e-8
    pif = L.politik_aus_q(Qf, prio)
    g_orakel = (inst.vstar - wert_iterativ(inst.welt, pif)) / (inst.vstar - (wert_zufall(inst)))
    assert inst.gap(pi) == pytest.approx(g_orakel, abs=1e-8)


def wert_zufall(inst):
    T, ziel = dynamik(inst.welt)
    V = [0.0] * inst.S
    for _ in range(20000):
        neu = [0.0 if s == ziel else sum(0.25 * w * (r + GAMMA * V[s2]) for a in range(4) for w, s2, r in T[(s, a)]) for s in range(inst.S)]
        ende = max(abs(a - b) for a, b in zip(neu, V)) < 1e-13
        V = neu
        if ende:
            break
    return V[inst.welt.start]


def test_vstar_und_zufallswert_gegen_eigene_iteration(inst908):
    T, ziel = dynamik(inst908.welt)
    V = [0.0] * inst908.S
    for _ in range(3000):
        V = [0.0 if s == ziel else max(sum(w * (r + GAMMA * V[s2]) for w, s2, r in T[(s, a)]) for a in range(4)) for s in range(inst908.S)]
    assert inst908.vstar == pytest.approx(V[inst908.welt.start], abs=1e-9)
    assert inst908.vzufall == pytest.approx(wert_zufall(inst908), abs=1e-9)


@pytest.mark.parametrize("welt, lage, N", [(908, "experte", 500), (908, "schlecht", 2000), (211, "zufall", 500)])
def test_referenz_gegen_eigene_beschraenkte_wertiteration(welt, lage, N):
    inst = R.instanz(welt)
    D = R.datensatz(inst, lage, N, 7 * welt + 5)
    prio = L.prioritaet(inst, 7 * welt + 5)
    M = L.zaehlmodell(inst, D)
    T, ziel = dynamik(inst.welt)
    V = [0.0] * inst.S
    for _ in range(3000):
        V = [0.0 if s == ziel else max(sum(w * (r + GAMMA * V[s2]) for w, s2, r in T[(s, a)]) if M["n"][s, a] >= 1 else V_MIN for a in range(4))
             for s in range(inst.S)]
    _, Vr, _ = L.referenz(inst, M["n"], prio, 1)
    assert Vr[inst.welt.start] == pytest.approx(V[inst.welt.start], abs=1e-8)


def test_weg_budget_und_weg_abdeckung_gegen_eigene_besuchszaehlung(inst908):
    D = R.datensatz(inst908, "experte", 2000, 3001)
    n = L.zaehlmodell(inst908, D)["n"]
    T, ziel = dynamik(inst908.welt)
    d = [0.0] * inst908.S
    masse = [0.0] * inst908.S
    masse[inst908.welt.start] = 1.0
    for t in range(3000):
        for s in range(inst908.S):
            d[s] += GAMMA ** t * masse[s]
        neu = [0.0] * inst908.S
        for s in range(inst908.S):
            if s != ziel and masse[s]:
                for w, s2, _ in T[(s, int(inst908.pistar[s]))]:
                    neu[s2] += w * masse[s]
        neu[ziel] = 0.0
        masse = neu
    d[ziel] = 0.0
    kz = R.weg_kennzahlen(inst908, n)
    assert np.allclose(kz["besuche"], d, atol=1e-9)
    nbeste = [n[s, int(inst908.pistar[s])] for s in range(inst908.S)]
    besucht = [s for s in range(inst908.S) if d[s] > 1e-9]
    B = sum(d[s] / nbeste[s] ** 0.5 for s in besucht if nbeste[s] >= 1)
    assert kz["B_teil"] == pytest.approx(B, abs=1e-9)
    assert L.weg_budget(inst908, n) == pytest.approx(kz["B"], abs=1e-12) if all(nbeste[s] >= 1 for s in besucht) else np.isnan(kz["B"])
    assert L.abdeckung_entlang_optimum(inst908, n, 1) == pytest.approx(sum(d[s] for s in range(inst908.S) if nbeste[s] >= 1) / sum(d), abs=1e-9)
