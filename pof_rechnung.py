"""Die Rechnung der Demo: die Verfahren auf einem Datensatz, die Kennzahlen des besten Wegs und das Raster.

Alles Planen läuft über den gemeinsamen Datenkern (rw_logdaten); hier steht nur, was die Demo zusätzlich braucht. Keine Zufallsquelle außer der des Kerns."""

import numpy as np

import pof_constants as C
import rw_logdaten as L


def instanz(labyrinth=C.LABYRINTH, p=C.P_RUTSCHEN):
    """Welt der Demo mit exakter Lösung (Belohnung A: Schritt -1, Ziel +10, gamma 0,99)."""
    return L.Inst(C.RASTER, labyrinth, p)


def datensatz(inst, lage, n, seed):
    """Logdaten der Datenlage mit mindestens n Übergängen (ganze Fahrten)."""
    return L.daten(inst, lage, n, seed)


def politik(inst, M, prio, c):
    """Planung im Zählmodell nach der Regel der Demo: nie Belegtes zählt -100 (verboten ist es nicht), belegte Paare bekommen den Abzug c / sqrt(Belege). c = 0: ohne Abzug."""
    return L.plane(inst, M, prio, 1, float(c), "falle")[0]


GESPERRT = -1e9       # Belohnung eines gesperrten Paars: kleiner als jede erreichbare Summe (Abzug höchstens c je Schritt, c <= 3000)


def politik_hart(inst, M, prio, c):
    """Harter Ausschluss als Vergleich: eine nie belegte Richtung darf gar nicht gewählt werden. Nur eine Zelle ohne jeden Beleg wählt beliebig
    (ihr Wert ist -100). Belegte mit Abzug c / sqrt(Belege). Gleiches Ergebnis wie rw_logdaten.fitted_q(ausschluss=True), exakt gelöst.

    Die Regel der Demo (`politik`) ist eine andere: dort zählt nie Belegtes -100 und wird gewählt, wenn alles Belegte darunter liegt."""
    n = M["n"]
    ok = n >= 1
    P = np.where(ok[..., None], M["P"], 0.0)
    R = np.where(ok, M["R"] - c / np.sqrt(np.maximum(n, 1.0)), np.where(ok.any(axis=1)[:, None], GESPERRT, inst.vmin))
    end = inst.welt.endzustand
    P[end] = 0.0
    R[end] = 0.0
    return L.loese_mdp(P, R, inst.gamma, prio)[0]


def politik_batch_q(inst, M, prio):
    """Batch-Q(0): nie belegte Paare behalten den Startwert 0 (für die Falle zu optimistisch)."""
    return L.plane(inst, M, prio, 1, 0.0, "opt0")[0]


def referenz_gap(inst, M, prio):
    """gap der besten Politik, die nur Belegtes wählt, geplant im WAHREN Modell. Keine obere Schranke."""
    return inst.gap(L.referenz(inst, M["n"], prio, 1)[0])


def bester_weg(inst):
    """Zellen des besten Wegs ohne Rutschen: ab dem Start die gewollte optimale Richtung bis zum Ziel (ohne Wiederholung)."""
    w = inst.welt
    s = w.start
    weg = [s]
    while not w.endzustand[s]:
        s = int(w.bewegung[s, int(inst.pistar[s])])
        if s in weg:
            break
        weg.append(s)
    return weg


def weg_kennzahlen(inst, n):
    """Belege und abgezinste Besuche des besten Wegs (mit Rutschen, exakt).

    Rückgabe dict: besuche (S,), n_beste (S,) Belege der optimalen Richtung je Zelle, besucht (bool, d > 1e-9), fehlt (bool: besucht und nie belegt),
    B_teil = Summe d(s) / sqrt(n(s, pi*(s))) über die besuchten und belegten Zellen, B (= B_teil, wenn nichts fehlt, sonst nan; gleich rw_logdaten.weg_budget),
    anteil_fehlt = Anteil der Besuche auf nie belegten Paaren."""
    d = L.besuche_abgezinst(inst, inst.expert_det)
    nbeste = n[np.arange(inst.S), inst.pistar]
    besucht = d > 1e-9
    fehlt = besucht & (nbeste < 1)
    ok = besucht & (nbeste >= 1)
    b_teil = float((d[ok] / np.sqrt(nbeste[ok])).sum())
    gesamt = float(d[besucht].sum())
    return dict(
        besuche=d,
        n_beste=nbeste,
        besucht=besucht,
        fehlt=fehlt,
        B_teil=b_teil,
        B=float("nan") if fehlt.any() else b_teil,
        anteil_fehlt=float(d[fehlt].sum() / gesamt) if gesamt > 0 else 0.0,
    )


def nie_belegt_gewaehlt(inst, n, pi):
    """Zellen (ohne Ziel), in denen pi eine nie belegte Richtung wählt: (alle solchen Zellen, davon Zellen, in denen andere Richtungen Belege haben), je als bool (S,).

    Nie Belegtes zählt fest -100; ein belegtes Paar kann durch den Abzug darunter fallen (bei c = 0 auch genau gleichauf liegen), dann wird doch nie Gesehenes gewählt."""
    nie = (n[np.arange(inst.S), pi] < 1) & ~inst.welt.endzustand
    return nie, nie & (n.sum(axis=1) >= 1)


def abzug_je_zelle(n_beste, c):
    """c / sqrt(n) der optimalen Richtung je Zelle; nan, wenn nie belegt (dort gibt es keinen Abzug, die Richtung zählt -100)."""
    out = np.full(n_beste.shape, np.nan)
    ok = n_beste >= 1
    out[ok] = float(c) / np.sqrt(n_beste[ok])
    return out


def live(inst, lage, n, seed, c):
    """Alles, was Reiter 2 für einen Datensatz braucht."""
    D = datensatz(inst, lage, n, seed)
    M = L.zaehlmodell(inst, D)
    prio = L.prioritaet(inst, seed)
    stufen = sorted(set(C.C_WERTE) | {c})
    politiken = {x: politik(inst, M, prio, x) for x in stufen}
    gaps = {x: inst.gap(pi) for x, pi in politiken.items()}
    nie = {}
    for x, pi in politiken.items():
        alle, mit_belegen = nie_belegt_gewaehlt(inst, M["n"], pi)
        nie[x] = (int(alle.sum()), int(mit_belegen.sum()))
    return dict(
        nie_belegt=nie,
        daten_n=D["N"],
        fahrten=D["s"].shape[0],
        n=M["n"],
        abdeckung=L.abdeckung(inst, M["n"]),
        weg_abdeckung=L.abdeckung_entlang_optimum(inst, M["n"], 1),
        kennzahlen=weg_kennzahlen(inst, M["n"]),
        gaps=gaps,
        gap_batchq=inst.gap(politik_batch_q(inst, M, prio)),
        gap_referenz=referenz_gap(inst, M, prio),
    )
