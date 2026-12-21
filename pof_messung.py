"""Vorrechnung der Messreihen -> daten/*.csv und daten/pof_kennzahlen.json.

Aufruf (im Repo-Ordner):  python pof_messung.py [haupt|rutschen|budget|niebelegt|hart|gleichheit] ...   (ohne Angabe alle; wenige Minuten)

Messaufbau: Lagerroboter 8 x 8, 60 Welten (Welt-Zufalls-Seeds 200 bis 259), Daten-Zufalls-Seed 7 * Welt + 5, Belohnung A (Schritt -1, Ziel +10, gamma 0,99),
vier Datenlagen, N = Übergänge (ganze Fahrten, bis N erreicht sind). gap = (V* - V_pi) / (V* - V_zufall) am Start, exakt."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import pof_constants as C  # noqa: E402
import pof_rechnung as R  # noqa: E402
import rw_logdaten as L  # noqa: E402

DATEN = Path(__file__).resolve().parent / "daten"
SPALTEN_HAUPT = (
    ["welt", "lage", "N", "abdeckung", "weg_abdeckung", "gap_verhalten", "batchq", "ausschluss"]
    + [f"c{c:g}" for c in C.C_MESSUNG]
    + [f"deckel{c:g}" for c in C.C_MESSUNG]
    + ["optimistisch_c1", "optimistisch_c10", "referenz"]
)
SPALTEN_RUTSCHEN = ["p", "welt", "lage", "N", "batchq", "ausschluss", "c1", "c3", "c10", "c30", "c100"]
C_RUTSCHEN = (1, 3, 10, 30, 100)
C_FEIN = tuple(1.04 ** k for k in range(1, 205))          # 1,04 bis etwa 3000


def welten():
    return range(C.LAB_ERSTES, C.LAB_ERSTES + C.LAB_ANZAHL)


def daten_seed(welt):
    return 7 * welt + 5


def fall(inst, welt, lage, n_max):
    """Datensatz der Lage mit n_max Übergängen; kleinere N sind die ersten Fahrten davon."""
    return L.daten(inst, lage, n_max, daten_seed(welt))


def zeile_haupt(inst, welt, lage, N, Dmax):
    D = L.kuerze(Dmax, N)
    M = L.zaehlmodell(inst, D)
    prio = L.prioritaet(inst, daten_seed(welt))
    n = M["n"]
    if lage == "mix":
        g_verh = float("nan")          # keine einzelne Politik (je Fahrt eine Münze)
    else:
        behav, _ = L.verhalten(inst, lage, daten_seed(welt))
        g_verh = inst.gap(behav[0])
    z = [welt, lage, N, L.abdeckung(inst, n), L.abdeckung_entlang_optimum(inst, n, 1), g_verh,
         inst.gap(R.politik_batch_q(inst, M, prio)), inst.gap(R.politik(inst, M, prio, 0))]
    z += [inst.gap(R.politik(inst, M, prio, c)) for c in C.C_MESSUNG]
    z += [inst.gap(L.plane(inst, M, prio, 1, float(c), "falle", deckel=True)[0]) for c in C.C_MESSUNG]
    z += [inst.gap(L.plane(inst, M, prio, 1, float(c), "opt0")[0]) for c in (1, 10)]
    z.append(R.referenz_gap(inst, M, prio))
    return z


def haupt():
    zeilen = []
    for welt in welten():
        inst = R.instanz(welt)
        for lage in C.LAGEN:
            Dmax = fall(inst, welt, lage, max(C.N_WERTE))
            for N in C.N_WERTE:
                zeilen.append(zeile_haupt(inst, welt, lage, N, Dmax))
        print(f"  haupt: Welt {welt}", flush=True)
    return zeilen


def zeile_rutschen(inst, p, welt, lage, N, Dmax):
    M = L.zaehlmodell(inst, L.kuerze(Dmax, N))
    prio = L.prioritaet(inst, daten_seed(welt))
    return [p, welt, lage, N, inst.gap(R.politik_batch_q(inst, M, prio)), inst.gap(R.politik(inst, M, prio, 0))] + [
        inst.gap(R.politik(inst, M, prio, c)) for c in C_RUTSCHEN]


def rutschen():
    zeilen = []
    for p in C.P_WERTE_MESSUNG:
        for welt in welten():
            inst = R.instanz(welt, p)
            for lage in C.LAGEN:
                Dmax = fall(inst, welt, lage, max(C.N_ALLE))
                for N in C.N_ALLE:
                    zeilen.append(zeile_rutschen(inst, p, welt, lage, N, Dmax))
        print(f"  rutschen: p = {p}", flush=True)
    return zeilen


def budget():
    """Fälle mit ganz belegtem bestem Weg: B, V*(Start) und das erste c (Gitter Faktor 1,04), bei dem der gap um mehr als 0,05 über dem gap bei c = 1 liegt."""
    zeilen = []
    for welt in welten():
        inst = R.instanz(welt)
        prio = L.prioritaet(inst, daten_seed(welt))
        for lage in C.LAGEN:
            Dmax = fall(inst, welt, lage, max(C.N_WERTE))
            for N in C.N_WERTE:
                M = L.zaehlmodell(inst, L.kuerze(Dmax, N))
                B = L.weg_budget(inst, M["n"])
                if np.isnan(B):
                    continue
                ref = inst.gap(R.politik(inst, M, prio, 1))
                kipp = float("nan")
                for c in C_FEIN:
                    if inst.gap(R.politik(inst, M, prio, c)) > ref + C.SCHWELLE_KIPPT:
                        kipp = c
                        break
                zeilen.append([welt, lage, N, B, inst.vstar, kipp])
        print(f"  budget: Welt {welt}", flush=True)
    return zeilen


def zeilen_niebelegt(welt):
    """N = 500, p = 0,1: in wie vielen Zellen mit Belegen wählt die Politik eine nie belegte Richtung, ob schon am Start, und welcher Anteil
    ihrer (abgezinsten, wahren) Besuche darauf fällt."""
    inst = R.instanz(welt)
    prio = L.prioritaet(inst, daten_seed(welt))
    zeilen = []
    for lage in C.LAGEN:
        M = L.zaehlmodell(inst, fall(inst, welt, lage, C.N_NIE))
        for c in C.C_NIE:
            pi = R.politik(inst, M, prio, c)
            mit_belegen = R.nie_belegt_gewaehlt(inst, M["n"], pi)[1]
            d = L.besuche_abgezinst(inst, pi)
            zeilen.append([welt, lage, c, int(mit_belegen.sum()), int(mit_belegen[inst.welt.start]), float(d[mit_belegen].sum() / d.sum())])
    return zeilen


def niebelegt():
    zeilen = []
    for welt in welten():
        zeilen += zeilen_niebelegt(welt)
    return zeilen


SPALTEN_NIE = ["welt", "lage", "c", "zellen", "start", "besuchsanteil"]
C_HART = (0,) + C.C_MESSUNG
SPALTEN_HART = ["welt", "lage", "N"] + [f"hart{c:g}" for c in C_HART]


def zeilen_hart(welt):
    """Vergleich harter Ausschluss (nie Belegtes darf nicht gewählt werden): gap je Datenlage, N und c, dieselben Datensätze wie die Hauptmessung."""
    inst = R.instanz(welt)
    prio = L.prioritaet(inst, daten_seed(welt))
    zeilen = []
    for lage in C.LAGEN:
        Dmax = fall(inst, welt, lage, max(C.N_WERTE))
        for N in C.N_WERTE:
            M = L.zaehlmodell(inst, L.kuerze(Dmax, N))
            zeilen.append([welt, lage, N] + [inst.gap(R.politik_hart(inst, M, prio, c)) for c in C_HART])
    return zeilen


def hart():
    zeilen = []
    for welt in welten():
        zeilen += zeilen_hart(welt)
    return zeilen


def gleichheit(welten_=range(C.LAB_ERSTES, C.LAB_ERSTES + 20)):
    """Planung im Zählmodell gegen Fitted Q Iteration auf denselben Zählungen (Mittel über die Belege, Abzug): größte Abweichung der Q-Werte."""
    groesste, faelle = 0.0, 0
    for welt in welten_:
        inst = R.instanz(welt)
        prio = L.prioritaet(inst, daten_seed(welt))
        for lage in C.LAGEN:
            Dmax = fall(inst, welt, lage, max(C.N_WERTE))
            for N in C.N_WERTE:
                M = L.zaehlmodell(inst, L.kuerze(Dmax, N))
                for c in (0.0, 1.0):
                    Qp = L.plane(inst, M, prio, 1, c, "falle")[2]
                    Qf = L.fitted_q(inst, M, q0=inst.vmin, tau=1, c=c)["Q"]
                    ok = inst.nz
                    groesste = max(groesste, float(np.abs(Qp[ok] - Qf[ok]).max()))
                    faelle += 1
        print(f"  gleichheit: Welt {welt}", flush=True)
    return {"faelle": faelle, "groesste_abweichung": groesste}


def schreibe(name, spalten, zeilen):
    DATEN.mkdir(exist_ok=True)

    def zelle(x):
        if isinstance(x, (float, np.floating)):
            return "nan" if np.isnan(x) else format(float(x) + 0.0, ".10g") if abs(x) >= 5e-11 else "0"
        return str(x)

    with open(DATEN / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(spalten)
        for z in zeilen:
            w.writerow([zelle(x) for x in z])


def main(args):
    t0 = time.time()
    was = args or ["haupt", "rutschen", "budget", "niebelegt", "hart", "gleichheit"]
    if "hart" in was:
        schreibe("pof_hart.csv", SPALTEN_HART, hart())
    if "niebelegt" in was:
        schreibe("pof_niebelegt.csv", SPALTEN_NIE, niebelegt())
    if "haupt" in was:
        schreibe("pof_haupt.csv", SPALTEN_HAUPT, haupt())
    if "rutschen" in was:
        schreibe("pof_rutschen.csv", SPALTEN_RUTSCHEN, rutschen())
    if "budget" in was:
        schreibe("pof_budget.csv", ["welt", "lage", "N", "B", "vstar", "kipp_c"], budget())
    if "gleichheit" in was:
        DATEN.mkdir(exist_ok=True)
        (DATEN / "pof_kennzahlen.json").write_text(json.dumps({"gleichheit": gleichheit()}, indent=1) + "\n", encoding="utf-8")
    print(f"fertig nach {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
