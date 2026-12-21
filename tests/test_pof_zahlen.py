"""Alle Zahlen der README aus den vorgerechneten Daten nachgerechnet."""

import re

import numpy as np
import pytest

import pof_auswertung as A
import pof_constants as C
import pof_rechnung as R
import rw_logdaten as L
from conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")
LAGE = {name: k for k, name in C.LAGE_NAME.items()}


def tabellenzeilen(kopf_beginn):
    """Datenzeilen der README-Tabelle, deren Kopfzeile so beginnt."""
    zeilen = README.splitlines()
    i = next(j for j, z in enumerate(zeilen) if z.startswith(kopf_beginn))
    out = []
    for z in zeilen[i + 2:]:
        if not z.startswith("|"):
            break
        out.append([x.strip() for x in z.strip("|").split("|")])
    return out


def test_haupttabelle():
    zeilen = tabellenzeilen("| Datenlage | N | Batch-Q(0) |")
    assert len(zeilen) == 12
    for name, n, *werte in zeilen:
        z = A.zelle(LAGE[name], int(n.replace(" ", "")))
        assert werte == [A.zahl(z[k][0]) for k in ("batchq", "ausschluss", "c1", "c30", "referenz")], (name, n)


def test_rutschtabelle():
    tab = A.lade("pof_rutschen.csv")
    zeilen = tabellenzeilen("| p | Datenlage |")
    assert len(zeilen) == 8
    for p, name, *werte in zeilen:
        m = A.auswahl(tab, p=float(p.replace(",", ".")), lage=LAGE[name], N=500.0)
        assert werte == [A.zahl(tab[k][m].mean()) for k in ("batchq", "ausschluss", "c1", "c30")], (p, name)


def test_spearman_tabelle():
    h = A.lade("pof_haupt.csv")
    zeilen = tabellenzeilen("| Datenmaß |")
    for (_, ref, aus), sp in zip(zeilen, ("weg_abdeckung", "abdeckung")):
        assert [ref, aus] == [A.zahl(A.spearman(h[sp], h[y]), 2).replace("-", "−") for y in ("referenz", "ausschluss")]


def test_fahrer_selbst():
    h = A.lade("pof_haupt.csv")
    for lage, wert in (("experte", "0,042"), ("schlecht", "0,377")):
        m = A.auswahl(h, lage=lage, N=500.0)
        assert A.zahl(h["gap_verhalten"][m].mean()) == wert
    assert f"gap 0,042 (Experte mit Rauschen) und 0,377 (Experte mit Fehlern)" in README
    assert A.zahl(h["gap_verhalten"][A.auswahl(h, lage="zufall", N=500.0)].mean()) == "1,000"


def test_gewinnanteil():
    a = A.gewinnanteile(1)
    v = [x for _, _, x in a]
    assert f"In {len(a)} der 12 Zellen" in README
    assert f"im Mittel {A.zahl(float(np.mean(v)), 2)} dieses Gewinns (Zellen {A.zahl(min(v), 2)} bis {A.zahl(max(v), 2)})" in README


def test_c_eins_gegen_ausschluss_und_batch_q():
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            z = A.zelle(lage, N)
            assert z["c1"][0] <= z["ausschluss"][0]
    h = A.lade("pof_haupt.csv")
    d = h["c1"] - h["ausschluss"]
    assert f"({len(d)} Fälle) ist c = 1 in {int((d > 1e-9).sum())} Fällen schlechter, nur in {int((d > 0.05).sum())} um mehr als 0,05" in README
    assert f"in {int((h['c1'] - h['batchq'] > 0.05).sum())} Fällen um mehr als 0,05 schlechter" in README


def test_kippschwellen():
    kipp = {(lage, N): A.erstes_c_kippt(A.zelle(lage, N)) for lage in C.LAGEN for N in C.N_WERTE}
    assert {kipp[(lage, 500)] for lage in C.LAGEN} == {30}
    assert min(kipp[(lage, 2000)] for lage in C.LAGEN) == 30 and max(kipp[(lage, 2000)] for lage in C.LAGEN) == 100
    viele = [kipp[(lage, 10000)] for lage in C.LAGEN if lage != "mix"]
    assert min(viele) == 100 and max(viele) == 300 and kipp[("mix", 10000)] is None
    assert "bei N = 500 in allen vier Datenlagen bei 30, bei N = 2 000 bei 30 bis 100, bei N = 10 000 bei 100 bis 300 (Mischung bis c = 3000 gar nicht)" in README
    assert all(A.zelle(lage, 500)["c30"][0] > A.zelle(lage, 500)["ausschluss"][0] + 0.05 for lage in C.LAGEN)
    assert sum(A.zelle(lage, 500)["c30"][0] > 1 for lage in C.LAGEN) == 2
    assert "in zwei davon sogar schlechter als Zufall" in README


def test_bestes_c():
    treffer = 0
    ausnahme = []
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            z = A.zelle(lage, N)
            best = min(z[f"c{c:g}"][0] for c in C.C_MESSUNG)
            if round(min(z["c1"][0], z["c3"][0]), 3) == round(best, 3):
                treffer += 1
            else:
                ausnahme.append((lage, N))
    assert treffer == 11 and ausnahme == [("mix", 500)]
    assert "in 11 von 12 Zellen" in README and "Ausnahme Mischung, N = 500" in README


def test_abzug_allein_und_deckelung():
    z = A.zelle("experte", 500)
    assert f"{A.zahl(z['optimistisch_c1'][0])} statt {A.zahl(z['c1'][0])}" in README
    gleich = frueher = 0
    for lage in C.LAGEN:
        for N in C.N_WERTE:
            zz = A.zelle(lage, N)
            ohne, mit = A.erstes_c_kippt(zz), A.erstes_c_kippt(zz, "deckel")
            gleich += ohne == mit
            frueher += mit is not None and (ohne is None or mit < ohne)
    assert (gleich, frueher) == (10, 2)
    assert f"in {gleich} von 12 Zellen dieselbe Kippschwelle, in {frueher} eine frühere" in README


def test_referenz():
    nah = [(lage, N) for lage in C.LAGEN for N in C.N_WERTE if A.zelle(lage, N)["c1"][0] - A.zelle(lage, N)["referenz"][0] > 0.025]
    assert nah == [("zufall", 500), ("zufall", 2000)]
    assert "in 10 von 12 Zellen höchstens 0,025 darüber" in README
    h = A.lade("pof_haupt.csv")
    d = h["ausschluss"] - h["referenz"]
    assert f"In {int((d < -1e-9).sum())} von {len(d)} Fällen ist die Politik ohne Abzug sogar besser als die Referenz (größter Abstand {A.zahl(-d.min())})" in README


def test_bester_weg_ganz_belegt():
    h = A.lade("pof_haupt.csv")
    voll = h["weg_abdeckung"] >= 1 - 1e-12
    assert h["referenz"][voll].max() < 1e-9
    assert f"In {int(voll.sum())} Fällen ist der beste Weg ganz belegt" in README
    assert f"ohne Abzug im Mittel {A.zahl(h['ausschluss'][voll].mean())} vom Optimum" in README
    assert f"Referenz {A.zahl(h['referenz'][~voll].mean())}, ohne Abzug {A.zahl(h['ausschluss'][~voll].mean())}" in README


def test_faustregel():
    k = A.kipp_budget()
    assert f"Von den {k['faelle']} Fällen mit ganz belegtem Weg kippen {k['kippt']} bis" in README
    assert f"im Median beim {A.zahl(k['median'], 1)}-Fachen von 100 / B, das kleinste Verhältnis ist {A.zahl(k['minimum'], 2)} ({k['unter_eins']} Fälle unter 1)" in README


def test_rutschen_gepaart():
    tab = A.lade("pof_rutschen.csv")
    besser = {}
    for p in C.P_WERTE_MESSUNG:
        besser[p] = 0
        for lage in C.LAGEN:
            for N in C.N_ALLE:
                m = A.auswahl(tab, p=p, lage=lage, N=float(N))
                mittel, se = A.mittel_se(tab["c1"][m] - tab["ausschluss"][m])
                besser[p] += mittel < -2 * se and mittel < -1e-9
                assert not (mittel > 2 * se and mittel > 1e-9), (p, lage, N)
    assert f"bei p = 0 in {besser[0.0]} Zellen besser, bei p = 0,1 in {besser[0.1]}, bei p = 0,2 in {besser[0.2]}" in README


def test_ausschluss_allein_in_einer_zelle_schlechter():
    tab = A.lade("pof_rutschen.csv")
    m = A.auswahl(tab, p=0.1, lage="zufall", N=5000.0)
    mittel, se = A.mittel_se(tab["ausschluss"][m] - tab["batchq"][m])
    assert f"N = 5 000: +{A.zahl(mittel)}, Standardfehler {A.zahl(se)}" in README


def test_beispielwelt_908(inst908):
    live = R.live(inst908, "experte", 500, 3001, 1)
    g = live["gaps"]
    satz = (f"mit Batch-Q(0) {A.zahl(live['gap_batchq'])}, ohne Abzug {A.zahl(g[0])}, mit c = 1 {A.zahl(g[1])}, mit c = 30 {A.zahl(g[30])}, "
            f"mit c = 100 {A.zahl(g[100])}; die Referenz hat {A.zahl(live['gap_referenz'])}")
    assert satz in README
    assert f"{inst908.S} Zustände" in README and "Welt-Zufalls-Seed 908" in README
    assert inst908.welt.p == C.P_RUTSCHEN == 0.1


def test_belohnung_b_und_gleichheit():
    assert "c / 10,9" in README
    assert (L.BELOHNUNG_B.schritt, L.BELOHNUNG_B.ziel) == (0.0, 10.0)
    g = A.kennzahlen()["gleichheit"]
    exponent = f"{g['groesste_abweichung']:.0e}".replace("e-", "e-")
    assert f"{exponent} in {g['faelle']} Vergleichen" in README


@pytest.mark.parametrize("muster", ["Raster 8 × 8", "60 Welten", "Zufalls-Seed 200 bis 259", "höchstens 64 Schritten", "22 % ein Regal", "Rutschen 0,1"])
def test_voraussetzungen_stehen_da(muster):
    assert muster in README
    assert (C.RASTER, C.LAB_ERSTES, C.LAB_ANZAHL) == (8, 200, 60)


def test_nie_belegt_tabelle():
    zeilen = tabellenzeilen("| c | Datensätze mit mindestens einer solchen Zelle |")
    assert [int(z[0]) for z in zeilen] == list(C.C_NIE)
    for c, datensaetze, start, anteil in zeilen:
        v = A.nie_belegt(int(c))
        assert v["von"] == 240
        assert [datensaetze, start, anteil] == [str(v["datensaetze"]), str(v["start"]), A.anteil_text(v["besuchsanteil"])]
    n30 = A.nie_belegt(30)
    assert f"c = 30 in {n30['datensaetze']} von {n30['von']} Messdatensätzen" in README
    tab = A.lade("pof_niebelegt.csv")
    m1, m0 = A.auswahl(tab, lage="zufall", c=1.0), A.auswahl(tab, lage="zufall", c=0.0)
    assert (f"{int((tab['zellen'][m1] > 0).sum())} von {int(m1.sum())} Datensätzen, Besuchsanteil {A.anteil_text(tab['besuchsanteil'][m1].mean())} "
            f"(bei c = 0: {A.anteil_text(tab['besuchsanteil'][m0].mean())})") in README


def test_regalanteil_und_zufallsaktion_des_fehlerfahrers():
    waende = [R.instanz(w).welt.wand.mean() for w in range(C.LAB_ERSTES, C.LAB_ERSTES + C.LAB_ANZAHL)]
    assert f"in den 60 Messwelten {100 * min(waende):.0f} bis {100 * max(waende):.0f} %, im Mittel {100 * np.mean(waende):.0f} %" in README
    nicht_optimal = []
    for welt in range(C.LAB_ERSTES, C.LAB_ERSTES + C.LAB_ANZAHL):
        inst = R.instanz(welt)
        aktion = L.schlechter_experte(inst, 0.25, 7 * welt + 5, eps=0.0).argmax(axis=1)
        nicht_optimal.append((aktion != inst.pistar)[~inst.welt.endzustand].mean())
    assert 0.15 < np.mean(nicht_optimal) < 0.25                          # die Zufallsrichtung trifft manchmal die richtige
    assert "Wahrscheinlichkeit 1/4 eine fest gezogene Zufallsrichtung" in README and "Viertel der Zustände falsch" not in README


def test_schlecht_belegte_faelle_und_spearman_je_zelle():
    h = A.lade("pof_haupt.csv")
    m = h["referenz"] > 0.9
    beste = np.min([h["ausschluss"]] + [h[f"c{c:g}"] for c in C.C_MESSUNG], axis=0)
    assert int((beste[m] < 0.5).sum()) == 0
    assert f"in den {int(m.sum())} Messfällen mit Referenz-gap über 0,9" in README
    weg, anteil = A.spearman_je_zelle("weg_abdeckung"), A.spearman_je_zelle("abdeckung")
    assert sum(abs(a) > abs(b) for a, b in zip(weg, anteil)) == 12
    satz = f"zwischen {A.zahl(min(weg), 2)} und {A.zahl(max(weg), 2)}".replace("-", "−")
    assert satz in README


def test_ausschluss_allein_auch_bei_p_02():
    tab = A.lade("pof_rutschen.csv")
    for N in (5000, 10000):
        m = A.auswahl(tab, p=0.2, lage="zufall", N=float(N))
        assert f"+{A.zahl((tab['ausschluss'][m] - tab['batchq'][m]).mean())}" in README
    assert "in zwei Zellen bei p = 0,2" in README


def test_readme_hat_keine_platzhalter():
    assert not re.search(r"TESTZAHL|TODO|XXX", README)
